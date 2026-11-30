"""Coordinator side of the vLLM worker: engine settings, runtime plans, and the process.

Every stage that runs the model talks to one persistent worker process in the vLLM
environment. The coordinator resolves the model-specific plan from the steering
profile and method config; the worker loads the model once and serves commands.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from multisteer.activations.models import ActivationSite
from multisteer.core import FrozenModel
from multisteer.model.plan import PlanSite, RuntimePlan

RESPONSE_PREFIX = "MULTISTEER_VLLM_RESPONSE "


class VLLMEngineConfig(FrozenModel):
    """Operational settings for the isolated vLLM worker."""

    python: Path | None = None
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = Field(default=0.65, gt=0, le=1)
    max_model_len: int = Field(default=4096, gt=0, strict=True)
    max_num_seqs: int = Field(default=64, gt=0, strict=True)
    max_num_batched_tokens: int = Field(default=32768, gt=0, strict=True)
    tensor_parallel_size: int = Field(default=1, gt=0, strict=True)
    enforce_eager: bool = False
    # Steering marks each request's last prompt token from the batch layout. Prefix
    # caching and chunked prefill would split or skip prompts and must stay off.
    enable_prefix_caching: Literal[False] = False
    enable_chunked_prefill: Literal[False] = False
    allow_download: bool = False
    startup_timeout_s: float = Field(default=600, gt=0)

    @property
    def numerics(self) -> dict[str, Any]:
        """Settings that can change computed values, for cache and bank identities."""
        return self.model_dump(
            mode="json", exclude={"python", "allow_download", "startup_timeout_s"}
        )


def _plan_site(site: ActivationSite) -> PlanSite:
    return PlanSite(id=site.id, module=site.module, component=site.component, capture=site.capture)


def _architecture(profile: Any) -> dict[str, str]:
    if profile is None or profile.vllm is None:
        raise ValueError("vLLM requires a steering profile with a `vllm` section")
    return {
        "architecture": profile.vllm.architecture,
        "base_class": profile.vllm.base_class,
        "hidden_size": profile.vllm.hidden_size,
    }


def steering_plan(profile: Any, method: Any, *, max_attributes: int) -> RuntimePlan:
    """Hook every site of the method's profile site set with its runtime operation."""
    from multisteer.methods.registry import create_method

    implementation = create_method(method)
    template = implementation.parse_request(method.request)
    operation, options = implementation.runtime_operation(
        template, max_attributes=max(1, max_attributes)
    )
    try:
        site_set = profile.methods[method.handler].activation_site_set
    except KeyError as error:
        raise ValueError(f"steering profile has no sites for method {method.handler!r}") from error
    return RuntimePlan(
        **_architecture(profile),
        mode="steer",
        sites=tuple(_plan_site(site) for site in profile.site_sets[site_set]),
        token_scope=template.token_scope,
        operation=f"{operation.__module__}:{operation.__qualname__}",
        operation_options=options,
    )


def capture_plan(
    profile: Any, sites: Sequence[ActivationSite], *, positions: Literal["last", "all"]
) -> RuntimePlan:
    return RuntimePlan(
        **_architecture(profile),
        mode="capture",
        sites=tuple(_plan_site(site) for site in sites),
        positions=positions,
    )


def resolve_vllm_python(configured: Path | None, repository: Path) -> Path:
    """Resolve the deliberately separate vLLM environment without hidden fallback."""

    candidates = []
    if configured is not None:
        candidates.append(configured)
    if value := os.environ.get("MULTISTEER_VLLM_PYTHON"):
        candidates.append(Path(value))
    candidates.append(repository / ".venv-vllm" / "bin" / "python")
    if importlib.util.find_spec("vllm") is not None:
        candidates.append(Path(sys.executable))
    for candidate in candidates:
        # Preserve virtual-environment interpreter symlinks. Resolving them to the
        # underlying uv-managed CPython silently drops that environment's site-packages.
        resolved = candidate.expanduser().absolute()
        if resolved.is_file() and os.access(resolved, os.X_OK):
            return resolved
    rendered = ", ".join(str(path) for path in candidates)
    raise RuntimeError(
        "no vLLM Python was found; set generation.vllm.python or MULTISTEER_VLLM_PYTHON "
        f"(checked: {rendered})"
    )


def vllm_versions(engine: VLLMEngineConfig) -> dict[str, str]:
    """Package versions of the worker environment, without starting an engine."""
    repository = Path(__file__).resolve().parents[2]
    python = resolve_vllm_python(engine.python, repository)
    script = (
        "import json, importlib.metadata as m\n"
        "print(json.dumps({n: m.version(n) for n in "
        "('vllm', 'torch', 'transformers', 'tokenizers', 'safetensors')}))"
    )
    output = subprocess.run(
        [str(python), "-I", "-c", script], check=True, capture_output=True, text=True
    )
    return json.loads(output.stdout.strip().splitlines()[-1])


class ModelWorker:
    """Own one vLLM engine in the vLLM environment and send it commands."""

    def __init__(
        self,
        *,
        model: dict[str, Any],
        engine: VLLMEngineConfig,
        seed: int,
        plan: RuntimePlan | None = None,
        method: dict[str, Any] | None = None,
    ) -> None:
        self.repository = Path(__file__).resolve().parents[2]
        self.engine = engine
        identity = {
            "model": model,
            "engine": engine.numerics,
            "plan": plan.to_json() if plan is not None else None,
        }
        self._cache_key = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:20]
        self._temporary = tempfile.TemporaryDirectory(prefix="multisteer-vllm-worker-")
        root = Path(self._temporary.name)
        plan_path = plan.write(root / "plan.json") if plan is not None else None
        self._init_path = root / "init.json"
        self._init_path.write_text(
            json.dumps(
                {
                    "model": model,
                    "engine": engine.model_dump(mode="json"),
                    "seed": seed,
                    "method": method,
                    "plan_path": str(plan_path) if plan_path else None,
                }
            )
        )
        self._process: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None

    def _read_output(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        for line in self._process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _receive(self, log_path: Path, timeout: float | None = None) -> dict[str, Any]:
        deadline = None if timeout is None else time.monotonic() + timeout
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8", buffering=1) as log:
            while True:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                try:
                    line = self._lines.get(timeout=remaining)
                except queue.Empty as error:
                    self.close(kill=True)
                    raise TimeoutError("timed out waiting for the vLLM worker") from error
                if line is None:
                    code = self._process.poll() if self._process is not None else -1
                    raise subprocess.CalledProcessError(code or 1, "multisteer.model.worker")
                if line.startswith(RESPONSE_PREFIX):
                    payload = json.loads(line[len(RESPONSE_PREFIX) :])
                    if not payload.get("ok"):
                        details = payload.get("traceback", payload.get("error", ""))
                        log.write(details + "\n")
                        print(details, flush=True)
                        raise subprocess.CalledProcessError(
                            1, "multisteer.model.worker", output=details
                        )
                    return payload
                log.write(line)
                print(line, end="", flush=True)

    def start(self, log_path: Path) -> None:
        if self._process is not None:
            return
        python = resolve_vllm_python(self.engine.python, self.repository)
        environment = os.environ.copy()
        environment["PATH"] = str(python.parent) + os.pathsep + environment.get("PATH", "")
        environment["PYTHONPATH"] = (
            str(self.repository) + os.pathsep + environment.get("PYTHONPATH", "")
        )
        # Run the engine core in this worker process. Every request of a call is then
        # queued before the first scheduler step, so batch composition (and with it
        # the bf16 numerics) is identical on every rerun. Captured activations and
        # steering states also stay in-process instead of being pickled.
        environment["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        cache_root = Path(
            environment.get(
                "MULTISTEER_VLLM_CACHE_ROOT", str(Path.home() / ".cache" / "vllm" / "multisteer")
            )
        )
        environment["VLLM_CACHE_ROOT"] = str(cache_root / self._cache_key)
        if not self.engine.allow_download:
            environment.setdefault("HF_HUB_OFFLINE", "1")
            environment.setdefault("TRANSFORMERS_OFFLINE", "1")
        command = [str(python), "-u", "-m", "multisteer.model.worker", str(self._init_path)]
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
            env=environment,
        )
        self._reader = threading.Thread(target=self._read_output, daemon=True)
        self._reader.start()
        self._receive(log_path, float(self.engine.startup_timeout_s))

    def request(self, command: str, config_path: Path, log_path: Path) -> dict[str, Any]:
        """Run one ``generate``, ``collect`` or ``capture`` command to completion."""
        self.start(log_path)
        assert self._process is not None and self._process.stdin is not None
        self._process.stdin.write(json.dumps({"command": command, "config": str(config_path)}))
        self._process.stdin.write("\n")
        self._process.stdin.flush()
        return self._receive(log_path)

    def generate(self, config_path: Path, log_path: Path) -> dict[str, Any]:
        return self.request("generate", config_path, log_path)

    def close(self, *, kill: bool = False) -> None:
        process = self._process
        if process is None:
            self._temporary.cleanup()
            return
        if process.poll() is None and not kill and process.stdin is not None:
            try:
                process.stdin.write(json.dumps({"command": "shutdown"}) + "\n")
                process.stdin.flush()
                process.wait(timeout=60)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                kill = True
        if process.poll() is None and kill:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        self._process = None
        self._temporary.cleanup()

    def __enter__(self) -> ModelWorker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close(kill=exc[0] is not None)


__all__ = [
    "ModelWorker",
    "RESPONSE_PREFIX",
    "VLLMEngineConfig",
    "capture_plan",
    "resolve_vllm_python",
    "steering_plan",
    "vllm_versions",
]
