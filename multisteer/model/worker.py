"""Long-lived vLLM worker: generation, activation extraction and feature capture.

Run as ``python -m multisteer.model.worker INIT.json`` inside the vLLM environment;
``multisteer.model.client.ModelWorker`` starts it and sends one JSON command per line.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from itertools import batched
from pathlib import Path
from typing import Any

import yaml

from multisteer.model.client import RESPONSE_PREFIX

SUPPORTED_ARGS = frozenset(
    {
        "max_new_tokens",
        "do_sample",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "stop_token_ids",
        "eos_token_id",
    }
)


def request_seed(base: int, prompt_id: str, sample: int) -> int:
    """A sampling seed for one sample of one prompt, independent of batch and condition."""
    digest = hashlib.sha256(f"{base}\0{prompt_id}\0{sample}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def sampling_arguments(args: Mapping[str, Any], *, repetition_penalty: float) -> dict[str, Any]:
    """Transformers ``generate`` semantics as vLLM sampling arguments.

    ``generate`` merges the checkpoint's generation config, so its repetition penalty
    applies under greedy decoding too; explicit arguments override it. Greedy decoding
    ignores the sampling-only settings, as Transformers does.
    """
    args = {key: value for key, value in args.items() if value is not None}
    if unknown := args.keys() - SUPPORTED_ARGS:
        raise ValueError(f"unsupported generation args: {sorted(unknown)}")
    args.pop("max_new_tokens", None)
    do_sample = args.pop("do_sample", False)
    eos_token_id = args.pop("eos_token_id", None)
    if eos_token_id is not None:
        values = eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id]
        args["stop_token_ids"] = [*args.get("stop_token_ids", []), *values]
    args.setdefault("repetition_penalty", repetition_penalty)
    if not do_sample:
        args["temperature"] = 0.0
        for name in ("top_p", "top_k", "min_p"):
            args.pop(name, None)
    return args


def _reply(**payload: Any) -> None:
    print(RESPONSE_PREFIX + json.dumps(payload, allow_nan=False), flush=True)


def _read(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    return json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)


def engine_arguments(
    model_args: Mapping[str, Any],
    tokenizer_args: Mapping[str, Any],
    engine: Mapping[str, Any],
    *,
    seed: int,
    plan: Any | None,
) -> dict[str, Any]:
    """The ``vllm.LLM`` arguments for a model config, engine settings and runtime plan."""
    kwargs: dict[str, Any] = {
        "model": model_args["pretrained_model_name_or_path"],
        "dtype": engine["dtype"],
        "seed": seed,
        "gpu_memory_utilization": engine["gpu_memory_utilization"],
        "max_model_len": engine["max_model_len"],
        "max_num_seqs": engine["max_num_seqs"],
        "max_num_batched_tokens": engine["max_num_batched_tokens"],
        "tensor_parallel_size": engine["tensor_parallel_size"],
        "enable_prefix_caching": False,
        "enable_chunked_prefill": False,
        # Asynchronous scheduling lets step timing decide which sampled tokens the
        # repetition penalty sees; exact reruns need synchronous scheduling.
        "async_scheduling": False,
        # Capture hooks record per-request tensors in Python and must run eagerly.
        "enforce_eager": engine["enforce_eager"] or (plan is not None and plan.mode == "capture"),
        "trust_remote_code": bool(model_args.get("trust_remote_code", False)),
    }
    if model_args.get("language_model_only"):
        # A multimodal checkpoint's language model alone: vLLM builds no vision tower, loads
        # none of its weights, and runs the model as text-only. Steered and unsteered workers
        # load the same model.
        kwargs["language_model_only"] = True
    if revision := model_args.get("revision"):
        kwargs["revision"] = revision
    if tokenizer_revision := tokenizer_args.get("revision"):
        kwargs["tokenizer_revision"] = tokenizer_revision
    if cache_dir := model_args.get("cache_dir"):
        kwargs["download_dir"] = cache_dir
    if plan is not None:
        kwargs["model_class_overrides"] = {
            plan.architecture: "multisteer.model.models:SteeredForCausalLM"
        }
    return kwargs


class Engine:
    def __init__(self, payload: dict[str, Any]) -> None:
        from multisteer.model.plan import PLAN_ENV, RuntimePlan

        plan_path = payload.get("plan_path")
        self.plan = RuntimePlan.read(plan_path) if plan_path else None
        if plan_path:
            os.environ[PLAN_ENV] = plan_path
        model = payload["model"]
        engine = payload["engine"]

        import torch
        from transformers import AutoTokenizer, GenerationConfig
        from vllm import LLM

        model_args = model["model_args"]
        tokenizer_args = dict(model["tokenizer_args"])
        local = not engine.get("allow_download", False)
        if local:
            tokenizer_args.setdefault("local_files_only", True)
        self.tokenizer = AutoTokenizer.from_pretrained(**tokenizer_args)
        self.template = model["template_args"]
        model_id = model_args["pretrained_model_name_or_path"]
        self.llm = LLM(
            **engine_arguments(
                model_args, tokenizer_args, engine, seed=payload["seed"], plan=self.plan
            )
        )
        self.dtype = getattr(torch, engine["dtype"])
        # Transformers' generate() applies the checkpoint's generation_config.json under
        # greedy decoding too (e.g. Qwen2.5's repetition_penalty=1.05). Mirror that.
        try:
            generation = GenerationConfig.from_pretrained(
                model_id,
                revision=model_args.get("revision"),
                local_files_only=local,
                cache_dir=model_args.get("cache_dir"),
            )
        except OSError:  # no generation_config.json: Transformers' defaults apply
            generation = GenerationConfig()
        eos = generation.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
        self.repetition_penalty = float(generation.repetition_penalty or 1.0)
        unsupported = {
            name: getattr(generation, name, None)
            for name in ("no_repeat_ngram_size", "bad_words_ids", "sequence_bias")
            if getattr(generation, name, None)
        }
        if unsupported:
            raise ValueError(f"checkpoint generation settings have no vLLM mapping: {unsupported}")
        self.method_config = payload.get("method")
        self._methods: OrderedDict[Path, Any] = OrderedDict()

    # Rendering and sampling -------------------------------------------------------------

    def token_ids(
        self, messages: list[dict[str, str]], *, max_input_tokens: int | None = None
    ) -> list[int]:
        options = {
            **dict(self.template.get("chat_template_kwargs") or {}),
            "tokenize": True,
            "add_generation_prompt": True,
        }
        if max_input_tokens:
            options.update(truncation=True, max_length=max_input_tokens)
        values = self.tokenizer.apply_chat_template(messages, **options)
        if isinstance(values, Mapping):
            values = values["input_ids"]
        return list(values)

    def sampling(self, args: Mapping[str, Any], *, max_tokens: int, seed: int) -> Any:
        from vllm import SamplingParams

        return SamplingParams(
            max_tokens=max_tokens,
            seed=seed,
            **sampling_arguments(args, repetition_penalty=self.repetition_penalty),
        )

    def stop_index(self, tokens: Sequence[int], extra: Sequence[int] = ()) -> int | None:
        stops = self.stop_ids | set(extra)
        return next((index for index, token in enumerate(tokens) if token in stops), None)

    # Steering state ----------------------------------------------------------------------

    def _method(self, artifact: Path) -> Any:
        from multisteer.methods.registry import create_method

        key = artifact.resolve()
        if key not in self._methods:
            prototype = create_method(self.method_config)
            self._methods[key] = type(prototype).load(key, device="cpu", dtype=self.dtype)
            while len(self._methods) > 4:
                self._methods.popitem(last=False)
        self._methods.move_to_end(key)
        return self._methods[key]

    def configure(self, artifact: Path | None, request: Any | None) -> None:
        from multisteer.model.runtime import configure

        if self.plan is None or self.plan.mode != "steer":
            if request is not None:
                raise ValueError("an unsteered vLLM worker received a steering request")
            return
        states: dict[str, Any] = {}
        if request is not None:
            if artifact is None:
                raise ValueError("steered vLLM generation requires a fitted artifact")
            if request.token_scope != self.plan.token_scope:
                raise ValueError(
                    f"request token_scope {request.token_scope!r} differs from the worker's "
                    f"{self.plan.token_scope!r}"
                )
            states = self._method(artifact).runtime_state(request)
        self.llm.apply_model(partial(configure, states=states))

    # Commands -------------------------------------------------------------------------

    @staticmethod
    def _instructions(config: Any, prompt: Any) -> str | None:
        parts = []
        if config.system_instructions is not None:
            parts.append(config.system_instructions[prompt.prompt_id])
        if config.attribute_system_instructions is not None:
            order = config.attribute_instruction_order or tuple(
                config.attribute_system_instructions
            )
            parts.extend(
                config.attribute_system_instructions[attribute][prompt.prompt_id]
                for attribute in order
                if attribute in config.attribute_system_instructions
            )
        return "\n\n".join(parts) if parts else None

    def generate(self, path: Path) -> dict[str, Any]:
        from multisteer.data.datasets.models import AffordanceRecord
        from multisteer.evaluation.models import EvaluationInput, ResponseRecord
        from multisteer.generation import GenerateConfig
        from multisteer.methods.registry import create_method
        from multisteer.prompting import system_with_instructions

        config = GenerateConfig.model_validate(_read(path))
        if config.output.exists():
            raise FileExistsError(f"generation output already exists: {config.output}")
        prompts = tuple(
            AffordanceRecord.model_validate(row)
            for row in json.loads(config.prompts.read_text(encoding="utf-8"))
        )
        request = None
        if config.method is not None:
            request = create_method(config.method).parse_request(config.method.request)
        generation = config.generation
        max_tokens = generation.args.get("max_new_tokens")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("generation args require a positive integer max_new_tokens")
        if generation.continuation_mode == "eos":
            # Continuing a capped response until EOS is one longer generation.
            max_tokens = max(max_tokens, generation.max_total_new_tokens)
        extra_stops = generation.args.get("eos_token_id") or ()
        if not isinstance(extra_stops, (list, tuple)):
            extra_stops = (extra_stops,)
        order = {prompt.prompt_id: index for index, prompt in enumerate(prompts)}
        records = []
        started = time.monotonic()
        self.configure(config.artifact, request)
        rendered: dict[str, list[int]] = {}
        for prompt in prompts:
            instruction = self._instructions(config, prompt)
            system = system_with_instructions(
                config.model.template_args.system_prompt,
                (instruction,) if instruction else (),
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt.prompt},
            ]
            rendered[prompt.prompt_id] = self.token_ids(
                messages, max_input_tokens=generation.max_input_tokens
            )
        # Every sample of every prompt is one request with its own seed, so a prompt
        # draws the same random numbers in every condition and under any batching.
        requests = [
            (sample, prompt)
            for sample in range(generation.samples_per_prompt)
            for prompt in prompts
        ]
        for batch in batched(requests, generation.batch_size):
            outputs = self.llm.generate(
                [{"prompt_token_ids": rendered[prompt.prompt_id]} for _, prompt in batch],
                [
                    self.sampling(
                        generation.args,
                        max_tokens=max_tokens,
                        seed=request_seed(generation.seed, prompt.prompt_id, sample),
                    )
                    for sample, prompt in batch
                ],
                use_tqdm=False,
            )
            for (sample, prompt), output in zip(batch, outputs, strict=True):
                tokens = list(output.outputs[0].token_ids)
                end = self.stop_index(tokens, extra_stops)
                records.append(
                    ResponseRecord(
                        prompt=prompt,
                        condition_id=config.condition.id,
                        sample_id=sample,
                        response=self.tokenizer.decode(tokens, skip_special_tokens=True),
                        output_tokens=end + 1 if end is not None else len(tokens),
                        finish_reason="eos" if end is not None else "length",
                    )
                )
        records.sort(key=lambda row: (row.sample_id, order[row.prompt.prompt_id]))
        conditions = (config.condition,)
        if config.baseline is not None:
            baseline = EvaluationInput.model_validate_json(
                config.baseline.read_text(encoding="utf-8")
            )
            conditions = (*baseline.conditions, *conditions)
            records = [*baseline.responses, *records]
        data = EvaluationInput(
            conditions=conditions,
            responses=tuple(records),
            metadata={
                **config.metadata,
                "generation": generation.model_dump(mode="json"),
                "backend": "vllm",
            },
        )
        config.output.mkdir(parents=True, exist_ok=False)
        (config.output / "responses.json").write_text(
            data.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        elapsed = time.monotonic() - started
        print(
            f"Saved {len(records)} responses to {config.output / 'responses.json'} "
            f"in {elapsed:.1f}s",
            flush=True,
        )
        return {"responses": len(records), "seconds": elapsed}

    def capture(self, sequences: Sequence[Sequence[int]]) -> list[dict[str, Any]]:
        """Run one prefill per token sequence and return its captured site tensors."""
        from vllm import SamplingParams

        from multisteer.model.runtime import set_capturing, take_captures

        if self.plan is None or self.plan.mode != "capture":
            raise ValueError("this worker was not started with a capture plan")
        self.llm.apply_model(partial(set_capturing, enabled=True))
        try:
            self.llm.generate(
                [{"prompt_token_ids": list(ids)} for ids in sequences],
                SamplingParams(max_tokens=1, temperature=0.0),
                use_tqdm=False,
            )
            captures = self.llm.apply_model(take_captures)[0]
        finally:
            self.llm.apply_model(partial(set_capturing, enabled=False))
        results = []
        for ids in sequences:
            bucket = captures.get(tuple(ids))
            if not bucket:
                raise RuntimeError("a submitted prompt was not captured in one prefill step")
            results.append(bucket.pop(0))
        return results

    def respond(self, prompts: Sequence[Sequence[int]], max_tokens: int) -> list[list[int]]:
        """Greedy responses under the checkpoint's generation settings, stop token excluded."""
        outputs = self.llm.generate(
            [{"prompt_token_ids": list(ids)} for ids in prompts],
            self.sampling({}, max_tokens=max_tokens, seed=0),
            use_tqdm=False,
        )
        responses = []
        for output in outputs:
            tokens = list(output.outputs[0].token_ids)
            end = self.stop_index(tokens)
            responses.append(tokens if end is None else tokens[:end])
        return responses

    def collect(self, path: Path) -> dict[str, Any]:
        """Extract one attribute's paired activations into a bank staging directory."""
        positions = self.plan.positions if self.plan is not None else "last"
        return collect_activations(
            _read(path),
            positions=positions,
            token_ids=self.token_ids,
            respond=self.respond,
            capture=self.capture,
            decode=lambda tokens: self.tokenizer.decode(tokens, skip_special_tokens=True),
        )

    def features(self, path: Path) -> dict[str, Any]:
        """Last-prompt-token site activations for plain system + user prompts."""
        import torch
        from safetensors.torch import save_file

        config = _read(path)
        messages = [
            [
                {"role": "system", "content": config["system_prompt"]},
                {"role": "user", "content": text},
            ]
            for text in config["texts"]
        ]
        captured = []
        for batch in batched(messages, config.get("batch_size", 256)):
            captured.extend(self.capture([self.token_ids(conversation) for conversation in batch]))
        sites = captured[0].keys() if captured else ()
        tensors = {
            site: torch.stack([row[site] for row in captured]).contiguous() for site in sites
        }
        save_file(tensors, config["output"])
        return {"prompts": len(captured)}


def collect_activations(
    config: Mapping[str, Any],
    *,
    positions: str,
    token_ids: Callable[[list[dict[str, str]]], list[int]],
    respond: Callable[[list[list[int]], int], list[list[int]]],
    capture: Callable[[list[list[int]]], list[dict[str, Any]]],
    decode: Callable[[list[int]], str],
) -> dict[str, Any]:
    """Render both branches of every pair, optionally respond, capture, and store them.

    Both branches of a batch of pairs share one engine call; with ``response_tokens``
    the captured sequence is the prompt plus its greedy response (stop token excluded).
    """
    from multisteer.activations import ActivationDataset, ActivationRecord, ActivationSite
    from multisteer.activations.collector import pair_conversations
    from multisteer.data.datasets.training.contrastive import ContrastivePair

    pairs = tuple(
        ContrastivePair.model_validate(row)
        for row in json.loads(Path(config["pairs"]).read_text(encoding="utf-8"))
    )
    response_tokens = int(config["response_tokens"])
    batch_size = int(config["batch_size"])
    started = time.monotonic()

    def records():
        for index, batch in enumerate(batched(pairs, batch_size)):
            prompts = [
                token_ids(conversation)
                for positive in (True, False)
                for conversation in pair_conversations(
                    batch, config["system_prompt"], positive=positive
                )
            ]
            responses: list[list[int]] = [[] for _ in prompts]
            if response_tokens:
                responses = respond(prompts, response_tokens)
            captured = capture(
                [prompt + response for prompt, response in zip(prompts, responses, strict=True)]
            )
            for row, pair in enumerate(batch):
                branches = (row, len(batch) + row)
                yield ActivationRecord(
                    source=pair,
                    positive_activations=captured[branches[0]],
                    negative_activations=captured[branches[1]],
                    positive_prompt_tokens=(
                        len(prompts[branches[0]]) if positions == "all" else None
                    ),
                    negative_prompt_tokens=(
                        len(prompts[branches[1]]) if positions == "all" else None
                    ),
                    positive_response=(decode(responses[branches[0]]) if response_tokens else None),
                    negative_response=(decode(responses[branches[1]]) if response_tokens else None),
                )
            done = min(len(pairs), (index + 1) * batch_size)
            print(
                f"{config['attribute_id']}: {done}/{len(pairs)} pairs "
                f"({time.monotonic() - started:.0f}s)",
                flush=True,
            )

    dataset = ActivationDataset.from_records(
        config["output"],
        records(),
        model_id=config["model_id"],
        dataset_fingerprint=config["dataset_fingerprint"],
        attribute_id=config["attribute_id"],
        provenance=config["provenance"],
        identity=config["identity"],
        contrastive_seed=config["contrastive_seed"],
        positions=positions,
        response_tokens=response_tokens,
        sites=tuple(ActivationSite.model_validate(site) for site in config["sites"]),
        shard_size=config["shard_size"],
    )
    return {"records": len(dataset), "seconds": time.monotonic() - started}


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m multisteer.model.worker INIT.json")
    try:
        engine = Engine(json.loads(Path(sys.argv[1]).read_text()))
        _reply(ok=True, event="ready")
    except Exception as error:
        _reply(ok=False, error=str(error), traceback=traceback.format_exc())
        return
    handlers = {"generate": engine.generate, "collect": engine.collect, "capture": engine.features}
    for line in sys.stdin:
        try:
            command = json.loads(line)
            name = command.get("command")
            if name == "shutdown":
                _reply(ok=True, event="shutdown")
                return
            if name not in handlers:
                raise ValueError(f"unknown worker command {name!r}")
            result = handlers[name](Path(command["config"]))
            _reply(ok=True, event=name, **result)
        except Exception as error:
            _reply(ok=False, error=str(error), traceback=traceback.format_exc())


if __name__ == "__main__":
    main()
