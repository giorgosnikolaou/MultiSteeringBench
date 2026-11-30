#!/usr/bin/env python
"""Run one MultiSteeringBench experiment: extract activations, calibrate, and evaluate.

    uv run python scripts/run.py --model Qwen3-8B --method caa --attributes pair_01

An experiment is one model, steering method and attribute set: a combination from
configs/mast.yaml or one of the seven benchmark attributes. Every stage is skipped or resumed
when its output exists, so rerunning a command continues an interrupted experiment. Extra
``key=value`` arguments are Hydra overrides for the calibration stage.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

METHODS = ("caa", "spillover_caa", "orbit", "k_steering", "lat", "icv")
# Activation banks by name and their configs/activation preset. ORBIT reads pre-norm
# activations; the other methods share one bank of every residual layer.
BANKS = {"residual": "icv", "orbit": "orbit"}
# Weight formats that duplicate the safetensors shards vLLM loads.
IGNORED_WEIGHTS = ("original/*", "consolidated*", "*.pth", "*.pt", "*.bin", "*.gguf")


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def attribute_groups() -> dict[str, str]:
    """Map each catalog attribute to its config group, e.g. humorous -> behavior."""
    groups = {}
    for entry in load_yaml(CONFIGS / "attributes" / "default.yaml")["defaults"]:
        if isinstance(entry, dict):
            for key, name in entry.items():
                groups[name] = key.split("@")[0].removeprefix("/attributes/")
    return groups


def selector(attributes: str, mast: dict[str, list[str]]) -> str:
    if attributes in mast:
        return f"mast={attributes}"
    return f"attributes=[{attribute_groups()[attributes]}/{attributes}]"


def child_environment() -> dict[str, str]:
    # An empty variable from .env would override Hydra's default locations with "".
    return {
        key: value
        for key, value in os.environ.items()
        if not (key.startswith("MULTISTEER_") and not value)
    }


def run(stage: str, command: list[str], *, dry_run: bool) -> None:
    print(f"[{stage}] {shlex.join(command)}", flush=True)
    if dry_run:
        return
    result = subprocess.run(command, cwd=ROOT, env=child_environment())
    if result.returncode:
        sys.exit(f"[{stage}] failed with exit code {result.returncode}")


def main() -> None:
    models = sorted(path.stem for path in (CONFIGS / "model").glob("*.yaml"))
    mast = load_yaml(CONFIGS / "mast.yaml")
    # Every method is fitted on the benchmark attributes, so their banks are shared.
    benchmark_attributes = load_yaml(CONFIGS / "calibrate.yaml")["fit_attribute_ids"]
    if set(benchmark_attributes) != {name for names in mast.values() for name in names}:
        raise RuntimeError("configs/mast.yaml must combine exactly the fitted attributes")

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, choices=models)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument(
        "--attributes",
        required=True,
        choices=[*mast, *benchmark_attributes],
        help="a combination from configs/mast.yaml or a single attribute",
    )
    parser.add_argument(
        "--name", default="benchmark", help="final-evaluation run that collects the results"
    )
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides for calibration")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    artifacts = Path(os.environ.get("MULTISTEER_ARTIFACT_ROOT") or ROOT / "artifacts")
    study = f"{args.model}-{args.method}-{args.attributes}"
    bank = "orbit" if args.method == "orbit" else "residual"
    report = artifacts / "activations" / "reports" / args.model / f"{bank}.json"
    python = [sys.executable, "-u", "-m"]
    model = [f"model={args.model}", f"steering_profile={args.model}"]
    attribute_ids = f"[{','.join(benchmark_attributes)}]"

    if not args.dry_run:
        weights = load_yaml(CONFIGS / "model" / f"{args.model}.yaml")["model_args"]
        snapshot_download(
            weights["pretrained_model_name_or_path"],
            revision=weights["revision"],
            ignore_patterns=list(IGNORED_WEIGHTS),
        )

    if report.is_file():
        print(f"[extract] reusing {report}")
    else:
        run(
            "extract",
            [
                *python,
                "multisteer.extract_activations",
                *model,
                f"activation={BANKS[bank]}",
                f"attribute_ids={attribute_ids}",
                f"report_output={report}",
            ],
            dry_run=args.dry_run,
        )

    run(
        "calibrate",
        [
            *python,
            "multisteer.calibrate",
            *model,
            f"method={args.method}",
            selector(args.attributes, mast),
            f"activation_reports=[{report}]",
            f"study.name={study}",
            *args.overrides,
        ],
        dry_run=args.dry_run,
    )

    run(
        "evaluate",
        [
            *python,
            "multisteer.final_evaluation",
            f"name={args.name}",
            f"model={args.model}",
            f"studies=[{artifacts / 'calibration' / study}]",
        ],
        dry_run=args.dry_run,
    )
    print(f"Results: {artifacts / 'final_evaluation' / args.name / study / 'summary.json'}")


if __name__ == "__main__":
    main()
