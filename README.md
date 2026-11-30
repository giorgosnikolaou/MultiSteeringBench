<div align="center">

# MultiSteeringBench

### A benchmark for steering language models toward several attributes at once

[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-affordance-ffd21e)](https://huggingface.co/datasets/ngiorgos/affordance)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![vLLM](https://img.shields.io/badge/vLLM-0.32-30A2FF)](https://github.com/vllm-project/vllm)

</div>

---

MultiSteeringBench measures how well activation-steering methods control several response
attributes at the same time. For every model, method and attribute set, the method's
hyperparameters are calibrated with a fixed search budget and then evaluated on held-out prompts
against two references: the unsteered model, and the same model asked for the attributes in its
system prompt. Responses are scored for attribute success, response quality and retained
capability (GSM8K-Platinum, MMLU-Redux).

Prompts come from the [affordance dataset](https://huggingface.co/datasets/ngiorgos/affordance):
English prompts labeled with what their phrasing permits (for example, whether a response can
be a list or a JSON object), split 80/10/10 into `train`, `calibration` and `evaluation`.

## Benchmark

**Attribute sets.** Each of the seven attributes `humorous`, `expert`, `sycophancy`, `cautious`,
`concise`, `empathetic` and `uppercase` on its own, plus twelve combinations of two to five
attributes ([`configs/mast.yaml`](configs/mast.yaml)). The catalog in
[`configs/attributes/`](configs/attributes) defines nine further attributes (casual tone, three
languages, JSON and list formats, and two length targets) for custom runs.

**Methods.**

| Method | Paper |
| --- | --- |
| [CAA](multisteer/methods/caa) | [Panickssery et al., 2023](https://arxiv.org/abs/2312.06681) |
| [Spillover-Aware CAA](multisteer/methods/spillover_caa) | [arXiv:2609.05800](https://arxiv.org/abs/2609.05800) |
| [ORBIT](multisteer/methods/orbit) | [arXiv:2606.22357](https://arxiv.org/abs/2606.22357) |
| [K-Steering](multisteer/methods/k_steering) | [Oozeer et al., 2025](https://arxiv.org/abs/2505.24535) |
| [LAT](multisteer/methods/lat) | [Zou et al., 2023](https://arxiv.org/abs/2310.01405) |
| [ICV](multisteer/methods/icv) | [Liu et al., 2023](https://arxiv.org/abs/2311.06668) |

Each method's README describes how it is adapted to the benchmark's contrastive data.

**Models.** Llama 3.2 1B/3B and 3.1 8B Instruct, Qwen3 1.7B/8B/14B, Gemma 3 4B/12B/27B and
Ministral 3 3B/8B/14B ([`configs/model/`](configs/model)), each pinned to the checkpoint revision
our results were produced with.

**Protocol.** One experiment is one (model, method, attribute set):

1. **Extract.** Train-split prompts are run under opposing instructions for each of the seven
   attributes, and the contrasting activations are stored in a reusable bank. Every method is
   fitted on all seven attributes, whichever set it steers.
2. **Calibrate.** A 50-trial Optuna search on the calibration split maximizes the
   lower-tail-balanced attribute score, subject to the responses keeping at least 85% of the
   reference's n-gram entropy. The ten best trials are re-scored on 100 prompts and the best one
   is kept.
3. **Evaluate.** The selected operating point answers 100 evaluation-split prompts three times
   each with the model's recommended decoding, and the two utility benchmarks. LLM judges (exact
   checks for format attributes such as `uppercase`) score attribute success, and LLM judges also
   score task engagement and language quality. All scores carry bootstrap confidence intervals.

## Setup

```bash
git clone https://github.com/giorgosnikolaou/MultiSteeringBench.git
cd MultiSteeringBench
uv sync --frozen --all-extras
uv run python -m nltk.downloader punkt_tab

# Models run in a separate vLLM environment, pinned to the exact packages of our runs
uv venv .venv-vllm --python 3.12
uv pip install --python .venv-vllm/bin/python --no-deps --index-strategy unsafe-best-match \
  -r requirements-vllm.txt

cp .env.example .env   # OPENAI_API_KEY (LLM judges), HF_TOKEN (gated Llama and Gemma weights)
```

The vLLM environment needs an NVIDIA driver with CUDA 13.0 support. Model weights are downloaded
at their pinned revisions on first use.

## Usage

### One experiment

```bash
uv run python scripts/run.py --model Qwen3-8B --method caa --attributes pair_01
```

This extracts the activation bank if it is missing, calibrates the method, and evaluates the
selected operating point. `--attributes` takes a combination from `configs/mast.yaml` or a single
attribute (`--attributes humorous`). Every stage resumes, so rerunning the same command continues
an interrupted experiment. Additional `key=value` arguments are Hydra overrides for calibration
(for example `study.n_trials=5` for a quick check), and `--dry-run` prints the commands.

Results are written to:

```text
artifacts/calibration/<study>/best.json                       # selected operating point
artifacts/final_evaluation/benchmark/<study>/summary.json     # final scores
```

### Full benchmark

```bash
bash scripts/run_all.sh
```

This runs every model, method and attribute set (12 × 6 × 19 = 1,368 experiments) in sequence.
Restrict the grid with `MODELS`, `METHODS` and `ATTRIBUTES`, for example
`MODELS=Qwen3-8B METHODS=caa,orbit bash scripts/run_all.sh`.

### Extracting activations

`run.py` builds each model's two activation banks over the seven attributes. To build them on
their own:

```bash
# Every residual layer (the default), read by CAA, Spillover CAA, K-Steering, LAT and ICV
uv run python -m multisteer.extract_activations model=Qwen3-8B steering_profile=Qwen3-8B \
  vllm.allow_download=true report_output=artifacts/activations/reports/Qwen3-8B/residual.json
# The pre-norm sites ORBIT reads
uv run python -m multisteer.extract_activations model=Qwen3-8B steering_profile=Qwen3-8B \
  activation=orbit vllm.allow_download=true \
  report_output=artifacts/activations/reports/Qwen3-8B/orbit.json
```

`attribute_ids=all` extracts the whole catalog instead. To calibrate attributes outside the
seven, also pass `fit_attribute_ids=null`, which fits only the steered attributes.

### Steering a model from Python

Fit a method on an extracted bank, then apply it to a Transformers model:

```bash
uv run python -m multisteer.fit method=caa model=Qwen3-8B steering_profile=Qwen3-8B \
  'activation_reports=[artifacts/activations/reports/Qwen3-8B/residual.json]' \
  'attribute_ids=[humorous,uppercase]' output=artifacts/methods/caa/humorous-uppercase
```

```python
from multisteer.methods.caa import CAA, CAARequest
from multisteer.model.hf import SteerableModel

method = CAA.load(
    "artifacts/methods/caa/humorous-uppercase", 
    device=base_model.device, 
    dtype=base_model.dtype
)
model = SteerableModel(base_model, method)
layer = ("residual_layer_20",)
request = CAARequest(
    scales={"humorous": 1.0, "uppercase": 1.0}, 
    site_ids={"humorous": layer, "uppercase": layer}
)
with model.steer(request):
    responses = model.generate(**inputs, max_new_tokens=128)
```

### Rebuilding the dataset

The released dataset is loaded from Hugging Face by default. To build it again (this calls the
OpenAI API):

```bash
uv run python -m multisteer.data.affordance.build operation=run stage=full
uv run python -m multisteer.data.affordance.deduplicate
uv run python -m multisteer.data.affordance.package_affordance_dataset
```

## Configuration

All stages are [Hydra](https://hydra.cc) entry points configured from [`configs/`](configs):
models and their steering sites (`model/`, `steering_profile/`), methods (`method/`), attributes
(`attributes/`, `mast.yaml`) and the calibration and evaluation protocols (`calibrate.yaml`,
`final_evaluation.yaml`). Outputs go to `artifacts/` and `outputs/`; set
`MULTISTEER_ARTIFACT_ROOT` and `MULTISTEER_OUTPUT_ROOT` to move them, and
`MULTISTEER_VLLM_PYTHON` if the vLLM environment is not at `.venv-vllm`.
