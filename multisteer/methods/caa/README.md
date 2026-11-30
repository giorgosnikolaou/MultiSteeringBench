# Contrastive Activation Addition (CAA)

This implementation follows [*Steering Llama 2 via Contrastive Activation
Addition*](https://arxiv.org/abs/2312.06681) (Panickssery et al.), the paper that introduced CAA.
The algebra and runtime intervention are CAA's, but the directions contrast the same user prompt
under positive and negative system instructions, whereas the paper mainly used question/answer
pairs with labelled answer choices. Report this condition as **CAA-style directions on
MultiSteeringBench contrasts**, not as a replication of the original data protocol.

## Components

| Module | Responsibility |
| --- | --- |
| `extractor.py` | `CAAExtractor` learns vectors keyed by attribute and site ID. |
| `controller.py` | `CAARequest` defines the controls; `CAAController` applies them. |
| `method.py` | `CAA` fits, builds controllers, and saves and loads artifacts. |

## Fitting

CAA learns one vector per attribute and activation site:

```text
vector[attribute, site] = mean_over_prompts(pool(positive) - pool(negative))
```

At each site the vectors are then rescaled to the mean norm of all fitted attributes' vectors, as
in the published implementation. Calibration always fits the benchmark's seven attributes
(`fit_attribute_ids` in `configs/calibrate.yaml`), so a vector's scale does not depend on which
attributes a study steers. Every site in the bank is fitted; the request chooses sites and
strengths.

`pooling: last` (the default) uses the last stored token of each branch, which is the end of any
captured response rather than of the prompt. `pooling: mean` averages each branch's tokens and
requires a bank extracted with `activation.positions=all`.

Fit on a residual bank (built by `scripts/run.py` or `multisteer.extract_activations`; see the
[main README](../../../README.md)):

```bash
uv run python -m multisteer.fit method=caa model=Qwen3-8B steering_profile=Qwen3-8B \
  'activation_reports=[artifacts/activations/reports/Qwen3-8B/residual.json]' \
  output=artifacts/methods/caa/Qwen3-8B
```

The fit script reads saved activations only, never model weights. It fits on CUDA when available,
reduces in float32 and stores the vectors in the model config's dtype. Direct `CAA().fit(...)`
callers choose `device` and `dtype` themselves (CPU and float32 by default).

## Steering

Benchmark runs apply requests inside the vLLM worker. `SteerableModel` applies the same requests
to a Transformers model:

```python
from multisteer.methods.caa import CAA, CAARequest
from multisteer.model.hf import SteerableModel

# base_model: a loaded Transformers causal LM, e.g. from multisteer.model.hf.load_model.
method = CAA.load(
    "artifacts/methods/caa/Qwen3-8B", device=base_model.device, dtype=base_model.dtype
)
model = SteerableModel(base_model, method).eval()
layer = ("residual_layer_20",)
request = CAARequest(
    scales={"humorous": 1.0, "uppercase": 2.0},
    site_ids={"humorous": layer, "uppercase": layer},
)
with model.steer(request):
    output = model.generate(**inputs, max_new_tokens=128)
```

`scales` maps each attribute to a finite strength applied at each of its sites: positive scales
add the learned direction and negative scales reverse it. Contributions at a shared site are summed.
Requesting an attribute or site that was not fitted raises `KeyError`.

`token_scope: last` (the default) edits the last unmasked token of each forward pass: the final
prompt token during prefill, then every decoded token. `token_scope: all` edits every token. Unlike
the released Llama 2 wrapper, which starts at the instruction delimiter, `last` leaves the earlier
tokens of a multi-token assistant header unedited.

## Calibration

Calibration searches one residual layer shared by the active attributes and one scale per
attribute in [0, 10]. The layer choices and the first point (scale 1 at the profile's default
layer, `residual_layer_20` on Qwen3-8B) come from the model's steering profile
(`configs/steering_profile/`); the same point is also queued at nine further layers.

## Persistence

`save()` writes `manifest.json` (pooling, site definitions and tensor references) and
`tensors.safetensors`; `load()` restores them without the bank. Artifacts store neither the model
identity nor the source bank. They use schema version 3; older artifacts must be refitted.
