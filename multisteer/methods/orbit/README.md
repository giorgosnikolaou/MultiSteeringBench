# ORBIT

This package implements the v2 algorithm from [*ORBIT: Training-Free Multi-Attribute
Behavioral Steering via Orthogonal Subspace Rotation*](https://arxiv.org/abs/2606.22357)
(Ghasemi et al., 2026). It keeps ORBIT's paired activation geometry and last-prompt-token
extraction, with MultiSteeringBench's shared contrasts: each positive or negative attribute
instruction is appended to the base system prompt, followed by the user prompt and the native
assistant marker. This standardizes the data across methods; the paper did not use these prompts.

## Method

Fitting builds each attribute's plane from its normalized contrastive mean and the leading
centered PCA direction of the paired differences; if that PCA axis is degenerate, the plane reduces
to the mean axis. At request time the selected planes at each site are merged with a float32 SVD,
using the paper's rank threshold of `1e-6` times the largest singular value.

The controller implements signed-projection gates, a gate-weighted target, full alignment inside
the joint subspace, preservation of its orthogonal complement, and the post-rotation boost. A
weight is `+1` or `-1`: in ORBIT it sets target polarity, not an additive scale. Use
`token_scope: last` (the default) to match the paper's response-token intervention.

## Sites

ORBIT edits every site in its fitted artifact, so sites are neither request nor calibration
parameters. The `activation=orbit` preset captures the outputs of each layer's pre-attention norm
(`input_layernorm`) and pre-MLP norm (`post_attention_layernorm`; `pre_feedforward_layernorm` on
Gemma 3). It omits layer 0's pre-attention norm: at the last prompt token it has seen only the
shared assistant marker, so every paired difference there is zero. A model with L layers has
2L − 1 sites (71 on Qwen3-8B). `scripts/run.py` writes this bank to
`artifacts/activations/reports/<model>/orbit.json`:

```bash
uv run python -m multisteer.extract_activations model=Qwen3-8B steering_profile=Qwen3-8B \
  activation=orbit report_output=artifacts/activations/reports/Qwen3-8B/orbit.json
```

## Calibration

Calibration searches one boost coefficient shared by the attribute set, in [0, 0.2] for every
model (`configs/steering_profile/base.yaml`). It queues rotation-only (`boost_coefficient: 0`,
the paper's parameter-free condition) first and 0.15 as a boosted anchor. The raw boost depends on
the bank and model, and coefficients near 1.0 produced degenerate text in pilot runs, so this range
is an empirical benchmark choice rather than a value from the paper.

The paper's judge scores all target attributes in one request, so a score depends on the other
targets. MultiSteeringBench judges each attribute in its own request with a fixed rubric, so its
scores are comparable across attribute sets.

Plane axes and boosts stay in float32; only the edited activation is cast back to the model dtype.
Artifacts use schema version 3; older ones must be refitted. Fitting reads saved activations only,
never model weights.
