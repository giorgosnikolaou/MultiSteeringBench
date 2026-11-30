# Spillover-Aware CAA on MultiSteeringBench contrasts

This implementation follows the geometric correction in [*Spillover-Aware Multi-Value
Steering for Pluralistic LLM Alignment*](https://arxiv.org/abs/2609.05800) (Pan et al., 2026).
The solver is the paper's, but its directions are MultiSteeringBench's positive-minus-negative CAA
directions rather than the paper's persona-prompted minus neutral-prompted activations. Report
this condition as **Spillover-Aware CAA on MultiSteeringBench contrasts**. Sharing the directions
with ordinary [CAA](../caa/README.md) isolates the effect of the correction.

## Method

Fitting computes the CAA mean difference for each attribute and site and unit-normalizes it. A
request names a control basis in `site_ids`, all at one shared site, and target projections in
`preferences`; controls missing from `preferences` have target projection zero. With `D` the
basis directions and `w = strength * preferences`:

```text
G = D.T @ D
coefficients = solve(G + regularization * I, w)
offset = D @ coefficients
```

With the default `regularization=0` (the paper's main method), `D.T @ offset == w` up to numerical
precision. A positive value gives the paper's appendix relaxation for nearly collinear directions.
Zero-target controls can still receive nonzero coefficients, since they cancel spillover.

```python
from multisteer.methods.spillover_caa import SpilloverAwareCAARequest

basis = ("humorous", "expert", "sycophancy", "cautious", "concise", "empathetic", "uppercase")
request = SpilloverAwareCAARequest(
    preferences={"humorous": 1.0, "uppercase": 1.0},
    strength=57.0,
    site_ids={attribute: ("residual_layer_20",) for attribute in basis},
)
```

## Basis

Calibration places every fitted attribute in the basis: by default the benchmark's seven
(`fit_attribute_ids` in `configs/calibrate.yaml`). Active attributes get preference 1 and the
inactive ones preference 0, so the correction also holds the unsteered benchmark attributes fixed,
as the paper does for every dimension of its taxonomy. `fit_attribute_ids=null` restricts the
basis to the active attributes. The two bases give different corrections, so report which one a
result used.

## Calibration

Calibration searches one residual layer shared by the basis and one strength. Strengths are
absolute: each model profile starts at 0.5 N and searches 0–2.5 N, where N is the median residual
norm at its default layer (Qwen3-8B: `residual_layer_20`, strength 57, range 0–280). See
`configs/steering_profile/` for every model. The bank must cover the whole basis.

Directions, Gram matrices and solves stay in float32; the offset is cast to the activation dtype
when applied. Artifacts use schema version 2; older ones must be refitted. Fitting reads saved
activations only, never model weights.
