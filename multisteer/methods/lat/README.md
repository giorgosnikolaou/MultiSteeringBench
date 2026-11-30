# LAT on MultiSteeringBench activations

This package implements Linear Artificial Tomography (LAT) from
[*Representation Engineering*](https://arxiv.org/abs/2310.01405). For every paired
positive/negative activation, the default estimator computes the raw contrast, assigns a seeded
random orientation to reproduce RepE's randomized within-pair order, and fits one centered PCA
component. The component is oriented toward the positive-minus-negative mean so that a positive
scale has positive benchmark semantics.

The LAT formulation used by [*AxBench*](https://arxiv.org/abs/2501.17148) is available as the
`pairing: positive_random` ablation. It shuffles only positive activations and subtracts the two
random halves, following the
[AxBench implementation](https://github.com/stanfordnlp/axbench/blob/main/axbench/models/mean.py).

## Why the default is contrastive

MultiSteeringBench banks pair prompts that hold the user request fixed and vary the attribute
instruction, which are the canonical inputs for RepE LAT. The positive-only variant instead makes
its first component track variation among unrelated user prompts. In a pilot on Qwen2.5-7B it did
not measurably steer French or uppercase, while the contrastive estimator gave a clear uppercase
response.

The pairing seed changes only the pair orientations, not the data. PCA directions and saved vectors
stay in float32 until the controller casts the update to the activation dtype.

## Faithfulness

The default keeps RepE's paired-difference PCA, last-token representation and linear control
direction, with MultiSteeringBench's instruction contrasts in place of the original stimuli. Report
it as **LAT (RepE formulation) on MultiSteeringBench contrasts**.

Report `pairing: positive_random` separately as **LAT (AxBench formulation), adapted to
MultiSteeringBench positive branches**. AxBench pools all labelled non-prefix tokens, whereas the
residual bank stores the final prompt token. Unlike the default, this variant unit-normalizes each
random-pair difference before PCA. AxBench's factor grid (`0.2` to `5.0` times a concept's maximum
activation) belongs to this ablation and is not used by the default.

## Calibration

Keep `pairing`, pooling, pairing seed and token scope fixed within a condition. Calibration
searches one residual layer shared by the active attributes and one nonnegative scale per
attribute. Scales are absolute: each model profile starts at 0.5 N and searches 0–2.5 N, where N
is the median residual norm at its default layer (Qwen3-8B: `residual_layer_20`, scale 57, range
0–280). See `configs/steering_profile/` for every model. These are engineering ranges, not values
from the paper.

Artifacts use schema version 2; schema-1 artifacts used the positive-only estimator and must be
refitted.
