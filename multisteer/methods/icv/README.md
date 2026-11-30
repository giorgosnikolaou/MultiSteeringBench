# ICV on MultiSteeringBench contrasts

This package implements the paired-demonstration path from
[*In-context Vectors*](https://arxiv.org/abs/2311.06668). For each record it concatenates the
positive-minus-negative activation difference across all fitted sites, fits one centered PCA
jointly in that space, and splits the oriented leading component back into per-site vectors.

The default `solver: dual` computes that component exactly in sample space: for centered
differences `X`, it finds the leading eigenvector of `X X^T` and maps it back with `X^T`. This
equals the leading right singular vector without forming the full feature-space `Vh`, which is too
large for all-layer banks. `solver: svd` remains available for small numerical comparisons.

At inference, the selected ICVs are added as task vectors and every edited activation is rescaled
to its original L2 norm (Equations 5–6 of the paper), at every layer and token
(`token_scope: all`). The default extraction preset, `activation=icv`, captures every
transformer-block output; this residual bank is shared with CAA, Spillover CAA, K-Steering and LAT.

## Faithfulness

The method follows the paper's equations: final-token paired differences concatenated across
layers, one global centered principal component, its layer segments added at every layer and token,
and each edited hidden state returned to its original L2 norm. The PCA sign is oriented toward the
mean paired difference. It is not an exact reproduction of the paper's experiments:

- The paper uses task-specific input/output demonstrations, such as matched informal/formal
  rewrites; this implementation uses MultiSteeringBench's positive/negative instruction branches.
- It hooks complete transformer-block outputs; the released code wraps the MLP output.
- The released code adds the PCA mean to the component, normalizes the hidden state and each ICV
  segment before addition, multiplies the strength by an input-dependent cosine factor, and
  averages multiple ICVs. These steps are not in Equations 5–6 and are omitted here.
- As a result, `scale` here is not the authors' `lambda`, and their default `lambda = 0.1` is not
  a reproduced operating point.

Report results as **ICV (published-equation formulation), adapted to MultiSteeringBench
instruction contrasts**. Reproducing the paper's numbers would need a controller compatible with
the [released ICV code](https://github.com/shengliu66/ICV).

## Calibration

ICV has no layer to select: the paper's all-layer intervention outperformed single-layer variants.
Calibration searches only a nonnegative strength per attribute, log-uniform over [1e-3, 100]
starting at 0.1 (`configs/steering_profile/base.yaml`); the Gemma 3 profiles search [1, 1e5]
starting at 100. The paper gives no range for this equation-faithful scale, so these ranges are
exploratory.

Fitted directions stay in float32; the edit keeps the activation's dtype.
