# K-Steering

This implementation follows the classifier-gradient intervention in Oozeer et al.,
[*Beyond Linear Steering: Unified Multi-Attribute Control for Language
Models*](https://arxiv.org/html/2505.24535v3), with the
[official implementation](https://github.com/withmartian/k-steering) used to resolve operational
details.

## Data

The paper repeats every neutral question under every label instruction and trains on the final
prompt-token activations of those prompts, not on generated responses. MultiSteeringBench reuses
its residual bank instead, so fitting runs no model inference. It intersects the prompt IDs stored
for the fitted attributes, takes each shared prompt's positive-branch activation at the fit site,
and labels it with its attribute; every class therefore sees the same prompts. Negative branches
are not used.

The classifier is fitted on the benchmark's seven attributes (`fit_attribute_ids` in
`configs/calibrate.yaml`), whichever of them a study steers. In the training split of dataset
v1.1.0, 86 prompts are shared by all seven, giving 602 labelled activations.

Report this condition as **K-Steering adapted to MultiSteeringBench instruction-conditioned
contrasts**. It uses the model's chat template and system message, unlike the paper's raw
instruction-plus-question prompts.

## Classifier and request

The classifier follows the paper: two 256-unit ReLU hidden layers, an attribute-sized logit layer,
cross-entropy, and Adam at learning rate `1e-3` with batch size 32 for 30 epochs. The released code
instead trains with sigmoid/BCE for one epoch at batch size 64; that is not substituted here.

A request takes one or more gradient steps on all token positions, raising the target attributes'
logits and lowering the avoided ones', with the paper's decayed step size. The base model and the
classifier stay frozen; only a temporary copy of the activation requires gradients.

## Calibration

Calibration searches the fit site over the same residual layers as CAA (default
`residual_layer_20` on Qwen3-8B) and one strength, log-uniform over the paper's typical
[0.1, 1024] starting at 1; the Gemma 3 profiles search [3.2, 32768] starting at 32. Requests target
the active attributes.

```bash
uv run python -m multisteer.fit method=k_steering model=Qwen3-8B steering_profile=Qwen3-8B \
  'activation_reports=[artifacts/activations/reports/Qwen3-8B/residual.json]' \
  output=artifacts/methods/k_steering/Qwen3-8B
```

As an ablation, `fit_attribute_ids=null method.args.include_negative_class=true` fits only the
active attributes plus a reserved `__none__` class, built deterministically from the targets'
negative branches with as many examples as each target class. The controller then also lowers the
`__none__` logit. This is a MultiSteeringBench adaptation, not the paper's condition:

```bash
uv run python -m multisteer.calibrate method=k_steering model=Qwen3-8B steering_profile=Qwen3-8B \
  mast=pair_03 fit_attribute_ids=null method.args.include_negative_class=true \
  'activation_reports=[artifacts/activations/reports/Qwen3-8B/residual.json]' \
  study.name=Qwen3-8B-k_steering-pair_03-active_none
```

The artifact manifest records the fitted attributes, the fit site, and the number and fingerprint of
the shared prompts.

In pilot runs on Qwen2.5-7B, the classifier reached 100% held-out accuracy while its gradients
barely moved generations before degrading them. Judge a calibrated condition by its output metrics,
not by classifier accuracy.
