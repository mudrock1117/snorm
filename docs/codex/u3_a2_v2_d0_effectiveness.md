# U3-A2-V2-D0 Effectiveness Audit

## Purpose and scientific status

This audit investigates why the trained High, Low, Joint and Spatial V2 arms
produced near-zero detection changes. It is diagnostic-only: it does not train,
update, or rewrite any checkpoint. It must not use Fog or Night test data for
sample selection or multiplier selection. The scientific status starts and
remains `UNASSESSED` unless the complete paired source-only protocol supports
a separately reviewed conclusion.

## Implemented numerical core

`u3_a2_v2_effectiveness_core.py` provides CPU-testable primitives for:

- finite, valid-pixel tensor summaries (mean, RMS, median, P95 and max absolute);
- the V2 frequency response and `limit * tanh(k * logits)` modulation;
- high/low residual RMS relative to legacy fusion and joint cancellation;
- Spatial bias/high-response/low-response decomposition and spatial logit std;
- Step5/Step6 gradient additivity, cosine and cancellation diagnostics;
- checkpoint progress validation, SHA256 and exclusive run-directory creation;
- exception-safe instance patch restoration.

The multiplier is applied to logits without modifying the source coefficient
tensor. For Joint and Spatial, the two frequency branches retain independent
coefficients, matching the V2 parameterization.

## Required full runner protocol

The complete runner must load the A0 initialization and all four V2 latest
checkpoints using the exact lineage checks in `eval_u3_a2_v2_frequency.py`.
It must verify the frozen teacher checksum with
`proj_norm.frequency_gate.` excluded, while separately recording the gate
tensor and full checkpoint SHA256.

Source cohorts must be drawn only from `bdd_daytime_clear_train`, reusing the
D1 eight-image fixed-gradient cohort and its existing fixed-sampling replay
contract. The 32-image response cohort must be deterministic and disjointness
must be recorded. Smoke uses two deterministic source images.

The required eight multiplier values are:
`[0, 1, 10, 30, 100, 300, -30, -100]`.
Each condition must preserve native and fixed-sampling RPN/ROI loss terms,
proposal/matcher/sampler changes, and per-image paired deltas. k=0 must match
the A0 forward/loss path; k=1 must match the native Joint V2 path within a
declared numerical tolerance.

Propagation measurements must cover Scale1 fusion, Step5, Step6, backbone/FPN,
RPN logits/regression and ROI logits/regression for fixed proposals. Report
absolute RMS and within-tensor relative RMS; do not divide unrelated tensor
scales to infer attenuation. GT-derived masks are for post-hoc reporting only.

For gradient attribution, use two independent temporary leaf coefficient
tensors initialized to the exact shared Joint values. Confirm their combined
forward is equal to the shared-parameter forward, then verify elementwise
`g5 + g6 == g_shared` for each loss term under identical RNG and fixed
sampling. Distinguish connected-zero, disconnected and non-finite gradients.
Never serialize these temporary tensors.

## Server execution prerequisites

Use the repository's existing Python 3.6 / PyTorch 1.9.1 environment, the
same strict FP32 backend controls and source-only model/data configuration as
D0/D1. No server command in this document starts training. The runner must
refuse an existing run-id and must not overwrite any output.

Smoke command (after the full runner is integrated):

```bash
python diagnose_u3_a2_v2_effectiveness.py \
  --stage smoke --run-id a2v2_d0_smoke01 \
  --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml \
  --initial-sha256 <A0_INITIAL_SHA256>
```

Formal command:

```bash
python diagnose_u3_a2_v2_effectiveness.py \
  --stage full --run-id a2v2_d0_full01 \
  --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml \
  --initial-sha256 <A0_INITIAL_SHA256>
```

## Acceptance and interpretation

Engineering acceptance requires all expected metrics and samples, finite values,
exact source/checkpoint lineage, frozen state, successful k=0/k=1 parity,
deterministic fixed-sampling replay, gradient additivity, and exception-safe
hooks/patches. Missing metrics are failures, not skipped values.

Engineering PASS is not scientific support. A tiny residual can explain weak
intervention magnitude but does not establish that stronger modulation helps.
Negative and positive multipliers are diagnostic interventions, not model
selection. No detection-performance improvement is claimed by this tool.
