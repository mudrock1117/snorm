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


## Main runner implementation status (GitHub branch)

The current main entry point is
`diagnose_u3_a2_v2_effectiveness.py`. It is an incremental implementation,
not yet the complete D0 acceptance runner.

Implemented in the current runner:

- Loads and lineage-checks the A0 initial checkpoint and all four V2 arm
  checkpoints; records checkpoint hashes, progress fields, gate coefficients,
  and frozen-teacher checksums.
- Uses a deterministic 32-image `bdd_daytime_clear_train` cohort for the
  four-arm Step5/Step6 modulation and propagation audit (two images in Smoke).
  The first eight IDs are taken in recorded order from the completed D1
  `pilot02/sample_manifest.json`; 24 additional IDs are sampled
  deterministically from the A0 source training split. Both groups and their
  source are recorded in the run manifest.
- Records the native gate limit, logits, tanh response, delta, high/low
  residual RMS and Joint cancellation metrics at the two late AHDR steps.
- Runs the eight requested Joint multipliers on the exact eight D1 fixed
  samples, recording native and fixed-sampling detection losses, paired
  deltas, proposal/matcher/sampler changes, and k=0/k=1 forward parity.
  Every multiplier verifies exact replay of RPN/ROI matches, labels, sampled
  indices and ROI training inputs.
- Loads one detector at a time to avoid holding four copies on the single
  visible GPU. Model parameters remain frozen and checkpoint files are read-only.

Implemented in the second development increment:

- Paired feature propagation capture for each arm and source image. The
  baseline uses multiplier k=0 and captures the D1 RPN/ROI sampling state;
  the intervention uses the checkpoint's native gate and replays that fixed
  sampling state. RPN predictions/proposals remain native so their changes
  are observable, while the ROI head consumes the baseline sampled ROI inputs.
  Hooks record AHDR encoder/local-attention/cross-attention/
  decoder invocations, the four ResNet backbone stages plus the
  `back_norm_w_snorm` boundary, RPN internals and ROI internals. The current
  detector passes a single backbone feature tensor to RPN; no separate FPN
  module is exposed in this path, so the report does not invent an FPN stage.
- Shape-matched floating activations record baseline/modulated RMS, delta RMS
  and relative delta RMS; discrete tensors record exact equality and changed-
  element counts. When native RPN proposal counts change, the report records
  both shapes and RMS summaries without inventing elementwise correspondence.
  ROI sampling is replayed from the baseline. Image-padding masks are
  applied only to image-grid activations; ROI pooled/cropped tensors are
  summarized without that mask because their spatial axes are proposal-local.
  AHDR call indices map back to temporal steps and x0/x1 branches.
- Independent Step5 and Step6 coefficient tensors are passed through the
  actual late-render recomputation boundary. Each A0 detection loss and total
  loss is differentiated with respect to Step5, Step6 and a shared coefficient
  forward. Results distinguish `connected_nonzero`, `connected_zero`,
  `disconnected` and `nonfinite`, and report additivity, cosine and
  cancellation when defined.
- Gradient audits run on the first eight deterministic images per arm;
  propagation capture runs on the complete selected stage cohort. Each
  propagation row also records RPN/ROI match, label and sampler replay checks.
- New artifacts: `feature_propagation_metrics.json` and
  `gradient_decomposition_metrics.json`, alongside the existing modulation,
  checkpoint, scale-sweep and provenance reports.

Still not implemented; these remain explicit blockers and must not be treated
as engineering PASS:

- Complete formal D0 acceptance, including the full expected metric manifest,
  all parity/replay checks and required output-file assertions.
- Runtime validation of the newly added hooks and independent-gradient path
  in the repository's Python 3.6 / PyTorch 1.9.1 / CUDA environment.

The runner therefore continues to write
`engineering_status=PARTIAL_NOT_ACCEPTED`, `engineering_pass.json` with
`NOT_ACCEPTED`, and `scientific_support=UNASSESSED`. Do not describe this
implementation as D0 complete, do not use its output to choose a V3 design,
and do not synchronize it to Gitee or a server before review.

### Current runner commands

Smoke (two source images):

```bash
python diagnose_u3_a2_v2_effectiveness.py \
  --stage smoke --run-id a2v2_d0_smoke01 \
  --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml \
  --initial-sha256 <A0_INITIAL_SHA256>
```

Full (32-image four-arm modulation and propagation cohort: D1's fixed eight plus 24 deterministic source-train images; eight-image gradient cohort per arm and eight-image paired Joint sweep):

```bash
python diagnose_u3_a2_v2_effectiveness.py \
  --stage full --run-id a2v2_d0_full01 \
  --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml \
  --initial-sha256 <A0_INITIAL_SHA256>
```

The current runner requires one visible CUDA device and the repository's
Python 3.6 / PyTorch 1.9.1 environment. Neither command has been executed as
part of the GitHub-only implementation work. CPU unit tests and GPU Smoke
remain unverified until run in the repository environment.
