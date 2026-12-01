# CDFKD / Detection-Gated AdvSP Audit

## Scope

Branch: `feature/cdfkd_accuracy_optimization`

This audit targets the active `feature_advsp_detection_gate` preset. It is intentionally conservative: historical presets remain available for reproducibility, while the active gated preset must fail fast if legacy mechanisms are accidentally enabled.

## Current active pipeline

For the gated preset the intended min-stage path is:

`source -> trainable E2 render -> backbone -> feature adapter -> frozen RPN/ROI detector`

AdvSP builds an adversarial source view in a separate max-stage, then the min-stage combines clean detection loss with reliability-gated adversarial detection loss. The adapter anchor remains enabled at weight 0.05.

## Verified isolation

The gated preset disables RGB adapter, source diversification, global FKD, instance FKD, hard-object loss, E2 anchor, E2 consistency, object-feature consistency, and AdvSP object protection.

Configuration validation fails fast if those legacy CDFKD mechanisms are re-enabled with the detection gate. The training script also audits the optimizer parameter IDs against the exact adapter + E2-render whitelist for joint E2 training.

The checkpoint path only snapshots official-E2 reference parameters when E2 anchor, E2 consistency, or object-feature consistency is enabled. Therefore the gated preset does not execute the old snapshot/reference path.

## Detection gate

The gate uses sampled positive ROI correct-class confidence from the clean and adversarial branches:

`excess_drop = relu(clean_conf - adv_conf - margin)`

`relative_drop = excess_drop / max(clean_conf, 1e-6)`

`gate = clamp(1 - relative_drop, floor, 1)`

`effective_mu = advsp_mu * gate`

The gate is detached and the same `effective_mu` weights adversarial RPN and ROI losses.

### Empty-positive safeguard

Audit found one concrete edge case in the previous implementation: a branch with zero sampled positive ROIs returned confidence 1.0. That could incorrectly represent an unobservable semantic state as perfect reliability and leave `gate=1`.

The implementation now returns the positive-ROI count together with confidence. If either clean or adversarial branch has zero sampled positive ROIs, the gate conservatively falls back to `detection_gate_floor`. Logs include `clean_pos` and `adv_pos` so this condition is visible.

## Legacy-code assessment

Historical CDFKD presets and their implementation are not deleted. Their presence alone does not affect the gated preset because their flags are disabled, their regularizers are conditionally executed, and the gated preset has fail-fast isolation.

Deleting shared historical code would create unnecessary regression risk and would make old experiments harder to reproduce. The preferred policy is isolation plus runtime audits, not broad cleanup.

## Gradient / optimizer assessment

The training path checks:

- feature adapter receives gradient;
- joint E2 render receives gradient;
- frozen detector receives zero parameter gradient;
- optimizer parameters exactly equal the adapter + E2-render whitelist.

The detector forward must remain differentiable with respect to its input features/images, so it must not be wrapped globally in `torch.no_grad()`; detector parameters themselves remain frozen.

## Evaluation / work-dir assessment

CDFKD presets use isolated work directories. Evaluation switches to eval mode and then restores training mode while re-applying frozen-detector BN eval policy.

## Remaining risks to verify experimentally

1. Gate statistics are batch/ROI-sampling dependent. Inspect `clean_pos`, `adv_pos`, confidence, gate, and effective_mu at early steps.
2. The gate measures classification semantics, not localization quality directly. RPN and ROI adversarial losses nevertheless share the same reliability weight by design.
3. AdvSP max-stage remains intentionally ungated. This preserves adversarial generation; only min-stage supervision is gated.
4. Historical modules remain in shared files. The active preset is protected by configuration fail-fast checks; do not remove those modules without a separate regression task.

## Recommended first validation

Do not start a long run before checking early logs. Confirm:

- `[ADVSP DETECTION GATE]`: plausible clean/adv confidence, positive counts, gate and effective_mu;
- `[CDFKD GRAD]`: RGB=0, feature>0, render>0, detector=0;
- Feature Adapter residual is finite and initially small;
- AdvSP alpha/beta/gamma gradients and updates are finite;
- no legacy consistency/FKD/source-diversification logs appear.

No training or evaluation was run as part of this audit.

## 1. Current Pipeline

[INFO] The executed gated path is: clear-source loader and 640 preprocessing -> AdvSP MAX-stage spectral search -> trainable clean/adversarial E2 renders -> shared ResNet-101 C4 backbone -> shared Feature Adapter -> shared frozen RPN/ROI -> positive-ROI gate -> MIN-stage loss -> adapter anchor -> backward -> exact-whitelist Adam/cosine scheduler -> ordinary evaluation/checkpoint path.

## 2. Active Gated Modules

[INFO] `feature_advsp_detection_gate` resolves to Feature Adapter on, RGB adapter off, source diversification off, CSG/TSG/SCG on, object protection off, joint E2 on, gate on, adapter anchor on at 0.05. Global/instance FKD, hard-object, E2 anchor, E2 consistency, and object-feature consistency are off. Resolver validation fails fast if any incompatible legacy CDFKD mechanism is explicitly re-enabled.

## 3. Legacy Code Classification

- A — required now: E2 render, AdvSP spectral MAX/MIN logic, C4 Feature Adapter, frozen detector, detection gate, adapter anchor, evaluation/checkpoint infrastructure.
- B — inactive here but required by historical presets: C1/C2/C3/C3V2, B1/B2, Selective-AHDR, RGB/multiscale adapters, FKD, hard-object, E2/object consistency, object protection, D1-D4.
- C — no code was proven globally dead without risking historical reproducibility; nothing is deleted.
- D — no legacy module was found accidentally entering this gated preset.
- E — target-server runtime memory headroom and ROI-sampling variance require experimental observation; they cannot be established by CPU static audit.

## 4. Clean/Adv Symmetry

[INFO] Both MIN-stage branches call the same `_cdfkd_advsp_detect`: same trainable E2 implementation, backbone, Feature Adapter, RPN, and ROI head. Only input appearance differs. Frozen detector BN/SyncBN modules are reset to eval after every outer `model.train()` and post-evaluation restoration. Detector forwards are not globally wrapped in `no_grad`, preserving input gradients.

## 5. Detection Gate

[INFO] The gate is computed from detached mean correct-class probability over sampled `labels > 0`. It uses the specified margin/floor formula and returns `gate.detach()`. The scalar `effective_mu = advsp_mu * gate` is reused by both adversarial RPN and adversarial ROI dictionaries.

## 6. Zero-Positive ROI Handling

[INFO] Clean and adversarial positive counts are explicitly measured. If either is zero, gate becomes `detection_gate_floor`; a zero-positive branch is never interpreted as confidence 1. Logs expose both counts, both confidences, floor, margin, gate, and effective mu.

## 7. Loss Dependency

[INFO] `ModuleSet` returns RPN/ROI losses already combined as `clean + effective_mu * adversarial`. `faster_rcnn.py` inserts each returned detection tensor once into `loss_dict`. The training loop sums `loss_dict` once, then adds adapter anchor once. For this preset the effective objective is:

`L = Lclean_rpn + Lclean_roi + effective_mu * (Ladv_rpn + Ladv_roi) + 0.05 * Ladapter_anchor`.

Global FKD, instance FKD, hard-object, E2 anchor, E2 consistency, and object-feature consistency contribute exactly zero and do not execute their reference forwards. No detection-loss double counting was found.

## 8. Optimizer Whitelist

[INFO] Joint-gated mode first freezes the complete model, then enables only `teacher.cdfkd_feature_adapter.*` and `teacher.proj_norm.render_net.*`. RGB adapter is absent. Parameter-ID equality is checked after optimizer construction, so sigma predictor, detector, old predictors, and selective modules cannot enter silently.

## 9. Gradient Flow

[INFO] Runtime checks require Feature Adapter and joint E2 render gradients to be nonzero and detector parameter gradient to be zero. Frozen detector operations remain differentiable with respect to their inputs, permitting gradients to E2/adapter. RGB gradient is zero/module absent.

## 10. Frozen Detector / BN

[INFO] Backbone, RPN, ROI, and evaluation heads retain `requires_grad=False`. Their BatchNorm and SyncBatchNorm instances are forced to eval at epoch start and after evaluation. This freezes parameters/statistics without severing input autograd.

## 11. Reference Forward Isolation

[INFO] `snapshot_cdfkd_e2_anchor()` is called only when E2 anchor, E2 consistency, or object-feature consistency is enabled. Official-E2 render/reference C4 creation inside AdvSP is guarded by the same consistency flags. All are false for the gated preset, so no snapshot, reference render, or reference C4 is created.

## 12. AdvSP MAX/MIN Separation

[INFO] The MAX stage optimizes temporary spectral factors from ungated detector difficulty. Gate application occurs only after clean/adversarial MIN-stage results exist. MAX graphs use per-image microbatching, optional saved-tensor CPU offload, `autograd.grad`, detached projected updates, and bounded factor clamps before persistent MIN graphs are constructed.

## 13. DDP / Memory

[INFO] Final `requires_grad` policy is applied before DDP reducer construction. Joint E2 uses DDP static graph for checkpoint recomputation. MAX microbatch, joint-render microbatch, and saved-tensor offload protections remain intact. No multi-GPU execution was attempted.

## 14. Evaluation

[INFO] Evaluation calls the normal teacher mode-1 route: E2 render -> Feature Adapter -> detector. It does not call the AdvSP training branch. `model.eval()` freezes all behavior; returning to training immediately re-applies frozen-detector BN eval. Preset-specific work directories isolate outputs.

## 15. Checkpoint

[INFO] Official E2 loading remains strict-by-audited-whitelist: only explicitly known new CDFKD/D4 keys are accepted; unknown detector/backbone/RPN/ROI missing or unexpected keys raise. Gated mode does not widen compatibility.

## 16. Bugs Found

[MEDIUM] Gated-preset isolation validation originally ran only after generic AdvSP normalization forcibly disabled legacy mechanisms. An explicit conflicting environment override (for example nonzero global FKD) was therefore silently rewritten to zero instead of failing fast. The executed loss stayed isolated, but launch contamination was hidden. Validation now runs before normalization. The previously identified zero-positive gate bug remains fixed by `b979b73` and its count logging by `ca09a2b`.

## 17. Changes Made

[MEDIUM] Added a pre-normalization fail-fast check for detection-gated AdvSP legacy-mechanism contamination. The normal gated preset and its algorithm, weights, optimizer, scheduler, detector, checkpoint, dataset, and evaluation behavior are unchanged. This report was expanded with the full pipeline audit.

## 18. Code Intentionally Retained

[INFO] All historical experiment paths, reference/consistency helpers, object protection, alternative adapters, and D1-D4 logic are retained because they remain reachable from historical presets or share infrastructure. Isolation and fail-fast validation are preferred to deletion.

## 19. Remaining Risks

- [MEDIUM] The gate compares aggregate sampled-positive confidence, not matched proposals or localization quality; sampling variance should be monitored.
- [MEDIUM] Joint E2 plus two MIN detector graphs remains memory intensive despite microbatch/offload protections; verify peak memory on the server.
- [LOW] When either branch has zero positives, floor fallback is intentionally conservative but may make rare batches noisy.
- [INFO] Static audit cannot establish Fog/Night accuracy or convergence.

## 20. Recommended First Experiment

[INFO] Run only `feature_advsp_detection_gate` first. At early steps verify `[CDFKD ACCURACY CONFIG]`, `[CDFKD OPTIMIZER AUDIT]`, `[ADVSP DETECTION GATE]`, `[ADVSP LOSS]`, `[CDFKD GRAD]`, adapter-anchor output, factor gradients/updates/clamp fractions, CUDA peak memory, and the absence of FKD/hard-object/E2-consistency/object-feature logs. Compare Fog and Night separately against Feature Det-only and Strong Consistency; do not judge only by Sum.

## Detection-Benefit Gate V2

### V1 experimental result and activation weakness

[INFO] V1 did not resolve the Fog/Night trade-off: its best reported point was Fog 0.4067, Night 0.4242, Sum 0.8309 at step 200, followed by Fog 0.3981, Night 0.4228, Sum 0.8210 at step 1000. Logs showed gate values usually near 1.0. The 0.05 absolute margin ignored common 3–5 point confidence drops, and sensitivity 1.0 produced a weak slope beyond the margin.

### V2 motivation and formula

[INFO] `feature_advsp_detection_gate_v2` changes only gate response. It inherits the complete V1 pipeline and isolation, with margin 0.02, floor 0.25, and sensitivity 4.0:

`raw_drop = clean_gt_conf - adv_gt_conf`

`excess_drop = relu(raw_drop - margin)`

`relative_drop = excess_drop / max(clean_gt_conf, 1e-6)`

`gate = clamp(1 - sensitivity * relative_drop, floor, 1)`

`effective_mu = advsp_mu * gate`

Gate remains detached. If either branch has zero sampled positive ROIs, gate is set directly to floor and normal gate calculation is skipped.

### V1 compatibility

[INFO] `feature_advsp_detection_gate` remains margin 0.05, floor 0.25, sensitivity 1.0. Sensitivity defaults to 1.0 for every preset that does not specify it, preserving historical behavior.

### Loss, optimizer, gradients, and isolation

[INFO] V2 keeps the same objective:

`L = Lclean_rpn + Lclean_roi + effective_mu * (Ladv_rpn + Ladv_roi) + 0.05 * Ladapter_anchor`.

The MAX stage remains ungated. RPN and ROI share one effective mu. Optimizer remains Feature Adapter at 1e-4 plus E2 render at 2e-6 under the exact whitelist. Expected gradients remain RGB=0, Feature>0, Render>0, Detector=0. No FKD, hard-object, E2/object consistency, source diversification, RGB adapter, or object protection is enabled.

### Work directory and first protocol

[INFO] Preset-derived output isolation writes V2 to `CDFKD/feature_advsp_detection_gate_v2/`, separate from V1 and historical experiments. First run should keep every non-gate hyperparameter identical to V1. Inspect the expanded gate log (`raw_drop`, `excess_drop`, `relative_drop`, sensitivity, gate, effective mu), gradients, MAX factor updates, adapter anchor, peak memory, Fog, and Night independently before any follow-up change.
