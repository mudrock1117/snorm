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
