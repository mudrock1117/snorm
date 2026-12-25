# U3-A2-V2 Frequency-Decoupled Spatial Adaptive AHDR

## Architecture

OHDR applies LocalWindowAttention to both encoder streams at each scale.
CrossAttentionFusion then estimates and smooths source weights, computes
low-pass features with the original reflect-padded 5×5 box blur, and defines
the high band as feature minus low-pass. Both legacy bands use the same
weights. Their sum enters the extractor and then the decoder.

A2-V2 attaches only to Scale1 on renderer calls 5 and 6. It shares the
same gate across those calls. The six-step SNorm recurrence, residual
blend, Step6 reference and structure guidance remain in the original path.
For each enabled band, add `delta * (band0 - band1)` to the legacy sum,
where `delta = 0.25 * min(w0,w1) * tanh(logit)`. This is a signed,
bounded transfer of source weight which preserves the sum. Spatial
logits are affine functions of per-pixel log1p mean absolute high- and
low-band source differences. No GT is used by the gate. All coefficients
start at zero. D4 stays disabled and frozen.

| Arm | Trainable parameters added | Incremental work per late Scale1 call |
|---|---:|---|
| A0 | 0 | None |
| High only | 1 | Two grouped 5×5 blurs, one band correction |
| Low only | 1 | Two grouped 5×5 blurs, one band correction |
| Joint scalar | 2 | Two grouped 5×5 blurs, two band corrections |
| Joint spatial | 6 | Joint work plus two channel reductions and four affine MACs per pixel |

For a Scale1 tensor of shape C×H×W the two extra blurs cost approximately
50CHW MACs per late call (100CHW across Steps 5/6), excluding padding,
elementwise operations, and backward recomputation. These are analytical
increments. Profile wall time and peak memory at full resolution before
launching the comparison.

## Execution and evaluation plan

Use the server's exact A0 detector YAML and source manifest. Each arm starts
from SHA-verified `a0_initial.pth`, uses the same source order, frozen detector,
four detection losses, deterministic FP32, and fixed 200-step budget.
One visible GPU is required by this entry. Verify a full-size single-image
forward/backward and checkpoint replay before launching all arms.

```sh
python -u train_u3_a2_v2_frequency.py --enable-u3-a2-v2 --config-file "$CFG" --mode high
```

Replace `high` with `low`, `joint`, or `spatial`. Append `--resume` to
resume that arm. Each arm writes to
`debug/city_2_foggy/U3_A2_V2_FrequencyDecoupled/<mode>/`.
The training entry does not construct target loaders. The checkpoint stores
the teacher with the gate; for evaluation instantiate the same gate before
strictly loading that state and use the same late-render wrapper. A0 uses
the original A0 evaluation path without a gate.

For the subsequent evaluation use the same original 800px VOC path and
strict FP32 policy for all arms. Freeze the final checkpoints before target
evaluation. Report Fog and Night per-class AP, mAP and recall. Report small
object recall using a fixed original-coordinate area below 32² pixels;
preserve the formal AP definition. On a separate fixed source validation
split use identical synthetic degradations and paired clean references for
PSNR and SSIM. Report full-frame and GT-union/background PSNR, and small
GT-union PSNR; exclude padding, count overlapping pixels once, and report
empty regions as unavailable. Do not treat unpaired Fog/Night images as
paired restoration ground truth. Use identical masks across arms and report
support counts. This evaluation plan is not an automated evaluation entry.

D1 established connectivity and showed that ROI sampling confounds loss
changes. It provides no AP evidence and does not establish that either
frequency band is preferable.

## GPU preflight

From the Linux repository root, set `CFG` to the exact A0 detector YAML.
Verify the GPU numbering with `nvidia-smi` before launching. Run this Bash
function on physical GPUs 1–3; it sets PCI bus ordering and exposes exactly
one GPU per independent process. GPU 0 is excluded.

```bash
: "${CFG:?Set CFG to the exact A0 detector YAML}"
log_dir=$(mktemp -d) || exit 1
preflight() {
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$1" \
      python -u train_u3_a2_v2_frequency.py --enable-u3-a2-v2 --gpu-preflight \
      --config-file "$CFG" --mode "$2" >"$log_dir/$2.log" 2>&1
}
preflight 1 high & p1=$!
preflight 2 low & p2=$!
preflight 3 joint & p3=$!
failed=0
report() {
    local mode="$1" status="$2"
    if [ "$status" -ne 0 ]; then
        failed=1
    fi
    printf 'mode=%s exit=%s log=%s\n' "$mode" "$status" "$log_dir/$mode.log"
    grep '^\[PREFLIGHT RESULT\]' "$log_dir/$mode.log" || :
}
wait "$p1" && report high 0 || report high "$?"
wait "$p2" && report low 0 || report low "$?"
wait "$p3" && report joint 0 || report joint "$?"
preflight 1 spatial && report spatial 0 || report spatial "$?"
printf 'exit_failure=%s logs=%s\n' "$failed" "$log_dir"
exit "$failed"
```

Save the block as a standalone Bash script and run `bash -n preflight.sh`
to check syntax. To verify exit propagation without GPUs, run the same script
with `CFG=dummy.yaml` and a temporary `python` stub first on `PATH`. Have the
stub return 0 for every mode, then repeat with exit 7 for exactly one mode
at a time. Check the script exit status immediately: expect 0 for all-success
and 1 for each injected failure. Every run should report all four modes,
including Spatial after a failure in a parallel mode.

The preflight uses the first deterministically shuffled source-train sample
for all arms, verifies the 800 resize configuration and reports the actual
unpadded image size (which can reflect the configured long-edge limit).
Forward time includes AHDR and the detector. Backward time includes four
loss-to-P6 connectivity probes and the summed-loss backward. Peaks cover the
whole process on the visible GPU from parity through checkpoint reload.
One disposable optimizer step exercises the production Adam/scheduler
checkpoint path in an automatically cleaned temporary directory. The
initial gate is restored, and the full model checksum is rechecked before
printing PASS. No formal output directory is created.

### Acceptance report template

Record Git SHA, A0 SHA256, config/manifest hashes, numerical backend and
sample ID from the result JSON. Record the exception and last logged phase
if a mode fails. A mode passes only with exit status zero and a PASS result.

| Mode | Physical GPU | Image size | A0 parity | Four losses / gate gradient | Frozen state | Forward / backward seconds | Peak allocated / reserved bytes | Resume parity | Status |
|---|---:|---|---|---|---|---|---|---|---|
| High | 1 | | | | | | | | Pending |
| Low | 2 | | | | | | | | Pending |
| Joint | 3 | | | | | | | | Pending |
| Spatial | 1 | | | | | | | | Pending |
