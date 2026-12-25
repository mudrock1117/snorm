# U3-A2-V2 paired frequency VOC evaluation

The five arms run the same G2 inference and VOC evaluator. Use the exact A0
800-pixel detector YAML. Evaluation requires one visible CUDA device per
process. Start only after the final checkpoint for every tunable arm is fixed.

```bash
: "${CFG:?Set CFG to the exact A0 detector YAML}"
RUN=a2v2_final01
for arm in baseline high low joint spatial; do
  CUDA_VISIBLE_DEVICES=1 python -u eval_u3_a2_v2_frequency.py \
    --arm "$arm" --run-id "$RUN" --config-file "$CFG" || exit $?
done
python -u eval_u3_a2_v2_frequency.py --arm summary --run-id "$RUN"
```

Independent arms can run concurrently with different visible GPUs and the same
run ID. The baseline is SHA-verified `a0_initial.pth` at step 0. Frequency
arms use their `checkpoints/latest.pth` only at the recorded final step.
The loader verifies arm, A0 lineage, config hash and full frozen teacher
state; only the matching gate tensor is loaded from a tuned checkpoint.
All model parameters are frozen for inference.

The existing detector returns predictions to the original G2 evaluator.
Box rescaling, NMS, score thresholds and the continuous VOC AP at IoU 0.5
use the original code and configuration. Fog precedes Night. Dataset ID
ordering and active class indices are recorded, including the existing
registry mapping of Fog to its VOC split named `train`. Neither target
dataset is used for selecting weights. `mRecall` is the original VOC
`mREC` returned by G2.

Outputs go to `debug/city_2_foggy/U3_A2_V2_FrequencyEvaluation/<run-id>/<arm>/`.
Each arm writes `evaluation.log`, `protocol.json`, `provenance.json`,
`results.json` and the VOC artifacts. Existing arm directories are protected;
use a new run ID after a failed run. Summary checks that the five evaluation
protocols and the four training plans match, and writes signed absolute
differences from A0 in AP units (multiply by 100 for percentage points).
