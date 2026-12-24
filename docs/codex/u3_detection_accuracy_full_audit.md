# U3-D0 — Detection accuracy audit

## Objective and golden baseline

Optimize Fog and Night VOC mAP, their arithmetic mean, and class AP. RPN recall, mREC and BestIoU are diagnostic. Use target domains only for final evaluation of a frozen protocol. U2-D3 is paused.

U1 uses identity normalization, six-step AHDR, and the existing A5-0 Faster R-CNN. Fog 0.4362, Night 0.4544, mean 0.4453. Historical A5-0 reports 0.4363 / 0.4542, sum 0.8905. The fixed artifact is `./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth`. Formal settings are six steps, res_w=.6, step6_src=5, EMA=.85, C2 disabled, ASAN absent. Remote tags resolved by GitHub comparison: `baseline/a5_0_best_0p8905` at `929c5fcccaca79e169a2dbd2064aec92b36d1708`, `baseline/u1_ahdr_only_0p8906` at `d757a1ecd47b657d52ce841c0d07ddbae2d4afa8`. Checkpoint binary contents: TO_VERIFY.

User-supplied evidence: A5-1 small-positive weighting produced no clear mAP gain. On 1000 clear images, U2-D1 small RPN300@50 P0=.791530 and P6=.791354. U2-D2 CLEAR consistency passed and BLUR_1.00 reduced small recall by about 0.5216 percentage points. These measurements cover proposals. They cannot establish final AP robustness or identify a unique detection bottleneck.

## Inference chain and AP

| Stage | Active operation and tensor contract |
|---|---|
| Data | `detection/data/build.py::build_data_loaders` selects the dataset and transforms. Exact BDD JPEG reader, RGB/BGR at decode, and server YAML to_bgr are TO_VERIFY. |
| Transforms | `detection/data/transforms/transforms.py` resize updates boxes, img_shape=(width,height) and scale_factor. `normalize.norm_f` optionally divides by 255 and reverses channels, then applies mean/std. With the reported 0.5/0.5 configuration, float HWC maps to [-1,1]. Auxiliary scale/transfer images are also constructed by normalize. `collect` converts to CHW and packages GT and metadata. Collation stacks/pads to NCHW. Exact batch padding implementation TO_VERIFY. |
| Model routing | `detection/engine/eval.py::do_evaluation` calls model with moe_mode=7 and consumes item zero. `faster_rcnn.py::FasterRCNN.forward` routes to teacher mode 1. `ModuleSet.forward` calls prev_norm (identity), then dist_prog and proj_norm. Identity input normalizer passes the tensor through. |
| Restoration | `SNorm_0322_valid_refine.py` builds SNorm memory candidates, converts references with norm_back, executes six RGB-shaped renders, then norm_forward converts to detector domain. The outputs need not obey a strict detector-domain bound if a conditional guidance branch modifies them. |
| Detector | `ModuleSet.back_norm_w_snorm` uses existing ResNet101 stem/layer1–3 up to a stride-16 feature tensor. `rpn_norm` predicts per-anchor logits and four offsets, decodes/clips and selects post-NMS proposals. `BoxHead` in `roi_heads/box_heads.py` pools [R,C,p,p] regions, runs the ROI representation, classifier [R,K] and box regressor [R,4K]. The pooler supports ROIAlign with sampling_ratio=2 and a configurable ROI pool alternative. Server pooler config TO_VERIFY. |
| Prediction | `BoxHead.post_processor` decodes class boxes, scores and filters detections. The evaluation path converts boxes with scale_factor before accumulating and gathering predictions. This is one formal detector pass per image. |
| AP | `detection/data/evaluations/voc_eval.py` reads original GT by image ID. `calc_detection_voc_prec_rec` matches at IoU >=0.5, sorts descending class scores within image for matching and globally for cumulative precision/recall, and marks repeated positives as false positives. Difficult annotations are handled if available. `calc_detection_voc_ap` with use_07_metric=False integrates the precision envelope across recall changes. Returned mAP is np.nanmean(ap). The IS_USE/background filter in the reporting loop controls printed classes and mREC, independently of the returned mAP. |

Reader, transforms and proposal postprocessing carry no learnable checkpoint state. AHDR, backbone, RPN and ROI parameters are expected from the loaded teacher state. Individual tensor provenance requires checkpoint key/shape inspection.

## AHDR architecture and six-step execution

`detection/modeling/HDR/OURS/OHDR.py::AHDR` applies a shared MultiScaleEncoder separately to x0 and x1. Default base width 64 gives 64/128/256 feature channels at 1, 1/2 and 1/4 spatial scale. LocalWindowAttention operates on each input at each scale with window sizes 8/4/2 and learned QKV/projection. CrossAttentionFusion predicts two input weights via context convolutions and softmax, combines inputs, then applies an extractor. Decoder upsamples coarse features with two transposed convolutions, resizes to the exact skip shape, adds the fused intermediate/fine skips, and maps to three output channels. Input synthesis branch is conditional on x1 being absent. Both encoders and both attention paths execute per render, with shared module weights across branches and steps. For width 64, idle input synthesis has 169 parameters, attention QKV/projection has 344512 in total, and scale_interact has 41345. Full checkpoint-specific encoder, fusion and decoder counts remain TO_VERIFY against the effective constructor and state dict.

Frequency fusion: _multiband_fusion builds low_i with box blur and high_i=f_i-low_i. Both use identical w0/w1, with no clamp, independent normalization, nonlinear operation, projection or residual between split and sum. The sum reduces algebraically to w0*f0+w1*f1, up to floating point roundoff. The downstream extractor is shared after summation and does not change this equivalence.

Scale interaction: AHDR constructs scale_interact and registers its parameters. Its forward does not call it, including the A3 recomputation branch. Its two 1x1 projections, interpolation, GroupNorm and PReLU would replace the inputs at fine and intermediate scales if connected directly. Registration permits state_dict keys and does not imply training gradients or checkpoint inclusion. Other repository-wide call sites and actual checkpoint keys are TO_VERIFY. The decoder already mixes scales through skip additions.

Third input: x2 tensor values never enter encoder, attention, fusion or decoder. x2=None selects tanh-residual restoration around x0. With x2 present, eval clamps decoder output to [0,1], while training returns the raw decoder output with auxiliaries. mem3 passed in the third slot is therefore not guidance. Preserve the interface for legacy callers.

| Step | x0 | x1 | x2 |
|---|---|---|---|
| 1 | mem0 | save_im0 | mem1 |
| 2 | mem1 | previous blend | mem3 |
| 3 | mem2 | previous blend | mem3 |
| 4 | mem3 | previous blend | mem3 |
| 5 | mem4 | previous blend | mem3 |
| 6 | configured mem5 | previous blend | mem3 |

Each formal step uses the same render_net and blends raw_render*.6+save_im0*.4. Step6 additionally has the structure-guidance hook, disabled in the golden setup. Candidate indices and recurrence advance together. SNorm builds memory from normalized candidate variants and includes the original-domain reference for Step6. The ordinary formal recurrent calls do not detach the previous blend. Audit captures detach separately. The trainer's normal training branch and OHDR training return/clamp differ from formal inference. D1–D3 use force_eval_render and a recomputation path. Explicitly audit recomputation, input detach, render mode and per-step gradients before claiming numerical parity. Full unrolling accumulates gradients into shared parameters and can retain six rounds of activations.

## Historical supervision

| Path | Verified distinction and remaining evidence |
|---|---|
| S0 / E1 / E2 / R1 | Main trainer routes detection-only mode_training=0 to teacher mode 5, collecting RPN and ROI losses. Historical render objectives also appear in modes 10/11. E1/E2 share a trainer dispatch with C1/C2, while R1 is separately referenced as head refinement. Exact per-run optimizer, freezing, teacher/EMA policy and checkpoint lineage need archived configs/logs. |
| D1–D3 | train_one_epoch adds a separate detector-guidance pass on tr_images via mode_training=1 and ModuleSet mode 5. It checks all four losses, sums them, weights the result and backpropagates into render_net with a frozen detector. Legacy render objectives from modes 10/11 also backpropagate. Defaults for guidance weight are .01/.005/.01 respectively. E2 initialization, auxiliary losses and altered input differ from U3-A0's A5-0/identity/detection-only recipe. Actual run results TO_VERIFY. |
| CDFKD / AdvSP / feature adapter | The trainer contains distinct CDFKD routing/presets and OHDR has optional joint render recomputation. Adapter-only and joint regimes must be distinguished by effective preset, optimizer membership and renderer flags. Exact latest AdvSP/preset loss, source augmentation and EMA provenance TO_VERIFY. None are selected by the formal U1 identity experiment. |
| ASAN A0/A4 | A0 trains the ASAN normalizer on source synthetic degradation using reconstruction, SSIM, edge and identity losses. A4 guides ASAN via the detached formal AHDR residual. These paths do not establish detector-loss training of AHDR. |
| A5-0/A5-1 | Mode 19 uses source clean and ASAN/AHDR transformed branches. Frozen transforms/backbone run under no_grad. Trainable norm RPN/ROI heads receive detection losses; A5-1 changes small-positive weighting. AHDR does not receive these gradients. |
| B2, C3, C3V2 | Separate selective/object-aware and detection-benefit branches exist. Exact active losses, parameter ownership, target/EMA use and gradient boundaries for each archived run require verification before claiming equivalence. |
| Other | A3 detector supervision uses a frozen-render recomputation route to supervise ASAN. Forwarding gradients through AHDR to ASAN differs from updating AHDR. |

Conclusion: code already provides formal-style six-step detection guidance to train AHDR in D1–D3. Actual execution and outcome require records. The full U3-A0 recipe is not established as an exact historical duplicate by the evidence reviewed.

## Full detection loss and mode control

| Key before trainer suffix | Implementation |
|---|---|
| rpn_cls_loss | RPN.losses. Mean BCE with logits over sampled positives/negatives; matcher .7/.3 with low-quality match allowance and sampler positive fraction .5. |
| rpn_reg_loss | Positive sampled anchors, summed Smooth L1 beta 1/9 divided by total sampled anchors. |
| rcnn_cls_loss | fastrcnn_loss, mean cross entropy over sampled ROI labels. BoxHead matcher .5/.5 with configurable foreground fraction. |
| rcnn_reg_loss | Positive class-specific offsets, summed Smooth L1 beta 1 divided by all sampled ROI labels. GT proposal append details by selectable head branch TO_VERIFY. |

D1–D3 explicitly sum the four suffixed keys and apply a detection weight alongside legacy objectives. Mask loss is conditional, and A5-1 changes ordinary weighting. Proposals are generated under no_grad. ROI gradients can still flow through pooled feature values, backbone and AHDR. RPN cls/reg have direct feature gradients; regression terms require positive samples. Avoid no_grad/detach on the rendered image or backbone features. Freezing detector parameters alone permits image gradients. For a future experiment, expose loss branches through RPN/ROI mode control, lock normalization modules in eval after mode transitions, preserve FrozenBatchNorm, inspect Dropout, and keep formal renderer clamp semantics while allowing autograd. Check reportable per-loss gradients and frozen parameter/buffer checksums.

## Identity authorization, data protocol and loading

Identity is gated by the training entry to ASAN_A0 and --test-only and requires internal authorization. Extend only a dedicated future experiment, at the entry and SNorm checks as required, with no ASAN creation/load, exact formal settings and a fixed source loader. Preserve default restrictions.

No dedicated source AP holdout was established from inspected entrypoints. The U2-D1/D2 fixed-prefix diagnostics are not train/validation splits. Audit source metadata for sequence ID, group before deterministic splitting, version the image-ID manifest and fail on overlap. If sequence IDs are unavailable, use source-only metadata grouping where reliable, otherwise a seeded image split with near-duplicate leakage disclosed. Possible overlap with historical A5-0 training disqualifies claims of independent generalization. Use holdout for relative new-training selection only. Freeze choices before final target AP.

The trainer's STANDARD_EXACT_LOAD label can coexist with load_state_dict(strict=False) and mode-specific checks. Require exact matching of all existing teacher tensor names/shapes after explicit prefix normalization, with only named additions allowed for new experiments. Refuse missing backbone, renderer or norm heads, ASAN overlay, R1 overwrite and unintended small-anchor conversion. Log checkpoint hash and key inventory when available. Verify golden output parity before any optimization. No claim is made about uninspected binary contents.

## Legacy scope

ACTIVE_FORMAL_INFERENCE: identity, SNorm memory/rendering, registered and executed encoder/attention/fusion/decoder, original backbone/RPN/ROI. Frequency split executes but cancels algebraically. Multi-scale decoder skips are active. INACTIVE_IN_FORMAL_PATH: ASAN, adapters, CDFKD/AdvSP, selective AHDR, C2, scale_interact and x2 tensor content. LEGACY_REACHABLE: APR, C2, adapter routing and alternate render signatures under their switches. ACTIVE_TRAIN_ONLY: C1, B2, C3/C3V2 objectives, ASAN losses, A5-1 weighting, historical teacher/student updates. DIAGNOSTIC_ONLY: U2-D1/D2, Step6 and trajectory audits. TO_VERIFY: exact reachability of all old EMA/update and normalization branches under archived configs. Presence alone does not imply an AP penalty.

## Candidate designs and priority

A0: run a bounded, low-LR detection-only AHDR fine-tune initialized from exact U1/A5-0, with a frozen detector and all four losses. Source labels supply direct task supervision but optimizing clean loss can overfit source appearance and alter transfer. Start with the clear-only comparison so diversification does not confound the experiment. Pre-register the budget and source holdout. A0 retains the existing network and inference cost and serves as the matched training control for future structural work.

A1: reuse the base weights and shift high-band log odds with one bounded scalar per scale. With p=w0 and normalized w1=1-p, choose d=tanh(g), a=exp(d), q=p*a/(1-p+p*a). Endpoints stay valid. Compute the original fusion plus (q-p)*(high0-high1), with g initialized to zero. The correction is zero at initialization, including for saturated weights. Three new scalars, a few pointwise operations per pixel per step, no extra pass. Use an explicit three-key loading allowlist. A scalar can change band preference but cannot create independent spatial routing. Noise and false edges may increase, and input attention may already account for parts of this effect.

A2: retain decoder skips and use scale_interact as a bounded gated residual, f_i + tanh(g_i)*(I_i(f)-f_i), i=1,2, with two zero scalars. Newly active projections/norms incur compute and activation memory across all six steps. At initialization a gate can learn before gradients reach interaction weights. Audit loaded interaction weights before use. A1 alters mixing within scale, while A2 changes semantic context across scales. Both can alter edges and interact with the decoder, making a combined first experiment hard to interpret.

Priority: A0 with fixed U1 as the no-update baseline. D1–D3 establish feasibility of loss delivery, while A0 tests the exact initialization and inference path before adding structural degrees of freedom. Compare matched source AP, and use a single final frozen Fog/Night evaluation when the protocol is settled. A1 is the better justified structural follow-on because the shared-band cancellation is confirmed. A2 has higher cost and overlaps with active decoder cross-scale fusion.

## TO_VERIFY

Exact server YAML and reader/channel/padding details, effective checkpoint key/tensor inventory and full parameter counts, archived S0/E1/E2/R1/AdvSP/CDFKD/B2/C3/C3V2 run histories and trainable/loss matrices, complete call-site reachability, sequence metadata and historical overlap, and per-loss/per-step gradients and mode parity. These are open audit items and must not be reported as runtime-validated.
