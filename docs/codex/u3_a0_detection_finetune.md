# U3-A0 detection-supervised AHDR finetuning

Run from the SNorm checkout with the audited U1 server YAML and the fixed A5-0 checkpoint at `./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth`.

```bash
export SNORM_U3_A0_DETECTION_FINETUNE=1
CFG=configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml
SNORM_U3_A0_GRAD_AUDIT=1 python train_u3_a0_detection_finetune.py --config-file "$CFG"
python train_u3_a0_detection_finetune.py --config-file "$CFG" --base-only
python train_u3_a0_detection_finetune.py --config-file "$CFG"
python train_u3_a0_detection_finetune.py --config-file "$CFG" --resume
```

Run G0 first and inspect its logs before G1. Supply the actual server path if the U1 YAML lives elsewhere. G0 uses at most 20 train-subset images. G1 requires a matching G0 provenance file. A0-BASE only evaluates step 0 and is optional because G1 computes the same baseline.

## Path and gates

The dedicated script grants existing identity authorization after environment checks. The model and renderer stay in eval mode, preserving the x2-present clamp, six renders, residual 0.6, original reference index 5 and EMA 0.85. Training uses normal autograd. Only the RPN and ROI root training flags are temporarily set for loss dispatch. Their children remain in eval, freezing BN statistics and dropout behavior. Proposals use the repository's selection under no_grad. ROI feature pooling still backpropagates to backbone input. Optimizer membership includes the active renderer parameters, excluding idle scale_interact and input synthesis. All detector and SNorm parameters are frozen.

Losses use the underlying head keys without the legacy wrapper suffix. RPN BCE averages sampled anchors; RPN Smooth L1 beta 1/9 sums positives and divides by all sampled anchors. ROI cross entropy averages sampled ROIs; class-specific ROI Smooth L1 beta 1 sums positives and divides by all sampled ROI labels. All weights are one. D1–D3 additionally use historical auxiliary AHDR objectives and different initialization/routing.

G0 checks exact teacher key/shape/dtype loading, model checksum, no ASAN instance, formal U1 P6 equality under a fresh no-update forward, exactly six renderer calls, finite losses, separate P6 gradients, each render tensor's gradient, and joint active-parameter gradients. A zero positive regression gradient is logged and must become nonzero on a later sample within the audit budget. Frozen teacher state is checked bytewise.

## Source protocol and restoration

The source loader uses only bdd_daytime_clear_train with test-style transforms, batch one, no flip or appearance stress. The manifest audits VOC split IDs and XML annotations and hashes their bytes. It groups by explicitly present video_id where complete, otherwise records fixed seed-0 image splitting and potential adjacent-frame leakage. Whole-group selection targets 10% holdout. Historical A5-0 training may overlap the holdout. Existing manifests must match.

G1 uses AdamW, LR 1e-6, zero weight decay, 20-step warmup and 200 optimizer updates. Source AP at steps 0/100/200 uses the same U1 model call and VOC AP implementation, with original-coordinate boxes and per-class AP. Best checkpoint follows only source mAP. Runtime logs loss components, gradients, parameter L2 change, throughput and peak allocated memory.

Output directory is debug/city_2_foggy/U3_A0_DetectionFinetune. Checkpoints contain teacher and renderer state, optimizer, scheduler, step, RNG and provenance. Initial/latest/best are written by atomic replacement. Latest rolls at 0/100/200. After failure use --resume from the last completed boundary with the same code/config/checkpoint and manifest. If initialization failed before latest was written, archive the incomplete output before restarting. Do not use target data to choose settings or checkpoints. Evaluate Fog/Night only after freezing the protocol.

Exact loading accepts the historical module. prefix and checks all instantiated teacher keys including inactive renderer registrations. Historical external ASAN keys are explicitly excluded and reported. No other missing or extra teacher key is permitted. Check the actual loader IDs/XML layout, frozen stats, checkpoint dtype and AdamW availability during server G0 before starting G1.

## Three-GPU model parallelism

Use one process with global batch size 1. CUDA_VISIBLE_DEVICES maps physical GPU 1/2/3 to logical cuda:0/1/2 in this example.

```bash
export CUDA_VISIBLE_DEVICES=1,2,3
export SNORM_U3_A0_DETECTION_FINETUNE=1
export SNORM_U3_A0_MODEL_PARALLEL=1
export SNORM_U3_A0_MP_DEVICES=0,1,2
CFG=configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml
SNORM_U3_A0_GRAD_AUDIT=1 python train_u3_a0_detection_finetune.py --config-file "$CFG"
SNORM_U3_A0_GRAD_AUDIT=0 python train_u3_a0_detection_finetune.py --config-file "$CFG"
```

Each forward uses differentiable PyTorch replication of one renderer. Steps 1–2, 3–4 and 5–6 execute on the first, second and third configured devices, respectively. SNorm candidate generation and blends stay on the third GPU with the frozen detector. Differentiable device copies connect the recurrent renders and preserve the original blending arithmetic. Backpropagation reduces replica gradients to master parameters on the first GPU. AdamW sees those master parameters only. The regular teacher and renderer state dictionaries retain their existing keys and contain no per-device replica copies.

G0 checks stage placement, gradient contribution reduction, all four detection losses, six recurrent render gradients and frozen teacher state. The no-grad comparison executes the original U1 inference entry with all six renders on the third device. It reports exact equality, maximum and mean absolute errors and requires allclose with atol=1e-5 and rtol=1e-5 if exact equality fails. G0 reports each GPU's peak allocated and reserved bytes. Provenance records CUDA visibility, stage mapping and detector placement, so single-GPU G0 cannot authorize three-GPU G1. Peak balance and legacy PyTorch multi-device autograd must be checked on the server.

## Activation checkpointing for three GPUs

```bash
export CUDA_VISIBLE_DEVICES=1,2,3
export SNORM_U3_A0_DETECTION_FINETUNE=1
export SNORM_U3_A0_MODEL_PARALLEL=1
export SNORM_U3_A0_MP_DEVICES=0,1,2
export SNORM_U3_A0_RENDER_CHECKPOINT=1
CFG=configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml
python -m u3_render_recompute_test --cuda
SNORM_U3_A0_GRAD_AUDIT=1 python train_u3_a0_detection_finetune.py --config-file "$CFG"
SNORM_U3_A0_GRAD_AUDIT=0 python train_u3_a0_detection_finetune.py --config-file "$CFG"
```

The switch defaults to off. The custom autograd boundary saves the three inputs and explicit replica parameter references. Backward recreates local input leaves and differentiates the unchanged eval renderer, returning gradients for both inputs and replica parameters. Broadcast backward reduces replica gradients into one master. This path relies on the deterministic eval renderer and does not call PyTorch's legacy reentrant checkpoint wrapper. G0 differentiates each loss only up to P6, then performs one combined traversal of all six render boundaries and verifies replica gradient reduction. Formal parity runs uncheckpointed under no_grad. Provenance includes the checkpoint setting and window chunk size (zero).

The Step2 OOM occurs before detector work, as another LocalWindowAttention QKV allocation overlaps saved Step1 activations. A padded level H×W with window side w, width C and FP32 uses approximately 12·Hp·Wp·C bytes for QKV and 4·Hp·Wp·w² bytes per logits or probability matrix at batch one. Levels are approximately (H,W,64,w=8), (H/2,W/2,128,w=4) and (H/4,W/4,256,w=2). Both image inputs run attention. Softmax and the output projection add further temporaries. Checkpointing removes long-lived renderer interiors, not the instantaneous single-render peak. Per-step RGB outputs and replica tensor references remain necessary for recurrence and G0 audits. SNorm candidates and final feature dict remain on the third GPU. Historical A3/CDFKD/D1 recomputation helpers are not activated. Window chunking and detector recomputation are deferred pending measured peaks.

Run the CPU helper with `python -m u3_render_recompute_test`. The server-only CUDA test compares real small AHDR renders with and without recomputation, and verifies three-device gradients. G0/G1 report allocated, reserved and peak memory by stage. Checkpoints keep the existing one-teacher layout. Inference can load that teacher state into the original U1 identity model with no model-parallel switches.

## Cross-device numerical diagnosis

```bash
CUDA_VISIBLE_DEVICES=1,2,3 python -u -m u3_render_recompute_test --cuda
CUDA_VISIBLE_DEVICES=1,2,3 python -u -m u3_render_recompute_test --cuda --strict-fp32
```

Cases A/B run on one GPU without/with recomputation. Cases C/D use the same two-step-per-GPU split without/with recomputation. A–B and C–D isolate recomputation within each placement. A–C measures the device split without recomputation; A–D measures both. All use the same initial weights, input, six blends and scalar loss. Replica parameters and buffers are compared exactly. Raw and blended outputs are checked per step, with first unequal and first out-of-tolerance locations reported separately. Independent output and gradient comparisons continue after numerical failures, and any required failure produces exit 1.

Default mode reports backend settings without changing them. Strict mode disables supported TF32 controls and cuDNN benchmarking, and enables cuDNN deterministic algorithm selection where supported. Improvement implicates the combined backend settings; isolating TF32 from algorithm selection requires changing one control at a time. Neither mode changes the training entrypoint or inference settings. If A–C and A–D show similar drift while C–D passes, investigate cross-device arithmetic and recurrent propagation before changing training tolerances.

The decoder's final PReLU participates in forward, while the eval output clamp can suppress gradients. Its slope receives a contribution only on negative preactivations. A zero gradient in this sample can reflect activation support or clipping and does not establish that the parameter is unused. CrossAttentionFusion weights remain active; small gradients alone do not establish cancellation or disconnection. The test reports zero and None separately, retains gradient connectivity checks, and uses atol=1e-6 and rtol=1e-5.

## Full-size three-GPU G0 with Strict FP32

Server evidence on PyTorch 1.9.1+cu111/cuDNN 8005: the default small CUDA test passed A–B and C–D, but A–C and A–D first exceeded tolerance at Step3 raw output. Strict FP32 passed every pair at the original tolerance, with bitwise-identical raw and blended outputs. The combined settings explain the observed improvement; this comparison does not isolate TF32 from deterministic algorithm selection.

```bash
export CUDA_VISIBLE_DEVICES=1,2,3
export SNORM_U3_A0_DETECTION_FINETUNE=1
export SNORM_U3_A0_MODEL_PARALLEL=1
export SNORM_U3_A0_MP_DEVICES=0,1,2
export SNORM_U3_A0_RENDER_CHECKPOINT=1
export SNORM_U3_A0_STRICT_FP32=1
CFG=configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml
SNORM_U3_A0_GRAD_AUDIT=1 python -u train_u3_a0_detection_finetune.py --config-file "$CFG"
# Run only after G0 passes.
SNORM_U3_A0_GRAD_AUDIT=0 python -u train_u3_a0_detection_finetune.py --config-file "$CFG"
```

Strict FP32 defaults off. The entrypoint and small CUDA test share the same backend helper. Strict mode disables both TF32 controls and cuDNN benchmark, enables cuDNN deterministic, and checks all four values after assignment. Unsupported controls fail the run. G0 and resume compare provenance including the actual backend values, runtime versions, GPU model/device mapping and recomputation flag. The G0 single-device reference dispatches the original SNorm render method with a temporary eval renderer replica co-located with the detector, under the same backend protocol and no_grad. Existing P6 acceptance tolerance is unchanged.

For final mAP evaluation, evaluate untouched A5-0/U1 and the source-selected U3-A0 checkpoint with identical backend flags, data preprocessing, detector, resolution and evaluator. Historical U1 Fog 0.4362 and Night 0.4544 remain reference results with unconfirmed backend flags. Use only the fixed source protocol for checkpoint selection, and run target evaluation after training choices are frozen.

## Attention checkpointing for full-size G0

Full-size Strict FP32 G0 reached all four individual loss-to-P6 checks. The combined gradient then ran out of memory on cuda:2 while rebuilding a renderer graph inside the decoder. That allocation site does not isolate the dominant activation consumer. Earlier attention intermediates coexist with fusion and decoder tensors in the same rebuilt graph.

Set `SNORM_U3_A0_ATTENTION_CHECKPOINT=1` alongside the Strict FP32, three-GPU and renderer checkpoint flags above for both G0 and G1. The new flag defaults to zero and participates in G0/G1 and resume provenance. Use `CUDA_VISIBLE_DEVICES=1,2,3 python -u -m u3_render_recompute_test --cuda --strict-fp32` before full-size G0. The small test retains A/B/C/D and adds attention-only, nested single-device and nested three-device paths plus ordinary backward comparisons.

Only during renderer backward reconstruction, LocalWindowAttention calls save the input and differentiable replica QKV/projection references. The original bound forward is recomputed as needed, preserving window partition, scaling, softmax and projection. The local input leaves return gradients to the outer graph; replica gradients return through the existing broadcast reduction. Forward overrides and timing hooks are scoped and removed on exit. The single-card U1 parity call uses the original inference route. Per-step and per-device logs identify the current module and local gradient phase. Window chunking remains disabled. Actual peak savings and compatibility with server PyTorch 1.9.1 require the CUDA and full-size G0 checks.
