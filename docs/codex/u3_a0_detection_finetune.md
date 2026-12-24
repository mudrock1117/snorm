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
