# A5-0 最佳基线与架构审计

> 静态审计基准：feature/cdfkd_accuracy_optimization @ 929c5fcccaca79e169a2dbd2064aec92b36d1708。未运行 Python、训练、evaluation 或 CUDA。

## 仓库与基线

- A5-D1 commit 929c5f... 位于当前历史，审计时就是远端 HEAD。
- GitHub connector 工作流没有本地 checkout，因此 git status --short 和完整 git log --oneline -20 为 TO_VERIFY；服务器应原样执行这两条命令复核。
- 最佳 A5-0：Fog 0.4363，Night 0.4542，Sum 0.8905。
- config：configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml。
- base/provenance：./debug/city_2_foggy/E2_R1_head_refine_lr5e6/E1/best.pth。
- ASAN：./debug/city_2_foggy/ASAN_A4_AHDRResidual_sourceonly_ddp3/asan_epoch_01.pth。
- A5-0：./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth。
- checkpoint 哈希、大小、服务器存在性：TO_VERIFY。
- 建议但不创建 tag：baseline/a5_0_best_0p8905，指向 929c5fcccaca79e169a2dbd2064aec92b36d1708。

## JPEG 到 detection

完整正式路径：

    JPEG/VOC annotation
    → BDDDataset.__getitem__
    → resize + box scale/clip → base normalize → CHW → collate/pad
    → FasterRCNN.forward(eval, moe_mode=7)
    → teacher/ModuleSet.forward(mode=1)
    → prev_norm(identity)
    → dist_prog/SNorm
       → norm_back → external A4 ASAN → norm_forward
       → user_norm_v2 生成五个 multi-kernel candidates
       → AHDR Step1→...→Step6 + structure guidance
       → norm_forward
    → ResNet101 stem/layer1/layer2/layer3
    → rpn_norm → box_head_norm → post_processor
    → dets_w {boxes,scores,labels} → VOC evaluator

detection/data/build.py 注册：

- bdd_daytime_clear_train：Daytime_Sunny/daytime_clear/VOC2007，split=train。
- bdd_daytime_fog_test：Daytime_Foggy/daytime_foggy/VOC2007，split=train。
- bdd_night_sun_test：datasets/datasets/Night-Sunny，split=test。
- 名称含 bdd_ 时 build_datasets() 构造 BDDDataset。DDP 训练用 DistributedSampler，非 DDP 训练用 RandomSampler，测试用 SequentialSampler；测试 batch=1。

当前 connector 无法取得 detection/data/datasets 源码，因此 JPEG reader、原始 RGB/BGR、dataset raw dtype/range和 annotation 解析为 TO_VERIFY，禁止猜测。

detection/data/transforms/transforms.py：random_flip 同步修改 box x；resize 保持宽高比、受 max_size 限制、cv2.resize，记录 origin_img_shape/img_shape/scale_factor，并缩放及 clip boxes；normalize 可选 /255、RGB/BGR重排，再做 (x-mean)/std；collect 转 CHW tensor。collate_fn 以 0 pad 到 batch 最大 H/W；项目不使用 torchvision ImageList，而是 batch tensor + img_metas。

用户确认 config 的 mean/std 均为 0.5、to_01=True，故 nominal detector input 为 [-1,1]；to_bgr和精确 train/test pipeline为 TO_VERIFY。ASAN/AHDR 位于 model 内，接收 resize、基础 normalize、collate 之后的 tensor。GT boxes 在 flip/resize 时同步变换。

## Faster R-CNN 与 tensor

- ModuleSet 将 torchvision ResNet101 拆为 backbone_0/1/2/3：stem、layer1、layer2、layer3；FrozenBatchNorm2d；无 layer4、无 FPN。
- 单一 backbone 输出为 1024 channels；H/W、proposal数和 detection数 runtime dependent。
- loader tensor nominal [-1,1]；norm_back 映到 [0,1]；ASAN 同分辨率3通道；AHDR可能轻微越界；norm_forward映回 detector域。
- 正式 A5 eval 全部 frozen。A5 train中 clean/transformed生成和 backbone在 no_grad 内，仅 rpn_norm/box_head_norm requires_grad。

RPN：3×3 shared conv、A路 objectness、4A bbox regression，matcher 0.7/0.3且允许 low-quality；decode→clip→remove-small→pre-NMS top-k→NMS→post-NMS top-k。ROI：配置的 ROI align/pool、BoxCoder(10,10,5,5)、matcher 0.5/0.5、分类与class-specific bbox regression；post processor执行softmax、decode、clip、score threshold、逐类NMS和每图截断。anchors、top-k、NMS、score阈值来自不可读取的YAML，精确数值 TO_VERIFY；项目约束为12 anchors但本次不从文件名反推。

## ASAN

AdaptiveSourceAppearanceNormalizer 静态参数量1713（旧docstring的471已过时）：global branch为pool→Conv3→16→ReLU→Conv16→10，共234；local branch为Conv3×3 3→3、Conv1×1 3→12、Conv3×3 12→12、Conv1×1 12→3，共1479。

global参数控制 exposure/contrast/gamma/gain/bias与alpha gate；local产生 epsilon*tanh residual；restored clamp到[0,1]，最终为(1-alpha)*image+alpha*restored。不改变分辨率。接口为 detector-normalized tensor→norm_back→ASAN([0,1])→norm_forward→SNorm memory/AHDR。

no_adverse_prior是A4 source-only训练degradation，仅color+contrast且禁止haze/low-light；不参与正式Fog/Night inference。feature consistency、object-aware feature、AHDR det supervision、AHDR residual guidance均为历史train-only监督/消融。

## SNorm/AHDR 与六步

SNorm/AHDR是 image-space restoration，之后才进入 feature-space detector。正式 memory：feats_0经过ASAN接口；user_norm_v2用default kernels 3/7/11/15/19和SNORM_EMA=0.85产生feats_mem[0:5]；再append norm_back(feats)为feats_mem[5]原始输入reference。EMA作用于candidate统计归一化，不是prediction EMA。

render_net=AHDR(3,64)，包含三尺度encoder、local-window attention(8/4/2)、cross-attention/multiband fusion、scale interaction、decoder。输入输出均为3-channel image-like tensor。每步均执行 output=raw_render*0.6+save_im0*0.4：

1. AHDR(mem0, save_im0, mem1)
2. AHDR(mem1, Step1, mem3)
3. AHDR(mem2, Step2, mem3)
4. AHDR(mem3, Step3, mem3)
5. AHDR(mem4, Step4, mem3)
6. SNORM_STEP6_SRC=5选mem5原始reference：AHDR(mem5, Step5, mem3)，blend后再执行structure guidance。

最终Step6经norm_forward送入ResNet。Step6不是普通recurrent step。sigma_weight_pred仅spatial sigma mode构造，正式run是否启用 TO_VERIFY；D4 adapter只在D4 experiment启用，A5-0不执行。

## A5-0 / A5-1

A5-0 mode_training=19：clean为 I_s→frozen backbone→trainable rpn_norm/box_head_norm→L_clean；transformed为 I_s→frozen ASAN→frozen formal六步AHDR→frozen backbone→同一heads→L_transformed；L_total=L_clean+L_transformed，1:1。仅heads训练。

A5-1架构相同，唯一实质变化是relative area<=0.01的matched small positive anchors/proposals默认权重1.25并归一化，negatives不变；RPN和ROI均应用。二者不改detector architecture/config，只更新原head参数。

正式A5-0 inference中ASAN和AHDR都存在；A5-0不是模块，而是rpn_norm/box_head_norm权重。

## Checkpoint顺序

A5训练：--resume R1/E2 base初始化模型（历史兼容的非严格load并有专用missing/unexpected检查）→ SNORM_ASAN_CHECKPOINT严格加载teacher.proj_norm.asan.* → 构造A5 optimizer/scheduler；如设置SNORM_A5_RESUME_CHECKPOINT，再恢复A5 model/optimizer/scheduler/epoch/global_step。

A5正式eval：--resume直接加载a5_epoch_01.pth；该checkpoint标记ASAN external，随后SNORM_ASAN_CHECKPOINT加载A4 ASAN并仅覆盖ASAN keys。R1是provenance，不应在A5 checkpoint后再次覆盖heads。实际keys/missing/unexpected与strict日志因二进制不在Git而为TO_VERIFY。

## 参数和代码状态图

- ACTIVE_FORMAL_PATH：ASAN core、user_norm_v2 memory、AHDR six-step/structure guidance、ResNet、rpn_norm、box_head_norm、VOC evaluator。
- ACTIVE_TRAIN_ONLY：A0/A4 degradation/loss、A5 clean/transformed双分支、A5-1 small weighting。
- DIAGNOSTIC_ONLY：inference/Step6/source audits、A5-D1 stage recall、prediction dump。
- LEGACY_REACHABLE：APR V1/V2、fixed-step、O1/O5 blend、raw/detector-only、CDFKD、D4及历史ablations，需显式env/experiment。
- DEAD/UNREACHABLE：静态审计不足以安全断言；不得删除，需coverage确认。

HEAD已发现但未修改的风险：929c5f在detection/engine/eval.py::run_asan_source_step_audit中把 if hasattr(image_id,'item') 退缩进到sample loop外，utilities初始化也受该if控制。它影响diagnostic source-step audit，不进入A5-0正式Fog/Night inference。

## ASAN/AHDR重叠和Unified边界

- ASAN only：显式global tone参数、identity gate、轻量local residual。
- SNorm/AHDR only：multi-kernel统计候选、三输入recurrent fusion、local-window/cross-attention/multiband。
- both：image appearance correction与回到input anchor的residual/blend，但数学不同。
- training only：source degradation、feature/object consistency、AHDR辅助监督。
- neither：正式inference detector guidance。

未来可考虑把ASAN tone/gate/local residual迁入AHDR单一位置，并删除inference不需要的训练监督；但直接合并会改变render_net/proj_norm keys、六步数学和checkpoint兼容性，还会重复encoder/spatial correction。detector应保持ResNet101+rpn_norm+box_head_norm不变。

推荐顺序：先在服务器补齐所有TO_VERIFY并归档checkpoint SHA256/完整env/原始评估命令；零改动复现A5-0；单独修复诊断缩进；做接口等价stub；每次只迁移一种能力；失败时checkout建议tag并恢复三个checkpoint。

## 正式复现清单

必须显式固定：SNORM_INPUT_NORMALIZER=asan、SNORM_STEPS=6、SNORM_RES_W=0.6、SNORM_STEP6_SRC=5、SNORM_EMA=0.85、SNORM_ABLATION=full、SNORM_ASAN_CHECKPOINT=A4 epoch01；关闭APR V1/V2、fixed-step、raw/detector-only、source calibration、utility/oracle/signal/inference/A5-D1 audits。SNORM_SIGMA_MODE、structure-guidance相关env、NBIAS/PJOTYPE/TRAIN_PROCESS/USE_STUDENT正式取值为TO_VERIFY，应从0.8905 run环境导出，不能猜。

Fog/Night精确launcher命令在仓库证据中不能唯一确认，均为TO_VERIFY；必须从产生0.4363/0.4542的服务器shell history固化，禁止用新拼命令宣称复现。

最终基准路径：Input→base preprocessing→external A4 ASAN→multi-kernel SNorm→image-space AHDR Step1-6→ResNet101 stem/layer1-3→A5-0 refined rpn_norm/box_head_norm→VOC detections。