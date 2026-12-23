# U1 — ASAN Bypass / AHDR-only

## 结论

审计基准代码原本没有合法 identity path：SNORM_INPUT_NORMALIZER 只接受 legacy/asan；legacy 会执行 user_norm_v2(kernel=1×1)，并非数学恒等。本次加入最小、test-only 的 identity path。

identity 在 SNorm._apply_input_normalizer 中直接 return feats。同一 Tensor对象继续进入 save_im0、SNorm memory和六步AHDR；identity分支不执行 clamp、rescale、channel conversion、normalization、detach或clone。

授权条件：--test-only、SNORM_EXPERIMENT=ASAN_A0、正式 fixed-Step6 设置。训练、其他 experiment、APR、step ablation、source/Step6/inference/A5-D1 diagnostics 均 fail fast。

## U0/U1唯一差异

- U0：norm_back(feats) → A4 ASAN → norm_forward → SNorm memory。
- U1：feats → SNorm memory。
- U1不实例化ASAN，因此不需要也不加载SNORM_ASAN_CHECKPOINT。
- A5-0 checkpoint仍通过--resume加载，提供正式ResNet101、rpn_norm、box_head_norm、AHDR/SNorm参数。
- SNorm kernels、EMA、AHDR render_net、Step1-6、Step6 source、res_w、structure guidance、backbone、RPN/ROI、postprocess和VOC evaluator均未改。
- base preprocessing仍输出nominal [-1,1]；U1不会插入额外[-1,1]↔[0,1]变换。原有SNorm在后续正式位置执行自身norm_back/norm_forward。

## 锁定参数

    SNORM_EXPERIMENT=ASAN_A0
    SNORM_INPUT_NORMALIZER=identity
    SNORM_STEPS=6
    SNORM_RES_W=0.6
    SNORM_STEP6_SRC=5
    SNORM_EMA=0.85
    SNORM_ABLATION=full

必须关闭SNORM_ADAPTIVE_STEPS_V1/V2、SNORM_INFERENCE_STEP_ABLATION、SNORM_SOURCE_D1_CALIBRATION_AUDIT、SNORM_ASAN_SOURCE_STEP_AUDIT、SNORM_STEP6_UTILITY_AUDIT、SNORM_STEP6_ORACLE_AUDIT、SNORM_STEP6_SIGNAL_AUDIT、SNORM_INFERENCE_AUDIT、SNORM_A5_STAGE_RECALL_DIAGNOSTIC、SNORM_RAW_FRCNN_EVAL。

## 公共变量

以下命令在仓库根目录运行。CONFIG和A5_CKPT必须保持不变：

    CONFIG=configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml
    A5_CKPT=./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth
    A4_ASAN=./debug/city_2_foggy/ASAN_A4_AHDRResidual_sourceonly_ddp3/asan_epoch_01.pth

建议先在干净shell显式执行：

    unset SNORM_ASAN_CHECKPOINT SNORM_ADAPTIVE_STEPS_V1 SNORM_ADAPTIVE_STEPS_V2
    unset SNORM_SOURCE_D1_CALIBRATION_AUDIT SNORM_ASAN_SOURCE_STEP_AUDIT
    unset SNORM_STEP6_UTILITY_AUDIT SNORM_STEP6_ORACLE_AUDIT SNORM_STEP6_SIGNAL_AUDIT
    unset SNORM_INFERENCE_AUDIT SNORM_A5_STAGE_RECALL_DIAGNOSTIC
    unset SNORM_RAW_FRCNN_EVAL SNORM_DETECTOR_ONLY_ABLATION
    export SNORM_INFERENCE_STEP_ABLATION=0
    export SNORM_EXPERIMENT=ASAN_A0
    export SNORM_INPUT_NORMALIZER=identity
    export SNORM_STEPS=6 SNORM_RES_W=0.6 SNORM_STEP6_SRC=5 SNORM_EMA=0.85
    export SNORM_ABLATION=full

## Smoke test

当前代码没有经审计的Fog 10-image partial evaluator。不要伪造MAX_IMAGES或为smoke新增复杂逻辑。建议先用独立GPU启动下述Fog命令并观察启动审计；若必须严格10图，应先由人工确认服务器已有的未跟踪partial-eval YAML/机制。

启动应打印：

    [U1 AUDIT] input_normalizer=identity
    [U1 AUDIT] ASAN=NOT_INSTANTIATED/NOT_LOADED
    [U1 AUDIT] AHDR steps=6 res_w=0.6 step6_src=5 ema=0.85
    [U1 AUDIT] work_dir=.../debug/city_2_foggy/U1_AHDR_ONLY

没有可靠10-image开关时，Fog full命令也是唯一安全的forward smoke；Codex未执行它。

## U1 Fog full

    CUDA_VISIBLE_DEVICES=1 python train_single_c2f_bn_color_0112_render_ahdr.py \
      --config-file "$CONFIG" --resume "$A5_CKPT" --test-only \
      DATASETS.TESTS "['bdd_daytime_fog_test']"

## U1 Night full

    CUDA_VISIBLE_DEVICES=1 python train_single_c2f_bn_color_0112_render_ahdr.py \
      --config-file "$CONFIG" --resume "$A5_CKPT" --test-only \
      DATASETS.TESTS "['bdd_night_sun_test']"

## U0 reference

在新的干净shell设置：

    export SNORM_EXPERIMENT=ASAN_A0
    export SNORM_INPUT_NORMALIZER=asan
    export SNORM_ASAN_CHECKPOINT="$A4_ASAN"
    export SNORM_STEPS=6 SNORM_RES_W=0.6 SNORM_STEP6_SRC=5 SNORM_EMA=0.85
    export SNORM_ABLATION=full

Fog reference：

    CUDA_VISIBLE_DEVICES=1 python train_single_c2f_bn_color_0112_render_ahdr.py \
      --config-file "$CONFIG" --resume "$A5_CKPT" --test-only \
      DATASETS.TESTS "['bdd_daytime_fog_test']" \
      WORK_DIR ./debug/city_2_foggy/U0_REFERENCE

Night仅把DATASETS.TESTS替换为['bdd_night_sun_test']。U0命令会按现有ASAN_A0 work-dir suffix写到U0_REFERENCE/ASAN_A0；U1固定写入debug/city_2_foggy/U1_AHDR_ONLY，两个dataset由evaluator自身dataset目录隔离。

## 结果检查

- ASAN forward=0的静态/启动证据：ASAN没有实例化；外部loader条件只在input_normalizer=asan时成立；启动打印NOT_INSTANTIATED/NOT_LOADED。
- 不新增每图counter，避免影响forward。若需动态计数，应另做一次性诊断任务。
- 从现有VOC evaluator日志记录per-class AP/RECALL、mAP、mREC。
- 最终表：U0=(0.4363,0.4542,0.8905)，U1填Fog/Night及sum；Delta按U1-U0分别计算，不根据sum自动改代码。

## Golden保护

本实现不移动tag，不修改929c5f，不写checkpoint，不加载或覆盖A4 ASAN，不修改A5 checkpoint。U1唯一写入目录为debug/city_2_foggy/U1_AHDR_ONLY。