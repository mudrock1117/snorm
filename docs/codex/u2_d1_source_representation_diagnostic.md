# U2-D1 Source-side AHDR Stepwise Small-object Representation Diagnostic

## 目的

该诊断在不访问 Fog/Night 的前提下，对固定 A5-0 detector checkpoint 的 identity-normalized source 图像进行一次正式 AHDR Step1–6 前向，比较 P0（AHDR 前）与 P1–P6（各步 residual-mixed 输出）的小目标表示和 RPN proposal 质量。它只提供证据，不训练、不选 checkpoint、不调整超参数。

## 协议与保护

- 数据集固定为 `bdd_daytime_clear_train`，test transforms，单进程、batch size 1、确定性顺序。
- checkpoint 固定为 `./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth`。
- `SNORM_EXPERIMENT=ASAN_A0`、`SNORM_INPUT_NORMALIZER=identity`。
- 正式 AHDR 参数固定为 Steps=6、RES_W=0.6、STEP6_SRC=5、EMA=0.85、ABLATION=full。
- 全模型 `eval()` 且参数 `requires_grad=False`；无 optimizer、backward 或参数更新。
- 与 APR、fixed-step ablation、source calibration、Step6 audits、raw/detector-only 模式互斥。
- 只构造 source loader；任何非 `bdd_daytime_clear_train` loader 立即失败。

## 表示定义

- P0：identity-normalized 输入经 `norm_back` 后的 pre-AHDR base，再经同一 `norm_forward` 返回 detector 数值域。
- P1–P5：对应 AHDR step 的 render 输出与 base 按正式 RES_W residual mix 后的结果。
- P6：正式 Step6 original-reference correction、residual mix 与 structure guidance 完成后的结果。

P0–P6 来自同一次 SNorm/AHDR forward，不重复执行 AHDR。

## 检测与特征路径

每个 Pi 按顺序执行同一冻结路径：

`backbone_0 -> backbone_1 -> backbone_2 -> backbone_3 -> rpn_norm`

P6 额外复用一次现有 `box_head_norm` 以维持上层 evaluation 返回协议；诊断统计不使用 ROI 结果。P0 的 layer1/2/3 特征作为 GPU 参考，P1–P6 每次只保留当前特征并在统计后释放。

## 小目标与指标

小目标定义严格复用 A5-D1：

`box_area / (img_shape_width * img_shape_height) <= 0.01`

使用 resized GT boxes、`img_meta['img_shape']` 和项目已有连续坐标 IoU 计算：

- small / non-small 的 RPN recall：top100、top300、top1000，IoU 0.50 / 0.75；
- best proposal IoU：mean、median、p25/p50/p75 与四个区间；
- layer1/2/3 GT 区域表示相对 P0 的 cosine、normalized L1、norm ratio、平均 cell count；
- feature box 映射使用 floor/ceil 并 clamp，每个 GT 区域每层至少一个 cell。

RPN 返回的 post-NMS proposal 不携带其对应 dense-anchor logit 索引，因此 objectness 标记为 `NOT_AVAILABLE_WITHOUT_INTRUSIVE_CHANGE`，不复制 decode/filter/NMS 逻辑。

## 输出

默认目录：

`./debug/city_2_foggy/U2_D1_SourceRepresentation`

文件：

- `u2_d1_source_representation.json`：完整协议、计数、P0–P6 分组指标、P6-P0 差值与证据摘要；
- `u2_d1_source_representation.txt`：small/non-small 紧凑轨迹表和 P6-P0 摘要。

`SNORM_U2_D1_MAX_IMAGES=0` 表示完整 source；正整数表示仅取确定性顺序的前 N 张作调试。

## 启动命令

Smoke（确定性前 20 张）：

```bash
CUDA_VISIBLE_DEVICES=1 \
SNORM_EXPERIMENT=ASAN_A0 \
SNORM_INPUT_NORMALIZER=identity \
SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC=1 \
SNORM_U2_D1_MAX_IMAGES=20 \
python train_single_c2f_bn_color_0112_render_ahdr.py \
  --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml \
  --test-only \
  --resume ./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth
```

完整 clear-source：

```bash
CUDA_VISIBLE_DEVICES=1 \
SNORM_EXPERIMENT=ASAN_A0 \
SNORM_INPUT_NORMALIZER=identity \
SNORM_U2_D1_SOURCE_REP_DIAGNOSTIC=1 \
SNORM_U2_D1_MAX_IMAGES=0 \
python train_single_c2f_bn_color_0112_render_ahdr.py \
  --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml \
  --test-only \
  --resume ./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth
```

可用 `SNORM_U2_D1_OUTPUT_DIR` 覆盖独立输出目录。

## 解释边界

P1–P6 同时更换 mem candidate 并推进 recurrent AHDR，因此 stepwise 变化只能描述为 combined candidate + recurrent effect，不能把某一步下降单独归因于递归次数。自动摘要仅按 P6-P0 small RPN@300 IoU50 差值报告证据强弱，并始终保留 P0–P6 完整轨迹，不宣称因果。

该模式默认关闭；关闭时不捕获 P0–P6，不增加正常 forward 的计算或显存占用。
