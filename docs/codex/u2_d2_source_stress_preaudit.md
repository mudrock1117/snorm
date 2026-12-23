# U2-D2 PRE-AUDIT — Source-only Controlled Adverse Stress Static Audit

## 1. Current evidence

本审计基于分支 `feature/cdfkd_accuracy_optimization`、基线 commit `4b5f046155bc037922d2249766bf274e12163bda`，仅做静态代码审计。

已固定事实：

- U1 inference 可移除 ASAN：`Input -> AHDR -> A5-0 detector`。
- U1：Fog mAP 0.4362，Night mAP 0.4544，sum 0.8906。
- A5-0：Fog 0.4363，Night 0.4542，sum 0.8905。
- U2-D1 使用 `bdd_daytime_clear_train` 前 1000 images：13570 GT，其中 small 11311、non-small 2259。
- small 定义：`GT area / effective resized image area <= 0.01`。
- P0 是 identity normalizer 后、AHDR 前 representation；P1–P6 是正式 residual-mixed Step1–6，P6 是正式最终输出。
- small P0：RPN300@50 0.791530，RPN300@75 0.487667，BestIoU 0.672235。
- small P6：RPN300@50 0.791354，RPN300@75 0.486606，BestIoU 0.671634。
- P6-P0：RPN300@50 -0.000177，BestIoU -0.000601。
- 因此，1000-image clear-source evidence 不支持 AHDR 造成了有意义的小目标 proposal degradation。
- A5-D1 Fog：small RPN300@50 约 0.68103，non-small 约 0.98583。

后续问题应表述为“小目标 proposal representation 对 adverse domain shift 的鲁棒性不足”，而不是“修复 AHDR 已破坏的小目标”。

## 2. Exact C1 call chain

真实入口与调用链：

1. `train_single_c2f_bn_color_0112_render_ahdr.py::train_one_epoch`
2. 仅当 `SNORM_EXPERIMENT == C1`：
   `SourceAdaptiveDiversification(det_cfg.C1_SOURCE_DIVERSIFICATION)(images, img_metas, s_targets)`
3. C1 使用增强后的 `images` 调用 `model_det(..., mode_training=0)`。
4. `detection/modeling/faster_rcnn.py` 的 `mode_training == 0` 调用
   `teacher(..., mode=5)`。
5. `detection/modeling/ModuleSet.py` 的 `mode == 5`：
   `prev_norm -> dist_prog/SNorm-AHDR -> back_norm_w_snorm/ResNet101 -> rpn_norm -> box_head_norm`。

完整位置：

`DataLoader resize/normalize -> detector-domain images -> C1 [0,1] appearance operations -> detector-domain images -> prev_norm -> input normalizer -> formal SNorm/AHDR -> ResNet101 -> rpn_norm -> box_head_norm`

C1 在 resize 和基础 DataLoader normalize 之后、SNorm/AHDR 之前。它不改变 boxes、resize 或 H/W。

## 3. Input/output domains and channel convention

`SourceAdaptiveDiversification.__call__` 硬编码当前配置的转换：

- 输入假定为 `[-1,1]` detector domain。
- 转 image domain：`x = clamp(images * 0.5 + 0.5, 0, 1)`。
- 所有 appearance operations 在 `[0,1]` 执行。
- 返回：`(x - 0.5) / 0.5`，恢复 `[-1,1]`。

这仅与当前 mean/std 均为 0.5 的 pipeline 严格一致；不是任意 normalization 的通用转换。

transform 的 `normalize.norm_f` 只有当 `to_bgr=True` 才交换通道。当前 YAML 给出的 mean/std/to_01 已确认，但本轮未取得目标 YAML 文件本身来静态确认 `to_bgr` 与 dataset loader 的原始读取顺序，因此 C1 输入究竟是 RGB 还是 BGR 标记为 **TO_VERIFY**。不过当前 saturation 使用通道均值 `mean(channel)`，对 RGB/BGR 排列置换对称，不依赖特定颜色权重。

## 4. Selection/composition semantics

`C1_SOURCE_DIVERSIFICATION.ENABLED=False` 时 helper 立即返回，不增强。

启用后：

- 以 `APPLY_PROB` 决定整张 batch 是否增强。
- `COMPOSITION.ENABLED=False` 时，不使用 MAX/PROB 配置，而是将所有已启用组中的操作全部加入：
  brightness、contrast、gamma、saturation、blur、noise、attenuation、detail、local。
- `COMPOSITION.ENABLED=True` 时，每组先按 group probability 采样，再在组内 `random.sample` 最多指定数量，最后受 `MAX_AUGS_PER_IMAGE` 限制。
- Python `random` 控制操作、标量强度与组合；Torch RNG 控制 noise 和 local coarse map。
- 采样的标量通常在整个 batch 共享；noise 是逐像素/逐通道，local coarse map 是逐 image。

因此现有默认调用不是 controlled single-stress 接口。

## 5. Perturbation implementation audit

### 5.1 Blur

实现：`_blur(x, sigma)`，可分离 Gaussian convolution。

- `radius = max(1, ceil(2*sigma))`
- kernel size = `2*radius+1`
- `g(t)=exp(-t^2/(2 sigma^2)) / sum(g)`
- 先水平、后垂直 depthwise convolution；各 channel 使用相同 kernel、独立卷积。
- padding 是 `conv2d` 的 zero padding，不是 reflect padding。
- H/W 不变。
- sigma 从 `BLUR_SIGMA` uniform 采样，再取
  `min(sample, BLUR_SIGMA_MAX)`。
- `sigma <= 1e-6` 时 identity。
- 最终公式：
  `x' = x + protection * (GaussianBlur(x,sigma) - x)`。
- 最终统一 clamp 到 [0,1]；blur 分支本身不单独 clamp。

它直接衰减局部高频与边缘，最可能对小目标有限像素几何和 RPN localization 产生选择性压力；zero-padding 还可能产生边界效应。

### 5.2 Attenuation

真实公式不是 `a*x`。先计算每图、每通道 spatial mean：

`A = mean_hw(x)`

然后：

`x' = x + protection * a * (A - x)`

其中 `a ~ Uniform(0,0.22)`。它将像素拉向该图该通道的全局均值，减少空间 contrast；标量 a 在 batch 内共享。它不改变 geometry，近似低对比/低能见度，但不是物理 haze transmission + independent airlight 模型。

### 5.3 Noise

`n ~ Normal(0, std^2)`，`std ~ Uniform(0,0.035)`：

`x' = x + protection * n`

noise 由 `torch.randn_like` 生成，逐 image、逐 pixel、逐 channel 独立；std 标量在 batch 内共享。最终 clamp [0,1]。它可能同时扰动 objectness 与 localization，但高强度时更接近非真实 sensor/high-frequency noise，而非 Fog/Night appearance。

### 5.4 Brightness

`b ~ Uniform(0.72,1.18)`：

`x' = clamp(b*x,0,1)`

全局标量、batch 共享。若 `b<1`，source-adaptive 会将其向 1 收缩。它不改变 geometry，但高强度暗化/饱和可能让小目标视觉消失。

### 5.5 Contrast

对每图、每通道 spatial mean `mu_c = mean_hw(x_c)`：

`x'_c = clamp((x_c-mu_c)*c + mu_c,0,1)`

`c ~ Uniform(0.72,1.18)`，batch 共享。不是围绕整图单一均值，也不是 luminance mean。若 `c<1`，source-adaptive 会向 1 收缩。

### 5.6 Gamma

输入已在 [0,1]，先 `clamp_min(1e-6)`：

`x' = clamp(x^gamma,0,1)`

`gamma ~ Uniform(0.78,1.28)`，batch 共享。gamma > 1 会暗化，且 source-adaptive 向 1 收缩；gamma < 1 不经过该 safety 缩放。随后返回 detector domain。

### 5.7 Saturation

`gray = mean_channel(x)`

`x' = clamp(gray + s*(x-gray),0,1)`

`s ~ Uniform(0.75,1.20)`。这是等权通道均值，不是标准 RGB luminance；对 RGB/BGR 通道排列对称。saturation 不受 source-adaptive 缩放。

### 5.8 DETAIL

这是 unsharp/detail scaling：

`low = GaussianBlur(x, sigma=1.0)`

`detailed = low + K*(x-low)`

`x' = x + protection*(detailed-x)`

- K < 1：抑制高频，向 low-pass 靠拢。
- K = 1：identity。
- K > 1：增强高频/锐化，可能产生 halo、false edge 或放大噪声。
- K < 1 时使用 gradient safety 向 1 收缩；K > 1 不缩放。

DETAIL suppression 很适合测试小目标 detail bottleneck；K>1 不适合作为首轮 adverse stress。

### 5.9 LOCAL

1. 每图生成 `3x5`、[0,1] uniform coarse map。
2. bilinear 插值到 padded H/W，`align_corners=False`。
3. 使用 Gaussian `sigma=5.0` 平滑并 clamp。
4. `s ~ Uniform(0.08,0.22)`。
5. 空间因子：
   `q(p)=1+s*(local(p)-0.5)`。
6. 先局部 brightness：
   `v=clamp(x*q,0,1)`。
7. 再用同一 q 做空间变化的 unsharp/detail scaling：
   `low=Blur(v, DETAIL.SIGMA)`
   `v'=clamp(low + q*(v-low),0,1)`
8. 最后：
   `x'=x+protection*(v'-x)`。

它是 smooth spatial photometric + detail modulation，不 warp、不改变 geometry。固定 strength 仍不等于固定 stress field；必须固定 Torch seed/样本顺序，或下一阶段显式传入 deterministic map。

## 6. SOURCE_ADAPTIVE behavior

统计量在当前实现中是整个传入 batch 的单一 scalar，不是逐图独立 scalar：

- `lum = mean_channel(x)`
- `mean = mean(lum)`
- `contrast = std(lum)`
- `gradient = mean(abs(horizontal difference(lum))) + mean(abs(vertical difference(lum)))`

安全系数：

- `dark_safety = clamp(mean / 0.35, 0.25, 1.0)`
- `contrast_safety = clamp(contrast / 0.18, 0.25, 1.0)`
- `detail_safety = clamp(gradient / 0.08, 0.25, 1.0)`

映射：

- brightness < 1：
  `b_eff = 1-(1-b)*dark_safety`
- contrast < 1：
  `c_eff = 1-(1-c)*contrast_safety`
- gamma > 1：
  `g_eff = 1+(g-1)*dark_safety`
- detail K < 1：
  `K_eff = 1-(1-K)*detail_safety`

它不映射到 blur、noise、attenuation、saturation 或 local。所有 safety 均 clamp [0.25,1]。

含义是：已经较暗、低对比或低梯度的 source batch 会获得较弱的进一步暗化/对比降低/detail suppression；较亮、高对比、高梯度 clear source 可获得完整采样强度。controlled fixed-strength diagnostic 应关闭 SOURCE_ADAPTIVE，否则“固定参数”会被图像内容重新映射。

## 7. OBJECT_PROTECTION behavior

### Mask

- 使用 resized GT boxes。
- 先 clip 至 valid image width/height。
- 以 box center 为中心，将 half-width/half-height 乘 `BOX_EXPAND_RATIO=1.1`。
- floor 起点、ceil 终点，clip 到 padded tensor H/W，至少 1 pixel。
- object mask 中 box 区域赋 1。
- 若原 clip 后 box area / valid image area **严格小于** 0.02，则 small mask 同一区域赋 1。
- overlapping boxes 仍为 1，不累加。
- object/small mask 分别经过 9x9、stride1、padding4 average pooling 并 clamp [0,1]，形成软边界。

注意：这里 small 阈值是 `<0.02`，与 U2-D1 的 `<=0.01` 不同。

### Protection formula

`p = clamp(1 - 0.35*object_mask - 0.25*small_mask, 0.15, 1.0)`

每种 degradation/detail/local 都通过：

`x' = x + p*(candidate-x)`

普通 object 核心约获得 0.65 倍 perturbation；被 C1 定义为 small 的 object 核心约获得 0.40 倍。保护是减弱 perturbation，不增强目标。GT boxes 不被修改。

因此默认 OBJECT_PROTECTION 会主动减弱 small-object stress，可能掩盖 U2-D2 希望观察的 failure。建议 controlled diagnostic 至少比较：

- unprotected：OBJECT_PROTECTION off，用于测量 stress 本身；
- protected：沿用当前保护，用于判断 C1 protection 是否消除了选择性 small drop。

不得只跑 protected 后得出“stress 无效”。

## 8. Label and geometry preservation

所有九种操作只改变像素 appearance，不执行 crop、resize、flip、warp，不修改 boxes，不改变 H/W；从代码操作类型看均 geometry-preserving。

但“geometry-preserving”不等于强度任意时 semantic-preserving：

- blur、detail suppression、attenuation、contrast reduction：高强度可抹除 tiny-object visual evidence；
- noise：高强度可淹没局部纹理；
- brightness/gamma：高强度可产生过暗或饱和区域；
- saturation：极端值可能移除类别相关颜色线索；
- detail K>1：可产生 halo/false edges；
- local：高强度 spatial modulation 可局部掩盖目标。

因此下一阶段只能称为 label-coordinate-preserving appearance stress，并需使用预先固定、温和到中等强度。

## 9. Deterministic controllability

现有 helper 可通过固定 Python/Torch seed、`APPLY_PROB=1`、固定 range endpoints 实现可重复采样，但没有正式的 “operation=name, strength=value” API。

在不改 helper 的情况下：

- blur/attenuation/noise：可将对应 range 设为 `(v,v)`，其余 degradation range 设为 identity `(0,0)`；photometric 设为 1，detail K=1，local 仍需关闭。
- brightness/contrast/gamma/saturation：可将目标 range 设为 `(v,v)`，其他 photometric 设为 `(1,1)`，degradation 设为 0，detail K=1，local 关闭。
- detail：K 设 `(v,v)`，其他操作中和。
- local：strength 可固定，但 spatial random map 仍需固定 seed；若要求跨实现完全固定的 map，需要小扩展。
- SOURCE_ADAPTIVE 必须关闭才能保证 effective strength 等于配置值。
- OBJECT_PROTECTION 是否开启必须作为显式 protocol 变量。

结论：标量单项 stress 可用配置中和方式勉强实现，但不够清晰、容易误配置。下一阶段推荐最小扩展：

`controlled_operation` + `controlled_strength` + optional `controlled_seed`

最小修改点仅应位于 `SourceAdaptiveDiversification._select_augmentations/__call__` 或新增只读 diagnostic wrapper；复用原数学 helper，不改正式 C1 默认行为。LOCAL deterministic field 需要额外固定 seed/显式 map 授权。状态标记为 **MINIMAL_EXTENSION_REQUIRED**。

## 10. Current C1 versus proposed U2-D2 path

当前 C1：

`resized/normalized source [-1,1] -> C1 [0,1] operations -> [-1,1] -> legacy input normalizer/SNorm-AHDR -> ResNet101 -> RPN/ROI`

是否经过 ASAN 取决于 `SNORM_INPUT_NORMALIZER`；历史 C1 默认路径不是 U2-D2 所需的 identity-only 明确协议。

建议 U2-D2：

`clear source [-1,1] -> controlled stress in [0,1] -> [-1,1] -> identity input normalizer -> formal SNorm/AHDR Step1–6 -> frozen ResNet101 -> frozen rpn_norm`

现有 appearance 数学可安全复用，但不应以 `SNORM_EXPERIMENT=C1` 进入训练分支；应使用独立 test-only/source-only diagnostic authorization，并明确禁止 ASAN checkpoint/normalizer。

## 11. Legacy contamination risks

未来 U2-D2 必须 fail-fast 或显式关闭：

- `SNORM_EXPERIMENT` 非诊断授权值，尤其 C1/C2/C3/C3V2/CDFKD/AdvSP/A5 training；
- `SNORM_INPUT_NORMALIZER != identity` 与任何 `SNORM_ASAN_CHECKPOINT`；
- APR V1/V2、fixed-step ablation、inference audit；
- source D1 calibration、ASAN source step/alpha audits；
- Step6 utility/oracle/signal audits；
- raw Faster R-CNN、detector-only ablation、U2-D1；
- C1_SOURCE_DIVERSIFICATION 正式训练开关；
- SELECTIVE_AHDR、B2_OBJECT_AWARE；
- C2_STRUCTURE_GUIDANCE、C3_DETECTION_BENEFIT、C3V2_DETECTION_SEMANTIC_BENEFIT；
- CDFKD adapters/presets、AdvSP preset；
- A1/A2 feature/object-aware losses、A3/A4 guidance；
- A5-1 weighting/refinement training；
- target loader、Fog/Night dataset construction；
- 非单进程 diagnostic。

同时固定 anchor、NMS、RPN top-K、resize、checkpoint 与 formal AHDR 参数。

## 12. Perturbation ranking

### Tier 1 — U2-D2 首选

1. **Gaussian blur**：直接移除 tiny-object edge/geometry evidence，最可能产生 small-selective RPN drop；强度可精确固定。
2. **DETAIL suppression (K<1)**：直接控制高频保留率，数学清晰，适合定位小目标 detail bottleneck。
3. **Attenuation toward per-channel mean**：模拟低对比/低能见度，appearance 相关且无 geometry change。
4. **Contrast reduction**：围绕每图每通道均值压缩 contrast，控制简单，可与 attenuation 区分。

### Tier 2 — Secondary diagnostic

- Gaussian noise：可能揭示 objectness/ranking instability，但真实性较弱。
- Gamma > 1 与 brightness < 1：适合低光敏感性控制，但更可能同时影响 non-small。
- LOCAL：可测试空间不均匀 visibility，但包含随机 field 和 brightness/detail 双重作用，解释不如 Tier 1 单纯。
- Saturation reduction：geometry-safe，但与 Fog/small localization 的直接相关性较弱。

### Tier 3 — 当前不建议

- DETAIL K>1 sharpening：可能引入 halo/false edges，不能作为干净 adverse stress。
- 同时随机组合多种操作：无法归因。
- 未关闭 SOURCE_ADAPTIVE 的“固定强度”：effective strength 实际不固定。
- 只使用 OBJECT_PROTECTION-on 的 stress：可能系统性掩盖 small-object drop。
- 高强度 saturation/brightening/gamma<1：与当前 Fog/low-visibility问题关联较弱且可能饱和。

## 13. Recommended U2-D2 protocol

### Fixed protocol

- dataset：`bdd_daytime_clear_train`
- checkpoint：`./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth`
- identity input normalizer，ASAN absent
- formal AHDR：steps=6、res_w=0.6、step6_src=5、ema=0.85
- C2 structure guidance disabled
- frozen ResNet101 + `rpn_norm`
- ROI 不需要
- no optimizer/backward
- small：area/effective resized image area <= 0.01
- 同一 clear sample 与 GT 对所有 stress；单次 stress 后执行正式 AHDR
- CLEAR 是每个 stress 的同样本 paired reference

### Pre-registered Tier 1 strengths

仅使用当前已有范围，SOURCE_ADAPTIVE off：

- BLUR sigma：0.40 / 0.70 / 1.00
- DETAIL K：0.90 / 0.78 / 0.65
- ATTENUATION：0.07 / 0.14 / 0.22
- CONTRAST：0.90 / 0.81 / 0.72

Secondary：

- NOISE std：0.010 / 0.020 / 0.035
- GAMMA：1.08 / 1.18 / 1.28
- BRIGHTNESS：0.90 / 0.80 / 0.72
- SATURATION：0.90 / 0.82 / 0.75
- LOCAL strength：0.08 / 0.15 / 0.22，固定 seed；结果必须标注其 field 仍是随机生成。

首轮建议 OBJECT_PROTECTION off；Tier 1 top candidates 再做 protection on/off paired confirmation。

### Metrics

small 与 non-small 分别输出：

- RPN@100/300/1000 IoU50/75
- best IoU mean/median/P25/P50/P75
- IoU bins
- 相对 CLEAR 的 DeltaSmall50/75/BestIoU
- 相对 CLEAR 的 DeltaNonSmall50/75/BestIoU

诊断排序建议使用带方向的：

`selective_small_drop = max(0,-DeltaSmall50) - max(0,-DeltaNonSmall50)`

相较 `abs(delta)`，它不会奖励 recall 提升或方向相反的变化。另加 non-small guard，例如只有 `DeltaNonSmall50 >= -0.01` 才进入“small-selective”候选。该 quantity 只用于 clear-source diagnostic 排序，不是 target tuning objective。

## 14. Sample scale

建议：

1. 所有预注册候选先用确定性前 1000 images screening；U2-D1 表明其中已有 11311 small GT，足以筛除明显无效/非选择性 stress。
2. 只将 Tier 1 top candidates 扩展到 3000 images 做稳定性确认。
3. 若 1000 与 3000 排名和差值稳定，不必默认跑完整 19318。
4. 只有候选差异接近、置信不足或要形成最终 source-side报告时，才对少量固定候选跑 full source。
5. 全程不得查看 Fog/Night 来选择 operation 或强度。Fog/Night 仅能在候选、强度和 protocol 完全冻结后做一次最终 evaluation。

## 15. Parameters safe to expose

Diagnostic-only、预注册并记录：

- operation
- fixed strength
- max images
- seed
- OBJECT_PROTECTION on/off
- output directory

必须固定：

- dataset/checkpoint/resize/normalization
- small threshold 0.01
- AHDR steps/res_w/step6_src/ema
- anchor/NMS/top-K/RPN
- detector weights
- SOURCE_ADAPTIVE off
- single process and sample order
- CLEAR paired reference
- no target/Fog/Night

## 16. TO_VERIFY items

- 目标 YAML 在当前分支的实际路径与 `to_bgr` 值；本轮给出的路径在 GitHub contents API 中不存在。
- dataset loader 在进入 transform 前使用 PIL/RGB 还是 cv2/BGR。saturation 对顺序对称，但任何未来带加权 luminance 的扩展必须先确认。
- 下一阶段实现前确认 diagnostic loader batch size 固定为 1；当前 SOURCE_ADAPTIVE 是 batch-level scalar，batch size 改变会改变 effective strength。
- zero-padding blur 的边界影响是否需在报告中单独统计；不得静默替换 padding，因为那会改变现有数学。

## 17. Final recommendation

下一阶段不要开启正式 C1 训练，也不要新增网络或 loss。实现一个独立、test-only、source-only controlled-stress wrapper，复用现有 `_blur` 与像素公式，强制单 operation、固定 strength、identity normalizer、固定 A5-0 checkpoint和冻结 RPN。首轮用 1000 images 对 blur、detail suppression、attenuation、contrast 做 CLEAR-paired screening；使用带方向的 selective-small-drop 与 non-small guard 排序，再对少数候选扩展到 3000/full source。

P1–P6 candidate 与 recurrent effect 的解释边界继续保留；任何 future Fog/Night 结果都不能反向用于选择 source stress。
