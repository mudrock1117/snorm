# U2-D2 Source-only Controlled Adverse Stress Diagnostic

## Motivation and inherited evidence

U2-D1 在 `bdd_daytime_clear_train` 的确定性前 1000 张上得到 13570 GT，其中 small 11311、non-small 2259。small 定义为：

`box_area / effective_resized_image_area <= 0.01`

CLEAR/AHDR 前后 small proposal 基本不变：

- P0 RPN300@50 0.791530、RPN300@75 0.487667、BestIoU 0.672235
- P6 RPN300@50 0.791354、RPN300@75 0.486606、BestIoU 0.671634

因此 U2-D2 不以“修复 AHDR 对 clear small objects 的破坏”为目标。它只回答：哪种已有、可控、geometry-preserving 的 source appearance stress 最容易暴露固定 detector 的 small-object robustness weakness，同时尽量保持 non-small proposal behavior。

## Source-only constraints

- dataset 固定为 `bdd_daytime_clear_train`
- checkpoint 固定为 `./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth`
- `SNORM_EXPERIMENT=ASAN_A0`
- `SNORM_INPUT_NORMALIZER=identity`
- ASAN checkpoint 禁止设置，ASAN 不加载
- single process、test-style source loader、`distributed=False`、`num_workers=0`
- model eval、全部参数 frozen、`torch.no_grad()`
- no optimizer/backward/training
- target/Fog/Night loader 不构造
- GT 只用于 stress 完成后的 proposal measurement；stress primitive 不接收 GT
- OBJECT_PROTECTION 与 SOURCE_ADAPTIVE 完全不参与
- C1 正式 experiment、random composition 和 APPLY_PROB 不参与

## Diagnostic switches

- `SNORM_U2_D2_SOURCE_STRESS_DIAGNOSTIC=1`
- `SNORM_U2_D2_MAX_IMAGES=0`：完整 source；正整数表示确定性前 N 张
- `SNORM_U2_D2_OUTPUT_DIR`：可选独立输出目录

开关关闭时不构造 source diagnostic loader、不施加 stress、不增加 forward，不改变 U1、U2-D1、C1、训练或正式 evaluation。

## Thirteen fixed conditions

所有非 CLEAR 操作先将当前 detector-domain tensor 从 `[-1,1]` 映射到 `[0,1]`，应用单一 primitive，再返回 `[-1,1]`。padding 区域通过 `img_meta['img_shape']` mask 恢复原输入。CLEAR 直接返回原 tensor，以保持与 U2-D1 P6 的严格可比性。

1. `CLEAR`
2. `BLUR_0.40`
3. `BLUR_0.70`
4. `BLUR_1.00`
5. `DETAIL_0.90`
6. `DETAIL_0.78`
7. `DETAIL_0.65`
8. `ATTEN_0.07`
9. `ATTEN_0.14`
10. `ATTEN_0.22`
11. `CONTRAST_0.90`
12. `CONTRAST_0.81`
13. `CONTRAST_0.72`

### Exact formulas

Blur 复用 C1 的 separable depthwise Gaussian：

- `radius=max(1,ceil(2*sigma))`
- kernel size `2*radius+1`
- zero padding，H/W 不变

Detail suppression：

`low=GaussianBlur(x,1.0)`

`x'=low+K*(x-low)`，且只允许 `0<K<1`。

Attenuation：

`A=mean_hw(x)`，每图、每通道；

`x'=x+a*(A-x)`。

Contrast：

`mu=mean_hw(x)`，每图、每通道；

`x'=clamp((x-mu)*c+mu,0,1)`。

没有 random sampling、组合、GT mask、source-adaptive strength 或 object protection。

## Execution path

每张 clear source image 只加载一次，模型和 checkpoint 只构造/加载一次。13 个条件顺序执行：

`base input -> one controlled stress -> identity normalizer -> formal SNorm/AHDR Step1-6 -> P6 -> frozen ResNet101 -> frozen rpn_norm -> post-NMS proposals -> source GT metrics`

每个条件输入不同，因此分别执行一次正式 AHDR；不重复 P0–P5 diagnostic。当前条件统计完成后立即释放临时 P6、backbone feature 与 proposal tensor，不同时保留 13 套 feature。

核心指标不调用 `box_head_norm`。

## Detector protocol

固定使用现有 `rpn_norm`，不重写 anchor decode、objectness 或 NMS：

- anchor sizes：(64,128,256,512)
- stride：16
- aspect ratios：(0.5,1,2)
- pre-NMS test：6000
- post-NMS test：300
- NMS threshold：0.7

实际 proposal 不超过 300。RPN@1000 使用所有可用 post-NMS proposals，JSON 明确记录每个条件实际 proposal count，绝不伪造 1000 proposals。

## Metrics

small 与 non-small 分别统计：

- RPN@100/300/1000，IoU50/75
- 每个 GT 的 best proposal IoU
- best IoU mean、median、P25/P50/P75
- IoU bins：<0.30、[0.30,0.50)、[0.50,0.75)、>=0.75

所有 delta 定义为 `stress-CLEAR`，因此 degradation 为负：

- DeltaSmall RPN300@50/75、BestIoU
- DeltaNonSmall RPN300@50/75、BestIoU

Selectivity：

- `SmallDrop50=CLEAR_small-STRESS_small`
- `NonSmallDrop50=CLEAR_non_small-STRESS_non_small`
- `SelectiveDrop50=SmallDrop50-max(NonSmallDrop50,0)`

IoU75 同理。该 score 只用于 source-side diagnostic 排序，不能作为 target tuning objective，也不能替代 small/non-small geometry 与 severity 的共同检查。

## Severity sanity

JSON/TXT 显式记录预注册顺序：

- Blur：0.40 -> 0.70 -> 1.00
- Detail suppression：0.90 -> 0.78 -> 0.65
- Attenuation：0.07 -> 0.14 -> 0.22
- Contrast reduction：0.90 -> 0.81 -> 0.72

这些是实际执行参数的强度顺序。RPN drop 不要求严格单调；非单调只报告，不报错、不调参。

## CLEAR consistency check

当且仅当实际处理 1000 张时，CLEAR 与 U2-D1 同 subset reference 比较：

- small：RPN300@50 0.791354、RPN300@75 0.486606、BestIoU 0.671634
- non-small：RPN300@50 1.000000、RPN300@75 0.986720、BestIoU 0.904798
- GT：13570 / small 11311 / non-small 2259

tolerance 为 `1e-5`。输出 PASS/FAIL、count match 和每项真实 delta。若 FAIL，仍保存全部原始指标，但不生成 candidate ranking，禁止解释结果。非 1000-image 运行标记为 `NOT_APPLICABLE_REQUIRES_1000_IMAGES`。

## Output schema

默认目录：

`./debug/city_2_foggy/U2_D2_SourceStress/`

文件：

- `u2_d2_source_stress.json`
- `u2_d2_source_stress.txt`

JSON 包含 commit、checkpoint、dataset/counts、normalizer/ASAN/AHDR、detector frozen、完整 RPN config、13 条件定义、severity order、small/non-small metrics、proposal availability、CLEAR consistency、delta、selectivity 与 source-only ranking。

TXT 先输出 metadata，然后输出 small、non-small、selectivity、severity order 与 top source-side candidates 表。不会输出 Fog/Night ranking。

## Legacy isolation

启用时拒绝：

- ASAN checkpoint/normalizer
- APR V1/V2、fixed-step ablation、inference audit
- raw/detector-only、U2-D1
- source calibration、ASAN/Step6 audits
- C1/C2/C3/C3V2、Selective AHDR、B2
- CDFKD/AdvSP presets
- distributed diagnostic
- 任何非固定 A5-0 resume checkpoint

## Commands

Smoke，确定性前 20 张：

```bash
CUDA_VISIBLE_DEVICES=1 \
SNORM_EXPERIMENT=ASAN_A0 \
SNORM_INPUT_NORMALIZER=identity \
SNORM_U2_D2_SOURCE_STRESS_DIAGNOSTIC=1 \
SNORM_U2_D2_MAX_IMAGES=20 \
python train_single_c2f_bn_color_0112_render_ahdr.py \
  --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml \
  --test-only \
  --resume ./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth
```

正式 1000-image screening：

```bash
CUDA_VISIBLE_DEVICES=1 \
SNORM_EXPERIMENT=ASAN_A0 \
SNORM_INPUT_NORMALIZER=identity \
SNORM_U2_D2_SOURCE_STRESS_DIAGNOSTIC=1 \
SNORM_U2_D2_MAX_IMAGES=1000 \
python train_single_c2f_bn_color_0112_render_ahdr.py \
  --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml \
  --test-only \
  --resume ./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth
```

完整 source 将 MAX_IMAGES 改为 0，但首轮不建议默认执行。

## Interpretation boundary

U2-D2 是 diagnostic，不是新方法。参数在运行前固定，不能查看 Fog/Night 后调整。候选必须同时检查 small drop、non-small control、BestIoU、severity 和 CLEAR consistency。Fog/Night 只能在 source-side候选与强度完全冻结后进行一次最终 evaluation。
