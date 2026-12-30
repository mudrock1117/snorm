# U1 AHDR-only 全量错误分析

## 正式身份与停止条件

原工具强制 A5-0 加外部 A4 ASAN，旧缓存没有 U1 证据。当前入口限定
`docs/codex/u1_ahdr_only.md` 的 identity 六步协议。兼容标识 ASAN_A0
保持原值。复用 G2 的授权与数值后端、原 build_detectors、engine.evaluation
和正式 VOC 路径，复用 A0 的 teacher 严格加载与 checksum。评估时
`teacher.proj_norm.asan is None`，关闭 D4，拒绝额外实验开关。无需
ASAN 权重。只执行 eval/no_grad；不修改检测配置、模型、权重或阈值。

- A5-0 检测器与内置 AHDR 来自同一文件：`debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth`。
- 参考配置：`configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml`。服务器必须提供可信原版 YAML。
- 仓库基线 manifest 的二进制校验标记仍待确认。须先从已归档且可信的
  U1 运行记录独立核对这两个 SHA256，将下例另存为服务器私有 JSON。
  不要用待测文件临时自签。若不能确认则停在此处。不要加载未知来源的 pickle。
- Fog 注册为 `bdd_daytime_fog_test`，Daytime_Foggy/daytime_foggy/VOC2007，
  split=train；Night 为 `bdd_night_sun_test`，Night-Sunny，split=test。
  实际注册、完整 ID 列表摘要、数量及加载顺序写入 provenance。
  两者只做最终描述，不能用来筛选模型或选择模块参数。

```json
{
  "baseline": "U1_AHDR_ONLY",
  "settings": {
    "SNORM_EXPERIMENT": "ASAN_A0",
    "SNORM_INPUT_NORMALIZER": "identity",
    "SNORM_STEPS": "6",
    "SNORM_RES_W": "0.6",
    "SNORM_STEP6_SRC": "5",
    "SNORM_EMA": "0.85",
    "SNORM_ABLATION": "full",
    "SNORM_KERNEL_MODE": "default"
  },
  "checkpoint_sha256": "REPLACE_WITH_TRUSTED_A5_0_SHA256",
  "config_sha256": "REPLACE_WITH_TRUSTED_U1_YAML_SHA256"
}
```

## 服务器手动运行

在项目根目录、干净的提交版本和干净的 SNORM 环境执行。需要与历史 U1
一致的服务器数据集实现、项目 CUDA 扩展和同一配置。只暴露一张空闲卡。
目录不存在时自动建立，运行 ID 不得复用。

```bash
: "${CFG:?original U1 YAML}" "${MANIFEST:?trusted U1 JSON}"
RUN=u1_full_001
CUDA_VISIBLE_DEVICES=1 python -u evaluate_u3_a2_baseline_full.py \
  --run-id "$RUN" --manifest "$MANIFEST" --config-file "$CFG" \
  --checkpoint 'debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth' --confirm-full-eval
```

## 产物和指标

根目录 `debug/city_2_foggy/U3_AHDR_FogNight_ErrorAnalysis/<run-id>/`。每次运行独占目录，失败另选 ID。
检查 checkpoint_audit.json、evaluation.log、provenance.json、predictions/
和 analysis_complete.json。模型正式输出经 scale_factor 还原，标签按
label2cat 映射一次，直接使用正式 VOC 入口同一份后处理字典。每域重新
校验唯一 ID 全覆盖和 SHA256，离线 VOC 按原插入顺序重算并核对正式
mAP、mREC、七类 AP/Recall。IoU=0.50，连续积分。零起始 bus 不跳过；
VOC 的 AP 积分未改。原 VOC 会给右下角 +1，原诊断匹配使用连续 xyxy；
两者的离散匹配、difficult 策略和逐类召回口径分别记录。

- 每域 metrics/ 输出 full_metrics、per_class_errors、per_size_metrics、
  confusion_matrix、strata、per_image_counts CSV，per_image_errors 和
  error_summary JSON。每图及其 events 包含原图坐标与 GT/保留预测。
- 同类 TP 优先，随后异类 IoU≥0.5、同类 [0.1,0.5)，各阶段按置信度降序、
  最大 IoU、原始索引消歧。余下 GT 为纯漏检，余框与已消耗 GT 高重叠为
  重复框，否则背景。事件互斥。混淆和定位各给 FP、FN 账户一次。
  FN rate=FN/GT，FP rate=FP/保留预测。AP/mREC 始终取原 VOC。
- 以原图框占比 1%、5% 分层；灰度均值 <60、P90−P10 <40、GT≥5
  分别是暗光、低对比度和密集代理。保留框的 0.5 只用于描述同类低分候选，
  无法从缓存恢复被阈值或 NMS 去掉的预测。XML 要核对数量、类别、坐标和
  顺序。字段缺失或映射不可信记 UNAVAILABLE，缺失不当作阴性。
- 每域 <domain>_32_cases/case_NNN/ 输出 original、gt、prediction、overlay PNG
  和 error.json。颜色为绿/黄 GT、蓝/红预测，按错误轮转、严重度、图片 ID
  排序去重；实际有错误的图不足 32 张就如实输出。
- comparison/ 保存整体、类别、尺度三张对照表。final_report/final_error_analysis_report.md
  仅在两个域分析和 VOC 一致性检查成功后发布。仅当 analysis_complete.json 存在
  才将该次运行视为完成。所有对比只支持描述性结论。

## CPU 检查

```bash
python -m unittest discover -s tests -p 'test_u3_a2_baseline_error_analysis.py' -v
python -m py_compile u3_a2_baseline_error_analysis.py analyze_u3_a2_baseline_errors.py evaluate_u3_a2_baseline_full.py
git diff --check
```
