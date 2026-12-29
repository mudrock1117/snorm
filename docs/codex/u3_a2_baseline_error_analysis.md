# U3-A2 Baseline Fog/Night 全量检测错误分析

## 1. 目标与边界

本工具只评估当前正式 A5-0 Baseline（A5-0 detector checkpoint + 外置 A4 ASAN checkpoint），覆盖配置中的完整：

- `bdd_daytime_fog_test`
- `bdd_night_sun_test`

严格使用当前 `detection/data/build.py` 的 DATASETS 映射：`bdd_daytime_fog_test` 指向 Daytime_Foggy/VOC2007 的 `train` split（这是项目现有 test-domain 注册方式），`bdd_night_sun_test` 指向 Night-Sunny 的 `test` split；不会自行改 split 或重抽样。

不训练、不更新模型、不比较 High/Low/Joint/Spatial，不修改模型实现或 checkpoint。评估调用项目原始 `train_single_c2f_bn_color_0112_render_ahdr.py --test-only` 入口；脚本只在独立输出目录写评估日志、预测缓存和分析结果。

默认 Baseline 工件来自仓库的 `docs/codex/best_baseline_manifest.md`：

- Config: `configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml`
- A5-0: `debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth`
- External A4 ASAN: `debug/city_2_foggy/ASAN_A4_AHDRResidual_sourceonly_ddp3/asan_epoch_01.pth`

服务器文件路径和 SHA256 必须在运行时确认。若项目正式基线已经另行冻结，应通过 CLI 显式传入对应 checkpoint/config；不得把其他实验 checkpoint 冒充 Baseline。

## 2. 执行流程

### Full evaluation（缺少完整预测时）

```bash
python evaluate_u3_a2_baseline_full.py \
  --run-id fog_night_full01 \
  --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml \
  --checkpoint debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth \
  --asan-checkpoint debug/city_2_foggy/ASAN_A4_AHDRResidual_sourceonly_ddp3/asan_epoch_01.pth
```

脚本在运行前校验配置的 TESTS 必须严格等于 Fog/Night，且 EVAL_TYPES 包含 VOC、MASK_ON 关闭。A5-0 是训练阶段名称，原始入口明确禁止以 `SNORM_EXPERIMENT=ASAN_A5_DET_REFINE` 进行 test-only；因此正式评估以 `SNORM_EXPERIMENT=ASAN_A0` + `SNORM_INPUT_NORMALIZER=asan` 加载 A5-0 detector checkpoint 和外置 A4 ASAN checkpoint。随后调用原始评估入口，使用 `--test-only`，并设置已审计的正式 inference switches：

- `SNORM_EXPERIMENT=ASAN_A0`
- `SNORM_INPUT_NORMALIZER=asan`
- `SNORM_STEPS=6`
- `SNORM_RES_W=0.6`
- `SNORM_STEP6_SRC=5`
- `SNORM_EMA=0.85`
- `SNORM_ABLATION=full`
- `SNORM_KERNEL_MODE=default`

通过现有 `SNORM_DUMP_EVAL_PREDICTIONS` 接口保存 evaluator 在 VOC 评估前生成的完整 NMS 后预测。预测框已经由原 evaluator 还原到原图坐标。原有置信度阈值、NMS、预处理、类别映射和 VOC AP 入口不变。

脚本在运行前后重新计算 config、A5-0 和 A4 ASAN 的 SHA256；任何文件发生变化即失败。不会调用 optimizer 或训练分支。

### Reuse existing full predictions

若已有完整预测缓存：

```bash
python evaluate_u3_a2_baseline_full.py \
  --run-id fog_night_reuse01 \
  --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml \
  --checkpoint debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth \
  --asan-checkpoint debug/city_2_foggy/ASAN_A4_AHDRResidual_sourceonly_ddp3/asan_epoch_01.pth \
  --reuse-predictions-dir /path/to/existing/full_predictions
```

目录必须含有：

- `baseline_bdd_daytime_fog_test_predictions.pkl`
- `baseline_bdd_night_sun_test_predictions.pkl`

分析器将其 image ID 集合与配置对应的完整 dataset IDs 严格比对；漏图、额外图片或重复 ID 会直接失败。缓存的 checkpoint/config 来源应由操作者确认，缓存 SHA256 会写入 provenance。

## 3. 逐图数据与 VOC AP

Analyzer 重新构建项目 Fog/Night dataset，并通过 `dataset.get_annotations_by_image_id` 读取 GT。预测缓存和 GT 按 dataset 原始 image ID 对齐。每张图片均保留：

- GT 类别、原图坐标、面积尺度及可用 XML 属性；
- NMS 后预测类别、原图坐标、置信度；
- 每个事件的 GT/prediction index、IoU、错误类别和辅助属性；
- 逐图 TP/FP/FN 与完整图像属性。

类别 ID 严格沿用项目 `dataset.CLASSES` / `dataset.label2cat` 映射；该 BDD 类别表为零起始类别索引（bus=0 ... truck=6），不人为插入 background 类。mAP 直接调用 `detection.data.evaluations.voc_eval.eval_detection_voc`，参数固定为 IoU=0.50、`use_07_metric=False`，并传入 dataset 提供的 difficult flags（仅当所有图像均提供该字段时）。不重写或替换项目 VOC AP。

对象级 TP/FP/FN 使用本工具单独定义的确定性匹配，故它是错误归因统计口径，不替代 VOC AP 内部逐类别排序匹配。对象级统计包含数据集返回的全部 GT（包括 difficult，如存在），并单独报告 difficult 数量；VOC AP 仍按原 evaluator 的 difficult 忽略规则计算。两者用途不同，报告会明确区分。Full evaluation 模式还会把重新计算的 overall/per-class AP 与原 evaluator 的 VOC 文本结果逐项对账（允许四位小数舍入误差 0.000051）。

## 4. 互斥主错误分类

预测按置信度降序、相同置信度按原始索引排序；GT 冲突按 IoU 降序、再按 GT index 排序。每个预测和 GT 最多进入一个配对阶段：

1. Same-class IoU >= 0.50: TP。
2. Remaining different-class IoU >= 0.50: Class Confusion。
3. Remaining same-class 0.10 <= IoU < 0.50: Localization Error。
4. Remaining GT: FN。
5. Remaining prediction 与任一 GT IoU >= 0.50: Duplicate Detection。
6. 其他剩余 prediction: Background FP。

Class Confusion 和 Localization Error 各计一个预测 FP 与一个 GT FN；Duplicate/Background FP 只计 FP。这样：

- `TP + FP = prediction count`
- `TP + FN = evaluable GT count`

逐图和全域都会执行会计一致性断言。辅助属性（small、occluded、dense、low-light、low-contrast、low-confidence）可以重叠，不改变主错误类型。

## 5. 尺度与场景属性

目标尺度沿用项目已有 `detection/engine/error_audit.py` 的面积比例阈值，以原图 bbox area / image area 计算：

- Small: ratio < 0.01
- Medium: 0.01 <= ratio < 0.05
- Large: ratio >= 0.05

Dense scene 是图像中至少 5 个 GT object 的可复现启发式。

Occlusion 只读取对应 VOC XML 的 `occluded` 字段；当 XML 缺失或 object 顺序/数量无法和 dataset GT 一一对齐时，该图像 occlusion 标记为 unavailable，不推断遮挡。

低照度/低对比度是图像级诊断代理量，不是因果标签：

- Low-light proxy: grayscale mean < 60（0–255）。
- Low-contrast proxy: grayscale P90-P10 < 40（0–255）。

阈值保存在 summary/provenance。报告按属性分层计算 GT/FN 和 FN rate，但不能将关联表述为因果影响。

Low-confidence miss：对 FN GT 搜索同类且 score < 0.50、IoU >= 0.10 的已保留预测候选。模型 postprocessor 已经删除的低于模型阈值预测不可从正式预测缓存恢复，因此没有候选不等于没有低分原始 proposal。

## 6. 典型错误图片

Fog、Night 各自独立从完整逐图结果中确定性选择最多32张唯一图片，按 FN、Background FP、Class Confusion、Duplicate、Localization、Small、Occlusion、Dense 的顺序轮询覆盖，剩余名额按错误事件数补齐。案例不参与指标计算。

每张 case 保存：

- `original.png`
- `gt.png`
- `prediction.png`
- `overlay.png`
- `error.json`

颜色：GT/正确 GT 绿色，TP prediction 蓝色，FN GT 黄色，错误 prediction 红色。Overlay 另复制到 domain 的 `error_images/`。

## 7. 输出

默认根目录：

`debug/city_2_foggy/U3_A2_Baseline_ErrorAnalysis/<run-id>/`

包括：

- `provenance.json`、`checkpoint_audit.json`
- `evaluation.log`、`analysis.log`（Full evaluation 模式）
- `fog/metrics/fog_full_metrics.csv`
- `fog/metrics/fog_per_class_errors.csv`（各类 FP/FN 主错误类型占比）
- `fog/metrics/fog_per_image_errors.json`
- `fog/metrics/fog_error_summary.json`
- `fog/fog_32_cases/`
- `night/metrics/night_full_metrics.csv`
- `night/metrics/night_per_class_errors.csv`（各类 FP/FN 主错误类型占比）
- `night/metrics/night_per_image_errors.json`
- `night/metrics/night_error_summary.json`
- `night/night_32_cases/`
- `comparison/fog_night_comparison.csv/json`
- `comparison/fog_night_scale_comparison.csv`
- `final_report/final_error_analysis_report.md`

每次 run-id 必须唯一，已存在目录不会覆盖。

## 8. 测试与执行命令

CPU 单元测试：

```bash
python -m unittest discover -s tests -p 'test_u3_a2_baseline_error_analysis.py' -v
python -m py_compile u3_a2_baseline_error_analysis.py analyze_u3_a2_baseline_errors.py evaluate_u3_a2_baseline_full.py
git diff --check
```

正式 GPU 全量评估由 Full evaluation 命令执行；Smoke/32-image 选样不作为全量指标。完成后检查：

```bash
cat debug/city_2_foggy/U3_A2_Baseline_ErrorAnalysis/<run-id>/final_report/final_error_analysis_report.md
python - <<'PY'
import json
p='debug/city_2_foggy/U3_A2_Baseline_ErrorAnalysis/<run-id>/provenance.json'
x=json.load(open(p))
print(x['baseline_identity'], x['checkpoint_sha256'], x['asan_checkpoint_sha256'])
for d in ('fog','night'):
    print(d, x['domains'][d]['images'], x['domains'][d]['prediction_sha256'])
PY
```

## 9. 解释原则

- Fog/Night AP 来自项目 VOC evaluator。
- Precision/Recall/F1 与主错误类型来自明确的一对一对象级匹配。
- 低照度/低对比度/遮挡结果必须同时报告样本数和 FN rate。
- 32张图片仅作定性案例，不能替代或筛选全量统计。
- 无 XML 遮挡标注时，遮挡结论为 UNAVAILABLE。
- 不得仅凭错误共现宣称雾、暗光或低对比度导致检测错误。
- 不报告模型提升或训练收益；本任务仅形成 Baseline 错误画像。
