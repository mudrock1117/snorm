# SNorm 评估索引

## B1 三卡阶段评估（2026-11-12）

- 测试集保持 `bdd_daytime_fog_test` 与 `bdd_night_sun_test`，指标保持 VOC mAP。
- 分布式评估由三个 rank 分片推理并 all-gather，只有 rank0 计算 VOC 指标和写输出；所有 rank 同步进入和退出评估，随后恢复 train mode。
- B1 DDP 默认 global optimizer step 500、1000、1500、1650、2000 保存独立 checkpoint 并评估，环境变量 `B1_DDP_EVAL_STEPS` 可显式覆盖。
- 日志分别报告 Fog mAP、Night mAP 和两者 Sum；这些测试域数据不得进入训练 loss、Gate supervision 或自适应统计。


## A5-D1 / Fog Small-Object Stage Recall Diagnostic

- `SNORM_A5_STAGE_RECALL_DIAGNOSTIC=1` 仅授权 `ASAN_A0 --test-only` 的只读统计；默认关闭，不改变 proposal、ROI、score、NMS、正式 detection 或 VOC evaluator。
- RPN tensor 直接取自 `rpn_norm.generate_proposals()` 返回的 post-NMS/post-top-k proposal list；该同一 list 原样传入 `box_head_norm`，因此当前实现不存在独立的 ROI candidate filtering stage，RPN-full 与 ROI candidate recall 应相同。
- GT 与 final detection 均在 formal evaluator 应用 `scale_factor` 前统计，使用 resized/effective `img_meta['img_shape']=(width,height)`；small 定义与 A5-1 相同：`box_area / image_area <= SNORM_A5_SMALL_AREA_THRESHOLD`，默认 0.01。
- RPN 报告 top 100/300/1000 的 IoU50/IoU75、mean/median max IoU；ROI、final localization、final class-aware 同样报告 IoU50/IoU75。stage decomposition 以 RPN@300 IoU50 为入口，每个 GT 只落入一个互斥状态。
- DDP rank records 通过现有 `all_gather` 汇总，并以 `image_id:gt_index` 去重和一致性校验。JSON 默认写到 dataset evaluation output 下的 `a5_stage_recall_diagnostic.json`，也可用 `SNORM_A5_STAGE_RECALL_DIAGNOSTIC_DIR` 隔离 A5-0/A5-1。
- `SNORM_A5_STAGE_RECALL_MAX_IMAGES` 默认 0（完整 Fog）；正数仅用于显式 smoke，达到限制后跳过正式 VOC evaluator，避免把部分数据指标误认为正式结果。

10-image 单卡 smoke（不执行正式 VOC evaluation）：

```bash
CUDA_VISIBLE_DEVICES=1 SNORM_EXPERIMENT=ASAN_A0 SNORM_INPUT_NORMALIZER=asan SNORM_ASAN_DEGRADATION=no_adverse_prior SNORM_ASAN_CHECKPOINT=./debug/city_2_foggy/ASAN_A4_AHDRResidual_sourceonly_ddp3/asan_epoch_01.pth SNORM_A5_STAGE_RECALL_DIAGNOSTIC=1 SNORM_A5_STAGE_RECALL_MAX_IMAGES=10 SNORM_A5_STAGE_RECALL_DIAGNOSTIC_DIR=./debug/a5_stage_recall_smoke SNORM_A5_SMALL_AREA_THRESHOLD=0.01 SNORM_STEPS=6 SNORM_RES_W=0.6 SNORM_STEP6_SRC=5 SNORM_EMA=0.85 python train_single_c2f_bn_color_0112_render_ahdr.py --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml --resume ./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth --test-only DATASETS.TESTS "('bdd_daytime_fog_test',)"
```

A5-0 正式三卡 Fog diagnostic：

```bash
CUDA_VISIBLE_DEVICES=1,2,3 SNORM_EXPERIMENT=ASAN_A0 SNORM_INPUT_NORMALIZER=asan SNORM_ASAN_DEGRADATION=no_adverse_prior SNORM_ASAN_CHECKPOINT=./debug/city_2_foggy/ASAN_A4_AHDRResidual_sourceonly_ddp3/asan_epoch_01.pth SNORM_A5_STAGE_RECALL_DIAGNOSTIC=1 SNORM_A5_STAGE_RECALL_DIAGNOSTIC_DIR=./debug/a5_stage_recall/a5_0 SNORM_A5_SMALL_AREA_THRESHOLD=0.01 SNORM_STEPS=6 SNORM_RES_W=0.6 SNORM_STEP6_SRC=5 SNORM_EMA=0.85 python -m torch.distributed.launch --nproc_per_node=3 train_single_c2f_bn_color_0112_render_ahdr.py --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml --resume ./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth --test-only DATASETS.TESTS "('bdd_daytime_fog_test',)"
```

A5-1 正式三卡 Fog diagnostic：

```bash
CUDA_VISIBLE_DEVICES=1,2,3 SNORM_EXPERIMENT=ASAN_A0 SNORM_INPUT_NORMALIZER=asan SNORM_ASAN_DEGRADATION=no_adverse_prior SNORM_ASAN_CHECKPOINT=./debug/city_2_foggy/ASAN_A4_AHDRResidual_sourceonly_ddp3/asan_epoch_01.pth SNORM_A5_STAGE_RECALL_DIAGNOSTIC=1 SNORM_A5_STAGE_RECALL_DIAGNOSTIC_DIR=./debug/a5_stage_recall/a5_1 SNORM_A5_SMALL_AREA_THRESHOLD=0.01 SNORM_STEPS=6 SNORM_RES_W=0.6 SNORM_STEP6_SRC=5 SNORM_EMA=0.85 python -m torch.distributed.launch --nproc_per_node=3 train_single_c2f_bn_color_0112_render_ahdr.py --config-file configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml --resume ./debug/city_2_foggy/ASAN_A5_SmallObjectRefine_sourceonly/a5_small_epoch_01.pth --test-only DATASETS.TESTS "('bdd_daytime_fog_test',)"
```

验证状态：仅完成静态代码审计，未运行 Fog/Night evaluation、训练或 CUDA。
