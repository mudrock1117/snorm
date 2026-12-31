# U3-A3 小目标定位实验

训练和选权重只读取白天晴天训练集。U1 审计发现大量漏检集中在小目标，Night 的漏检中定位问题占比较高。这支持做消融。能否改善 AP 取决于同预算对照。三组从同一份 **A5-0** 重新开始，不从 A0 的最佳权重继续。协议按 arm 固定，运行前记录配置、代码、数据划分、初始 teacher、设备和数值后端。

| arm | 目标函数 | 训练时额外工作 |
| --- | --- | --- |
| a3-0 | 原四项损失直接相加 | 同预算对照 |
| a3-1 | 原四项之和 + 0.05 × SDP | 原图经冻结 stem 和 layer1 的无梯度参考，只在有小 GT 时计算 |
| a3-2 | 两项原分类 + 两项 SLO 框回归 | 复用 RPN 和 ROI 已匹配、已采样的正例 |

0.05 和 2 是本轮预设的实验系数。调整系数须另开源域实验。三组均使用原 800 短边配置及长边上限、identity、6 步、残差 0.6、Step6 引用 5、EMA 0.85。A0 兼容实验名中的 ASAN 字样用于授权 identity，任何实例化的 ASAN 都会被拒绝，历史 ASAN 键显式过滤。保留原渲染和推理，不启用适配器。优化范围沿用 A0 活动 renderer 白名单。检测器仅打开两个顶层 loss 分支，子模块保持 eval，检测器权重、BN 和其余教师状态受校验保护。

## 目标与损失

- 使用现有 resize 变换后的 xyxy GT，裁剪至有效图像。面积严格小于有效宽高乘积的 1% 才属小目标，padding 不计入面积。SDP 根据实际 padded tensor 和 feature 的高宽投影，用左上向下取整、右下向上取整的半开区域。空框或无小目标返回连图零损失。
- SDP 的 clean 和 P6 均在检测器数值域，复用 P6 正常前向时 backbone_1 的输出。每个 GT 区域池化到 3×3，计算 mean(abs(rendered - reference)) / max(mean(abs(reference)), 1e-6)，逐目标等权平均。参考侧 no_grad。临时 hook 在 finally 中移除。
- SLO 两头各自把小正例与其它正例的原始权重设为 2:1，正例内归一至均值 1，逐框乘以四坐标 Smooth L1 之和，除以原采样数（含背景）。RPN beta=1/9，ROI beta=1。GT 归属跟随原 matcher、类别和采样索引。只有一种尺寸正例时与原回归等价。零正例回归为可反传的零。分类、采样、anchor、NMS 和阈值沿用原实现。A3 单图无 GT 时按背景处理，无 ROI proposal 时两项 ROI loss 为连图零。
- A0 复用源域分组留出约 10%，seed 0。每组同序 200 次更新，全局 batch=1，AdamW、AdamW weight decay=0、学习率 1e-6、前 20 步 warmup。仅在 0、100、200 步看晴天留出集 VOC AP，平分保留更早的权重。step 0 也可能胜出。每 50 步滚动恢复，保存 teacher、renderer、AdamW、scheduler、步数和 RNG。保持相同 Git SHA、可见卡序和环境；同组禁止并发写。

## 运行

使用已部署 A0 的服务器环境和原 YAML、原 A5-0，仓库根目录运行。先由独立保存的 U1 记录核对以下两个摘要。若资源未随代码分发，须使用服务器原件。目标域只在最终评估进程构建。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1,2,3
CFG=configs/dbias/city_2_foggy/domain_det_s0_moe_bn_color_train800_test800.yaml
BASE=./debug/city_2_foggy/ASAN_A5_DetRefine_sourceonly/a5_epoch_01.pth
sha256sum "$CFG" "$BASE"
CFG_SHA=$(sha256sum "$CFG" | cut -d' ' -f1)
BASE_SHA=$(sha256sum "$BASE" | cut -d' ' -f1)
train=(python -u train_u3_a3_small_object.py --config-file "$CFG" --config-sha256 "$CFG_SHA" --base-sha256 "$BASE_SHA")
python -m unittest discover -s tests -p test_u3_a3_small_object.py -v
for arm in a3-0 a3-1 a3-2; do
  "${train[@]}" --arm "$arm" --grad-audit
  "${train[@]}" --arm "$arm" --smoke-update
done
```

训练使用一个进程，逻辑 0/1/2 各承担 1–2、3–4、5–6 步，检测器在最后一张。保留 A0 重计算、注意力重计算和严格 FP32。G0 检查真实六步梯度、分卡归并、检测损失、单卡等价和冻结状态。smoke 执行单张真实源图的一次 AdamW 更新后丢弃内存状态，不写训练权重。两道检查的记录与协议一致才能正式运行。正式训练进程重新载入 A5-0。各臂按顺序运行，避免显存争用。

```bash
for arm in a3-0 a3-1 a3-2; do
  "${train[@]}" --arm "$arm"
done
```

中断时只对中断组执行，例如 `"${train[@]}" --arm a3-1 --resume`。目录下沿用 A0 内部文件名 a0_latest.pth、a0_source_best.pth。按累计步数截取确定性样本序列，重放尚未保存的后缀，原子替换对应步骤日志。不得混用组目录。启动新一轮前手动归档原实验。

## 锁定后正式评估

先执行 lock。它读取三组源域验证事件、200 条更新日志、数据清单及最新和源域最佳权重，复核相同预算和源图顺序、目标函数实际参与、配置与初始权重摘要。若 Git 提交不同需要核对同步历史。只接受固定的源域选择结果，不接受任意目标域选定的权重文件。使用唯一 run ID。

```bash
RUN=a3_fixed_01
ev=(python -u eval_u3_a3_small_object.py --run-id "$RUN" --config-file "$CFG")
"${ev[@]}" --arm lock
for arm in a3-0 a3-1 a3-2; do
  CUDA_VISIBLE_DEVICES=1 "${ev[@]}" --arm "$arm" --confirm-full-eval
done
"${ev[@]}" --arm summary
```

逐组重建正式 U1 单卡模型，校验初始 teacher、严格加载已锁定的 teacher，再比较 renderer 以外的完整 checksum。复用 G2 正式 VOC 和 U1 全量错误工具，每域仅推理一次。比较原始 VOC 与预测回放的逐类及总体指标。每次评估独占目录；失败时保留现场，用新 run ID 重新锁定相同源域选择。

训练文件位于 `debug/city_2_foggy/U3_A3_SmallObjectLocalization/<arm>/`，评估位于其同级的 `evaluation/<run-id>/`。检查 locked.json、各组 results.json、comparison.json 及原工具的逐图统计。mREC 为项目 VOC 宏平均召回。小目标 FN 率用小 GT 作分母，小目标在 FN 中的占比用全部 FN 作分母。定位错误同时给出占 GT 和占 FN 的比例，分母为零时输出 null。以各域 mAP 及相对 A3-0 绝对差为主，mREC、逐类 AP、FN 和定位率解释变化。禁止从 Fog / Night 结果反选超参和训练步数。

CPU 合成测试使用真实渲染器、RPN、ROI 匹配、采样和损失，随机初始化。默认使用轻量骨干和预测层。设置 `A3_FULL_CPU=1` 可启用仓库 ResNet101 和双分支预测器；测试跳过下载，使用缩小输入和人工候选框以确保混合正例。服务器上仍需完整图像预检。
