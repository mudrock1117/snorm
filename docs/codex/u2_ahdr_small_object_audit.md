# U2-D0 — AHDR Small-Object Information-Flow Audit

> 基准：U1 AHDR-only（Fog 0.4362 / Night 0.4544 / Sum 0.8906）。本轮仅静态审计和文档；未修改Python、未运行训练/evaluation/CUDA。

标记：**CODE FACT**=代码直接证明；**ARCHITECTURAL INFERENCE**=由结构推导；**HYPOTHESIS**=待实验验证；**TO_VERIFY**=当前仓库证据不足。

## 1. Current U1 Complete Inference Path

**CODE FACT**：JPEG/annotation → BDDDataset → transforms.resize（box同步scale/clip）→ base normalize → CHW → collate/pad → FasterRCNN eval → teacher ModuleSet mode=1 → prev_norm(identity) → SNorm identity input normalizer → multi-kernel candidates → AHDR Step1-6 → _apply_structure_guidance → norm_forward → ResNet101 stem/layer1/layer2/layer3 → rpn_norm → box_head_norm → VOC detections。

Dataset reader源码仍未进入Git：raw RGB/BGR和decode dtype为 **TO_VERIFY**。用户确认的test min-size=800、mean/std=.5、to_01=True来自服务器配置；该YAML在GitHub分支不存在，需服务器核对。

Tensor主干：loader B×3×H×W nominal [-1,1]；identity不变；SNorm随后norm_back到[0,1]；AHDR保持B×3×H×W；norm_forward回到detector域；ResNet输出B×1024×ceil(H/16)×ceil(W/16)（padding/边界具体取整runtime dependent）；RPN只接收这一张feature map。

## 2. SNorm Candidate Generation

**CODE FACT**：user_norm_v2先AdaptiveAvgPool2d(k)，这里k=3/7/11/15/19表示输出网格k×k，不是滑窗kernel；再bicubic插值回H×W。局部均值为pool→upsample；局部方差来自(feats-mean)^2再次pool→sqrt→upsample。默认sfeats=0.85*local_std+0.15*global_std。输出为(feats-local_mean)*alpha_ba/(std+1e-3)+alpha_bu，最后clip到[-1,1]。

**CODE FACT**：在U1，feats_0为base-normalized输入本身；五个candidate经norm_back进入mem0..mem4；mem5=norm_back(feats)，即同一原始base-normalized输入映射到[0,1]。

- mem0(k=3)：最粗空间统计网格，最强大尺度归一化倾向。
- mem1(k=7)、mem2(k=11)、mem3(k=15)：逐步更细的统计网格。
- mem4(k=19)：五个candidate中统计变化最细，理论上最保留局部差异。
- mem5：不经过user_norm_v2，最直接保留输入像素。

后两项为**ARCHITECTURAL INFERENCE**；实际频谱能量需测量。clip和局部均值/方差归一化是非可逆的，因此candidate可丢失绝对亮度、局部对比和clip后的幅度。较大的k并非更大平滑核，不能简单说k=19比k=3更平滑；相反其统计网格更密。

## 3. AHDR Architecture

文件：detection/modeling/HDR/OURS/OHDR.py。正式AHDR(3,64)：

    x0,x1
      ├─ shared MultiScaleEncoder → [64@1x,128@1/2,256@1/4]
      ├─ each scale LocalWindowAttention
      ├─ per-scale CrossAttentionFusion(x0-scale,x1-scale)
      └─ Decoder: 1/4→1/2→1x → 3 channels

**CODE FACT**：x2只用于判断是否为None；正式三输入调用中x2的tensor值从未参与encoder、attention、fusion或decoder。所谓guide mem3当前没有数学作用。scale_interact已实例化但AHDR.forward从未调用，属于 **DEAD/UNREACHABLE in formal forward**。

Eval且x2非None时，decoder输出直接clamp[0,1]。没有AHDR内部全局residual；外层SNorm负责0.6/0.4 mixing。

## 4. Multi-scale Encoder

**CODE FACT**：stage1 Conv3×3 stride1 3→64 + ReLU；stage2 Conv3×3 stride2 64→128 + ReLU；stage3 Conv3×3 stride2 128→256 + ReLU。无pooling，最低为输入1/4。

    input B×3×H×W
      → f1 B×64×H×W
      → f2 B×128×H/2×W/2
      → f3 B×256×H/4×W/4
                        ↓ ConvTranspose2d×2
                  add f2 → ConvTranspose2d×2
                  add f1 → output convs

Shallow f1通过add直达decoder末端；不是concat。**ARCHITECTURAL INFERENCE**：该skip为定位保留提供通路，但add可能被decoder分支幅度覆盖，不能证明细节一定保留。

## 5. Local-window Attention

**CODE FACT**：三尺度window分别8、4、2；换算到输入像素均约8×8。Q/K/V均来自同一scale同一输入feature，经Linear(C→3C)，窗口内self-attention和Linear projection。没有shifted window、跨窗口连接、相对位置编码、attention residual或FFN。

**ARCHITECTURAL INFERENCE**：窗口内每个位置会混合约8×8输入邻域；这可聚合局部结构，也可能把极小目标与背景混合。无residual意味着原位置feature没有显式identity旁路，风险高于标准residual window block。

## 6. Cross-attention

名称与实现不完全一致。**CODE FACT**：f0、f1先分别做local self-attention；权重网络对二者分别shared/ctx处理，再concat生成w0/w1。不存在Q来自f0、K/V来自f1的cross-attention。每个scale独立处理，没有跨scale attention。

ctx2为AvgPool2d(2)→Conv3×3→bilinear upsample，与ctx1 concat后估计权重；w0/w1再经3×3 box blur和平面归一化。低分辨率semantic feature不会在这里主导高分辨率feature，因为scale间尚未交互；“背景context平滑权重压低小目标”是 **HYPOTHESIS**。

## 7. Multi-frequency Fusion

**CODE FACT**：没有FFT/DCT。box_blur kernel=5定义low，high=x-low。随后：

    fused_low  = w0*f0_low  + w1*f1_low
    fused_high = w0*f0_high + w1*f1_high
    fused      = fused_low + fused_high

因为low+high=原feature且两带使用完全相同w0/w1，代数上fused=w0*f0+w1*f1。high frequency没有独立weight、gain、normalization或保护；频带拆分不改变融合结果（浮点舍入除外）。

可从代码hook f0_high/f1_high和w0/w1做diagnostic，但当前正式路径不输出它们；本轮不加hook。天然可做training-only structure约束的位置是decoder最终3-channel输出或每scalefused feature，而不是假设现有frequency branch已提供独立高频控制。

## 8. Scale Interaction

MultiScaleInteraction定义了f3经1×1投影+bilinear加入f2、再投影加入f1，并用GroupNorm/PReLU；但 **CODE FACT**：AHDR.forward从未调用self.scale_interact，decoder直接消费fused_feats。因此当前不存在scale interaction导致high-resolution稀释，也不存在可直接调权的已激活scale gate。未来启用它属于行为/结构改变，而非调整现有active mechanism。

## 9. Decoder

**CODE FACT**：ConvTranspose2d(256→128,stride2)，与f2相加；ConvTranspose2d(128→64,stride2)，与f1相加；最终Conv3×3 64→32 + GroupNorm/PReLU，Conv3×3 32→32 + PReLU，Conv3×3 32→3 + PReLU。没有最终image residual，正式eval clamp[0,1]。

浅层f1是local edge/detail的直接高分辨率来源，decoder同时重建低尺度context。哪个贡献占主导不能静态证明，是 **TO_VERIFY**。

## 10. Six-step Recursive Rendering

**CODE FACT**：

1. AHDR(mem0, save_im0, mem1)
2. AHDR(mem1, Step1, mem3)
3. AHDR(mem2, Step2, mem3)
4. AHDR(mem3, Step3, mem3)
5. AHDR(mem4, Step4, mem3)
6. AHDR(mem5, Step5, mem3)

x0是每步primary candidate，x1是recurrent前一步（Step1为save_im0）。x2/mem3虽传入但当前OHDR不读取其值；因此“所有Step2-6由mem3 guide”只存在于调用签名，不存在于数学执行。

**ARCHITECTURAL INFERENCE**：Step1-5不断让前一步经encoder/window mixing/decoder重建，局部细节可能累积变化；但每步也重新引入不同x0并在外层混入save_im0。Step6的x0=mem5确实把原始输入送入AHDR，同时外层再次混入原始anchor。

## 11. Residual Mixing

**CODE FACT**：每一步均执行output=raw_render*0.6+save_im0*0.4。raw_render是当步OHDR clamp[0,1]输出；save_im0是identity-normalized输入经norm_back后的[0,1]图像。

这提供每步40%直接identity/detail旁路，不是六次相乘衰减，因为每步都重新混合同一个save_im0。仍可能退化的原因（**ARCHITECTURAL INFERENCE**）：60%分支可改变小目标边缘；低幅度小目标在融合后仍可能低于ResNet/RPN可分辨阈值；candidate normalization和window mixing在OHDR前/内已改变局部对比。

## 12. Structure Guidance

**CODE FACT**：_apply_structure_guidance在Step6 mixing后调用。若C2 disabled，严格return legacy。defaults.py中C2_STRUCTURE_GUIDANCE.ENABLED=False；正式U1服务器YAML未纳入Git，最终值为 **TO_VERIFY**，但默认U1路径为no-op。

若启用：3×3 avg-pool得到base/legacy low，high=original-low；以base high magnitude生成spatial cue，output=legacy+strength*cue*(base_high-legacy_high)。无参数、显式高频/空间变化，具备edge preservation机制。它属于C2实验而非U1 active AHDR；不能把其能力当成U1已有事实。

## 13. AHDR-to-ResNet Interface

**CODE FACT**：AHDR/mixing输出B×3×H×W image-domain；默认C2 no-op；norm_forward=(x-0.5)/0.5，不clamp。因为raw和save_im0均[0,1]，U1正常输出nominal[-1,1]。随后back_norm_w_snorm按stem/layer1/2/3执行。

## 14. ResNet Spatial Downsampling

**CODE FACT**：torchvision ResNet101 stem包含conv1 stride2和maxpool stride2，故stem=/4；layer1保持/4；layer2首block stride2→/8；layer3首block stride2→/16。项目截断于layer3，输出1024 channels。RPN前总下采样16倍。

例如输入中16×16目标理论上只覆盖约1×1 C4 cell；真实padding、对齐和receptive field影响为runtime dependent。

## 15. RPN Feature Input

**CODE FACT**：无FPN。rpn_norm只接收B×1024×H/16×W/16单feature map。默认ANCHOR_STRIDE=16、test post-NMS top300；正式服务器YAML可能覆盖，需 **TO_VERIFY**。D1已证明small RPN@300=RPN@1000且miss31.897%。

**ARCHITECTURAL INFERENCE**：最能跨/16下采样影响RPN的是稳定的局部对比、边界方向、中心响应和足够强的低/中频形状，而不是孤立单像素高频噪声。

## 16. Small-object Information-Loss Candidates

按当前证据排序：

1. ResNet /16单层RPN瓶颈：D1直接证据强；AHDR-only不可修改detector，inference cost无变化，checkpoint兼容。
2. user_norm_v2非可逆局部统计+clip：代码证据强；是否伤害proposal为HYPOTHESIS；修改AHDR/SNorm可行但会影响checkpoint数学。
3. LocalWindowAttention无residual并进行8×8混合：结构风险明确；真实损失TO_VERIFY；改内部block会破坏AHDR checkpoint。
4. 六步recurrent重建：存在重复处理，但每步40%anchor和Step6 mem5缓解；风险中等。
5. decoder重建：有f1 skip，风险低于无skip网络，但add融合的幅度主导未知。
6. 平滑的w0/w1：3×3权重blur可能忽略小区域，HYPOTHESIS。
7. multi-frequency与scale_interaction：前者代数退化为普通融合，后者未执行；不是当前独立控制点。
8. U1 structure guidance：默认关闭/no-op，不是当前退化来源。

## 17. Existing Relevant Losses/Diagnostics

- ASAN edge loss：TRAIN_ONLY，横纵一阶差分L1；ASAN已退出未来方向。
- C2 high-frequency residual guidance：LEGACY_REACHABLE/C2-only，parameter-free，U1默认inactive。
- CDFKD object feature consistency：TRAIN_ONLY/experimental，在GT投影C4 crop上pool后cosine；不是small-specific，且C4=/16。
- C3/C3V2 paired detection-loss machinery：TRAIN_ONLY/experimental，可对base/AHDR的frozen detector loss做label/benefit。
- A5-1 small-positive RPN/ROI weighting：TRAIN_ONLY，已实验证明无收益。
- A5-D1 stage recall：DIAGNOSTIC_ONLY，定位Fog small RPN miss。
- AdvSP FFT：LEGACY_REACHABLE但属于spectral perturbation，不是active AHDR frequency fusion。
- 未发现active Sobel/Laplacian/DCT small-object structure loss。

## 18. Missing Causal Evidence

D1只证明U1/A5-0表示下Fog small proposal recall低，不能证明AHDR导致它。当前缺少同一source-clear样本/GT/固定A5 detector下：pre-AHDR identity representation vs each AHDR Step output的RPN recall、objectness、bbox IoU和layer1/2/3 feature保真度。仓库存在raw/detector-only开关，但没有已确认的对应small-object stage-recall结果。

因此“representation loss”与“detector本身/16限制”尚未因果分离。

## 19. Candidate A Analysis

Small-object local structure consistency可复用一阶gradient（现有ASAN edge公式）或C2的3×3 high residual，在source GT small mask内比较clean和Step6。优点是training-only、zero inference cost、detector不变；风险是优化像素edge未必提高/16 RPN recall，且边框mask/背景context处理会影响结果。最贴合现有代码的representation是3×3 high residual或一阶gradient，不应引入FFT。

## 20. Candidate B Analysis

Frozen backbone feature consistency可比较clean与AHDR输出。layer1=/4最保留small spatial support，最适合局部mask一致性；layer2=/8可辅助；layer3=/16直接对应RPN但小GT常只剩1个cell，单独使用可能退化为粗语义匹配。优点是training-only且与detector表征对齐；风险是强行匹配clean可能抑制必要的domain-robust restoration。现有CDFKD C4 crop cosine可复用思想，但不应直接照搬为唯一层。

## 21. Candidate C Analysis

Frozen-RPN supervision可用clean source detached teacher，对AHDR branch的RPN objectness+bbox regression反传到AHDR，detector参数全冻结；这不改变detector architecture/config。它最直接对应D1的objectness/geometry瓶颈，也已有RPN loss与paired-loss基础设施。风险是anchor/matcher采样和source-clear过拟合，且若detector自身已是限制，可能迫使AHDR生成source-specific纹理。严格SDG可满足：只用clear source，不用Fog/Night。

证据充分后的训练候选排序：1) C detector-aware frozen-RPN supervision；2) B layer1-dominant feature consistency；3) A local structure consistency。该排序不是立即开训建议。

## 22. Recommended Next Experiment

唯一选择：**B. 先做 source-side representation diagnostic（U2-D1）**。

理由：A5-1失败排除了简单small-positive reweighting；D1定位RPN miss但未证明AHDR损伤；U1只排除了ASAN。直接训练A/B/C会把detector固有限制与AHDR representation loss混在一起。最有信息价值的是在clear source、固定A5-0 detector、同一GT与同一预处理下，一次forward捕获pre-AHDR和pure Step1-6，比较small/all的RPN recall@100/300、IoU50/75、objectness与bbox geometry，并统计layer1/2/3 GT区域差异。只做diagnostic，不用Fog/Night，不选超参数。

判定逻辑：若pre-AHDR显著优于Step6，再根据损失出现于哪个step/layer选择C/B/A；若二者接近，则主要是/16单层detector limitation，继续改AHDR的因果依据不足。

## 23. Files Changed

仅新增docs/codex/u2_ahdr_small_object_audit.md。未修改Python、模型、配置、tag或checkpoint。

## 24. Commit SHA

由本次documentation commit记录。

## 25. Push Status

目标：feature/cdfkd_accuracy_optimization；不merge、不force push、不rebase、不移动baseline tags。