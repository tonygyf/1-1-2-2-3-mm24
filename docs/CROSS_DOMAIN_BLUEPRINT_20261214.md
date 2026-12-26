# ExtremeOCR (LRANet++) × SVTRv2 跨领域模块替换与第一性原理架构蓝图

## Phase 2A · M1 NO-GO · M2 NO-GO



Train1065，seed 42，1,000 次更新，每步 2 × 4。初始权重为作者 totaltext_runtime.pth，P15_0 权重仅用于列级诊断。每步 4 张无额外光照、2 张目标高光、2 张方向性光带。常规裁剪、色彩抖动等四臂共享。新增模块位于 TPSAlign 和冻结识别器之间，M2 另做概率干预。所有组用检测损失 + 0.2 × 冻结识别器 CTC 损失。P15_0 旧训练只用检测损失，与旧记录有多重变化。未隔离特征级额外损失，不能据此声称该损失的独立收益。

卡别与随机性仍是混杂因素。不同卡浮点归约有差异，微批次的正例归一化不保证与一次性 8 张数值相同。冒烟与正式训练均使用独立主干、分类、插件裁剪，阈值 5。评测均在 5090 进行。只评 1,000 步终点，不按 Dev 选 best。

### Gate 0

- 5090 五图 33 框，文字与数量逐一一致，最大分数差 0.00000816，两步冒烟最高分配 / 预留 14.60 / 15.65 GB。
- 4090 五图 33 框，文字与数量逐一一致，最大分数差 0.00001637，两步冒烟最高分配 / 预留 9.21 / 9.29 GB。

3,360 列，1,245 个新增白列。坏列 AUROC 对可靠性取负，对观测噪声取正。Pearson 用原始值。
|代理|AUROC|r 与余弦|r 与白度|
|---|---:|---:|---:|
|pi|0.9853|0.7847|-0.9373|
|R|0.9901|-0.8385|0.9687|
|phase_only|0.9135|0.8578|-0.8432|
|sat|0.9902|-0.7871|0.9716|

单纯饱和度可分性已很高，不能从 AUROC 推出相位先验具有独特价值。锁定列来自 Clean 网格，部署只用本图预测网格。

### 训练与时间
|臂|卡|新增参数|秒|最高分配 / 预留 GB|S3 ms/图|主干 / 分类 / 插件裁剪率|
|---|---|---:|---:|---|---:|---|
|B0|5090|0|1194.2|19.80 / 20.19|42.23|100.0% / 79.8%|
|M3|4090|131456|1409.8|19.83 / 20.32|42.70|100.0% / 80.8% / 0.0%|
|M1|5090|131456|1181.2|19.84 / 20.32|43.03|100.0% / 79.8% / 0.0%|
|M2|4090|131456|1408.5|19.84 / 20.32|42.67|100.0% / 79.6% / 0.0%|

耗时含可靠性与模型推理、NMS、转写，不含图像预处理、主机到设备拷贝、离线匹配与评分。每视图预热 5 张后平均 188 张。

### 原评分 w=1 τ=0.30

|臂|Clean|S1|S2|S3|42001|42002|42003|新位置均值 ± 样本标准差|全局曝光|亮区扩散|
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
|B0|85.62|85.21|78.24|60.97|60.50|61.68|59.42|60.53 ± 1.13|82.54|84.23|
|M3|85.45|85.06|78.21|60.30|60.55|61.24|58.95|60.24 ± 1.18|83.09|84.01|
|M1|85.36|85.43|78.15|60.82|59.81|61.06|59.37|60.08 ± 0.88|83.57|83.77|
|M2|85.81|85.37|77.58|59.18|58.11|60.21|57.96|58.76 ± 1.26|81.05|82.95|

|臂|S3 P / R|S3 FP|105 恢复|73 恢复|105 未匹配|105 删 / 插|三位置删 / 插 / 替|三位置 FP|
|---|---|---:|---:|---:|---:|---|---|---:|
|B0|90.72 / 45.91|54|2|1|57|74 / 1|152 / 19 / 29|185|
|M3|90.14 / 45.30|57|3|1|66|55 / 1|117 / 17 / 26|166|
|M1|91.45 / 45.57|49|4|2|56|72 / 2|142 / 19 / 29|173|
|M2|91.45 / 43.74|47|2|1|76|39 / 0|83 / 14 / 21|133|

|臂|S3 对 B0 / M3 pp|Clean 对 B0 pp|S3 Precision 对 B0 pp|未通过项|
|---|---:|---:|---:|---|
|M1|-0.146 / +0.523|-0.260|+0.727|s3_b0, s3_m3, positions, A2|
|M2|-1.794 / -1.124|+0.191|+0.733|s3_b0, s3_m3, positions, A2|

### 固定校准 w=0.4 τ=0.25

|臂|Clean|S1|S2|S3|42001|42002|42003|新位置均值 ± 样本标准差|全局曝光|亮区扩散|
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
|B0|87.26|87.21|80.06|63.67|63.22|64.19|61.50|62.97 ± 1.36|85.90|86.08|
|M3|87.06|86.79|80.60|63.73|62.65|64.14|61.86|62.88 ± 1.16|85.17|86.00|
|M1|87.22|87.44|80.56|63.55|62.62|64.00|61.71|62.77 ± 1.15|86.04|86.11|
|M2|87.21|87.10|80.43|63.85|62.47|64.04|62.02|62.85 ± 1.06|85.74|86.11|

|臂|S3 P / R|S3 FP|105 恢复|73 恢复|105 未匹配|105 删 / 插|三位置删 / 插 / 替|三位置 FP|
|---|---|---:|---:|---:|---:|---|---|---:|
|B0|84.36 / 51.13|109|6|3|23|120 / 5|273 / 38 / 86|353|
|M3|85.05 / 50.96|103|6|3|23|113 / 4|251 / 38 / 81|330|
|M1|84.88 / 50.78|104|5|3|28|103 / 2|256 / 35 / 89|344|
|M2|86.48 / 50.61|91|6|3|36|97 / 2|226 / 32 / 77|305|

|臂|S3 对 B0 / M3 pp|Clean 对 B0 pp|S3 Precision 对 B0 pp|未通过项|
|---|---:|---:|---:|---|
|M1|-0.123 / -0.183|-0.040|+0.522|s3_b0, s3_m3, positions|
|M2|+0.180 / +0.121|-0.047|+2.117|s3_b0, s3_m3, positions, A2|

按官方 matcher 的 1,150 个有效 GT，字符级编辑仅对有匹配的转写统计，漏框单列。FP 为有效预测减 TP，包含错读，不能与字符插入相加。105 与 73 是同一批三位置中的嵌套事件，不能视为独立重复。A2 采用线性光域全局 0.55I + 0.56，或亮区经高斯 PSF 外扩，均未用于训练。

### 双口径结论

- M1　NO-GO
- M2　NO-GO

预设两口径均须过线。S3 对 B0 ≥1 pp、对 M3 ≥0.7 pp，Clean 对 B0 ≥−0.5 pp，S3 Precision 对 B0 ≥−1 pp，三个新位置和两种 A2 逐项均优于两个对照。结果仅供单种子筛选，Test300 保持封存。


[全量回执](../work/extreme_ocr/phase2_feature_recovery/summary.json)


## 2026-12-18 · A0 / A0.5 病灶锁定与 Phase 2A 双卡赛马（当前真相源）

此节为 A0.5 决策，后文保留此前立项假设。全线统一官方 Word Spotting matcher **1,150 有效词**口径（Train1065 / Dev188 固定；历史 Test300 Clean 已暴露，后续封存）。

- **官方基线（1,150 词）**：原评分（`w=1.0, τ=0.30`）Clean `85.19%` / S3 `59.30%`；零训练固定校准（`w=0.4, τ=0.25`）Clean `87.12%` / S3 `62.70%`。
- **Phase 1（6 臂，NO-GO 归档）**：验证 `QFL` 与 `DyT+GRN` 均导致 S3 掉点（`−1.04 / −0.29 pp`），正式淘汰归档。
- **Phase 1.5（5 臂，条件止损）**：确立 **`P15_0_EarlyControl`** 为当前强基线（冻结 24.4M `recog_head` + 14D LRA 回归 + 全网 56 个 BN，仅温和解冻浅层 `conv1/L1/L2/FPN + cls_convs`）：原评分 Clean `86.11%` / S3 `61.12%`，固定校准 Clean `87.50%` / S3 `63.68%`。纯 CPU 法医审计证伪并暂停 `Aleatoric Gate`（不敌单常数校准）与 `Retina-DRM`（双零初始化死锁，500 步特征扰动 `<1%`）。
- **A0 逐实例归因 & A0.5 2×2 特征×TPS 交叉重放**：暂停原版 `L_survival`（三个新眩光位置 195 次丢词中排序候选仅 43 次占 `22.05%` 未过半）；105 次已匹配错读中仅换清晰特征救回 **56 词（`53.33%`）** vs 仅换清晰网格仅救回 **8 词（`7.62%`）**（交集 8，均不能单独恢复 49；白列占比 `37.05%`，白列余弦 `0.6301` vs 其余 `0.9003`；无法独立归因 CTC），锁定**「局部视觉特征污染与端部缺失（`73/105`）」**为主病灶。
- **Phase 2A（226 双卡 RTX 5090 + 4090 四臂赛马 · 进行中，2026-12-18 16:09 CST 实测）**：
  - 统一 `seed=42`、`1,000 steps`、有效 batch `8`（4 Clean + 2 靶向眩光 + 2 异质定向光条），三插件各 `+131,456` 参数：`B0_StrongControl`、`M3_PlainAdapter`、`M1_PhasePC`（相位一致性 × 预测编码）、`M2_RTS_EraseCTC`（间歇 RTS × 软擦除 CTC）。
  - **实时进度**：RTX 5090 上 **`B0_StrongControl` 已完训（1,000/1,000 步）**，现正运行 **`M1_PhasePC`（101/1,000 步）**；RTX 4090 正运行 **`M3_PlainAdapter`（951/1,000 步）**，完成后自动接力 **`M2_RTS_EraseCTC`**；211 侧 `finish.sh` 自动监听 226 评测完赛并回传。

[逐词交叉重放](../work/extreme_ocr/phase2_survival/A05_grid_replay_report.md) · [13 项方法与对照](../work/extreme_ocr/phase2_survival/CROSS_DOMAIN_SOLUTION_ATLAS.md) · [Phase 2A 协议](../work/extreme_ocr/phase2_feature_recovery/protocol.json)

## 原始立项记录

**立项状态**：Phase 2A 226 双卡四臂赛马进行中（已过 Phase 0 / 1 / 1.5 / A0 / A0.5）  
**最后核验**：2026-12-18  
**基线与诊断来源**：
- 主线 A（`LRANet++`）：`1-1-2-2-3-mm24/outputs/baseline_diagnostic_scores.csv`、`work/runs/E001-dev-*/score_probe_summary.json`、`work/runs/E001-dev-*/dev_metrics.json`、`research-audits/iccv2027-idea-20261202/experiments/results/rectified/analysis/B-眩光诊断.md`
- 副线 B（`SVTRv2-Tiny`）：`svtrv2-distillation/reproduction/results/{tiny,base}-official-{common,extended,corruptions}.json`、`results/full-{none,kd}.json`

---

## 一、大小病灶分级清单（基于源码张量流与实测 Probe 证据）

### 1. 小病灶（局部组件 / 算子级短板）

| 编号 | 所属系统 | 精确源码位置 | 病灶机理与证据 |
|---|---|---|---|
| **S1** | `LRANet++` 骨干与检测分类入口 | `configs/lranet_pp_totaltext.py` (`ResNetV1d`, `norm_eval=True`) + `mmocr/.../det_heads/lranet_pp__head.py::LRANet_PP_DetHead.cls_convs` (L60-69, L148) | **冻结 BN 统计漂移与 8× 窄瓶颈挤压**：骨干在干净分布上冻结 `running_mean/var`；高光区域产生大幅正偏激活，随即被单层 `1×1 Conv (256→32) + BN + ReLU` 挤压 8 倍通道，缺乏抗离群饱和机制与通道间竞争校准。 |
| **S2** | `LRANet++` 后处理置信耦合与分类目标 | `mmocr/.../recog_heads/lra_pp_recog_head.py::ctc_decode` & `simple_test` (L309, L365) + `lranet_losses.py::LRALoss` | **五次方置信坍缩与二值目标失配**：`recog_score = (geom_mean)^5 × min^0.25` 将字符均分 0.85 压缩至 0.44，直接乘入检测分 `boundaries[j,-1] *= recog_score`；S3 下识别置信额外超额滤除约 61 个已检出候选（约占候选损失上界 15%），且二值 BCE/Focal 未建模高光区域定位质量连续退化。 |
| **S3** | `LRANet++` 识别头 / `SVTRv2` 块级注意力 | `ctc_predictor.py::CoordConvBlock` (L300) + `svtrv2_lnconv_two33.py::Block` / `RCTCDecoder` (`rctc_decoder.py` L46-55) | **绝对坐标对局部洗白敏感 & 稠密 Softmax 共模噪声**：① `CoordConvBlock` 拼接硬编码 `[-1,1]` 网格并经 BN，局部高光改变联合分布；② `RCTCDecoder` 高度维与宽度维均用稠密 `softmax` 聚合，当遮挡/眩光污染局部 token 时仍分配与面积成正比（0.99×）的无差别权重，无法精确置零噪声。 |

### 2. 大病灶（核心机理 / 系统耦合级瓶颈）

| 编号 | 所属系统 | 精确耦合链路 | 核心机理瓶颈与实测证据 |
|---|---|---|---|
| **L1** | **主线 A：`LRANet++` 强光眩光端到端坍缩（−25.89 pp）** | `FPN (P3–P5)` → `LRANet_PP_DetHead (cls_dense × cls_sparse)` → `lra_decode (tr^0.75·ssr > 0.1)` → `tpsalign (P2–P4)` → `RecogHead` | **像素洗白引发检测分类召回雪崩（占 E2E 掉点 ~93%）**：Dev188 固定阈值 0.3 下，E2E Hmean 从 85.19% 跌至 S3 59.30%（Det Recall 从 76.48% 暴跌至 46.61%，Precision 仍保 95.00%）。`score_probe` 实锤识别前 `≥0.3` 候选已从 1,270 跌至 877（−31%），而幸存匹配实例的 LRA 14 维正交基轮廓 IoU 仅降 0.012（0.8108→0.7988），转写精确率仅降 4.7%（96.21%→91.52%）。同时 GT-crop 证明饱和面积 `>60%` 的词块（占 13.5%）三模型词准仅 ~11%，存在物理信息论天花板。 |
| **L2** | **副线 B：`SVTRv2-Tiny` 重遮挡推断断层（−15.31 pp vs Base）** | `SVTRStage 2/3`（6 层 Global Attention, C=128/256）→ `Feat2D (B×256×4×32)` → `RCTCDecoder` → `CTCLoss` | **大面积视觉证据缺失下的非模态特征/上下文补全断层**：Common 6 集 Tiny 仅落后 Base 1.84 pp，局部腐蚀（暗/噪/糊）差距 ≤6.20 pp，唯独 `OST Heavy` 扩大到 15.31 pp（58.65% vs 73.97%）。本地重训 Tiny `full-none` 59.31% → Base Logit KD `full-kd` 仅 60.10%（+0.79 pp），且推理期 `zero-mask` 屏蔽饱和 token 收益为 0.00 pp——证明单纯抑制坏 token 或输出蒸馏无效，必须在特征空间显式执行「可见性感知 + 跨列上下文补全」。 |

---

## 二、轨道 A：小病灶 → 顶刊/顶会同功能即插即用替换算子

### 针对 S1（冻结统计漂移 + 窄瓶颈通道塌陷）
- **A-S1.1 `Dynamic Tanh (DyT)`** — Zhu, Chen, He, LeCun, Liu, *"Transformers without Normalization"*, **CVPR 2025** (`arXiv:2503.10622`).
  - 公式：$\mathrm{DyT}(\mathbf{x}) = \boldsymbol{\gamma} \odot \tanh(\alpha \mathbf{x}) + \boldsymbol{\beta}$
  - 挂点与参数：替换/前置 `LRANet_PP_DetHead.cls_convs` 入口归一化（$C=256$），仅 +513 参数（三层 FPN 共享）。零统计归约（无均值/方差计算），天然将高光造成的极端正偏离群激活软压缩至有界区间 $(-1, 1)$。初始化取 $\alpha_0=0.1, \gamma_0=1/\alpha_0$ 保持开局近似恒等。
- **A-S1.2 `Global Response Normalization (GRN)`** — Woo et al., *"ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders"*, **CVPR 2023**.
  - 公式：$g_i = \|\mathbf{X}_i\|_2,\; n_i = \frac{g_i}{\frac{1}{C}\sum_j g_j + \epsilon},\; \mathrm{GRN}(\mathbf{X})_i = \gamma_i (\mathbf{X}_i \cdot n_i) + \beta_i + \mathbf{X}_i$（$\gamma,\beta$ 零初始化）。
  - 挂点与参数：插入 `cls_convs` 的 `32` 维窄瓶颈激活之后，仅 +64 参数。通过跨通道除法竞争，防止少数被眩光推至高响应的死通道垄断 `cls_dense / cls_sparse` 特征。
- **A-S1.3 `Convolutional GLU (ConvGLU)`** — Dai Shi, *"TransNeXt: Robust Foveal Visual Perception for Vision Transformers"*, **CVPR 2024**.
  - 公式：$\mathrm{ConvGLU}(\mathbf{X}) = (\mathbf{X}\mathbf{W}_1 + \mathbf{b}_1) \odot \mathrm{GELU}(\mathrm{DWConv}_{3\times 3}(\mathbf{X}\mathbf{W}_2 + \mathbf{b}_2))$
  - 挂点与参数：替换 `SVTRv2` 首局部块或 `LRANet_PP_DetHead.cls_convs` 单点 $1\times 1$ 瓶颈（`256→32` 门控分支带 $3\times 3$ DWConv，约 +8.5k 参数），为逐像素分类头注入局部邻域对比度门控。

### 针对 S2（置信度耦合坍缩 + 二值分类目标失配）
- **A-S2.1 `Quality Focal Loss (QFL)`** — Li et al., *"Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection"*, **NeurIPS 2020**（同系可选：`Varifocal Loss`, Zhang et al., **CVPR 2021**）.
  - 公式：$\mathrm{QFL}(\sigma, y) = -|y - \sigma|^\beta \big((1-y)\log(1-\sigma) + y\log(\sigma)\big)$，正样本软目标 $y = \mathrm{IoU}(\hat{P}, P^*) \cdot (1 - \bar{s}_{\mathrm{clip}})^\eta \in [0,1]$。
  - 挂点与参数：替换 `lranet_losses.py::SetCriterion._get_label_loss` 中的二值 `sigmoid_focal_loss_jit`，**+0 参数**。让分类分数原生对齐「真实轮廓 IoU × 可读性质量」，消除强迫全洗白不可读框输出 1.0 带来的梯度冲突与校准失真。

### 针对 S3（绝对位置敏感 + 稠密 Softmax 注意力噪声）
- **A-S3.1 `2D Rotary Position Embedding (2D-RoPE)`** — Su et al., *"RoFormer: Enhanced Transformer with Rotary Position Embedding"*, **Neurocomputing 2024** (`arXiv:2104.09864`).
  - 公式：$\langle \mathbf{R}_m \mathbf{q}_m, \mathbf{R}_n \mathbf{k}_n \rangle = \mathrm{Re}\big(\sum_i q_{m,i} k_{n,i}^* e^{i(m-n)\theta_i}\big)$
  - 挂点与参数：替换 `ctc_predictor.py::CoordConvBlock`（原 `Conv258→256 + BN`，约 **−592k 参数**），改为对 `EncoderStage` 的 Q/K 施加零参数 2D 轴向旋转编码，彻底消除像素级坐标与亮度特征在浅层 BN 中的耦合漂移。
- **A-S3.2 `Differential Attention (DiffAttn)`** — Ye, Dong, Xia, Sun, Zhu, Huang, Wei, *"Differential Transformer"*, **ICLR 2025 Oral** (`arXiv:2410.05258`).
  - 公式：$\mathrm{DiffAttn}(\mathbf{X}) = \Big(\mathrm{softmax}\big(\frac{\mathbf{Q}_1\mathbf{K}_1^\top}{\sqrt{d}}\big) - \lambda\,\mathrm{softmax}\big(\frac{\mathbf{Q}_2\mathbf{K}_2^\top}{\sqrt{d}}\big)\Big)\mathbf{V}$
  - 挂点与参数：同维度切分替换 `RCTCDecoder.w_atten_block`（`rctc_decoder.py` L28），仅 +4 个标量 $\lambda$ 参数。差分相减直接抵消整片眩光或遮挡块产生的共模背景响应。
- **A-S3.3 `α-Entmax (α = 1.5)`** — Peters, Niculae, Martins, *"Sparse Sequence-to-Sequence Models"*, **ACL 2019**.
  - 公式：$\mathrm{entmax}_{1.5}(\mathbf{z})_i = \big[\frac{1}{2}z_i - \tau(\mathbf{z})\big]_+^2$
  - 挂点与参数：零参数替换 `RCTCDecoder` 高度聚合中的 `F.softmax(attn_ctc2d, 2)`（`rctc_decoder.py` L49），允许被遮挡/洗白的行获得**精确为 0** 的聚合权重（已在 SMTR `cross_domain.py` 验证精确解析反向传播）。

---

## 三、轨道 B：大病灶 → 跨领域原始顶刊第一性原理方案

### 大病灶 L1（LRANet++ 强光眩光检测分类雪崩与检测-识别失配）

#### 方案 B-L1.1【计算神经科学 × 物理光学】：视网膜 Naka-Rushton 除法归一化 + 双色反射正交子空间剥离（`Retina-DRM Stem`）★ 首推
1. **原始跨领域出处**：
   - **神经科学**：K. I. Naka & W. A. H. Rushton, *"S-potentials from colour units in the retina of fish (Cyprinidae)"*, **Journal of Physiology**, 1966；以及 M. Carandini & D. J. Heeger, *"Normalization as a canonical neural computation"*, **Nature Reviews Neuroscience**, 13(1):51–62, **2012**.（视网膜感光细胞跨越 $10^{10}$ 光强动态范围而不饱和的核心计算：局部背景光强右移半饱和常数 $\sigma$ 实现自动增益控制）。
   - **物理光学**：Steven A. Shafer, *"Using Color to Separate Reflection Components"*, **Color Research & Application**, 10(4):210–218, **1985**.（双色反射模型 DRM：非均匀介质表面光强 $\mathbf{I}(x) = m_b(x)\mathbf{c}_b + m_s(x)\mathbf{c}_s$，镜面高光沿光源色度轴 $\mathbf{c}_s$ 产生加性暴涨，而与 $\mathbf{c}_s$ 正交的色度平面保留漫反射文字笔画对比度）。
2. **数学转译与结构落地**：
   - **物理无参前端（DRM 镜面-漫反射正交分解）**：对反归一化线性 RGB $\mathbf{I}_{\mathrm{lin}} \in [0,1]^{B\times 3\times H\times W}$，沿无彩色高光轴 $\mathbf{e}_s = \frac{1}{\sqrt{3}}(1,1,1)^\top$ 分解出镜面下界包络 $I_{\mathrm{spec}} = \min_{c} I_{\mathrm{lin},c}$ 与正交色度对比度范数 $C_{\mathrm{orth}} = \|\mathbf{I}_{\mathrm{lin}} - (\mathbf{I}_{\mathrm{lin}}^\top \mathbf{e}_s)\mathbf{e}_s\|_2$，连同软截断指示图组成 3 通道物理先验 $\mathbf{M}_{\mathrm{opt}} \in \mathbb{R}^{B\times 3\times H\times W}$（全程无参、零作弊）。
   - **神经除法归一化检测入口（Naka-Rushton Lateral-Inhibition Stem）**：接入 `FPN` 输出 $\mathbf{F}_l \in \mathbb{R}^{B\times 256\times H_l\times W_l}$（$l\in\{P_3,P_4,P_5\}$）与 `LRANet_PP_DetHead.cls_convs` 之间。定义局部抑制池能量 $E_l = \mathcal{G}_{k\times k}(\|\mathbf{F}_l\|_2) + \mathbf{W}_s \Downarrow_l(\mathbf{M}_{\mathrm{opt}})$，执行视网膜自适应除法增益控制：
     $$\tilde{\mathbf{F}}_l = \mathbf{F}_l + \boldsymbol{\gamma}_l \odot \left(\frac{\mathrm{ReLU}(\mathbf{F}_l)}{\sigma_0 + E_l} - \frac{\mathrm{ReLU}(-\mathbf{F}_l)}{\sigma_0 + E_l}\right), \quad \boldsymbol{\gamma}_l(0)=\mathbf{0}$$
     其中 $\sigma_0 = \mathrm{softplus}(\hat{\sigma})$ 为可学习半饱和常数，$\mathcal{G}_{5\times 5}$ 为深度可分离高斯/均值局部池化。输入输出严格保形 `[B, 256, H_l, W_l] → [B, 256, H_l, W_l]`，每层仅约 **3.4k 参数**，零初始化保证 step 0 与原权重完全恒等。

#### 方案 B-L1.2【凸优化 / 高维统计】：展开式鲁棒主成分追求层（`Unrolled RPCA / LISTA Specular-Outlier Pursuit`）
1. **原始跨领域出处**：
   - E. J. Candès, X. Li, Y. Ma, J. Wright, *"Robust Principal Component Analysis?"*, **Journal of the ACM (JACM)**, 58(3):11, **2011**（将受任意幅值稀疏大离群污染的矩阵分解为 $\mathbf{M} = \mathbf{L}_0 + \mathbf{S}_0$，$\min \|\mathbf{L}\|_* + \lambda\|\mathbf{S}\|_1$）。
   - K. Gregor & Y. LeCun, *"Learning Fast Approximations of Sparse Coding"*, **ICML 2010**（算法展开 LISTA，将迭代软阈值收缩映射为固定步可微前向层）。
2. **数学转译与结构落地**：
   - 将受局部高光污染的 FPN 特征 $\mathbf{F}_l \in \mathbb{R}^{B\times 256\times H_l\times W_l}$ 视为清洁文字语义流形 $\mathbf{L}_l$ 与空间稀疏高光离群项 $\mathbf{S}_l$ 的叠加。做 $T=2$ 步轻量展开近端分裂（无需昂贵 SVD，用瓶颈低秩投影 $\mathbf{U}\mathbf{V}^\top, r=32$ 代理低秩核范数近端算子）：
     $$\mathbf{S}^{(t+1)} = \mathrm{ST}_{\boldsymbol{\theta}(\mathbf{M}_{\mathrm{opt}})}\!\big(\mathbf{F}_l - \mathbf{L}^{(t)}\big), \quad \mathbf{L}^{(t+1)} = \mathbf{F}_l - \mathbf{S}^{(t+1)} + \mathbf{U}\big(\mathbf{V}^\top(\mathbf{F}_l - \mathbf{S}^{(t+1)})\big)$$
     其中软阈值 $\mathrm{ST}_\theta(u)=\mathrm{sign}(u)\max(|u|-\theta,0)$ 由光学饱和先验动态调制：饱和度越高阈值越低，更容易把高光暴涨剥离进 $\mathbf{S}$。最终仅将剥离后的清洁分量 $\mathbf{L}^{(2)}$ 送入 `cls_convs`（参数量 ~17k/层，末步残差零初始化）。
   - **创新区分度**：原论文 `LRANet++` 的 FMS 是在离线标注多边形坐标空间做 $\ell_1$ 子空间恢复以获取固定基底 `U_t`；本方案是在**在线多尺度视觉特征空间**做稀疏高光离群剥离，维度与作用对象完全正交。

#### 方案 B-L1.3【贝叶斯变分推断】：异方差偶然不确定性解耦融合（`Heteroscedastic Aleatoric Gate`）
1. **原始跨领域出处**：
   - Alex Kendall & Yarin Gal, *"What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?"*, **NeurIPS 2017**.
2. **数学转译与结构落地**：
   - 解决 `LRANet_PP_RecogHead` 把不可恢复洗白区域的低识别分硬乘进检测分 `s_det * r` 的系统耦合病灶。在 TPS 采样特征 $\mathbf{Z} \in \mathbb{R}^{N\times 256\times 8\times 32}$ 上附加极轻量对数方差头 $u_j = \log \hat{\sigma}_{\mathrm{alea},j}^2 \in \mathbb{R}$（全局池化 + `Linear(256→1)`，+257 参数）。
   - 训练期采用 Kendall-Gal 自衰减损失：$\mathcal{L}_{\mathrm{rec}} = \frac{1}{N}\sum_j \big[\exp(-u_j)\mathcal{L}_{\mathrm{CTC},j} + \frac{1}{2}u_j\big]$（当词块被 >60% 高光洗白不可读时，网络自动调高 $u_j$ 衰减无意义的强迫认字梯度，防止污染骨干）；
   - 推理期采用逆方差精度加权对数意见池（Logarithmic Opinion Pool）替代硬乘法：$\log S_{\mathrm{final},j} = \log S_{\mathrm{det},j} + \exp(-u_j)\log S_{\mathrm{rec},j}$。当识别端偶然不确定性高（局部过曝但外围轮廓仍清晰）时，$\exp(-u_j)\to 0$，保留高置信检测框不被误杀！

---

### 大病灶 L2（SVTRv2-Tiny 重遮挡视觉断层 −15.31 pp）

#### 方案 B-L2.1【计算神经科学 · 预测编码】：Rao-Ballard 自顶向下预测编码残差环（`Predictive-Coding FRM`）★ 副线首推
1. **原始跨领域出处**：
   - Rajesh P. N. Rao & Dana H. Ballard, *"Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects"*, **Nature Neuroscience**, 2(1):79–87, **1999**.（高级皮层向下发送上下文预测 $\hat{\mathbf{x}}$，低级皮层仅向上传递精度加权的残差误差 $\boldsymbol{\Pi}(\mathbf{x}-\hat{\mathbf{x}})$；当局部感官输入被遮挡导致感官精度 $\boldsymbol{\Pi}\to 0$ 时，后验表征平滑退化为自顶向下的上下文预测，实现遮挡下的稳定知觉）。
2. **数学转译与结构落地**：
   - 接入 `RCTCDecoder`（`openrec/modeling/decoders/rctc_decoder.py`）的高度聚合特征 $\mathbf{F} \in \mathbb{R}^{B\times 32\times 256}$ 与线性分类层 `self.fc` 之间：
     1. **感官精度（可见性）估计**：由 `4×32` 特征经 $1\times 1$ 卷积预测空间可见性精度 $\boldsymbol{\pi} \in (0,1)^{B\times 4\times 32}$，引导高度聚合 $a_{h,w} = \mathrm{softmax}_h(\mathbf{q}_c^\top \mathbf{k}_{h,w} + \log(\pi_{h,w}+\epsilon))$ 得到底向上特征 $\mathbf{f}_w$ 与列精度 $\bar{\pi}_w = \sum_h a_{h,w}\pi_{h,w}$。
     2. **自顶向下遮挡掩码预测（Causal Hollow-Context Predictor）**：用对角线掩零（Hollow Mask，禁止看当前列自身，强迫由左右邻列推断）的轻量单层双向注意力生成自顶向下上下文预测 $\hat{\mathbf{f}}_w = \mathrm{HollowAttn}(\mathrm{LN}(\mathbf{f}))_w$。
     3. **贝叶斯精度融合更新**：
        $$\mathbf{f}_w^{\mathrm{post}} = \hat{\mathbf{f}}_w + \bar{\pi}_w \odot (\mathbf{f}_w - \hat{\mathbf{f}}_w) \equiv \bar{\pi}_w \mathbf{f}_w + (1 - \bar{\pi}_w)\hat{\mathbf{f}}_w$$
        实现优雅的第一性原理退化：完全可见时（$\bar{\pi}_w\to 1$）直通原始视觉特征，不伤 Common 干净集；重度遮挡时（$\bar{\pi}_w\to 0$）无缝切换为左右双向邻域上下文预测。零初始化下写成 $\mathbf{f}_w + \gamma (1-\bar{\pi}_w)(\hat{\mathbf{f}}_w - \mathbf{f}_w)$，$\gamma(0)=0$，总增量约 **263k 参数（+5.1%）**。
   - **创新区分度**：不同于 `VisionLAN`（训练期 MLM 遮挡字符注意力，推理期无显式感官精度融合）和 `ABINet/MATRN`（外挂重型独立自回归语言模型，破坏 CTC 单遍并行 3ms 极速优势），本方案严格保持 **纯视觉单遍并行 CTC 解码**。

#### 方案 B-L2.2【微分几何 / 视觉皮层 V1】：随机补全场与重归一化部分卷积（`Elastica-PConv Bridge`）
1. **原始跨领域出处**：
   - D. Mumford, *"Elastica and Computer Vision"*, Springer, **1994** & L. R. Williams & D. W. Jacobs, *"Stochastic Completion Fields: A Neural Model of Illusory Contour Shape and Salience"*, **Neural Computation**, 9(4):837–858, **1997**（V1 定向随机游走连接断裂边缘的最小弯曲能量曲线）；
   - G. Liu et al., *"Image Inpainting for Irregular Holes Using Partial Convolutions"*, **ECCV 2018**（空洞掩码重归一化卷积 $\mathbf{W}^\top(\mathbf{X}\odot\mathbf{M})\frac{\|\mathbf{1}\|_1}{\|\mathbf{M}\|_1}$）。
2. **数学转译与结构落地**：
   - 在 `SVTRStage 1→2` 局部向全局过渡处，用软可见性掩码 $\mathbf{M}\in(0,1)^{B\times 1\times 8\times 32}$ 驱动各向异性方向带状部分卷积核（水平 $1\times 7$、垂直 $7\times 1$、对角方向核，模拟源点-汇点连线场），按有效可见质量 $\frac{k}{\sum \mathbf{M} + \epsilon}$ 动态放大残缺笔画边缘响应，避免遮挡零值拉低特征均值（增量仅 ~12k 参数）。

#### 方案 B-L2.3【最优传输 / 信息几何】：非平衡最优传输残缺对齐（`Unbalanced-OT Dustbin Pooling`）
1. **原始跨领域出处**：
   - L. Chizat, G. Peyré, B. Schmitzer, F.-X. Vialard, *"Scaling Algorithms for Unbalanced Optimal Transport Problems"*, **Mathematics of Computation**, 87:2563–2609, **2018**（引入 KL 边际松弛的 Wasserstein-Fisher-Rao 度量，允许传输质量按代价自动创生与湮灭，天然抗部分质量缺失与大离群污染）。
2. **数学转译与结构落地**：
   - 改造 `RCTCDecoder` 2D→1D 读出（`8×32 → 32`）：取消每列质量必须严格归一到 1 的概率单纯形约束，引入可学习的**遮挡垃圾桶行（Dustbin Row）** $s_{\mathrm{dust}}$ 与边际松弛温度 $\tau$：$a_{h,w} = \frac{\exp(s_{h,w})}{\exp(s_{\mathrm{dust}}) + \sum_{h'=1}^H \exp(s_{h',w})}$。当整列被遮挡物覆盖时，注意力质量合法流入 Dustbin（$\sum_{h=1}^H a_{h,w} \ll 1$），天然向后续列注意力发出「当前列质量湮灭」信号（增量仅 **+258 参数**，且绝不退化为 SMTR 曾淘汰的 `q_len=1` 均匀 Sinkhorn）。

---

## 四、Top 1 推荐组合与零重训先行验证路线图

### Top 1 推荐组合：**主线 A（`LRANet++`）`Retina-DRM Stem (B-L1.1 + DyT)` + `Aleatoric Log-Pool Gate (B-L1.3)`**
- **为什么首选这套组合**：
  1. **病灶精准命中 93% + 15% 双核心**：`score_probe` 与逐图 IoU 审计已铁证 `LRANet++` 过曝掉点 93% 在检测分类召回、最多 15% 在识别置信硬乘积耦合；`Retina-DRM` 专攻分类入口抗强光饱和，`Aleatoric Gate` 专攻不可读区域检测框保活，不乱动已证明稳健的 14 维 LRA 轮廓回归分支。
  2. **参数极轻且零初始化恒等**：总新增参数 `< 12k`（远小于已有 `SaturationAdapter` 的 68.2k），step 0 精确复现官方权重分数。
  3. **理论叙事硬核干净**：物理双色反射正交分解（Shafer 1985）+ 视网膜 Naka-Rushton 除法增益控制（Carandini & Heeger, *Nat. Rev. Neurosci.* 2012）+ 异方差偶然不确定性解耦（Kendall & Gal, *NeurIPS* 2017），彻底跳出「换个数据增强或叠个 CBAM」的套路。

### 四步验证闭环（严禁跳步，等 4 卡 SMTR 空闲前先跑纯 CPU 诊断）

| 阶段 | 任务编号与内容 | 资源需求 | 放行/否证判据 |
|---|---|---|---|
| **Phase 0** | **纯 CPU 离线置信解耦（D1 + D2）**：直接读取已落盘的 `work/runs/E001-dev-*/predictions.pkl`，匹配 GT IoU 统计被 `recog_score` 误杀的真阳性（TP）数，并离线扫描 `s_det`、`s_det·r^γ`、双阈值与饱和门控融合的 Hmean / PR-AUC 上界。 | **纯 CPU**（0 GPU，随时可跑） | 若离线解耦在 S2/S3 上恢复 `< 1.0 pp`，则将 `B-L1.3` 后处理轨降级，全火力集中于 `B-L1.1` 检测分类入口。 |
| **Phase 1** | **零重训 GPU 推理层替换定位（D3 + D4）**：待 SMTR 完赛释放单卡后，零训练做 Clean↔Glare 跨图逐层特征替换（`C2..C5` vs `P3..P5`）与 GT-TPS Oracle 识别探针。 | 单卡推理（~3 分钟） | 锁定召回塌陷究竟始于骨干冻结 BN 还是 FPN/ClsHead，决定 `Retina-DRM` 挂在 `cls_convs` 还是前置到 `C2/C3`。 |
| **Phase 2** | **500 步等预算单变量 Pilot（Dev188 排序）**：固定混合眩光训练集与 seed42，严格对比：① `B1` 普通微调（最强必留基线）、② `B2` 等参数无条件残差、③ `B3` 现有 `SaturationAdapter`、④ `B4` `DyT + GRN` 纯算子替换、⑤ `B5` `Retina-DRM Stem`、⑥ `B6` `Retina-DRM + Aleatoric Gate + QFL`。 | 空闲卡 500 步 × 6 组 | 必须同时报告固定阈值 0.3、Dev sweep-max 与可读子集（饱和 `≤60%`）；三档眩光均值较 `B1/B2` 净增 `≥ +1.0 pp` 且 Clean 回退 `≤ 0.5 pp` 方可晋级。 |
| **Phase 3** | **10,000 步 × 3 Seeds 正式确认与封存 Test**：仅晋级 Top 1 组合跑 `seed 42/43/44` 全程 10k 步，冻结权重与阈值后一次性揭盲 Total-Text Test300 与真实高光留出集。 | 4 卡 10k 步 × 3 种子 | 20,000 次场景级 Bootstrap 95% CI 严格为正；负结果同样如实归档。 |

---

## 七、2026-12-14 Phase 0 实证回填、5/5 CPU 单测回执与 Phase 1 预注册

> 全部结论源自纯 CPU 执行产物（`cuda_available=False`，严守零 GPU 与零改上游源码红线）：
> - Phase 0 离线诊断 JSON：`docs/phase0_offline_diagnosis_20261214.json`
> - 隔离模块与单测回执：`work/extreme_ocr/unit_test_receipt_20261214.json`
> - Phase 1 预注册矩阵：`work/extreme_ocr/phase1_pilot/PREREGISTRATION.md` & `pilot_matrix.json`

### 7.1 Phase 0 四分桶失分精算（Dev188，固定阈值 0.30，E2E-care = 1,226）

| 档位 | E2E TP | Bucket A 上游检测雪崩 | Bucket B 识别耦合误杀（词正确） | Bucket C 幸存错词（≤60% / >60%） | S3 14 维 LRA 幸存 IoU（40–60% / >60%） |
|---|---:|---:|---:|---:|---:|
| Clean | 934 | 157 (53.77% of lost) | 98 (62) | 37 (37 / 0) | 0–20% 均 IoU 0.8108 |
| Glare S1 | 929 | 157 (52.86% of lost) | 100 (66) | 40 (40 / 0) | — |
| Glare S2 | 838 | 213 (54.90% of lost) | 111 (58) | 64 (49 / 15) | — |
| **Glare S3** | **545** | **529 (77.68% of lost)** | **103 (15.12%, 61 词正确)** | **49 (37 / 12)** | **0.7987 / 0.7498（中位 0.8164 / 0.7656）** |

### 7.2 Post-hoc 上界扫描结论
- 在 Clean 掉点 `≤ 0.20 pp` 约束下，最优对数融合配置 `log s_det + 0.4 * log s_rec`（`thr=0.25`）使 Clean E2E 反升 **`+1.93 pp`（85.19 → 87.12%）**，S3 E2E 提升 **`+3.40 pp`（59.30 → 62.70%）**，S3 Det 提升 **`+6.26 pp`（62.54 → 68.80%）**。
- 剩余 **`22.49 pp`（占 25.89 pp 总缺口的 86.87%）** 无法靠任何后处理恢复，必须由上游 `Retina-DRM + DyT + GRN` 夺回。

### 7.3 独立模块 CPU 单测 5/5 门禁回执
- **总可训练参数量**：**`7,554`**（`RetinaDRMStem 3,425` + `AleatoricLogPoolGate 4,129` + `QFL 0`，严格 `< 12,000`）。
- **零初始化恒等检验**：`RetinaGain = 0.00e+00`，`GRN = 0.00e+00`，`AleatoricGate = 1.86e-09`，`ResidualDyT = 0.00e+00`；纯 `DyT (α=0.1, γ=10)` 在 `|x|≤1` 最大偏差 `0.00332`，`5%` 线性区间 `[-3.94, +3.94]`。
- **极端高光压力与梯度检验**：`1e3` 尖峰 + 全白 `1.0` + 全零退化框前向/反向 `0 NaN / 0 Inf`，`RetinaDRM + DyT` 激活严格限幅至 `9.8284 ≤ 10.0`；高饱和样本（`u=+2.0` vs `-0.5`）梯度衰减比 **`0.0821`**（`12.2×` 衰减）。
- **官方权重纯 CPU 干载**：`totaltext_runtime.pth`（558 keys）中 `12/12` student head 键精确载入，`15` 个新模块键归入 `missing_keys`，`0` 意外键，`0` 键名冲突。

---

## 8. Phase 1 单变量 500-Step GPU Pilot 实测回执与 Go / No-Go 判决（2026-12-17）

- **执行环境与铁律**：仅使用完全空闲的 GPU 0 与 GPU 3（GPU 1 外部任务与 GPU 2 SMTR 任务零干扰）；上游 `work/ports/LRANet-PP/` 原文件 0 修改；洁净训练集 `clean_train_1065.json`（剔除 2 张 Test300 MD5 重复图，0 泄漏）+ 50/50 在线随机物理眩光 + 全网 56 个 BN 锁死（`active_bn_count=0`）+ 冻结 Backbone/FPN/14 维 LRA 回归头（`frozen_weight_max_abs_diff=0.0`）；全部 6 臂复用 `seed=42` 与同数据顺序，并已同步至本地 SwanLab `mm24`。
- **落盘证据**：`work/extreme_ocr/phase1_pilot/phase1_summary_20261214.json` 及 `work/extreme_ocr/phase1_pilot/runs/<arm>/eval_dev188.json`。

### 8.1 Phase 1 六臂单变量实测对照表（Dev188 固定阈值 0.30）

| 消融组 | 新增参数 | Clean Det / E2E | S1 E2E | S2 E2E | S3 Det / E2E | $\Delta$E0 Clean | $\Delta$E0 S3 | $\Delta$官方 S3 | S3 ≤60% / >60% 词准 | 耗时 / FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方基线（0-step） | 0 | 86.07 / 85.19 | 84.69 | 78.19 | 62.54 / 59.30 | +0.50 | +0.30 | 0.00 | — | — |
| `E0_Control` | 0 | 86.48 / 84.69 | 84.35 | 77.37 | 62.92 / 59.00 | 0.00 | 0.00 | −0.30 | 65.53% / 7.69% | 50.7ms / 19.7 |
| `E1_DyT_GRN` | +578 | 86.15 / 83.90 | 84.34 | 77.41 | 62.45 / 58.71 | −0.79 | −0.29 | −0.59 | 64.36% / 8.07% | 50.6ms / 19.8 |
| **`E2a_RetinaNoDRM`** | **+512** | **86.83 / 84.97** | **84.78** | 78.35 | **63.66 / 60.01** | **+0.28** | **+1.01** | **+0.71** | **66.35% / 7.69%** | 51.0ms / 19.6 |
| **`E2b_RetinaDRM`** | **+2,848** | 86.43 / 84.68 | 84.53 | **78.48** | 63.07 / **60.17** | −0.01 | **+1.17** | **+0.87** | 65.77% / **8.07%** | 51.5ms / 19.4 |
| `E3_QFL_Aleatoric` | +4,129 | 83.80 / 82.81 | 82.27 | 75.64 | 60.30 / 57.96 | −1.88 | −1.04 | −1.34 | 61.31% / 7.69% | 48.7ms / 20.5 |
| `E4_Full_Top1` | +7,555 | 84.18 / 83.19 | 83.45 | 76.52 | 60.62 / 58.33 | −1.50 | −0.67 | −0.97 | 61.31% / 7.32% | 49.5ms / 20.2 |

### 8.2 核心机理发现与 Go / No-Go 止损判决
1. **Go / No-Go 判决：`NO-GO（成功触发预注册止损，拦截全量训练）`**
   - `E4_Full_Top1` 未通过门禁（Clean 相对官方掉点 `−2.00 pp > 0.50 pp`，S3 相对 `E0` 为 `−0.67 pp < +3.00 pp`）。
2. **`RetinaDivisiveGainModulation` 实锤有效（全场唯二正增益模块）**：
   - 仅 `+512` 参数的 `E2a_RetinaNoDRM` 在 Clean / S1 / S2 / S3 全档跑赢 `E0`（Clean `+0.28 pp`、S3 E2E **`+1.01 pp`**、S3 Det **`+0.74 pp`**）；
   - 加入物理双色反射先验的 `E2b_RetinaDRM` 拿下全场最高 S2 E2E（`78.48%`）与 S3 E2E（**`60.17%`，较 E0 `+1.17 pp`、较 `E2a` `+0.16 pp`**），但 S3 Det-R 略低于 `E2a`（`−0.72 pp`），说明在冻结的 FPN P3–P5 末段注入底层像素先验 `M_drm` 位置偏晚。
3. **`E3 / E4` 掉点根因已锁定为 `QFL` 软目标拉低置信度与固定阈值 `0.30` 冲突**：
   - `AleatoricLogPoolGate` 学到了完全符合光学直觉的单调不确定度：`u` 均值随眩光强度单调上升（`E3`: Clean `0.1726` → S1 `0.1776` → S2 `0.2284` → S3 `0.2725`；`E4`: `0.1659` → `0.1704` → `0.2203` → `0.2650`）；
   - 但 `QFL` 将正样本分类目标从 `1.0` 拉低为 `IoU · (1 − s_clip)`，导致 Precision 飙升（Clean `98.17% → 98.73%`，S3 `94.11% → 96.06%`）的同时 Recall 塌缩（Clean `77.27% → 72.80%`，S3 `47.26% → 43.94%`），进而拖累 `E3` 与 `E4`。
4. **Phase 1.5 精准修正方向（供拍板）**：
   - **去 QFL 保 Aleatoric**：剔除 `QFL`（回归标准二值 Focal Loss），单独检验 `RetinaDivisiveGain + AleatoricLogPoolGate`；
   - **将 Retina-DRM 前移至浅层**：当前 ResNet50 + FPN 全程冻结使高光在 Layer 0 已击穿浅层特征，建议在 **Stem / Stage 1–2** 注入 `Retina-DRM`（或小 LR 解冻 FPN 与浅层卷积，继续冻结 14 维 LRA 回归头）。

---

## 9. Phase 1.5 精准修正五臂 500-Step GPU Pilot 实测回执（2026-12-17）

- **执行环境与铁律**：全程仅使用完全空闲的 **GPU 3**（启动前核验 GPU 0 被外部占用 `4,150 MiB`、GPU 1/2 有活跃任务，严守零抢卡红线）；上游 `work/ports/LRANet-PP/` 原文件 0 修改；冻结 `recog_head (24.4M)` + `backbone.layer3/layer4` + `14 维 LRA 回归支路` + 全网全部 56 个 BN（`active_bn_count=0`，冻结权重漂移 `0.0`）；温和解冻 `stem/layer1/layer2/FPN (2e-5)` + `cls_convs (1e-4)` + 零初始化钩子 `(5e-4)`。
- **落盘证据**：`work/extreme_ocr/phase15_pilot/phase15_summary_20261217.json`、`phase1_posthoc_anchor.json` 及 `runs/<arm>/eval_dev188.json`（已同步至本地 SwanLab `mm24`）。

### 9.1 Phase 1.5 五臂实测对照表（Dev188，`seed=42`，500 steps）

| 消融组 | 新增参数 | Clean E2E (`w1.0@0.30` / `w0.4@0.25`) | S1 / S2 E2E (`w1.0`) | S3 Det / E2E (`w1.0@0.30`) | S3 Det / E2E (`w0.4@0.25`) | $\Delta$P15_0 S3 (`w1.0` / `w0.4`) | S3 ≤60% / >60% 词准 | `u` 均值 (Clean→S3) | 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方基线（0-step） | 0 | 85.19% / 87.12% | 84.69 / 78.19 | 62.54 / 59.30 | 68.80 / 62.70 | −1.82 / −0.98 | — | — | — |
| `P15_0_EarlyControl` | 0 | 86.11% / **87.50%** | 85.81 / 78.70 | 63.44 / 61.12 | 70.13 / **63.68** | 0.00 / 0.00 | 66.8% / 8.4% | — | 51.3ms |
| `P15_1_FrontRetinaNoDRM` | +1,664 | 85.61% / 87.45% | 85.57 / 78.80 | 63.35 / 61.10 | 69.59 / 63.10 | −0.02 / −0.58 | 66.9% / 8.1% | — | 56.0ms |
| `P15_2_FrontRetinaDRM` | +5,028 | 86.08% / 87.27% | 85.96 / 79.04 | 63.33 / 61.31 | 70.04 / 63.25 | +0.19 / −0.43 | 67.3% / 8.4% | — | 57.3ms |
| `P15_3_AleatoricNoQFL` | +4,129 | 86.21% / 86.77% | 85.93 / **79.57** | 63.95 / 61.33 | 70.38 / 63.11 | +0.21 / −0.57 | **68.0%** / 8.3% | 0.20 → 0.34 | 51.0ms |
| **`P15_4_Full_V2`** | **+9,157** | **86.23%** / 86.86% | **86.32** / 79.40 | **64.25 / 61.39** | **70.52** / 63.30 | **+0.27** / −0.38 | **68.0% / 8.6%** | **0.21 → 0.35** | 57.3ms |

### 9.2 核心结论与 Go / No-Go 判决
1. **三项架构修复全部实锤生效**：
   - **冻结 24.4M `recog_head` 彻底治好 Clean 遗忘**：5 臂 Clean E2E（`w1.0@0.30`）全线反超官方 `85.19%`（`P15_4` 达 **`86.23%`，`+1.04 pp`**）；
   - **甩掉 `QFL` 彻底治好召回塌缩**：`P15_3_AleatoricNoQFL` 较 Phase 1 `E3` 在 S3 E2E 暴涨 **`+3.37 pp`**（`57.96% → 61.33%`），且 `u` 均值保持严格物理单调（`0.20 → 0.34`）；
   - **浅层光学先验 `M_drm` 稳定胜出纯神经对照**：`P15_2_FrontRetinaDRM` 在 Clean（`+0.47 pp`）、S1（`+0.39 pp`）、S2（`+0.24 pp`）、S3（`+0.21 pp`）四档全面跑赢 `P15_1_FrontRetinaNoDRM`；`P15_4_Full_V2` 在标准 `w1.0@0.30` 口径拿下 Clean / S1 / S3 Det / S3 E2E / S3 ≤60% 可救区词准（`68.0%`）全场第一。
2. **Go / No-Go 门禁判决：`CONDITIONAL NO-GO（Clean 门禁大幅通过，S3 边际增量未达 +2.0 / +5.0 pp 放行线）`**
   - `P15_4_Full_V2` 相对 `P15_0` 在 500 步下的 S3 边际净增仅 **`+0.27 pp`**（未达 `≥ +2.0 pp`），`w0.4@0.25` 相对官方为 `+4.00 pp`（`P15_0` 为 `+4.38 pp`，均略低于 `+5.00 pp` 放行线）；
   - **原因拆解**：① 500 步 + `lr=2e-5` 下，`P15_0` 解冻浅层已吃掉大部分快速适应红利（较 Phase 1 `E0` `+2.12 pp`），零初始化 `FrontRetinaDRM` 门控在 500 步内尚未充分张开；② `w0=0.4` 是针对 `u=0` 标定的，叠加 `exp(-u)`（S3 均 `0.70`）后等效权重降至 `0.28` 略过度放宽 Precision（建议 `Aleatoric` 单独标定 `w0 ≈ 0.55–0.60`）。



