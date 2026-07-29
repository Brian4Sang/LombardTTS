# Lombard TTS 本周实验与论文推进计划

## 1. 本周目标

本周不再大范围扩展新方向，核心目标是：

1. 补齐论文所需的核心实验与泛化验证；
2. 固定最终方法与实验协议；
3. 产出论文主表、主要图和结论；
4. 尽早开始论文初稿撰写。

当前主方法为：

- Frozen BEATs 噪声编码器；
- K=4 LLM-side prefix adapter；
- Flow-side noise adapter；
- CosyVoice3 的 LLM、Flow、HiFT 全部冻结；
- 总可训练参数约 2.45M。

当前核心结论：

- K=1 容量不足，K=4 最优，K=8 出现条件失效；
- LLM 侧主要控制 speech token、duration 和高层韵律；
- Flow 侧主要补足 RMS、频谱与声学实现；
- 双侧条件化能够明显缓解 muted Lombard；
- CER 和 speaker similarity 基本无损。

---

## 2. 本周必须完成的实验

### 2.1 统一主结果与消融实验

> **[0713 修正]** 按 07-07 / 07-08 报告，K=1 / K=4 / K=8 / Flow-only / LM+Flow
> 已全部在同一套 `eval_lombard_suite` 协议（A/B 各 100 文本 × 16 条件 × 4 音色）
> 下评测完成，Base（none 条件）内含在每次 synth 里。本节是**重新制表，
> 不是重新生成**，预算半天；省下的时间挪给 2.2B（当前主模型的 unseen noise
> 是真缺口）。

统一评测以下模型：

- Base TTS
- Flow-only
- LM-only K=1
- LM-only K=4
- LM-only K=8
- LM K=4 + Flow

统一控制：

- 测试文本
- 说话人
- 噪声类型
- 40 / 60 / 80 dB 条件
- checkpoint 选择标准
- CER、SIM 和声学特征提取代码

主要指标：

- CER / bad case rate
- Speaker similarity
- RMS
- F0 mean / F0 std
- Spectral centroid
- HF ratio
- Duration
- Direction Accuracy
- Delta ratio

最终产出：

- 一张主结果表
- 一张 K-prefix 消融表
- 一张 LM-only / Flow-only / LM+Flow 消融表

---

### 2.2 泛化性实验

#### A. Unseen speaker

测试 Adapter 训练期间完全未出现的说话人。

> **[0713 修正]** b1 / b10 本来就是任何训练未见的说话人，已在主 suite 4 音色
> 内——seen/unseen 对比数据已有一半，只需再补 2 个凑男女平衡，不必新建大
> 测试集。已知混淆因子：集外说话人（如 tianqing）听感差是**冻结 flow 的
> zero-shot 渲染问题，与噪声训练无关**。因此：
> 1. 新增 unseen speaker 前先确认其 base TTS（none 条件）渲染质量可接受；
> 2. 报告**只用相对量**（Δratio、Direction、SIM-gap = 条件化相对 none 的
>    变化），不报绝对质量对比，否则测的是 CosyVoice3 zero-shot 能力而不是
>    本方法。

建议：

- 共 4 个 unseen speakers（b1 / b10 + 新增 2 个）
- 男女尽量平衡
- 每人 20–30 条文本
- 对比 seen speaker 与 unseen speaker

报告：

- CER
- SIM-gap（相对 none）
- Delta ratio
- Direction Accuracy
- 40 / 60 / 80 dB 单调性

#### B. Unseen noise category

测试训练中未出现过的噪声类别，而不是同类噪声的新录音片段。

> **[0713 修正]** 训练噪声库是 5 类：white / babble / factory1 / factory2 /
> volvo。**餐厅、咖啡厅与 babble 同类**，只能算 unseen recording，不能当
> unseen category 报。真正的 unseen category 应选与这 5 类声学差异大的，
> 建议直接用 DEMAND：NRIVER（水流）、STRAFFIC（街道交通）、TMETRO（地铁）、
> NPARK（公园）。另注意：此前 DEMAND 泛化结论（06-22）是在旧 K=1 模型上做
> 的（`eval_out/demand_1021_adapter_ep99`），**当前主模型 V2 双侧尚未测过
> unseen noise，这是本周真正的实验缺口**。
>
> **指标协议缺口**：suite 里 Direction / Δratio 依赖同集同类型的真实录音 Δ，
> unseen category 没有真实 Lombard 参照，这两个指标算不了。unseen 条件改报：
> 单调性（Mono Accuracy / Spearman）+ 绝对 Δ；方向用全局 Lombard 先验判
> （rms↑、centroid↑、hf_ratio↑ 随 dB）。

建议覆盖（unseen category，取自 DEMAND）：

- 水流噪声：NRIVER
- 交通噪声：STRAFFIC、TMETRO
- 户外环境：NPARK

同时可选补一组 unseen recording（如 DEMAND 的 PCAFETER/PRESTO 对应 babble
类别）作为对照，但在论文中须明确标注为 unseen recording。

需要区分：

- Unseen recording：类别见过，但具体录音未见
- Unseen category：整个噪声类别训练中未见

#### C. Joint-OOD

> **[0713 修正]** B 集（read）文本与 instruction 训练零重叠，所有 B 集评测
> 天然就是 text-OOD——Text 维度没有独立信息量，砍掉。设置简化为 2×2
> （speaker × noise），工作量减半：

| 测试设置 | Speaker | Noise |
|---|---|---|
| In-domain | Seen (1021/1166) | Seen (5 类) |
| Speaker-OOD | Unseen (b1/b10+2) | Seen |
| Noise-OOD | Seen | Unseen (DEMAND 4 类) |
| Joint-OOD | Unseen | Unseen |

（文本统一用 B 集 read 文本，即全部自带 text-OOD。）

目标：

证明模型学习的是可泛化的环境响应，而不是记忆训练说话人或噪声场景。

---

### 2.3 Noisy ASR 可懂度实验

目的：

证明生成的 Lombard speech 不只是声学指标变化，而是真正提高噪声环境下的可懂度。

对比模型：

- Base TTS
- LM-only
- Flow-only
- LM + Flow
- Ground-truth Lombard（若可用）

> **[0713 修正]** 两个细节：
> 1. 混噪用**与条件化时相同的那条噪声**（模拟"在该环境里播放"），这是实验
>    合理性所在，manifest 里要带上条件对应关系；
> 2. Whisper large-v3 抗噪很强，0 dB 下各系统 CER 可能全部接近干净水平、
>    拉不开差距——SNR 下探到 -15 dB，并把"0 dB 无差异"视为预期结果而非失败。

测试 SNR：

- 0 dB
- -5 dB
- -10 dB
- -15 dB

至少做两套设置：

1. 保留模型原始响度；
2. 对所有语音进行响度归一化（统一 LUFS）后再混噪。

报告：

| Model | Clean CER | 0 dB | -5 dB | -10 dB |
|---|---:|---:|---:|---:|

关键判断：

- 如果响度归一化后 LM+Flow 仍然优于 Base，可说明收益不仅来自简单增大音量；
- 如果归一化后优势消失，则论文重点应放在真实 Lombard 声学响应建模，而不是强调 intelligibility 提升。

---

### 2.4 连续控制与单调性分析

利用 40 / 60 / 80 dB 条件分析模型是否学到连续 Lombard 强度变化。

分析特征：

- RMS
- F0 mean
- F0 std
- Spectral centroid
- HF ratio
- Duration

计算：

1. Monotonic Accuracy
2. Spearman correlation
3. 40→60 和 60→80 的变化幅度
4. 不同噪声类型下的均值与方差

输出：

- dB level 与各声学特征的趋势图
- 单调性结果表
- LM-only、Flow-only、LM+Flow 对比

---

### 2.5 小规模主观听测与错误分析

先做小规模可行版本，不等待完整 MOS。

> **[0713 修正]** 原设置 20 文本 × 2 spk × 2 噪声 × 2 dB × 4 系统 = 640 条，
> 超出"小规模"。砍到 10 条文本，或改成 pairwise A/B 偏好测试
> （Base vs LM+Flow），优先回答一个关键问题：**HF ratio 过冲（B 集 1.18）
> 刺不刺耳**。

建议设置：

- 10 条文本（或 pairwise A/B）
- 2 个说话人
- 2 种噪声
- 40 dB 与 80 dB
- Base / LM-only / LM+Flow / Ground truth

问题：

1. Lombard 强度是否匹配当前噪声环境；
2. 自然度；
3. 是否过亮、刺耳、过度用力；
4. 是否存在音色漂移；
5. HF ratio 过冲是否影响听感。

同时人工分析至少 30 个 bad cases，并分类：

- 内容错误
- 音色漂移
- 过亮或过响
- Pitch 不自然
- Duration 异常
- 噪声条件不敏感

---

## 3. 每日安排

### 周一：统一实验协议与结果整理

> **[0713 修正]** 六模型统一评测已存在（见 2.1 注），周一上午完成制表即可；
> 下午提前启动周二的 unseen noise bank 提取（DEMAND 4 类）与 OOD manifest。

- 从 `eval_out/lombard_suite/*/report.md` 汇总六模型主结果 CSV；
- 明确哪些实验只需补评测，哪些必须补生成（预期：仅 OOD 相关需补生成）；
- 提取 DEMAND unseen category 噪声 bank（NRIVER / STRAFFIC / TMETRO / NPARK）；
- 确定 2 个新增 unseen speaker 并验证其 base 渲染质量；
- 定稿 unseen 条件的替代指标协议（Mono / Spearman / 绝对 Δ / 先验方向）。

交付物：

- `main_results.csv`
- 主结果表初版
- 实验缺口清单
- unseen noise bank + OOD 评测 manifest

---

### 周二：泛化生成与评测

- （统一评测已完成，周一制表）
- 生成 unseen speaker 测试集（新增 2 spk）；
- 用 V2 双侧主模型生成 unseen noise 和 Joint-OOD 测试集；
- 跑 CER、SIM 和声学指标。

交付物：

- 主结果表
- K-prefix 消融表
- LM / Flow 消融表
- Seen / unseen 泛化结果初版

---

### 周三：泛化与连续控制分析

- 完成 Speaker-OOD、Noise-OOD、Joint-OOD；
- 计算 Direction Accuracy 和 Delta ratio；
- 计算单调性与 Spearman correlation；
- 按噪声类型和说话人拆分结果。

交付物：

- 泛化结果表
- 单调性表
- dB 趋势图
- 按噪声类型拆分的结果图

周三之后，除非发现致命问题，不再训练新的主模型。

---

### 周四：Noisy ASR 与主观试听

- 完成混噪脚本；
- 跑不同 SNR 下的 ASR；
- 完成响度归一化对照；
- 整理小规模试听集；
- 做主观偏好与 bad case 分析。

交付物：

- Noisy ASR 表格与曲线
- 主观评测初步结果
- Bad case 分类
- 是否需要简单推理 scale 修正的结论

---

### 周五：固定论文版本并开始写作

- 确定最终方法；
- 固定全部主表和图；
- 完成方法框图；
- 整理实验设置；
- 开始撰写 Introduction、Method、Experimental Setup。

周五不再启动高风险新实验。

---

### 周末：完成论文初稿骨架

至少完成：

- Abstract 初稿
- Introduction
- Related Work 骨架
- Method
- Experimental Setup
- Main Results
- Generalization Analysis
- Ablation Study
- Limitations
- Conclusion

---

## 4. 论文最终需要的材料

### 表格

1. 主结果表
2. K=1 / 4 / 8 消融表
3. LM-only / Flow-only / LM+Flow 消融表
4. Seen / unseen speaker 泛化表
5. Seen / unseen noise 泛化表
6. Joint-OOD 结果表
7. Noisy ASR intelligibility 表
8. 参数量与训练开销表
9. 主观评测表

### 图片

1. 方法结构图
2. K-prefix 对比图
3. LM / Flow 功能分工图
4. 40 / 60 / 80 dB 连续变化趋势图
5. 泛化结果图
6. Noisy ASR 曲线
7. 典型声谱图案例
8. Bad case 案例图

---

## 5. 本周暂时不做

为避免拖延论文写作，本周不优先进行：

- 更换另一套 TTS 基座；
- 完整验证“任意 TTS 即插即用”；
- Cross-Attention 或复杂 AdaLN 注入；
- 大规模训练可学习 BEATs；
- 继续搜索更多 K 值；
- 复杂 pitch / duration 辅助损失；
- 大规模 MOS；
- 大范围数据重构。

第二 TTS 基座属于加分项，不是当前论文完整性的必要条件。

当前更重要的是先证明：

- 未见说话人可泛化；
- 未见噪声类别可泛化；
- Joint-OOD 仍然有效；
- 双侧条件化提高真实 Lombard 匹配度；
- 方法在噪声环境下具有实际价值。

---

## 6. 实验停止条件

满足以下条件后立即停止扩展实验并转入论文写作：

1. 主结果和关键消融完整；
2. Unseen speaker、unseen noise、Joint-OOD 有明确结果；
3. Noisy ASR 完成至少一组正式对照；
4. 连续控制与单调性分析完成；
5. 小规模听测未发现明显致命问题；
6. 所有结论能够由统一协议下的实验支持。

若某个局部指标仍不理想，例如：

- F0 std 较弱；
- Dataset B duration 方向错误；
- HF ratio 轻微过冲；

优先作为 limitation 或 bad case 分析，不因单个指标继续拖延整篇论文。

---

## 7. 论文主线建议

论文可以围绕以下逻辑展开：

1. 单侧 LLM 条件化能够产生 Lombard 趋势，但声学幅度不足；
2. Prefix 容量存在 sweet spot，K=4 最优，过多 prefix 会导致条件失效；
3. Flow-side adapter 补足低层声学实现；
4. LLM 与 Flow 分别承担高层韵律规划和低层声学实现；
5. 仅训练约 2.45M 参数即可获得有效 Lombard 控制；
6. 方法能够泛化到未见说话人和未见噪声环境；
7. 在噪声环境下能够保持或提升语音可懂度，同时不损伤内容和音色。

建议暂时使用以下表述：

> Parameter-efficient dual-stage environmental conditioning for Lombard TTS with a frozen token-and-flow backbone.

在没有第二 TTS 基座验证前，不使用：

- universally plug-and-play
- model-agnostic
- applicable to arbitrary TTS systems
