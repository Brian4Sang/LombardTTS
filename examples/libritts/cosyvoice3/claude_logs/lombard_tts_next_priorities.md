# Lombard TTS 下一阶段重点工作说明

## 1. 当前判断

目前项目已经完成了较完整的基础实验：

- 冻结 BEATs 提取噪声条件；
- LLM 侧 K-prefix 条件化；
- Flow 侧噪声条件化；
- K=1 / 4 / 8 容量实验；
- LM-only / Flow-only / LM+Flow 消融；
- unseen speaker / unseen noise / Joint-OOD；
- Noisy ASR intelligibility；
- 连续档位趋势与单调性分析。

当前最重要的问题已经不是“模型是否有效”，而是：

1. 模型是否真正学到了连续、稳定的 Lombard 响应，而不是只记住 40/60/80 dB 三个档位；
2. LLM 和 Flow 的分工是否能够用更强的因果证据说明；
3. 当前瓶颈是在 BEATs 噪声表征，还是在 TTS 对条件的消费方式；
4. 如何把现有工作从“两个 Adapter 的工程组合”提升为具有明确建模思想的方法。

因此，下一阶段应优先做少量但有深度的实验，不再大面积扩展普通消融。

## 2. 第一优先级：连续噪声强度控制实验

### 2.1 实验目的

当前模型只在 40 / 60 / 80 dB 三个固定档位训练和评测，需要验证：

- 未见过的中间声级能否合理插值；
- Lombard 强度是否随噪声连续、平滑地变化；
- 模型学到的是连续响应函数，还是离散档位映射；
- unseen noise 下连续控制是否仍然成立。

### 2.2 建议设置

固定文本、说话人、噪声类型和随机种子。

测试声级：

- 40 / 45 / 50 / 55 / 60 / 65 / 70 / 75 / 80 dB。

建议规模：

- 20 条文本；
- 4 个说话人；
- 3 个 seen noise；
- 3 个 unseen noise；
- 对比 LM-only 与 LM+Flow。

### 2.3 客观指标

对以下特征画连续曲线：

- RMS；
- F0 mean；
- F0 std；
- spectral centroid；
- HF ratio；
- duration。

计算：

1. Per-utterance Spearman correlation；
2. Monotonic Accuracy；
3. Monotonic Violation Rate；
4. 二阶平滑度；
5. 中间档位是否落在相邻训练档位之间；
6. seen noise 与 unseen noise 的差异。

### 2.4 弱参考

由于没有真实 45/50/55/65/70/75 dB Lombard 数据，可以：

- 使用真实 40/60/80 dB 数据拟合单调 spline；
- 或使用 isotonic regression；
- 把拟合曲线作为 pseudo-reference，而不称为真实 GT。

### 2.5 主观评测

不需要只做传统 MOS，优先做：

- Pairwise intensity ordering：判断哪个样本对应更强噪声；
- Smoothness rating：判断 40→80 dB 是否平滑变化；
- Environment appropriateness：语音风格是否适合对应噪声；
- 自然度 MOS 作为辅助指标。

### 2.6 可能产出

如果结果好，可以形成结论：

> 模型仅在离散声级训练，但能在未见声级和未见噪声中产生平滑、单调的连续 Lombard 响应。

如果结果差，则可直接引出新的方法改进：

- continuous level embedding；
- ranking loss；
- monotonic regularization；
- interpolation consistency loss。

## 3. 第二优先级：LLM–Flow 条件交叉替换实验

### 3.1 实验目的

当前 LM-only / Flow-only / LM+Flow 已经说明两条通路互补，但仍主要是相关性证据。

需要进一步验证：

- 哪些属性跟随 LLM 条件变化；
- 哪些属性跟随 Flow 条件变化；
- 两条路径是否具有可交换、近似因果的控制作用。

### 3.2 实验设计

选择两个条件：

- 条件 A：40 dB；
- 条件 B：80 dB。

分别得到 LLM token / prefix condition 与 Flow condition，交叉组合：

| LLM 条件 | Flow 条件 |
|---|---|
| 40 dB | 40 dB |
| 80 dB | 40 dB |
| 40 dB | 80 dB |
| 80 dB | 80 dB |

分析：

- RMS；
- F0 mean / std；
- centroid；
- HF ratio；
- duration；
- CER；
- SIM。

### 3.3 预期解释

如果：

- F0、duration 主要跟随 LLM 条件；
- RMS、centroid、HF 主要跟随 Flow 条件；
- 完整 80/80 才产生最完整 Lombard；

则可以更有力地支持：

> LLM 负责高层发音与韵律规划，Flow 负责低层声学实现和放大。

### 3.4 价值

该实验基本不需要重新训练，但可能成为论文中最有辨识度的机制实验之一。

## 4. 第三优先级：判断是否需要微调 BEATs

### 4.1 当前判断

不建议直接把“解冻 BEATs 后几层”作为主创新。

现有结果已经显示：

- BEATs 能很好区分噪声类型和 dB；
- Adapter 后 dB/type 信息没有丢失；
- K=8 失败并不是条件信息缺失；
- 当前更明显的问题是条件方向与真实 Lombard 响应不稳定对齐。

因此，BEATs 不是最明确的瓶颈。

### 4.2 推荐先做：多层可学习加权

冻结 BEATs 全部参数，提取不同层输出：

\[
h = \sum_l \alpha_l h_l,\qquad \alpha=\operatorname{softmax}(w)
\]

只学习少量层权重。

目的：

- 判断最后层是否最适合 Lombard 控制；
- 检查中间层是否包含更强的声级、频谱或非平稳性信息；
- 保留参数高效和冻结 backbone 的故事；
- 提供可解释的层权重结果。

### 4.3 表示评测不能只看 dB 分类

由于当前 dB probe 已接近饱和，不应只比较 dB 分类准确率。

应该测试表示对真实 Lombard 响应的预测能力。

定义真实声学变化：

\[
\Delta y=
[\Delta RMS,\Delta F0,\Delta Centroid,\Delta HF,\Delta Duration]
\]

使用 BEATs 或 prefix 表示预测该向量，报告：

- 线性 probe R²；
- Ridge regression；
- seen noise 训练；
- unseen noise 测试。

真正希望证明的是：

> 新表示更容易预测真实 Lombard 声学变化，而不仅是更容易预测噪声 dB。

### 4.4 再考虑小规模解冻

只有在多层冻结表示仍无法改善 Joint-OOD F0 或连续控制时，再做：

- 解冻最后 1 层；
- 解冻最后 3 层；
- BEATs 学习率设为 Adapter 的 1/10 或 1/20；
- 使用 layer-wise learning-rate decay；
- 加表示保持损失，避免破坏通用噪声表征。

重点比较：

- seen noise；
- unseen noise；
- Joint-OOD；
- 连续声级控制；
- prefix-to-Lombard-response probe。

如果只提升集内结果、OOD 下降，则不值得作为最终方法。

## 5. 第四优先级：针对逐句不稳定的排序约束

### 5.1 当前问题

当前结果显示：

- 群体均值趋势基本单调；
- 但逐句 Monotonic Accuracy 明显低于真实语音；
- 模型更像学到了平均响应，而不是每条句子都稳定响应。

因此，比继续提高平均 Delta ratio 更重要的是提升逐句一致性。

### 5.2 推荐方法

对同一文本、同一说话人构造：

- 40 dB；
- 60 dB；
- 80 dB。

增加排序损失：

\[
\mathcal{L}_{rank}
=
\max(0,m-r_{60}+r_{40})
+
\max(0,m-r_{80}+r_{60})
\]

其中 \(r\) 可以是：

- 可微的 Lombard strength head；
- 从 LLM hidden state 预测的 F0 / duration；
- 从 Flow hidden state 预测的 RMS / centroid / HF；
- 或一个综合 Lombard score。

### 5.3 目标

直接优化：

> 对同一句话，噪声越强，Lombard 响应越强。

### 5.4 价值

这一方向与当前失败模式高度匹配，比简单增加模型容量更有针对性，也更容易形成方法创新。

## 6. 第五优先级：噪声 level / type 因素分解

### 6.1 实验目的

分析模型到底主要响应：

- noise level；
- noise type；
- level × type interaction。

### 6.2 实验设计

固定文本和说话人：

1. 固定 dB，替换噪声类型；
2. 固定噪声类型，改变 dB；
3. 对 seen 和 unseen noise 分别分析。

对每个声学特征做方差分解：

\[
Var(y)=Var_{level}+Var_{type}+Var_{interaction}
\]

分析：

- RMS 是否主要由 level 决定；
- centroid/HF 是否受 noise type 影响；
- F0 为什么在 Joint-OOD 中失效；
- TBUS 等失败噪声是否来自特殊频谱或非平稳性。

### 6.3 价值

该分析能够解释：

> 为什么能量响应比韵律响应更容易泛化。

也可以作为后续显式 level/type disentanglement 的动机。

## 7. 暂时不优先做的内容

为了尽快进入论文写作，暂时不优先：

- 直接大规模解冻整个 BEATs；
- 完整迁移到第二套 TTS 基座；
- 重新搜索大量 K 值；
- 复杂 Cross-Attention 或大规模 AdaLN 改造；
- 大范围重构训练数据；
- 只追求把 RMS ratio 从 0.84 提高到更接近 1；
- 只增加更多普通声学指标；
- 大规模 MOS。

第二 TTS 基座属于加分项，不是当前论文完整性的必要条件。

## 8. 推荐执行顺序

### 第一阶段：无需重训的高价值分析

优先完成：

1. 连续声级 40–80 dB 插值评测；
2. LLM / Flow 条件交叉替换；
3. level / type 方差分解；
4. prefix 到真实 Lombard 响应的跨 OOD probe；
5. 小规模连续控制主观评测。

### 第二阶段：低成本方法升级

根据第一阶段结果选择：

- 多层冻结 BEATs 加权；
- 逐句 ranking loss；
- interpolation consistency loss；
- continuous level embedding。

### 第三阶段：小规模解冻 BEATs

只有在有明确证据说明前端表示限制了连续/OOD 响应时，再尝试：

- last-1 layer；
- last-3 layers；
- 小学习率联合训练。

## 9. 最推荐的论文主线

建议把论文主线从：

> BEATs 提取噪声特征并通过 prefix 控制 TTS。

提升为：

> Lombard speech 需要高层韵律规划与低层声学实现的双阶段协同控制。本文通过冻结的环境编码器与轻量双路径条件化，揭示 LLM–Flow 的功能分工，并验证模型在未见说话人、未见噪声及连续声级下的泛化能力。

核心贡献可以组织为：

1. 参数高效的双阶段环境条件化；
2. K-prefix 容量 sweet spot 与条件失效分析；
3. LLM–Flow 功能分工及交叉替换因果验证；
4. unseen speaker / noise / Joint-OOD 泛化；
5. Noisy ASR 可懂度提升；
6. 离散训练条件下的连续 Lombard 控制；
7. 对逐句单调性不足和 Joint-OOD F0 失效的系统分析。

## 10. 最终决策建议

当前最值得立即做的三件事是：

1. **连续噪声强度实验**  
   验证未见声级的单调性、平滑性和逐句一致性。

2. **LLM–Flow 条件交叉替换实验**  
   将当前功能分工从相关性提升为近似因果证据。

3. **多层冻结 BEATs 加权与 Lombard-response probe**  
   在不破坏参数高效故事的前提下，判断是否真的有必要解冻 BEATs。

只有上述结果表明前端表示确实限制了连续控制或 OOD 韵律泛化时，才值得进一步解冻 BEATs 顶部层。
