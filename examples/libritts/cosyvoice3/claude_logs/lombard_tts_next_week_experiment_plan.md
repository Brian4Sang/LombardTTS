# Lombard TTS 下一周实验计划：BEATs / Adapter / Prefix Token 表示分析与结构改进

## 0. 当前背景

当前工作基于 CosyVoice3 做 Lombard TTS 初步探索：

- 噪音波形经过 frozen BEATs 提取 768-d noise embedding；
- noise embedding 经过轻量 Noise Adapter；
- Adapter 输出 1 个 prefix token，插入 CosyVoice3 LLM；
- 当前主要训练 Adapter，不微调 CosyVoice3 LLM，也不继续做 LoRA；
- 已有实验说明模型能够感知噪音条件，在 RMS、HF ratio、spectral centroid 等维度上与真实 Lombard speech 呈现同向变化；
- 当前主要问题是 Lombard 变化幅度偏弱，即 muted Lombard：
  - 真实 RMS 40→80 dB 增幅约 +3.7 dB；
  - 合成 RMS 40→80 dB 增幅约 +1.4 dB；
  - 高频占比、F0、duration 等变化也偏弱；
- 后续主线转为研究：
  1. BEATs / Adapter / prefix token 表示中到底编码了什么信息；
  2. 增大 prefix token 数 K 是否能缓解单 token 信息瓶颈；
  3. 是否需要轻微训练 BEATs 后几层；
  4. 多 prefix 是否在 loudness / spectral brightness / F0 / duration 等 Lombard 因素上产生分工。

本阶段暂时不继续微调 LLM / LoRA，把重点放在 BEATs、Adapter、prefix token 的训练与可解释性分析上。

---

## 1. 本周总目标

本周尽量完成一个最小闭环：

1. 先做表示诊断：
   - BEATs embedding 是否包含 dB level 信息；
   - BEATs embedding 是否主要编码 noise type；
   - 当前单 prefix token 是否仍保留 dB / noise type 信息。

2. 再做结构改进：
   - K=1 prefix baseline；
   - K=4 prefix；
   - K=8 prefix；
   - K=4 + BEATs last block trainable。

3. 最后做初步可解释性：
   - K=4 中每个 prefix token 是否能预测 dB；
   - 每个 prefix token 与 RMS / HF ratio / F0 / duration 等声学特征的相关性；
   - 条件允许的话做 prefix token ablation。

本周暂时不做距离分析 / UMAP / intensity direction cosine，优先完成预测 probe 和训练实验。

---

## 2. 实验一：dB / noise type probe 预测实验

### 2.1 目的

判断现有表示中是否包含以下信息：

- dB level：40 / 60 / 80；
- noise type：white / babble / traffic / factory / music 等训练噪音类别。

这个实验只是训练小 probe 分类器，不训练 TTS 主模型，不训练 BEATs，不训练 CosyVoice3。

---

### 2.2 需要导出的表示

对每个 noise condition 导出：

```text
noise_id
noise_type
db_level
raw_beats_emb
adapter_output
prefix_emb
```

如果当前 Adapter 输出本身就是单个 prefix token，那么 adapter_output 和 prefix_emb 可以只保留一个。

最低要求导出两类表示：

```text
raw_beats_emb
prefix_emb
```

---

### 2.3 dB probe

分别训练小分类器：

```text
raw_beats_emb -> predict db_level
prefix_emb    -> predict db_level
```

分类类别：

```text
40 dB / 60 dB / 80 dB
```

模型优先使用 linear probe：

```python
Linear(input_dim, 3)
```

指标：

```text
accuracy
macro-F1
confusion matrix
```

---

### 2.4 noise type probe

分别训练小分类器：

```text
raw_beats_emb -> predict noise_type
prefix_emb    -> predict noise_type
```

分类类别按照当前训练噪音种类设置。

指标：

```text
accuracy
macro-F1
confusion matrix
```

---

### 2.5 结果记录表

输出如下表格：

| Representation | dB Acc | dB Macro-F1 | Noise Type Acc | Noise Type Macro-F1 |
|---|---:|---:|---:|---:|
| raw BEATs emb |  |  |  |  |
| Adapter output |  |  |  |  |
| prefix emb |  |  |  |  |

如果 adapter output 和 prefix emb 相同，可以只写 raw BEATs emb 和 prefix emb。

---

### 2.6 结果判断逻辑

#### 情况 A：BEATs dB Acc 很高

说明 BEATs 原始表示已经包含强度信息。  
优先做：

```text
扩大 prefix token 数 K
改 Adapter 结构
```

不急着训练 BEATs。

#### 情况 B：BEATs dB Acc 一般，但 prefix dB Acc 高

说明 Adapter / prefix 已经帮助提取强度信息。  
优先做：

```text
K=4 / K=8 prefix
Adapter MLP
```

#### 情况 C：BEATs 和 prefix 的 dB Acc 都低

说明当前链路对强度信息捕捉不足。  
后续考虑：

```text
显式 dB embedding
训练 BEATs 最后一层
level-aware adapter
```

#### 情况 D：noise type Acc 高，但 dB Acc 低

说明 BEATs 更偏向噪音类别识别，而不是强度建模。  
这可以作为后续引入 explicit dB embedding 或训练 BEATs 后层的动机。

---

## 3. 实验二：扩大 prefix token 数 K

### 3.1 目的

当前模型只使用 1 个 prefix token。  
由于 Lombard speech 包含 loudness、spectral brightness、F0、duration 等多个因素，单 prefix token 可能存在信息瓶颈。

本实验验证：

```text
K=1 -> K=4 -> K=8
```

是否能增强 Lombard 控制幅度，尤其是 F0 和 duration。

---

### 3.2 模型结构修改

原始结构：

```text
BEATs emb [B, 768]
-> Adapter
-> prefix [B, 1, hidden_dim]
```

修改为：

```text
BEATs emb [B, 768]
-> MLP Adapter
-> prefix [B, K, hidden_dim]
```

实现方式：

```python
prefix = adapter(beats_emb)              # [B, K * hidden_dim]
prefix = prefix.view(B, K, hidden_dim)   # [B, K, hidden_dim]
```

输入序列从：

```text
<sos> <noise_prefix> text/speech tokens...
```

改为：

```text
<sos> <noise_prefix_1> ... <noise_prefix_K> text/speech tokens...
```

训练 loss 不变，仍使用原本 TTS token loss。

---

### 3.3 实验组

| Exp ID | BEATs | Adapter | Prefix K | 目的 |
|---|---|---|---:|---|
| E0 | frozen | current / linear | 1 | 当前 baseline |
| E1 | frozen | MLP | 4 | 验证多 prefix 是否有效 |
| E2 | frozen | MLP | 8 | 验证 K 继续增大是否有收益 |

如果时间不够，优先完成 E0 和 E1。

---

## 4. 实验三：训练 BEATs 最后一层

### 4.1 目的

如果 probe 显示 raw BEATs 对 dB level 不敏感，或者 K=4 后仍然 muted Lombard 明显，则尝试轻微训练 BEATs 后层。

注意：不要一上来全量训练 BEATs。

---

### 4.2 实验组

| Exp ID | BEATs | Adapter | Prefix K | 目的 |
|---|---|---|---:|---|
| E3 | last block trainable | MLP | 4 | 验证轻微调整 BEATs 是否提升 Lombard 控制 |
| E4 | last 2 blocks trainable | MLP | 4 | 可选，只有 E3 有提升时再做 |

本周优先只做 E3。

---

### 4.3 训练注意事项

- 只解冻 BEATs 最后 1 个 transformer block；
- 前面层继续 frozen；
- CosyVoice3 LLM / Flow 继续 frozen；
- 不做 LLM LoRA；
- Adapter 继续训练；
- 学习率建议 BEATs 层小于 Adapter，例如：
  - Adapter lr: 1e-4 ~ 5e-4；
  - BEATs last block lr: 1e-5 ~ 5e-5；
- 需要记录是否出现过拟合、读错字、音色漂移。

---

## 5. 统一评测指标

所有模型统一使用同一套文本、同一套噪音条件、同一套合成和评测脚本。

---

### 5.1 声学特征

继续使用已有 6 个声学特征：

```text
RMS
F0 mean
F0 std
Spectral centroid
HF ratio
Duration
```

如果已有 voiced ratio，也可以保留：

```text
Voiced ratio
```

---

### 5.2 变化方向指标

对每种噪音，检查特征是否随 dB 增大而呈现与真实 Lombard 相同方向。

输出：

| Feature | Direction Match Count |
|---|---:|
| RMS |  / N |
| HF ratio |  / N |
| Spectral centroid |  / N |
| F0 mean |  / N |
| F0 std |  / N |
| Duration |  / N |

---

### 5.3 幅度指标

重点计算 40→80 dB 的变化幅度：

```text
Delta_feature = feature_80dB - feature_40dB
```

并与真实 Lombard 对比：

```text
Ratio = Delta_synthetic / Delta_real
```

记录表格：

| Model | K | BEATs Trainable | RMS Δ | RMS Ratio | HF Δ | F0 Mean Δ | Duration Δ | CER |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| E0 | 1 | no |  |  |  |  |  |  |
| E1 | 4 | no |  |  |  |  |  |  |
| E2 | 8 | no |  |  |  |  |  |  |
| E3 | 4 | last block |  |  |  |  |  |  |

---

### 5.4 内容保持指标

每个模型必须评估：

```text
ASR CER / WER
是否漏字
是否读错字
是否音色明显漂移
```

如果已有 speaker similarity 工具，也一起跑。

---

## 6. 多 prefix 可解释性实验

前提：完成 K=4 模型训练。

---

### 6.1 prefix-wise dB probe

对 K=4 模型分别取每个 prefix token：

```text
prefix_1
prefix_2
prefix_3
prefix_4
```

分别训练 dB 分类器：

```text
prefix_i -> 40 / 60 / 80 dB
```

输出：

| Prefix Token | dB Acc | dB Macro-F1 |
|---|---:|---:|
| prefix 1 |  |  |
| prefix 2 |  |  |
| prefix 3 |  |  |
| prefix 4 |  |  |

目的：观察是否有某些 prefix token 更强地编码 noise level。

---

### 6.2 prefix-wise acoustic regression

用每个 prefix token 预测生成语音的声学特征：

```text
prefix_i -> RMS
prefix_i -> HF ratio
prefix_i -> Spectral centroid
prefix_i -> F0 mean
prefix_i -> F0 std
prefix_i -> Duration
```

可以使用 Linear Regression 或小 MLP regression。

输出 R²：

| Prefix Token | RMS R² | HF R² | Centroid R² | F0 Mean R² | F0 Std R² | Duration R² |
|---|---:|---:|---:|---:|---:|---:|
| prefix 1 |  |  |  |  |  |  |
| prefix 2 |  |  |  |  |  |  |
| prefix 3 |  |  |  |  |  |  |
| prefix 4 |  |  |  |  |  |  |

目的：判断不同 prefix 是否对应不同 Lombard 因素。

---

### 6.3 prefix ablation，可选

推理时依次 mask 某个 prefix token：

```text
mask prefix_1
mask prefix_2
mask prefix_3
mask prefix_4
mask all prefix
```

mask 方式可以是：

```text
zero vector
mean prefix vector
learned null prefix
```

优先使用 zero vector 或 mean prefix vector。

观察输出声学特征变化：

| Ablation | RMS | HF ratio | Centroid | F0 mean | Duration | CER |
|---|---:|---:|---:|---:|---:|---:|
| no mask |  |  |  |  |  |  |
| mask p1 |  |  |  |  |  |  |
| mask p2 |  |  |  |  |  |  |
| mask p3 |  |  |  |  |  |  |
| mask p4 |  |  |  |  |  |  |
| mask all |  |  |  |  |  |  |

---

## 7. 一周执行顺序

### Day 1：导出表示 + probe

完成：

- raw BEATs emb 导出；
- prefix emb 导出；
- dB probe；
- noise type probe。

交付：

```text
probe_result.csv
probe_confusion_matrix.png
```

---

### Day 2-3：训练 K=4

完成：

```text
E1: Frozen BEATs + MLP Adapter + K=4
```

交付：

```text
checkpoint
training loss curve
sample synthesis
```

---

### Day 4：训练 K=8

完成：

```text
E2: Frozen BEATs + MLP Adapter + K=8
```

交付：

```text
checkpoint
training loss curve
sample synthesis
```

---

### Day 5：训练 BEATs last block + K=4

完成：

```text
E3: BEATs last block trainable + MLP Adapter + K=4
```

交付：

```text
checkpoint
training loss curve
sample synthesis
```

如果训练成本太高，则先跳过 E3，优先完成 E0/E1/E2 的统一评测。

---

### Day 6：统一评测

对比：

```text
E0 baseline K=1
E1 K=4
E2 K=8
E3 K=4 + BEATs last block trainable
```

输出：

```text
acoustic_metrics.csv
cer_wer_result.csv
main_comparison_table.md
```

---

### Day 7：K=4 prefix 可解释性

完成：

- prefix-wise dB probe；
- prefix-wise acoustic regression；
- 可选 prefix ablation。

输出：

```text
prefix_probe_result.csv
prefix_regression_result.csv
prefix_ablation_result.csv
```

---

## 8. 本周优先级

### P0：必须完成

1. raw BEATs emb / prefix emb 的 dB probe；
2. raw BEATs emb / prefix emb 的 noise type probe；
3. K=4 prefix 训练；
4. K=1 vs K=4 统一声学评测；
5. CER / WER 内容保持评测。

---

### P1：尽量完成

1. K=8 prefix 训练；
2. BEATs last block trainable + K=4；
3. K=4 prefix-wise dB probe；
4. K=4 prefix-wise acoustic regression。

---

### P2：有时间再做

1. prefix ablation；
2. BEATs last 2 blocks trainable；
3. UMAP / PCA；
4. 距离连续性分析；
5. Flow-side conditioning。

---

## 9. 预期结论模板

完成本周实验后，希望能得到以下几类结论之一。

---

### 结论方向 A：单 prefix 是主要瓶颈

如果结果为：

```text
raw BEATs dB probe 较高
prefix dB probe 较低
K=4 显著优于 K=1
```

则说明：

```text
BEATs 原始表示包含噪音强度信息，但单 prefix 压缩造成控制信息损失。
```

后续主线：

```text
多 prefix condition tokens + prefix 可解释性分析
```

---

### 结论方向 B：BEATs 对 dB 不敏感

如果结果为：

```text
raw BEATs dB probe 低
prefix dB probe 低
K=4 提升有限
BEATs last block trainable 有提升
```

则说明：

```text
冻结 BEATs 原始表示不足以稳定编码噪音强度，需要轻微适配 BEATs 后层。
```

后续主线：

```text
level-aware BEATs adaptation / explicit dB embedding
```

---

### 结论方向 C：BEATs 更偏 noise type，而不是 level

如果结果为：

```text
noise type probe 高
dB probe 低
```

则说明：

```text
BEATs 更擅长识别噪音类别，不擅长建模噪音强度。
```

后续主线：

```text
BEATs embedding + explicit dB embedding
```

---

### 结论方向 D：K=4 改善 loudness / spectral，但 F0 / duration 仍弱

如果结果为：

```text
K=4 提升 RMS / HF / centroid
F0 / duration 仍然弱
```

则说明：

```text
LLM-side prefix 更擅长控制能量和频谱亮度，不擅长控制细粒度韵律。
```

后续自然引出：

```text
Flow-side conditioning，用于控制 F0 / duration / acoustic realization
```

---

## 10. 当前阶段暂不做的内容

本周暂时不做：

```text
LLM LoRA
大规模微调 CosyVoice3
全量训练 BEATs
复杂主观听测
完整 Flow-side conditioning
大量 OOD noise 扩展
```

原因：

```text
当前重点是先判断 BEATs / Adapter / prefix 链路中哪一环限制了 Lombard 控制。
```

---

## 11. 给实现者的关键提醒

1. probe 预测实验只训练小分类器，不训练 TTS；
2. K prefix 训练不需要新标签，loss 仍然是原始 TTS token loss；
3. 所有模型必须使用同一批文本、同一批 noise condition 做评测；
4. 评测不仅看方向是否一致，还要看 40→80 dB 的变化幅度；
5. 每个模型都必须记录 CER / WER，防止 Lombard 控制提升但内容被破坏；
6. BEATs 不要全量解冻，最多先解冻最后一层；
7. 如果 K=4 已经明显优于 K=1，而 K=8 没有继续提升，后续主模型可以选择 K=4；
8. 如果 BEATs dB probe 很低，优先考虑 explicit dB embedding，而不是直接大规模训练 BEATs。
