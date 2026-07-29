# Lombard TTS 训练与评测指标建立方案（精简版）

## 0. 目的

当前 TTS 训练中的 LLM token validation accuracy 不能可靠反映 Lombard TTS 效果。因此需要建立一套专门用于评估 Lombard 控制效果的指标体系。

核心目标：

1. 内容不能坏：不能明显读错字、漏字；
2. 音色不能漂：Lombard 条件不能严重破坏 speaker similarity；
3. Lombard 方向要对：噪音强度越高，语音应出现合理 Lombard 变化；
4. Lombard 幅度要够：变化不能只是 muted Lombard，要尽量接近真实 Lombard speech 的幅度。

---

## 1. 数据集使用方式

目前有两个 Lombard TTS 数据集，文本基本不同。

建议划分：

| 数据集 | 用途 | 说明 |
|---|---|---|
| Dataset A | train / in-domain validation | 当前训练用的数据集，从中留出 heldout 部分做同分布测试 |
| Dataset B | cross-text / cross-style test | 另一个文本不同的数据集，用于泛化测试 |

注意：

- Dataset B 可以作为测试集；
- 但由于 A/B 文本不同，不能做逐句绝对值对齐；
- 应在每个数据集内部计算 40/60/80 dB 的相对变化；
- Dataset B 主要用于证明模型不是记住训练文本，而是学到了 noise level → Lombard style 的映射。

---

## 2. 固定验证集设计

建议固定一个小规模 validation set，用于每个 checkpoint 自动评测。

推荐配置：

```text
20 条文本 × 5 种噪音 × 3 个 dB level = 300 条合成音频
```

如果生成成本较高，可以先用：

```text
10 条文本 × 5 种噪音 × 3 个 dB level = 150 条合成音频
```

每个模型 / checkpoint 都用完全相同的文本和噪音条件。

---

## 3. 指标组一：内容保持 Content Preservation

### 3.1 ASR CER / WER

用外部 ASR 识别合成语音，与输入文本比较。

记录：

```text
CER
WER
Deletion rate
Substitution rate
Insertion rate
```

中文优先看 CER，英文可看 WER 或 CER。

---

### 3.2 CER Gap

不要优先使用 CER ratio，因为 base CER 可能很低甚至为 0，ratio 不稳定。

推荐：

```text
CER_gap = CER_lombard - CER_base
```

其中：

- `CER_base`：原始 TTS 模型合成结果的 CER；
- `CER_lombard`：Lombard TTS 模型合成结果的 CER。

目标：

```text
CER_gap 越接近 0 越好，不能明显上升。
```

---

### 3.3 Bad Case Rate

统计严重失败样本比例：

```text
bad_case_rate_10 = proportion(CER > 10%)
bad_case_rate_20 = proportion(CER > 20%)
```

目标：

```text
bad case rate 越低越好。
```

---

## 4. 指标组二：音色保持 Speaker Preservation

如果已有 speaker similarity 工具，则计算：

```text
SIM_base
SIM_lombard
SIM_gap = SIM_lombard - SIM_base
```

目标：

```text
SIM_gap 越接近 0 越好，不能明显下降。
```

也可以同时记录：

```text
SIM_ratio = SIM_lombard / SIM_base
```

但主表建议报告 `SIM_gap`，更直观。

---

## 5. 指标组三：Lombard 方向一致性

对每个文本、每个 noise type，分别生成：

```text
40 dB / 60 dB / 80 dB
```

提取声学特征：

```text
RMS
HF ratio
Spectral centroid
F0 mean
F0 std
Duration
Voiced ratio，可选
```

---

### 5.1 Direction Accuracy

定义：

```text
Direction Accuracy = 满足 feature_80 > feature_40 的样本比例
```

适用特征：

```text
RMS
HF ratio
Spectral centroid
F0 mean
F0 std
```

Duration 方向需要谨慎解释，因为不同数据和说话风格下可能不完全一致，可单独报告。

---

### 5.2 Monotonicity Score

定义：

```text
Monotonicity = 满足 feature_40 <= feature_60 <= feature_80 的样本比例
```

该指标比 Direction Accuracy 更严格。

输出表格示例：

| Model | RMS Dir | HF Dir | Centroid Dir | F0 Mean Dir | Duration Dir | RMS Mono | HF Mono | F0 Mono |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K=1 |  |  |  |  |  |  |  |  |
| K=4 |  |  |  |  |  |  |  |  |

---

## 6. 指标组四：Lombard 幅度

这是当前最关键的指标，因为已有结果主要问题是 muted Lombard，即方向对但幅度弱。

---

### 6.1 Delta

对每个声学特征计算：

```text
Delta_syn = feature_syn_80dB - feature_syn_40dB
Delta_real = feature_real_80dB - feature_real_40dB
```

其中：

- `Delta_syn`：合成 Lombard TTS 的变化幅度；
- `Delta_real`：真实 Lombard 录音的变化幅度。

---

### 6.2 Delta Ratio

定义：

```text
Delta_ratio = Delta_syn / Delta_real
```

目标：

```text
Delta_ratio 越接近 1 越好。
```

如果：

```text
Delta_ratio < 1
```

说明合成 Lombard 幅度弱于真实 Lombard。

如果：

```text
Delta_ratio > 1
```

说明可能过度增强，需要结合听感和 CER 判断。

---

### 6.3 Slope，可选

也可以拟合：

```text
feature = a * dB + b
```

记录 synthetic slope 和 real slope：

```text
slope_ratio = slope_syn / slope_real
```

该指标比只看 40→80 delta 更充分利用 40/60/80 三个点。

---

## 7. 两个数据集上如何计算 Delta Ratio

### 7.1 In-domain Dataset A

在 A-heldout 内部计算：

```text
Delta_real_A = mean(real_A_80 - real_A_40)
Delta_syn_A  = mean(syn_A_80  - syn_A_40)
Delta_ratio_A = Delta_syn_A / Delta_real_A
```

---

### 7.2 Cross-text Dataset B

在 B 内部计算：

```text
Delta_real_B = mean(real_B_80 - real_B_40)
Delta_syn_B  = mean(syn_B_80  - syn_B_40)
Delta_ratio_B = Delta_syn_B / Delta_real_B
```

注意：

```text
不要用 syn_A_delta / real_B_delta 做严格结论。
不要跨数据集做逐句绝对值对齐。
```

---

## 8. 主结果表建议

### 8.1 内容与音色保持表

| Test Set | Model | CER | CER Gap vs Base | Bad Case Rate | SIM | SIM Gap vs Base |
|---|---|---:|---:|---:|---:|---:|
| A-heldout | Base TTS |  | - |  |  | - |
| A-heldout | K=1 |  |  |  |  |  |
| A-heldout | K=4 |  |  |  |  |  |
| B-cross | Base TTS |  | - |  |  | - |
| B-cross | K=1 |  |  |  |  |  |
| B-cross | K=4 |  |  |  |  |  |

---

### 8.2 Lombard 方向表

| Test Set | Model | RMS Dir | HF Dir | Centroid Dir | F0 Mean Dir | F0 Std Dir | Duration Dir |
|---|---|---:|---:|---:|---:|---:|---:|
| A-heldout | K=1 |  |  |  |  |  |  |
| A-heldout | K=4 |  |  |  |  |  |  |
| B-cross | K=1 |  |  |  |  |  |  |
| B-cross | K=4 |  |  |  |  |  |  |

---

### 8.3 Lombard 幅度表

| Test Set | Model | RMS Δ | RMS Ratio | HF Δ | HF Ratio | Centroid Δ | Centroid Ratio | F0 Mean Δ | F0 Mean Ratio | Duration Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A-heldout | K=1 |  |  |  |  |  |  |  |  |  |
| A-heldout | K=4 |  |  |  |  |  |  |  |  |  |
| B-cross | K=1 |  |  |  |  |  |  |  |  |  |
| B-cross | K=4 |  |  |  |  |  |  |  |  |  |

---

## 9. Checkpoint 选择规则

不要用 LLM validation accuracy 选 checkpoint。

建议选择规则：

```text
1. CER_gap 不明显上升；
2. SIM_gap 不明显下降；
3. RMS / HF / Centroid 的 Direction Accuracy 和 Monotonicity 更高；
4. RMS / HF / Centroid / F0 的 Delta Ratio 更接近 1；
5. 听感无明显爆音、重复、漏字、错字；
6. 如果多个 checkpoint 接近，优先选择 OOD Dataset B 上也稳定的 checkpoint。
```

---

## 10. 可选综合分数，仅用于内部筛选

可以定义一个内部使用的 Normalized Lombard Score，不建议作为论文主指标。

示例：

```text
NLS = mean(
    clip(RMS_delta_ratio, 0, 1.5),
    clip(HF_delta_ratio, 0, 1.5),
    clip(Centroid_delta_ratio, 0, 1.5),
    clip(F0_mean_delta_ratio, 0, 1.5)
) - lambda * max(0, CER_gap)
```

用途：

```text
快速筛 checkpoint。
```

注意：

```text
论文中仍建议分项报告 CER、SIM、Direction、Delta Ratio。
```

---

## 11. 当前阶段 P0 实现清单

请优先实现以下指标脚本：

```text
1. ASR CER / WER
2. CER_gap = CER_lombard - CER_base
3. SIM_gap = SIM_lombard - SIM_base，可选
4. RMS_delta = RMS_80 - RMS_40
5. HF_delta = HF_80 - HF_40
6. Centroid_delta = Centroid_80 - Centroid_40
7. F0_mean_delta = F0_80 - F0_40
8. F0_std_delta = F0std_80 - F0std_40
9. Duration_delta = Duration_80 - Duration_40
10. Direction Accuracy
11. Monotonicity Score
12. Delta Ratio = Delta_syn / Delta_real
```

---

## 12. 当前阶段 P1 实现清单

有时间再实现：

```text
1. slope_ratio = slope_syn / slope_real
2. bad_case_rate
3. OOD Dataset B 上的 Direction / Delta Ratio
4. prefix embedding -> acoustic feature regression R²
5. noisy ASR intelligibility，即合成语音混噪后再跑 ASR
```

---

## 13. 最终判断标准

一个 Lombard TTS 模型是否有效，不看 LLM token acc，而看：

```text
在 CER / SIM 基本不变差的前提下，
RMS、HF ratio、spectral centroid、F0 等特征是否随 dB 上升呈现正确方向，
并且 40→80 dB 的变化幅度是否更接近真实 Lombard speech。
```
