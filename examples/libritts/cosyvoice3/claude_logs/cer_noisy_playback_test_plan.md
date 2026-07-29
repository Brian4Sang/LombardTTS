# 闭环 Noisy-Playback CER 测试计划（2026-07-23）

## 1. 目的与设计

测"真实使用闭环"：模型在噪声条件 c=(type, dB) 下合成 → 把**同一条噪声按该
条件对应的强度**混回语音 → ASR 测 CER/WER。对比：

- **Base**（none 合成 = 原版 CosyVoice3，不知道环境）放进环境 c；
- **LM+Flow**（条件化合成）放进同一环境 c；
- 干净（0dB/none）作为地板。

与已有 noisy_asr 实验的区别：那次是固定 SNR 网格 + 只测 80dB 条件；这次
噪声强度**跟随条件 dB**（40 弱 / 60 中 / 80 强），Lombard 提升的响度自动
转化为 SNR 优势——这正是 Lombard 效应的生态学意义。

## 2. 数据集与 ASR

| | 中文 | 英文 |
|---|---|---|
| 文本 | seed-tts-eval test-zh（2020 条，采样 200，固定种子） | test-en（1088 条，采样 200） |
| 已就位 | `/data2/niushihao/datasets/lombard/seedtts_texts/zh_meta.lst` | 同目录 `en_meta.lst`（第 4 字段为目标文本） |
| ASR | whisper large-v3（与套件一致；可选补 paraformer-zh 对齐 seed 官方） | whisper large-v3（= seed 官方约定） |
| 指标 | 字符级 CER（沿用套件 norm_zh） | 词级 WER（小写化+去标点，需新增实现） |

注意：我们的合成协议是固定音色（1021 embedding + instruct，无 prompt 音频），
**不是 seed 官方 zero-shot 协议**——数字不能直接和 CosyVoice3 论文表对比，
计划里只做自身模型间对比。英文文本还是**跨语言泛化测试**：adapter 只在中文
Lombard 数据上训过，英文合成的 Lombard 条件化是否成立本身是一个新结论点。

## 3. 关键设计：噪声强度标定（先导实验决定）

数字域没有绝对 SPL，只能定"锚点 + 间隔"：
- **间隔固定 ×10 / 20dB**（与训练 bank 的 SPL 缩放约定一致，物理自洽）；
- **锚点需标定**：实测合成语音 RMS≈0.051（−25.8 dBFS）。若照搬 bank 锚点
  （60dB 噪声 RMS=0.05），三档 SNR ≈ +20 / 0 / −20 dB——而之前实验证明
  whisper 在 −15dB 已饱和（CER 0.8-0.9），80dB 档会全部打崩、无区分度。
- **建议锚点**：60dB 噪声 RMS = 0.016 → 三档 SNR ≈ +30 / +10 / −10 dB
  （40dB≈近干净，60dB 可分辨，80dB 困难但不饱和）。
- **先导标定**（正式跑之前）：20 条 zh 文本 × 3 个候选锚点（0.05 / 0.016 /
  0.009）× 三档，跑 whisper，选 base 在 60dB 落于 CER 0.15-0.5 且 80dB
  <0.9 的锚点。约 360 条 ASR，单卡 20 分钟。
- **[0723 标定结果] anchor60 = 0.016 当选**：base CER 40/60/80 =
  0.19/0.14/0.25（0.05 时 80dB 达 0.68 近饱和；0.009 时 80dB 无区分度）。
  P2 命令带 `--anchor60 0.016`。40dB 略高于 60dB 是 12 文本小样本 +
  base bad case 的噪声，正式实验配对设计不受影响。

削峰：混合后 |peak|>1 时整体缩放（不改 SNR）。噪声裁剪按 (text_id, type)
确定性选取，保证 base/条件版逐对可比。

## 4. 规模与流程

| 阶段 | 内容 | 量 | 预计 |
|---|---|---|---|
| P0 标定 | 20 zh 文本 × 3 锚点 | ~360 ASR | 单卡 0.5h |
| P1 合成 | 2 语言 × 200 文本 × (none + 5 类型 × 3dB)，LM+Flow，spk 1021 | 6400 token 生成 | 3 卡 ≈ 2×2h |
| P2 混噪+ASR | 每 (文本,type,dB)：base-mix + cond-mix；另加干净对照 | ~12.8k ASR | 5 卡 ≈ 2-3h |
| P3 报告 | CER/WER 曲线（条件 dB × 模型 × 语言）+ 表 | 纯计算 | 0.5h |

产出：`eval_out/lombard_suite/noisy_playback/{zh,en}/` + `report.md`：

| 语言 | 模型 | clean | 40dB 环境 | 60dB 环境 | 80dB 环境 |
|---|---|---|---|---|---|
（每格 CER/WER；按噪声类型细分的附表；Lombard SNR 增益 = base 与 cond 的
实际混合 SNR 差，单独一列量化"提了多少音量"）

## 5. 预期结论形态

- 若 cond 在 60/80dB 环境显著优于 base 且 clean 无损 → "条件化带来真实
  环境下的可懂度收益"闭环成立（比固定 SNR 版更有说服力）；
- 英文若同样成立 → 跨语言 Lombard 泛化（新贡献点）；若英文 clean CER 即
  劣化 → 标注为 limitation（中文语料训练的 adapter 干扰英文合成）。

## 6. 待确认

1. 200 文本/语言的规模是否 OK（可 100 起步）；
2. zh 是否需要补 paraformer（对齐 seed 官方口径，需装 funasr）；
3. 说话人固定 1021 一个，还是加一个 unseen（tianqing）做双保险。
