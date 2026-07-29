# 实验缺口清单（2026-07-13，周一交付物）

对照 `lombard_tts_weekly_plan_0713.md`（已按当日修正更新）逐项盘点：
哪些已完成只需制表，哪些必须补生成，哪些有协议缺口要先修。

## 一、已完成，只需制表/计算（零生成成本）

| 项目 | 状态 | 位置 |
|---|---|---|
| 六模型统一评测（§2.1） | ✅ 已制表 | `eval_out/lombard_suite/summary_0713/{main_results.csv, main_table.md}` |
| K=1/4/8 消融表 | ✅ 已制表 | `summary_0713/ablation_k.md` |
| LM/Flow 消融表 | ✅ 已制表 | `summary_0713/ablation_lm_flow.md` |
| Seen-speaker vs unseen-speaker（部分） | 数据已有 | b1/b10 本就是 unseen，report.md 已有 per-spk CER/SIM；Δratio/Direction 按 spk 拆分需从各模型 `synth_features.csv` 重算（脚本待写，无需生成） |
| 单调性 / Spearman / dB 趋势图（§2.4） | 数据已有 | 各模型 `synth_features.csv` 直接可算，无需重新合成 |
| DEMAND unseen noise bank | ✅ 已存在 | `/data2/niushihao/datasets/lombard/noise_bank_demand.pt`：18 类 × 40/60/80 dB × 20 crops，meta（center_db 60 / ref_rms 0.05 / normalize）与训练 bank 完全一致，直接可用 |
| 参数量与训练开销表 | 从 config/log 统计即可 | LM adapter + flow adapter ≈ 2.45M；训练时长见 claude_logs |

## 二、必须补生成（本周真实验缺口，按优先级）

1. ✅ **Noise-OOD**（0714 完成合成+ASR，metrics 进行中）：扩到 **DEMAND 全
   18 类**（用户要求），tag `noiseood_lmflow_ep99`，22000 wav，4 音色
   （1021/1166/tianqing/zhihao）。分析按 near-OOD（PCAFETER/PRESTO/SCAFE/
   OMEETING≈babble、TCAR≈volvo）/ far-OOD（其余 13 类）分组
   （`tools/ood_report.py`）。
2. ✅ **Speaker-OOD**（0714 完成）：tianqing/zhihao（`spkood_lmflow_ep99`）。
   结果：方向保持（Dir rms 0.77≈域内），幅度衰减（rms 0.70/f0 0.62/
   centroid 0.56），CER 无损（gap −0.005），**SIM gap 转负（−0.067）**→
   unseen spk 上条件化有轻微音色偏移，写 limitation。
3. ✅ **Joint-OOD**：包含在 noiseood tag 内（tianqing/zhihao × DEMAND）。
4. 🔄 **Noisy ASR（§2.3）**：`tools/noisy_asr_eval.py` 已写好并启动
   （0714）：同条件噪声、SNR 0/-5/-10/-15、orig+norm 双响度、含 50 条真实
   Lombard 参照，共 8400 条，5 shard。
5. **主观听测包（§2.5）**：10 文本 × 2 spk × 2 噪声 × {40,80} dB ×
   {Base, LM-only, LM+Flow, GT}，或 pairwise A/B；核心问题 = HF 过冲
   （B 集 Δratio 1.18）是否刺耳。
6. **方法结构图 + 声谱图案例**：写作素材，周四五做。

## 三、协议缺口（周二跑 OOD 前必须先修）

- `eval_lombard_suite.py` 的 Direction / Δratio 依赖同集同类型真实录音 Δ
  （`real_deltas.json`），DEMAND 类别没有真实参照 → 需给 report 加
  **先验方向模式**：unseen 条件下 Direction 按全局 Lombard 先验判
  （rms↑ / centroid↑ / hf_ratio↑ / f0_mean↑ / dur↑ 随 dB），幅度只报绝对 Δ
  与 Mono/Spearman，不报 Δratio。
- OOD synth 需要确认 `--noise_bank` 换成 demand bank 后 type 名解析
  （`STEM_RE` 的 `[a-z0-9]+` 不匹配大写 DEMAND 类名，需归一为小写或扩展正则）。

## 四、明确不做（与周计划 §5 一致）

第二 TTS 基座、可学习 BEATs、更多 K、E-F2（mu 逐帧残差）、read 语料合并重
训、大规模 MOS。f0_std 弱、B 集 dur 方向错、hf 轻微过冲 → limitation 处理。
