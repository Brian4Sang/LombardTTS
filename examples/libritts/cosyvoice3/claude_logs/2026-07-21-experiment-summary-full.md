# Lombard 噪声条件 TTS —— 实验与分析总结（截至 2026-07-21）

> 汇总全部 claude_logs 纪要与 eval_out 产出，含 07-15 三个机制实验（此前未单独成文）。
> 单文件可独立阅读；取代 2026-07-14-project-experiment-summary.md。

---

## 0. 项目目标与最终方法

给 CosyVoice3（Qwen2-0.5B LLM + flow + HiFT，**全部冻结**）外挂**冻结 BEATs**
噪声编码器，按（噪声类型 × dB）条件化生成 Lombard 风格语音（输出是干净语音，
噪声只是条件）。硬约束：全增量实现，不改 CosyVoice 原文件。

**最终方法（V2 双侧条件化，总可训练 ≈ 2.45M）**：
- dB 编码：噪声波形按居中 SPL 缩放（40dB=×0.1 / 60=×1 / 80=×10）后过 BEATs，
  无显式 level embedding（诊断证明不需要）；
- **LM 侧**：MLP adapter（768→512→4×896）→ **K=4 前缀 token** 插 `<sos>` 后
  （2.23M，`exp/cosyvoice3_noise_k4/llm/epoch_98_whole.pt`）；
- **Flow 侧**：BEATs→零初始化 MLP→加在 spks 全局向量（0.22M，
  `exp/cosyvoice3_noise_flow/flow/epoch_99_whole.pt`）。

---

## 1. 阶段一（06-15~06-19）：搭建与首轮训练

- 全链路：noise_bank 离线预计算（5 NOISEX × 3dB × 20 裁剪）、前缀注入、
  parquet 数据流、单卡 4090（~2.3min/ep）；BEATs 向量类型可分 0.987、
  dB 类型内可分 1.000 且单调。
- **V1 adapter-only**（0.69M）：best CV ep97 2.969/0.270，平稳无过拟合；
- V2-V5 四版 LoRA 当时结论"打不过 adapter"——**后证全部无效**（§3 bug）。
- token 级验证：不同噪声条件 token 显著发散（条件通路生效）。

## 2. 阶段二（06-21~06-22）：首轮客观评测与 OOD 初探

- **方向学到、幅度 muted**：rms/hf_ratio 5/5、centroid 4/5 命中真实趋势；
  f0_mean 3/5、f0_std 没学到；真实 white 40→80 rms +3.7dB vs 合成 +1.4dB。
- 归因 → 三个改进方向：多 prefix、flow 条件化、显式 level。
- DEMAND 11 类集外噪声（V1）：9-10/11 方向正确 → dB 映射与噪声类型解耦。
- 集外说话人（tianqing）听感差 = 冻结 flow 的 zero-shot 渲染问题
  （LM 不接收说话人输入，token 与 1021 逐条相同），与噪声训练无关。

## 3. 重大 bug：peft 改名（V2-V5 作废）

`lora=True` 时 peft 把 backbone 键名改成 `base_model.model...`，strict=False
加载导致 llm.pt 语音 backbone 没灌入 → V2-V5 实际训在**原始文本 Qwen2** 上，
其全部结论无效。修复：peft 命名重映射 ckpt
`warmstart_FIXED_speechbase_plus_adapter.pt`（**以后任何 LoRA 必须用它**）。
修复后 V6（FFN-LoRA ep33）CV 2.761/0.293 曾为 token 指标最佳。

## 4. 阶段三（07-04~07-07）：探针、K-prefix、正式评测体系

- **表示探针**：dB/type 信息经 adapter 完好保留、集内 dB 信噪比放大 2 倍
  （3.18→6.5）→ 瓶颈在下游，主攻多 prefix，训 BEATs 无动机。
- **评测套件 `eval_lombard_suite.py`**：A(instruction dev)/B(read，text-OOD)
  各 100 文本 × 16 条件 × 4 音色（1021/1166 + b1/b10 任何训练未见）；
  Direction/Mono 按同集同类型真实 Δ 符号；CER=whisper large-v3；SIM=campplus；
  600 条真实参照自包含。
- **K 对比**（每模型 12800 条）：

| | K=1 | **K=4（当选）** | K=8 |
|---|---|---|---|
| token CV | 2.969 | 2.940 | **2.933** |
| B: Δratio rms/centroid/hf | .47/.59/.72 | **.54/.90/.97** | .21/.29/.43 |
| A: Δratio dur | −.23（反向） | **.93** | −1.28 |

- **方法论核心教训：token CV 与 Lombard 控制负相关**——K=8 CV 最好但条件
  声学失效（"有方差、无信号"：扰动与 dB 不对齐，声学平均为零），前缀退化为
  语料风格锚。选型必须用声学 suite。
- prefix-wise 探针：各 token 冗余（CKA≈0.99）无分工 → flow 侧输入直接用
  raw BEATs。none 基线比条件合成更不稳（bad>20% 10-15%）。

## 5. 阶段四（07-08）：Flow 侧条件化 → 当前最佳

三方归因（Δratio，A/B 集）：

| | Flow 单独 | LM 单独(K=4) | **LM+Flow** |
|---|---|---|---|
| rms_db | .21/.25 | .36/.54 | **.56/.84** |
| f0_mean | −.05/−.13 | .46/.75 | **.50/.91** |
| centroid | .07/.12 | .32/.90 | **.39/.99** |
| CER(A) | .029 | .012 | **.0075** |

rms 两通路线性可加；F0 是协同（flow 单独≈0）。B 集 muted 基本解决，
CER 无损反降（bad>20% 0.1%），SIM 持平。
工程：flow 训练 CV loss 无信息量勿选型；align_feat_to_token 修帧错位。

## 6. 阶段五（07-13~07-14）：论文冲刺——统一制表、三组 OOD、Noisy ASR

协议修正：餐厅/咖啡厅≈babble 不算 unseen category；unseen 条件用集均先验
方向、不报 Δratio；Joint-OOD 砍 Text 维度（B 集天然 text-OOD）；unseen
speaker 只报相对量。

**产出**（`eval_out/lombard_suite/summary_0713/`、`noisy_asr/`）：

1. **主表/K 消融/LM-Flow 消融**：六模型统一制表（`main_table.md` 等）。
2. **Speaker-OOD**（tianqing/zhihao，embedding 取自 pretained/spk2info.pt）：
   方向保持（Dir rms 0.77 ≈ 域内 0.78）、幅度衰减（rms ratio 0.70 vs 0.84）、
   CER 无损（0.032）、**SIM gap 转负（−0.067）**→ unseen spk 上条件化有轻微
   音色偏移（limitation）；b1/b10 组几乎无衰减（rms 0.84、f0 ratio 1.07）。
3. **Noise-OOD**（DEMAND 全 18 类 × 4 音色 × B 集，22000 条）：far-OOD 上
   rms Δ 保持约一半（+1.37 vs 域内 +2.68）、方向 0.64；**CER 全部无损
   （≈0.035）**；SIM gap 仍正（音色偏移只与 unseen spk 相关，与噪声无关）。
   逐类：NRIVER/NPARK/OHALLWAY 强（Δ 2.1-2.9），**TBUS 唯一失败（−0.27）**。
4. **Joint-OOD**：rms 方向保持（0.64）但 **f0 崩掉（Δ≈0）** →
   "能量响应比韵律响应更可泛化"。
5. **Noisy ASR**（同条件噪声混合、SNR 0/-5/-10/-15、orig+norm 双响度、含
   真实参照，8400 条）：**响度归一化后优势依然成立**（0dB：LM-only 0.10 vs
   Base 0.18；−5dB：0.30 vs 0.47）→ 可懂度收益来自频谱/时长特征而非音量，
   intelligibility 主线成立；Flow-only≈Base。
6. **连续控制（3 档）**：均值趋势单调，但逐三元组 MonoAcc 远低于真实
   （B rms：0.39 vs 0.86）。

## 7. 阶段六（07-15）：三个零训练机制实验（下一步优先级文档 §2/§3/§6）

### 7.1 LLM–Flow 交叉替换（`cross_swap.md`，近因果证据）

2×2 网格（LM 条件 × Flow 条件，{40,80}²，200 个完整网格）：

| feature | LM eff | Flow eff | 交互 | LM share |
|---|---:|---:|---:|---:|
| dur | +0.134 | **精确为 0** | 0 | 1.00 |
| f0_mean | +1.69 | −0.02 | **+1.06** | 0.99 |
| centroid | +89.9 | +3.5 | −0.8 | 0.96 |
| hf_ratio | +.054 | +.002 | ≈0 | 0.97 |
| rms_db | +2.07 | +0.79 | ≈0 | 0.72 |
| f0_std | +0.25 | **−0.51** | +0.14 | 0.33 |

**修正了原有分工假设**（原以为频谱亮度走 flow）：
- LM 承载几乎全部 Lombard 计划（dur/F0/centroid/hf 96-100%）；
- rms 是唯一真双通路（LM 72% / Flow 28%，纯可加）；
- flow 对 F0 是**门控放大器**（单独为 0，交互项大：只在 LM=80 时放大）；
- **f0_std 学不到的机制根源找到：flow 侧效应为负（−0.51）**。

### 7.2 连续 9 档声级（`continuous_level.md` + 曲线图）

9 档（40..80 step5）bank = `noise_bank_cont9.pt`（3 seen + 3 unseen 类型），
20 B 文本 × 4 spk × 2 模型：

- **群体层成立**：均值曲线在未训练的中间档位平滑插值（rms/centroid/hf
  单调爬升）→ "离散训练 → 连续均值响应"可写进论文；
- **逐句层不成立**：逐句 rho ~0.2、相邻步违反率 ~0.48（≈随机）、全程单调率 0
  —— 5dB 步长的条件差被采样方差淹没。

### 7.3 level × type 方差分解（`variance_decomp.md`，零合成）

- seen 噪声：level 占响应方差 12-22%；**unseen 塌到 3-7%**（type 份额不变
  ~0.35-0.42）→ **OOD 退化就在 level 通路**，解释 Noise-OOD 幅度减半与
  Joint-OOD F0 崩溃；
- 失败有声学规律：**宽带噪声 level 响应强（NRIVER +2.70 / NPARK +2.64），
  低频主导最弱（TBUS −0.30；seen 里 volvo 也最弱 +1.71）**——推测 BEATs 对
  低频 rumble 的 SPL 缩放不敏感；
- 逐句 std 2.7-4.5 dB >> 均值 Δ 1-3 dB，与逐句 MonoAcc 低同源。

### 7.4 由此确定的训练决策

| 候选 | 决策 | 依据 |
|---|---|---|
| **逐句 ranking loss** | **GO（唯一主线训练）** | 三实验同时指向逐句一致性；语料跨 dB 平行天然支持；flow 侧先做（5h/次）；待定：可微 strength 来源（CFM 插值目标 vs 独立 head） |
| continuous level embedding | NO-GO | 均值插值已成立，其目标问题不存在 |
| 多层 BEATs 加权 | 可选加分 | 若中间层对低频 SPL 更敏感可救 TBUS/volvo；4h 一次 |
| 解冻 BEATs | 不做 | 证据链不支持 |

---

## 8. 结论一页纸（论文主线支撑）

1. 单侧 LLM 条件化有 Lombard 趋势但幅度不足；K=4 是 sweet spot，K=8 条件
   失效且 token loss 更好——**选型必须用声学指标**；
2. **分工（因果版）**：LM 承载几乎全部 Lombard 计划，flow 补能量实现（28%
   rms）并门控放大 F0；f0_std 缺失源于 flow 负效应；
3. 仅 2.45M 可训练、全 base 冻结；
4. 泛化：text-OOD √；speaker-OOD 方向保持/幅度衰减/轻微音色偏移；
   noise-OOD（18 类）方向六成/幅度一半/CER 无损；Joint-OOD 能量保持、F0 丢失
   ——机制 = level 通路 OOD 衰减（方差分解）；
5. 噪声环境可懂度：归一化后仍显著优于 base；
6. 连续控制：均值层插值平滑，逐句层近随机 → ranking loss 动机；
7. limitations：f0_std（flow 负效应）、B 集 dur 方向错（LM token 侧）、
   A 集 rms/centroid 仍偏 muted、hf 轻微过冲（1.18）、逐句一致性低、
   低频噪声（TBUS/volvo）level 响应弱。

## 9. 未完成清单

- **训练**：flow 侧逐句 ranking loss（设计待定稿）；可选多层 BEATs 加权；
- **评测**：§2.5 小规模主观听测（核心问题：hf 过冲是否刺耳；连续控制
  pairwise ordering 可并入）；
- **写作素材**：方法结构图、声谱图案例、泛化/机制结果图、参数量表；
- **论文初稿**。

## 10. 产物索引

| 内容 | 位置 |
|---|---|
| 主表/消融/OOD/单调性/机制实验 | `eval_out/lombard_suite/summary_0713/*.md` + 图 |
| Noisy ASR | `eval_out/lombard_suite/noisy_asr/report.md` |
| 各模型评测明细 | `eval_out/lombard_suite/<tag>/report.md`（adapter_ep99/k4_ep98/k8_ep78/flowonly_ep99/lmflow_ep99/spkood/noiseood） |
| 工具链 | `tools/{eval_lombard_suite, summarize_lombard_results, analyze_lombard_trends, ood_report, noisy_asr_eval, eval_continuous_level, eval_cross_swap, analyze_variance_decomp}.py` |
| 噪声 bank | `/data2/niushihao/datasets/lombard/{noise_bank, noise_bank_demand, noise_bank_cont9}.pt` |
| 主模型 ckpt | LM: `exp/cosyvoice3_noise_k4/llm/epoch_98_whole.pt`；Flow: `exp/cosyvoice3_noise_flow/flow/epoch_99_whole.pt` |

---


## 11. 附录（2026-07-23）：自录数据集趋势体检

> 工具 `tools/analyze_real_dataset.py`；产物 `eval_out/real_dataset_analysis/`
> （report.md + outliers_*.csv 听测清单 + triplet_deltas_*.csv 全量 Δ）。
> 对 instruction（5952 三元组）/ read（5999 三元组）全量数据，按（噪声类型 ×
> dB 三元组）检查真实录音本身是否符合 Lombard 趋势。

**总体：数据质量好。**
- rms 方向一致率 0.97–1.00：instruction 反转仅 29 个（0.5%）+ 平坦 107
  （1.8%）；read 反转 107（1.8%）+ 平坦 203（3.4%）。
- 特征强度排序：rms（0.99）> hf（0.90-0.92）> centroid（0.87）>
  f0_mean（0.75）>> f0_std / dur（0.52-0.68，弱）。
- instruction 的 Lombard 强于 read（rms Δ +4.2 vs +3.3 dB）。

**三个发现：**
1. **read × factory2 系统性异常**：read 的 107 个反转里 80 个（75%）集中在
   factory2，且以男性说话人为主（该场景 rms 一致率 0.90，其余 0.98-1.00）
   —— 待人工听测确认是录制/切分问题还是说话人未配合；若确认为脏数据，
   剔除约 1.3% 后可与 ranking loss 一并重训。
2. **vovlo 是两集共同最弱场景**（rms Δ 仅 +2.5dB、f0 +1.7Hz/一致率 0.60、
   instruction 的 dur 方向为负）——与模型侧"volvo/TBUS（低频噪声）响应
   最弱"互证：**真人对低频噪声的 Lombard 响应本来就弱**，模型的弱响应
   部分是忠实反映数据（可写进论文分析章节）。
3. **模型 f0_std/dur 短板部分继承自数据**：数据本身这两个特征方向一致率仅
   0.52-0.68（read 的 dur Δ ≈ 0）——limitation 归因应修正为"数据信号弱"
   而非单纯"模型没学到"。

## 12. 附录（2026-07-24）：闭环 Noisy-Playback CER 实验（进行中）与 en 时长核实

> 计划：`claude_logs/cer_noisy_playback_test_plan.md`；工具
> `tools/noisy_playback_eval.py`；产物 `eval_out/lombard_suite/noisy_playback/`。

### 实验设计与进度

测"真实使用闭环"：模型在条件 (type, dB) 下合成 → **同一噪声按条件对应强度
混回**（anchor60=0.016，×0.1/×1/×10 → SNR ≈ +30/+10/−10 dB，P0 标定选定：
bank 原值 0.05 会让 80dB 档 CER 0.68 近饱和）→ whisper large-v3 测
zh CER / en 词级 WER。base（none 合成 ≡ 原版 CosyVoice3，"不知道环境"）
放进同一环境作对照，base/cond 用同段噪声裁剪严格配对。

- 文本：seed-tts-eval **全量**（zh 2020 / en 1088，HF 镜像缓存在
  `/data2/niushihao/datasets/lombard/seedtts_texts/`）。注意：固定音色协议
  （非官方 zero-shot），数字不与论文表直接对比；**en = 跨语言泛化测试**
  （adapter 只训过中文）。
- 音色：1021（域内）+ tianqing/zhihao（unseen），token 三音色共享。
- P1 合成 ✅（07-24）：zh 96,960 + en 52,224 wav，零报错；en 抽查干净/
  Lombard 版 whisper 转写全对。
- P2 混噪 ASR 🔄：约 29 万条，5 卡 ~20-24h。
- **待出指标**：语言 × 音色 × 模型(base/cond) × 环境(clean/40/60/80dB) 的
  CER/WER 矩阵；按噪声类型细分附表；Lombard 实测 SNR 增益（cond 与 base
  混合时的 SNR 差 = "条件化提了多少有效音量"）。判读：若归一环境下 cond
  显著优于 base 且 clean 无损 → 闭环可懂度收益成立；en 若同样成立 →
  跨语言泛化新结论。

### en 条件合成时长膨胀的核实（07-24）

抽查发现 en 条件样本比 none 明显变长，全量核实（spk 1021，时长读文件头 +
150 文本抽样测尾部静音）：

| | zh cond/none 时长比 | en cond/none 时长比 |
|---|---|---|
| 40 dB | 1.19 | 1.30 |
| 60 dB | 1.20 | 1.31 |
| 80 dB | 1.21 | 1.31 |
| ratio>1.5 占比 | ~11% | ~22% |

三个结论：
1. **膨胀真实存在且 en（1.30×）明显大于 zh（1.19×）**；
2. **与 dB 无关**（40/60/80 几乎相同）→ 不是 Lombard 语速变慢（那应随 dB
   增长），而是**前缀把生成锚定到中文 Lombard 语料的说话风格**（与 07-07
   "任意前缀都是语料风格锚"结论同源），对英文文本的拖拽更明显；
3. **不是尾部静音/终止问题**（trailing silence 均 ~0.12s；active 占比仅从
   90%→79% 轻微下降 = 句内停顿略多）。
   对 WER 的影响预计中性偏正（慢语速对 ASR 无害），但写论文时 en 的
   duration 指标要单独说明这个 style-anchor 效应。
