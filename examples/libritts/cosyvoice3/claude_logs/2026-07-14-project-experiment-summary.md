# Lombard 噪声条件 TTS —— 项目实验总结（截至 2026-07-14）

> 依据 claude_logs 各期纪要（README / EXPERIMENT_REPORT / 06-18 / EVAL_REPORT /
> 07-05 / 07-07 / 07-08 / 0713-14 本周产出）汇总。单文件可独立阅读。

## 0. 项目目标与总体方案

给 CosyVoice3（Qwen2-0.5B LLM + flow + HiFT，全部冻结）外挂一个**冻结的
BEATs 噪声编码器**，按（噪声类型 × dB 级别）条件化生成 **Lombard 风格**语音
（人在噪声中会提高音量、抬升 F0、频谱变亮、放慢语速）。输出仍是干净语音，
噪声只是条件。硬约束：全增量实现，不改 CosyVoice 任何原文件。

**当前最终方法（V2 双侧条件化）**：
- 冻结 BEATs(768d)，dB 用波形 SPL 缩放编码（40dB=×0.1 / 60dB=×1 / 80dB=×10）；
- **LM 侧**：MLP adapter（768→512→4×896）生成 **K=4 前缀 token** 插在
  `<sos>` 后（2.23M，`exp/cosyvoice3_noise_k4/llm/epoch_98_whole.pt`）；
- **Flow 侧**：BEATs→零初始化 MLP→加到 spks 全局向量（0.22M，
  `exp/cosyvoice3_noise_flow/flow/epoch_99_whole.pt`）；
- 总可训练 ≈ 2.45M；数据 stage1_instruction 28.4h（17499/357 划分）。

## 1. 第一阶段（06-15~06-19）：搭建与首轮训练

- 全链路搭通：noise_bank 离线预计算（5 NOISEX 类型 × 3dB × 20 裁剪）、
  `llm_noise.py` 前缀注入、数据 parquet、单卡 4090 训练（~2.3min/ep）。
- 免训练诊断：BEATs 向量 5 类型可分 acc 0.987、类型内 3 档 dB acc 1.000 且
  单调 → 不需要显式 level embedding。
- **V1 adapter-only**（0.69M，冻结全部 LLM）：best CV ep97 2.969/0.270，
  全程平稳无过拟合。
- V2 LoRA(qkvo+ffn 9.49M)、V3 down_proj LoRA(1.8M)、V4 续训 300ep、
  V5 ffn_all(7.3M)——当时结论"LoRA 全打不过 adapter"，**后证明全部无效**（见 §3）。
- token 级验证：不同噪声条件下生成 token 显著发散（条件通路生效）。

## 2. 第二阶段（06-21~06-22）：首轮客观评测与 OOD 初探（V1 模型）

`tools/eval_noise_features.py`，100 文本 × 16 条件，特征 rms/f0/centroid/
hf_ratio/voiced/dur，与真实录音**方向对比**：

- **方向学到了**：rms 5/5、hf_ratio 5/5、centroid 4/5 命中真实趋势；
  f0_mean 仅 3/5、f0_std 基本没学到。
- **幅度 muted**：真实 white 40→80 rms +3.7dB，合成仅 +1.4dB。
- 归因：(a) BEATs 对绝对响度不敏感；(b) 单 token 杠杆有限；(c) F0 主要由
  flow 决定而 flow 未条件化 → 指出后续三个方向：多 prefix、flow 条件化、
  显式 level。
- **集外噪声初探**（DEMAND 11 类，V1 模型）：9-10/11 类方向正确 →
  dB→Lombard 映射与噪声类型基本解耦，可泛化。
- **集外说话人排查**：tianqing 听感差与噪声训练无关——LM 不接收说话人输入
  （同文本同条件 token 与 1021 逐条相同），是冻结 flow 对语料外音色的
  zero-shot 渲染问题。
- **重大 bug（peft 改名）**：`lora=True` 时 peft 把 backbone 键名改成
  `base_model.model...`，strict=False 加载导致 llm.pt 语音 backbone 没灌入，
  V2-V5 实际训在**原始文本 Qwen2**上，结论全部作废。修复：按 peft 命名重映射
  存 `warmstart_FIXED_speechbase_plus_adapter.pt`（以后所有 LoRA 必须用它）。
- **V6**（FFN-LoRA r16/a16 + 修复 base + adapter 热启动，lr2e-5）：
  best ep33 CV 2.761/0.293，token 指标当时最佳。

## 3. 第三阶段（07-04~07-07）：表示探针、K-prefix 与正式评测体系

- **表示探针**（`probe_noise_adapter.py`）：dB/type 信息经 adapter 后完好保留，
  集内 dB 信噪比反而放大 2 倍（3.18→6.5）→ 瓶颈在下游，**多 prefix 是主攻
  方向，训 BEATs 无动机**。
- **正式评测套件**（`eval_lombard_suite.py`）：A(instruction dev)/B(read，
  文本零重叠=text-OOD) 各 100 文本 × 16 条件 × 4 音色（1021/1166 +
  b1/b10 任何训练未见）；Direction/Mono 按**同集同类型真实 Δ 符号**判；
  CER=whisper large-v3（中文归一），SIM=campplus；600 条真实参照自包含。
- **K 对比终版**（每模型 12800 条合成）：

| | K=1 | **K=4（当选）** | K=8 |
|---|---|---|---|
| token CV | 2.969 | 2.940 | **2.933** |
| B: Δratio rms/centroid/hf | .47/.59/.72 | **.54/.90/.97** | .21/.29/.43 |
| A: Δratio dur | −.23（反向） | **.93** | −1.28 |
| B: Direction rms | .67 | **.71** | .57 |

- **核心教训：token CV loss 与 Lombard 控制负相关**——K=8 CV 最好但条件在
  声学上几乎失效（rms Δ≈0、方向~随机），前缀退化成"语料风格锚"。选型必须
  用声学 suite。（这也是为什么 V6 的 token 优势不再是主线依据。）
- prefix-wise 可解释性（`probe_prefix_tokens.py`）：K=8 失效机制 =
  "有方差、无信号"——adapter 输出信息完好、生成仍受扰动，但扰动方向与 dB
  不对齐，声学上平均为零；各 token 结构性冗余（CKA≈0.99）无分工 →
  指导 flow 侧 adapter 直接用 raw BEATs 768d 输入。
- none（无前缀）基线比条件合成更不稳（bad>20% 10-15%），base 对照需谨慎解读。

## 4. 第四阶段（07-08）：Flow 侧条件化（E-F1）→ 当前最佳 V2 双侧

BEATs→零初始化 MLP→加在 flow 的 spks 向量上，0.22M，5h 训练。三方归因
（Δratio，A/B）：

| | Flow 单独 | LM 单独(K=4) | **LM+Flow（最佳）** |
|---|---|---|---|
| rms_db | .21/.25 | .36/.54 | **.56/.84** |
| f0_mean | −.05/−.13 | .46/.75 | **.50/.91** |
| centroid | .07/.12 | .32/.90 | **.39/.99** |
| CER(A) | .029 | .012 | **.0075** |

- **归因清晰**：rms 两通路近似线性可加；F0 是协同（flow 单独≈0，叠加 LM 后
  0.75→0.91）——flow adapter 是"放大 token 已携带韵律的声学实现"，不凭空造 F0。
- B 集 muted 基本解决，CER 不仅无损还降（bad>20% 0.1%），SIM 持平。
- 工程坑：flow 训练 CV loss 无信息量勿选型；processor_noise.align_feat_to_token
  修 token×mel 帧错位。

## 5. 第五阶段（07-13~14 本周）：论文冲刺——统一制表、三组 OOD、Noisy ASR、连续控制

**协议修正**（周计划 [0713 修正]）：餐厅/咖啡厅≈babble 不算 unseen category；
unseen 条件 Direction 用集均先验、不报 Δratio；Joint-OOD 砍 Text 维度；
unseen speaker 只报相对量。

**产出**（`eval_out/lombard_suite/summary_0713/` 与 `noisy_asr/`）：

1. **主表/消融制表**（`summarize_lombard_results.py`）：六模型统一表 +
   K 消融 + LM/Flow 消融，全部复用既有评测。
2. **Speaker-OOD**（tianqing/zhihao，来自 pretained/spk2info.pt）：
   方向保持（Dir rms 0.77 ≈ 域内 0.78），幅度衰减（rms ratio 0.70 vs 0.84），
   CER 无损（0.032），**SIM gap 转负（−0.067）** → unseen spk 上条件化有轻微
   音色偏移（limitation）。b1/b10 组则几乎无衰减（rms 0.84、f0 ratio 1.07）。
3. **Noise-OOD**（DEMAND 全 18 类 × 4 音色 × B 集，22000 条，
   `noiseood_lmflow_ep99`）：far-OOD 9+4 类上 rms Δ 保持约一半
   （+1.37 vs 域内 +2.68），方向 0.64；**CER 全部无损（≈0.035）**；
   SIM gap 仍为正（+0.04，音色偏移只与 unseen spk 相关、与 unseen 噪声无关）。
   逐类：NPARK/NRIVER/OHALLWAY 强（rms Δ 2.1-2.9），**TBUS 唯一失败**
   （Δ −0.27）→ bad case 素材。
4. **Joint-OOD**：rms 方向保持（0.64）但 **f0 崩掉（Δ≈0）** →
   "能量响应比韵律响应更可泛化"。
5. **Noisy ASR**（`noisy_asr_eval.py`：同条件噪声混合、SNR 0/-5/-10/-15、
   orig+norm 双响度、含真实参照，8400 条）：**响度归一化后优势依然成立**
   （0dB：LM-only 0.10 vs Base 0.18；−5dB：0.30 vs 0.47）→ 可懂度收益来自
   频谱/时长特征而非单纯变响，intelligibility 主线成立。Flow-only≈Base
   （再证 flow 是放大器）。
6. **连续控制**（`analyze_lombard_trends.py`）：群体均值趋势三模型均单调，
   但逐三元组 MonoAcc 远低于真实（B rms：LM+Flow 0.39 vs Real 0.86）→
   模型学到平均响应、逐句一致性不足（analysis/limitation 素材）。

## 6. 当前结论一页纸

1. 单侧 LLM 条件化产生 Lombard 趋势但幅度不足；K 有 sweet spot（K=4），
   过大（K=8）条件失效且 token loss 反而更好——选型必须用声学指标。
2. LLM 管高层韵律/duration/token，flow 管低层声学实现；双侧条件化把 B 集
   muted 基本解决，且 CER/SIM 无损甚至改善。
3. 仅 2.45M 可训练参数、冻结全部 base；
4. 泛化：unseen 文本（B 集全程）√；unseen speaker 方向保持/幅度衰减/轻微
   音色偏移；unseen 噪声（18 类）方向保持约六成、幅度约一半、CER 无损；
   Joint-OOD 能量保持、F0 丢失。
5. 噪声环境可懂度：归一化后仍显著优于 base → 收益是真 Lombard 特征。
6. 残余短板（limitation）：f0_std 未学到；B 集 dur 方向错（继承 LM token）；
   A 集 rms/centroid 仍偏 muted；hf 轻微过冲（B 1.18，待听感确认）；
   逐句单调一致性低于真实；TBUS 类失败。

## 7. 未完成

- §2.5 小规模主观听测包（核心问题：hf 过冲是否刺耳）；
- 方法结构图、声谱图案例、泛化结果图；参数量/开销表；
- 论文初稿（Intro/Method/Exp Setup 起笔）。
