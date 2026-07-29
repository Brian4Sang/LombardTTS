# 项目总结：BEATs 噪声条件化 CosyVoice3（Lombard 风格 TTS）

> 时间：2026-06-15 ~ 07-24（暂停中，最近一个月精力在 Gemma3-ASR）· 个人研究项目，目标产出论文
> 代码：`/data2/niushihao/codes/CosyVoice`（全部**增量新增**，零修改上游文件，未 push）
> 完整记录：`examples/libritts/cosyvoice3/claude_logs/`（分阶段纪要 + `2026-07-21-experiment-summary-full.md` 总纲）

---

## 0. 一句话与最终方法

给**全部冻结**的 CosyVoice3（Qwen2-0.5B LLM + flow + HiFT）外挂**冻结 BEATs** 噪声编码器，按（噪声类型 × dB）条件化生成 Lombard 风格语音——输出是干净语音，噪声只作条件。仅 **2.45M 可训练参数**。

**最终方法（V2 双侧条件化）**：
- **dB 编码**：噪声波形按居中 SPL 缩放（40dB=×0.1 / 60=×1 / 80=×10）后过 BEATs，无显式 level embedding（诊断证明 BEATs 空间 dB 完美可分且单调，不需要）；
- **LM 侧**：MLP adapter（768→512→4×896）→ **K=4 前缀 token** 插 `<sos>` 后（2.23M）；
- **Flow 侧**：BEATs → 零初始化 MLP → 加在 spks 全局向量上（0.22M）。
- 主 ckpt：LM `exp/cosyvoice3_noise_k4/llm/epoch_98_whole.pt` + Flow `exp/cosyvoice3_noise_flow/flow/epoch_99_whole.pt`。

**数据**：自录 Lombard 语料（instruction 5952 / read 5999 组三元组，同文本跨 3 个 dB 平行；5 种 NOISEX 噪声 × 40/60/80 dB SPL）；噪声 embedding 来自独立噪声文件（不带说话人信息，天然无 speaker/env 混淆）。

---

## 1. 阶段一（06-15~19）：搭建与首轮训练

- 全链路打通：noise_bank 离线预计算（5 类 × 3dB × 20 裁剪）、前缀注入（`llm_noise.py` 把噪声折成首个 instruct token，复用父类 `prepare_lm_input_target`）、parquet 数据流、单卡 4090（~2.3min/ep）；
- 前置验证：BEATs 向量噪声类型可分 0.987，dB 在类型内可分 1.000 且单调；
- **V1 adapter-only**（0.69M）训练平稳无过拟合；token 级验证不同噪声条件下生成 token 显著发散（条件通路生效）。

## 2. 阶段二（06-21~22）：首轮客观评测

- **方向学到、幅度 muted**：rms/hf_ratio 5/5 命中真实趋势、centroid 4/5；f0_mean 3/5、f0_std 没学到；幅度如真实 white 40→80 rms +3.7dB vs 合成仅 +1.4dB → 引出三个改进方向：多 prefix、flow 条件化、显式 level；
- DEMAND 11 类集外噪声：9-10/11 方向正确 → dB 映射与噪声类型解耦；
- 集外说话人听感差被定位为冻结 flow 的 zero-shot 渲染问题，与噪声训练无关。

## 3. 重大 bug：peft 改名导致 V2-V5 全部作废

`lora=True` 时 peft 把 backbone 键名改成 `base_model.model...`，strict=False 加载**静默**没灌入语音 backbone → V2-V5 的 LoRA 实际训在原始文本 Qwen2 上，"LoRA 打不过 adapter"的结论全部无效。修复：键名重映射 warmstart ckpt（`warmstart_FIXED_speechbase_plus_adapter.pt`，以后任何 LoRA 必须用它）。修复后 FFN-LoRA 曾为 token 指标最佳。
**教训：strict=False + 权重包装库 = 静默灾难，warmstart 必须校验键覆盖率。**

## 4. 阶段三（07-04~07）：探针、K-prefix、正式评测体系

- **表示探针**：dB/type 信息经 adapter 完好保留、集内 dB 信噪比放大 2 倍 → 瓶颈在下游，训 BEATs 无动机；
- 建立**正式评测套件** `eval_lombard_suite.py`：A（instruction dev）/B（read，text-OOD）各 100 文本 × 16 条件 × 4 音色；指标 Direction/MonoAcc（按真实 Δ 符号）、CER（whisper large-v3）、SIM（campplus），600 条真实参照自包含；
- **K 对比**（K=1/4/8，各 12800 条）：**K=4 当选**（B 集 Δratio rms/centroid/hf = .54/.90/.97；K=8 全面崩掉且 A 集 dur 反向）；
- **方法论核心教训：token CV loss 与 Lombard 控制能力负相关**——K=8 的 CV 最好但条件声学失效（"有方差、无信号"），前缀退化为语料风格锚。**选型必须用声学 suite，不能看 loss。**

## 5. 阶段四（07-08）：Flow 侧条件化 → 当前最佳

三方归因（Flow 单独 / LM 单独 / LM+Flow）：LM+Flow 全面最优（B 集 Δratio：rms .84 / f0_mean .91 / centroid .99），**B 集 muted 问题基本解决**，CER 反而降（bad>20% 只 0.1%），SIM 持平。rms 两通路线性可加，F0 是协同效应（flow 单独 ≈0）。
工程点：flow 训练的 CV loss 无信息量勿用于选型；`align_feat_to_token` 修帧错位。

## 6. 阶段五（07-13~14）：论文冲刺——统一制表、三组 OOD、Noisy ASR

产出在 `eval_out/lombard_suite/summary_0713/` + `noisy_asr/`：

1. **主表 + K 消融 + LM/Flow 消融**：六模型统一制表；
2. **Speaker-OOD**：方向保持（Dir rms 0.77 ≈ 域内 0.78）、幅度衰减（0.70 vs 0.84）、CER 无损；**SIM gap 转负 → unseen speaker 上有轻微音色偏移（limitation）**；
3. **Noise-OOD**（DEMAND 全 18 类，22000 条）：far-OOD 幅度保持约一半、方向 0.64、**CER 全部无损**；逐类看宽带噪声强（NRIVER/NPARK），**TBUS（低频主导）唯一失败**；
4. **Joint-OOD**：能量响应保持（0.64）但 **F0 崩掉** → "能量比韵律更可泛化"；
5. **Noisy ASR**（条件噪声混回，SNR 0/-5/-10/-15，8400 条）：**响度归一化后可懂度优势依然成立**（0dB：0.10 vs Base 0.18；−5dB：0.30 vs 0.47）→ 收益来自频谱/时长而非单纯音量，**intelligibility 主线成立**；
6. **连续控制（3 档）**：均值单调，但逐三元组 MonoAcc 远低于真实（0.39 vs 0.86）。

## 7. 阶段六（07-15）：三个零训练机制实验（论文机制章节）

1. **LLM-Flow 交叉替换**（2×2 条件网格，近因果证据）：**修正了分工假设**——LM 承载几乎全部 Lombard 计划（dur/F0/centroid/hf 的 96-100%）；rms 是唯一真双通路（LM 72%/Flow 28%，纯可加）；flow 对 F0 是**门控放大器**（单独为 0、交互项大）；**f0_std 学不到的根源 = flow 侧效应为负（−0.51）**；
2. **连续 9 档声级**（40..80 step5，含 unseen 类型）：**群体层成立**（均值曲线在未训练档位平滑插值，可写论文）；**逐句层不成立**（逐句 rho ~0.2，相邻步违反率 ≈ 随机）；
3. **level × type 方差分解**（零合成）：seen 噪声 level 占响应方差 12-22%，**unseen 塌到 3-7%（type 份额不变）→ OOD 退化全在 level 通路**，统一解释了 Noise-OOD 幅度减半与 Joint-OOD F0 崩溃；低频噪声（TBUS/volvo）level 响应最弱，推测 BEATs 对低频 rumble 的 SPL 缩放不敏感。

**由此定训练决策**：逐句 **ranking loss = 唯一主线训练（GO，flow 侧先做）**；continuous level embedding NO-GO（目标问题不存在）；多层 BEATs 加权可选；解冻 BEATs 不做。

## 8. 附录实验（07-23/24）

- **自录数据集趋势体检**（07-23，全量 ~12000 三元组）：数据质量好（rms 方向一致率 0.97-1.00）；三个发现：① read×factory2 系统性异常（75% 反转集中于此，待听测，或剔 1.3% 重训）；② **vovlo/低频场景真人 Lombard 响应本来就弱**——模型弱响应部分是忠实反映数据（论文分析素材）；③ **f0_std/dur 短板部分继承自数据**（数据本身一致率仅 0.52-0.68），limitation 归因要改写；
- **闭环 Noisy-Playback CER 实验**（07-24，进行中被搁置）：模拟真实使用闭环——按条件合成 → 同噪声按对应强度混回（SNR ≈ +30/+10/−10）→ whisper 测 CER/WER，base 严格配对对照；文本用 seed-tts-eval 全量（zh 2020/en 1088），en 兼测跨语言泛化。**进度：P1 合成完成（zh 96,960 + en 52,224 wav），zh ASR 三 shard 跑完（07-24 深夜），en ASR 未完成，最终指标矩阵未产出**；
- **en 时长膨胀核实**（07-24）：en 条件合成比 none 长 1.30×（zh 1.19×），**与 dB 无关** → 不是 Lombard 慢语速，是**前缀把生成锚定到中文 Lombard 语料风格**（style-anchor 效应），论文里 en duration 指标需单独说明。

---

## 9. 结论一页纸（论文主线）

1. 冻结 base + 冻结 BEATs，仅 2.45M 可训练，实现（类型×dB）条件化 Lombard 生成；
2. K=4 前缀是 sweet spot；**token loss 与控制能力负相关，选型必须用声学指标**；
3. 分工（因果版）：LM 定 Lombard 计划，flow 补能量（28% rms）并门控放大 F0；
4. 泛化：text-OOD √；speaker-OOD 方向保持/幅度衰减/轻微音色偏移；noise-OOD 方向六成/幅度一半/CER 无损；Joint-OOD 能量保持、F0 丢失——机制统一为 **level 通路的 OOD 衰减**；
5. 噪声环境可懂度：归一化后仍显著优于 base；
6. 连续控制：均值层平滑插值，逐句层近随机 → ranking loss 动机；
7. limitations：f0_std（flow 负效应 + 数据信号弱）、低频噪声响应弱（数据侧同样弱，可辩护）、逐句一致性低、unseen speaker 轻微音色偏移、en 有 style-anchor 时长膨胀。

## 10. 未完成清单（恢复项目时从这里接）

1. **闭环 Noisy-Playback**：补跑 en ASR shard → 汇总 CER/WER 矩阵 + Lombard 实测 SNR 增益（zh 中间产物已齐，`eval_out/lombard_suite/noisy_playback/`）；
2. **主线训练**：flow 侧逐句 ranking loss（设计待定稿：可微 strength 来源 = CFM 插值目标 vs 独立 head）；可选多层 BEATs 加权（救 TBUS/volvo）；
3. read×factory2 疑似脏数据人工听测，确认后剔除重训；
4. 小规模主观听测（hf 轻微过冲 1.18 是否刺耳）；
5. 论文写作：方法结构图、声谱图案例、泛化/机制结果图、初稿。

## 11. 资产索引

| 内容 | 位置 |
|---|---|
| 总纲文档 | `claude_logs/2026-07-21-experiment-summary-full.md`（含全部阶段与附录） |
| 主表/消融/OOD/机制实验 | `eval_out/lombard_suite/summary_0713/*.md` |
| Noisy ASR / Noisy-Playback | `eval_out/lombard_suite/{noisy_asr/report.md, noisy_playback/}` |
| 数据体检 | `eval_out/real_dataset_analysis/`（report + 听测清单 CSV） |
| 主模型 ckpt | `exp/cosyvoice3_noise_k4/llm/epoch_98_whole.pt` + `exp/cosyvoice3_noise_flow/flow/epoch_99_whole.pt` |
| LoRA 修复 warmstart | `warmstart_FIXED_speechbase_plus_adapter.pt`（任何 LoRA 必用） |
| 工具链 | `tools/{eval_lombard_suite, eval_cross_swap, eval_continuous_level, analyze_variance_decomp, analyze_real_dataset, noisy_playback_eval, ...}.py` |
| 噪声 bank | `/data2/niushihao/datasets/lombard/{noise_bank, noise_bank_demand, noise_bank_cont9}.pt` |
| 新增代码 | `cosyvoice/beats/`、`cosyvoice/llm/llm_noise.py`、`cosyvoice/flow/flow_noise.py`、`cosyvoice/dataset/processor_noise.py`、`conf/cosyvoice3_noise*.yaml` |
| 环境 | conda `cosyvoice`（torch 2.3.1+cu121，peft 0.15.2），`PYTHONPATH=/data2/niushihao/codes/CosyVoice` |
