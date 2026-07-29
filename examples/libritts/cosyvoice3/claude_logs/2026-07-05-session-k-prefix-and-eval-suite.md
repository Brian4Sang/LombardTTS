# 会话纪要 2026-07-05:表示探针 + K-prefix 实验启动 + Lombard 评测体系搭建

> 本周依据 `lombard_tts_next_week_experiment_plan.md`(实验计划)与
> `lombard_tts_metrics_plan.md`(指标计划)推进。本文件为工作纪要,非逐字聊天记录。
> 上期背景见 `EXPERIMENT_REPORT.txt`、`2026-06-18-session-eval-and-lora-ffn.txt`
> 与 `../eval_out/EVAL_REPORT.txt`。

---

## 1. 新数据集 stage1_read 解压与文本对比(7/4)

- `stage1_read.zip`(38G)解压至 `/data2/niushihao/datasets/lombard/stage1_read_wav/`:
  17997 wav(44.1k 单声道 float32)+ `stage1_read_6000.txt`,mp4 跳过。
- 与 stage1_instruction 对比:
  - 两集**文本零重叠**;instruction 为指令风格,read 为书面朗读风格(含数字/百分号);
  - 两集内部都是**跨 dB 平行**(同 id 的 40/60/80 共用同一句文本);
  - 5951 个 id 编号相同但内容不同(id 是说话人/会话索引);**48 个 id 为 read 独有**;
  - read 的 txt 文件名与文本之间无空格(instruction 有),解析需用 stem 正则。
- 本周训练继续只用 stage1_instruction(与 baseline 严格可比);read 作评测 B 集。

## 2. 表示探针:adapter 前后 dB/type 信息保留(新增 tools/probe_noise_adapter.py)

对 raw BEATs(768d)、V1 adapter 后、V6 adapter 后(896d prefix)三种表示,
在 NOISEX(集内)/DEMAND(集外)两个 bank 上做:最近质心、trained linear probe
(5 种子、留出裁剪)、dB 连续回归 R²、单调性、dB 信噪比(档间距/档内散布)。

| bank | 表示 | type NC/LP | dB NC/LP | dB R² | 单调 | dB SNR |
|---|---|---|---|---|---|---|
| NOISEX | raw | .99/1.0 | 1.0/.99 | .99 | 5/5 | **3.18** |
| NOISEX | adapter-V1 | 1.0/1.0 | .99/.98 | .99 | 5/5 | **6.38** |
| NOISEX | adapter-V6 | 1.0/1.0 | .99/.98 | .99 | 5/5 | **6.50** |
| DEMAND | raw | .97/1.0 | .95/.95 | .97 | 18/18 | 1.28 |
| DEMAND | adapter-V1 | .83/.98 | .80/.92 | .98 | 18/18 | 1.29 |
| DEMAND | adapter-V6 | .83/.98 | .81/.92 | .98 | 18/18 | 1.33 |

**结论:落在计划"情况 A"且更强**——集内 adapter 不丢信息反而把 dB 轴信噪比放大 2 倍;
集外线性可解码信息完好(LP/R² 不降)只是簇几何变形(NC 降)。瓶颈不在 BEATs/adapter,
dB 信号完好送到 LLM 门口 → muted Lombard 在下游(单 token 杠杆/LLM→flow)。
**资源应压给 E1/E2(多 prefix),E3(训 BEATs)降级观望。**
(注:此前 diagnose_noise_bank.py 的 5-way 0.987 / dB 1.000 为免训练的最近质心诊断,
本次新增的是 adapter 后表示 + 回归 + SNR。)

## 3. K-prefix 实现(编辑 cosyvoice/llm/llm_noise.py,向后兼容)

- 新参数 `noise_prefix_tokens`(K)与 `noise_adapter_hidden`(>0 → 单隐层 MLP);
  默认 K=1/hidden=0 与旧版逐字节等价,旧 ckpt 加载 missing=0(已验)。
- 结构:768 → Linear(768,512)+SiLU → Linear(512,K×896) → view(B,K,896);
  即 4 组输出头共享一个隐层,K 个 token 占 `<sos>` 后 K 个连续序列位置,
  target 均为 IGNORE_ID,noise_dropout 整组置零;inference 路径天然兼容。
- 新配置 `conf/cosyvoice3_noise_k4.yaml` / `conf/cosyvoice3_noise_k8.yaml`
  (hidden 512;K=4 可训 2.23M,K=8 约 4.06M;其余超参与 V1 adapter 一致)。
- `run_noise_train.sh` 增加 `k4`/`k8` 变体与 `GPUS` 环境变量覆盖(多卡 DDP)。

## 4. E1(K=4)训练结果

- 3 卡 DDP(GPU 4-6),数据 stage1_instruction(train 17499/dev 357),100 epoch。
- **best CV = ep98: loss 2.9399 / acc 0.2724**;ep0 即 2.981,全程无过拟合。
- 对比 K=1 baseline(V1 adapter ep97: 2.9686/0.270):loss ↓1%,acc +0.002。
- ckpt: `exp/cosyvoice3_noise_k4/llm/epoch_98_whole.pt`;日志 `logs/train_k4.log`。

## 5. Lombard 评测体系(新增 tools/eval_lombard_suite.py)

按 metrics 计划实现,子命令:`evalset / collect / realstats / spktable / synth / asr / metrics`。

**协议要点(含用户修订):**
- 固定验证集:**A(instruction dev)/ B(read)各 100 条文本**(A dev 共 119 id);
- 每文本合成 none + 5 类型 × 3 dB = 16 条件;
- **4 个评测音色**:1021(dev F)、1166(dev M)、b1/b10(read 独有 id,任何训练未见;
  campplus 向量现算存 `eval_spk2emb.pt`);token 每(文本,条件)只生成一次、
  按音色分别过 flow/hift(LLM 不接收说话人输入);
- **Direction/Monotonicity 以真实录音为判据**:与同集同类型 Δ_real 符号一致才算命中
  (修正了"写死 f80>f40"的初版;B 集用 B 自己的参照);
- 幅度:Δ_syn、Δ_real、Delta_ratio(分类型算再宏平均);
- 内容:whisper large-v3 CER(中文归一:标点/数字/百分号/年份)、CER_gap
  (base=none 条件;冻结 LLM 时 none≡原版 CosyVoice3)、bad_case_rate@10/20;
- 音色:campplus 余弦 SIM、SIM_gap,每音色分解;
- `collect` 把评测集对应真实录音(每集 100id × 3dB,共 600 条,472M)拷入
  `eval_out/lombard_suite/real_wav/{A,B}/`,测试包自包含,Δ_real 与合成侧逐文本配对;
- 真实参照幅度(RMS 40→80):A 集 +3.1~5.6 dB,B 集 +2.7~3.8 dB
  (read 的真实 Lombard 整体更弱,印证 B 需用自身参照);
- `synth --text_shard I N` / `asr --shard I N` 支持多卡分片,均断点续跑。

## 6. 过夜自动流水线(7/5 深夜 → 7/6 早)

1. E0(adapter ep99)+ E1(k4 ep98)合成:各 12800 wav,6 进程 3 卡(进行中);
2. 合成完 → K=8 训练(GPU5,6)+ E0/E1 CER(GPU4 起步,后扩至 5,6)+ 特征/SIM(CPU);
3. K=8 训完 → K=8 合成(2 分片)→ K=8 CER/特征/SIM;
4. 三份 `eval_out/lombard_suite/<tag>/report.md` + K=1/4/8 汇总对比(写入 claude_logs)。

## 7. 本次新增/修改文件清单

| 文件 | 说明 |
|---|---|
| `tools/probe_noise_adapter.py` | 新增:adapter 前后表示探针 |
| `tools/eval_lombard_suite.py` | 新增:Lombard 四组指标评测套件 |
| `cosyvoice/llm/llm_noise.py` | 编辑(自有文件):K-prefix + MLP adapter,向后兼容 |
| `conf/cosyvoice3_noise_k4.yaml` / `_k8.yaml` | 新增:E1/E2 配置 |
| `run_noise_train.sh` | 编辑(自有文件):k4/k8 变体 + GPUS 覆盖 |
| `eval_out/lombard_suite/` | 评测集、真实参照、音色表、各模型合成与报告 |
| CosyVoice 原有文件 | 未改动(符合硬约束) |

## 8. 待办 / 下一步

- [ ] 早上查收三模型对比报告,判定 K 选型(计划 §9 结论方向 A/D);
- [ ] Day 7 可解释性:K=4 的 prefix-wise dB probe / 声学回归 R² / ablation
  (probe_noise_adapter.py 可扩展逐 token 分析);
- [ ] 视结果决定:E3(BEATs last block,建议用"缓存倒数第二层特征"方案)或
  K 选定后合并 read 语料重训 / flow 侧条件化(F0 短板);
- [ ] LoRA 组合(K=best + FFN-LoRA)时务必用 peft 重映射 ckpt
  `warmstart_FIXED_speechbase_plus_adapter.pt` 的同款流程,避免 base bug 复发。
