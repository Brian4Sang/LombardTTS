# LombardTTS — BEATs 噪声条件化 CosyVoice3

给**全部冻结**的 CosyVoice3（Qwen2-0.5B LLM + flow + HiFT）外挂**冻结 BEATs** 噪声编码器，
按（噪声类型 × dB）条件化生成 Lombard 风格语音（输出为干净语音，噪声只作条件）。
仅 **2.45M 可训练参数**（LM 侧 K=4 前缀 adapter 2.23M + Flow 侧全局向量 adapter 0.22M）。

> 实验时间：2026-06-15 ~ 07-24。完整实验总结见
> [`docs/项目总结_Lombard噪声条件TTS_CosyVoice3.md`](docs/项目总结_Lombard噪声条件TTS_CosyVoice3.md)，
> 分阶段纪要见 [`examples/libritts/cosyvoice3/claude_logs/`](examples/libritts/cosyvoice3/claude_logs/)
> （总纲：`2026-07-21-experiment-summary-full.md`）。

## 方法

- **dB 编码**：噪声波形按居中 SPL 缩放（40dB=×0.1 / 60=×1 / 80=×10）后过 BEATs，
  无显式 level embedding（BEATs 空间 dB 完美可分且单调）；
- **LM 侧**：MLP adapter（768→512→4×896）→ K=4 前缀 token 插 `<sos>` 后；
- **Flow 侧**：BEATs → 零初始化 MLP → 加在 spks 全局向量上。

主要结论（详见总结文档"结论一页纸"）：
LM 承载几乎全部 Lombard 计划、flow 补能量并门控放大 F0（交叉替换实验）；
token loss 与控制能力**负相关**，选型必须用声学评测套件；
噪声环境可懂度在响度归一化后仍显著优于 base（0dB CER 0.10 vs 0.18）；
OOD 退化统一归因为 level 通路衰减（方差分解）。

## 复现指南（在任意新服务器上）

本仓库只含**相对上游 CosyVoice 的新增文件**（零修改上游代码，已验证工作区对上游无任何 diff），
目录结构与上游一致，覆盖即用：

```bash
git clone https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice && git checkout 074ca6d                      # 实验所基于的确切上游 commit
git submodule update --init third_party/Matcha-TTS
cp -r ../LombardTTS/{cosyvoice,examples,tools} .          # 覆盖增量文件
conda create -n cosyvoice python=3.10 && pip install -r ../LombardTTS/requirements-freeze.txt
# 关键版本：torch 2.3.1+cu121 / transformers 4.51.3 / peft 0.15.2 / accelerate 1.14.0
```

**迁移时必须改的绝对路径**（原样保留了实验时的配置，全部指向旧服务器 `/data2/niushihao/...`）：
1. 全部 `conf/cosyvoice3_noise*.yaml` 里的 `noise_bank_path`（→ 本仓库 `assets/noise_banks/noise_bank.pt`）
   和 `utt2noise_path`（由 `prepare_stage1_noise.py` 从语料重新生成）；
2. `run_noise_train.sh` 里的 `PY=`（conda env 的 python 路径）；
3. `tools/noisy_playback_eval.py` 等工具里的 `NOISE_DIR` / whisper `download_root`。

**需另行下载/备份恢复的资产**：`Fun-CosyVoice3-0.5B`（ModelScope/HF 公开）、
`BEATs_iter3_plus_AS2M.pt`（微软官方，链接易失效，建议用自己的备份）、训练语料（见文末备份清单）。
训练 data.list 必须写**绝对路径**的 parquet（相对路径会静默 0 batch，见总结坑 3）。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `cosyvoice/beats/` | vendored BEATs + `noise_encoder.py` |
| `cosyvoice/llm/llm_noise.py` | `CosyVoice3NoiseLM`（前缀注入，支持 adapter/LoRA/全参开关） |
| `cosyvoice/flow/flow_noise.py` | flow 侧噪声条件化 |
| `cosyvoice/dataset/processor_noise.py` | `add_noise_to_batch`（按 utt 查 noise_bank） |
| `examples/libritts/cosyvoice3/conf/` | 9 份实验配置（adapter/K4/K8/LoRA 系列/flow） |
| `examples/libritts/cosyvoice3/run_noise_train.sh` | 训练入口 |
| `examples/libritts/cosyvoice/local/prepare_stage1_noise.py` | 自录语料 → kaldi 格式 + utt2noise |
| `tools/` | 18 个评测/分析工具（声学套件、OOD、交叉替换、方差分解、noisy-ASR/playback 等） |
| `examples/libritts/cosyvoice3/eval_out/` | **全部评测产物**（报告 md/csv/图，已剔除 wav，~108M） |
| `examples/libritts/cosyvoice3/claude_logs/` | 分阶段实验纪要（含 07-21 总纲） |
| `checkpoints/` | **训练好的 adapter 权重**（从完整 ckpt 抽取，见下） |
| `assets/noise_banks/` | 三份噪声 bank（基础 5×3 / DEMAND 18 类 / 连续 9 档） |

## checkpoints/（全部实验的可训练参数完整保留）

每个实验每 epoch 的全模型 ckpt 共 ~1.86TB 无法带走；但基座全冻结，**真正训练出的参数已全部
从各实验的关键 epoch 抽出存于此**（基座另行下载后 `strict=False` 灌回即可完整复原）：

| 文件 | 参数量 | 说明 |
|---|---|---|
| `llm_k4_ep98_noise_adapter.pt` | 2.23M | **主力** LM 侧 K=4 adapter（epoch 98） |
| `flow_ep99_noise_adapter.pt` | 0.22M | **主力** Flow 侧 adapter（epoch 99） |
| `llm_k1_adapter_ep99_noise_adapter.pt` | 0.69M | V1 K=1 基线 adapter |
| `llm_k8_ep78_trainable.pt` | 4.07M | K=8 消融（epoch 78，评测所用） |
| `llm_lora_ffn_all_lr2e5_ep33_trainable.pt` | 7.32M | **修复后 V6 FFN-LoRA**（best CV 2.761 @ep33，曾为 token 指标最佳；已由 tensorboard 曲线核实此 run 即 V6） |
| `llm_lora_ffn_all_lr2e5_ep99_trainable.pt` | 7.32M | V6 训满 100ep 的终点（ep33 后已过拟合，见下方曲线） |
| `llm_lora{,_ffn,_ffn_all}_ep99 / llm_lora_ffn_cont_ep299` | 1.79~9.49M | ⚠️ peft 键名 bug 作废的 V2-V5 及其续训（CV loss 停在 4.6~5.0，训在文本 Qwen2 上），仅作存档 |

注意：LoRA 系变体的 warmstart 修复（peft 键名 bug，总结 §3）意味着加载 LoRA 权重时
键名带 `base_model.model.` 前缀，需按 peft 包装后的模型灌入。

加载方式：先正常加载 CosyVoice3 预训练 llm/flow，再对 noise 模型
`load_state_dict(torch.load(...), strict=False)` 灌入 adapter 键
（键名：`noise_adapter.*`）。基座 backbone 全冻结，不在本仓库
（`Fun-CosyVoice3-0.5B` 官方下载）。

## 训练曲线

由 `tools/plot_tb_curves.py` 从 tensorboard 事件文件渲染（仅含有效实验；已按事件文件时间
处理过重启覆盖）。注意：**token CV loss/acc 与 Lombard 控制能力负相关**（K=8 loss 更低但
条件声学失效；V6 acc 最高但控制不如 K=4），模型选型以声学评测套件为准——曲线仅用于
判断收敛与过拟合。

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/curves/lm_cv_loss_dark.png"><img src="assets/curves/lm_cv_loss_light.png" alt="LM-side CV loss"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="assets/curves/lm_cv_acc_dark.png"><img src="assets/curves/lm_cv_acc_light.png" alt="LM-side CV acc"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="assets/curves/flow_loss_dark.png"><img src="assets/curves/flow_loss_light.png" alt="Flow loss"></picture>

## 备份清单（离开原服务器前需转存网盘的文件，按优先级）

| 优先级 | 文件（原服务器路径） | 大小 | 原因 |
|---|---|---|---|
| **P0 不可再生** | `datasets/lombard/stage1_instruction.zip` | 37G | 自录语料（instruction 集）原始包 |
| **P0 不可再生** | `datasets/lombard/stage1_read.zip` | 38G | 自录语料（read 集）原始包 |
| P1 | `datasets/lombard/norm.zip` | 42M | NOISEX 噪声源（5 类） |
| P1 | `codes/beats/BEATs_iter3_plus_AS2M.pt` | 345M | BEATs 权重，官方链接易失效 |
| P1 | example 的 `tensorboard/` | 98M | 原始事件文件（曲线图已渲染进本仓库 `assets/curves/`，原始文件备份后可重画） |
| P2 | `exp/cosyvoice3_noise_k4/llm/epoch_98_whole.pt` + `exp/cosyvoice3_noise_flow/flow/epoch_99_whole.pt` | 3.2G | 主力完整 ckpt（保险；理论上 adapter+官方基座可复原） |
| P2 | `exp/cosyvoice3_noise_adapter/llm/warmstart_FIXED_speechbase_plus_adapter.pt` | 2.0G | LoRA 修复 warmstart（可由基座+脚本重做，备份省事） |
| P3 可再生 | example 的 `data/`（训练 parquet） | 8.1G | 可由语料 zip + prep 脚本重建（需 GPU 提特征） |
| 不必备份 | `exp/` 其余全部 epoch（~1.8T）、`eval_out/` 合成 wav（63G）、`stage1_wav/`/`stage1_read_wav/`（zip 的解包）、`Fun-CosyVoice3-0.5B`（公开可下） | — | 可再生或公开资源 |

另：`pretained/{flow20-3best.pt(430M), rank3-ref-beta.pt(2.4G)}` 来历未见于实验记录（疑似手动下载的
第三方 ckpt），未列入清单——如有印象请自行判断。`pretained/spk2info.pt`（spk-OOD 评测用）已存入本仓库 `assets/`。

## 环境

conda env `cosyvoice`（torch 2.3.1+cu121，peft 0.15.2，transformers 4.51.3），
运行需 `PYTHONPATH=<CosyVoice根目录>`。BEATs 预训练权重：`BEATs_iter3_plus_AS2M.pt`（官方下载）。

## 当前状态与下一步

- 闭环 noisy-playback 实验：合成与 zh ASR 已完成（中间产物在 `eval_out/lombard_suite/noisy_playback/`），
  **en ASR 与最终 CER/WER 矩阵未完成**；
- 已定的主线训练：flow 侧逐句 ranking loss（GO，设计见总纲 §7.4）；
- 其余待办见总结文档 §10。
