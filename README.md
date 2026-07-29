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

## 仓库结构（增量覆盖式）

本仓库只含**相对上游 CosyVoice 的新增文件**（原始实现零修改上游代码），目录结构与上游一致，
可直接覆盖到上游 checkout 上使用：

```bash
git clone https://github.com/FunAudioLLM/CosyVoice.git   # 上游（实验基于 2026-06 的 cosyvoice3 分支点，commit 074ca6d 附近）
cp -r LombardTTS/{cosyvoice,examples,tools} CosyVoice/    # 覆盖增量文件
```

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

## checkpoints/（可训练参数完整保留）

| 文件 | 参数量 | 说明 |
|---|---|---|
| `llm_k4_ep98_noise_adapter.pt` | 2.23M | **主力** LM 侧 K=4 adapter（epoch 98） |
| `flow_ep99_noise_adapter.pt` | 0.22M | **主力** Flow 侧 adapter（epoch 99） |
| `llm_k1_adapter_ep99_noise_adapter.pt` | 0.69M | V1 K=1 基线 adapter |

加载方式：先正常加载 CosyVoice3 预训练 llm/flow，再对 noise 模型
`load_state_dict(torch.load(...), strict=False)` 灌入 adapter 键
（键名：`noise_adapter.*`）。基座 backbone 全冻结，不在本仓库
（`Fun-CosyVoice3-0.5B` 官方下载）。

## 不在仓库里的资产（原服务器路径）

- 完整 ckpt（含冻结 backbone，1.3~1.9G/个）与全部 epoch：
  `codes/CosyVoice/examples/libritts/cosyvoice3/exp/`；
  LoRA 实验的修复版 warmstart：`warmstart_FIXED_speechbase_plus_adapter.pt`
  （**任何 LoRA 复现必须用它**，peft 键名 bug 见总结 §3）；
- 自录 Lombard 语料（37G）：`datasets/lombard/stage1_instruction.zip` + `stage1_wav/`；
  NOISEX 噪声源：`datasets/lombard/norm.zip`；训练 parquet：example 的 `data/`；
- 合成 wav（63G）：`eval_out/`（本仓库剔除，csv/报告保留了全部指标与逐条明细）。

## 环境

conda env `cosyvoice`（torch 2.3.1+cu121，peft 0.15.2，transformers 4.51.3），
运行需 `PYTHONPATH=<CosyVoice根目录>`。BEATs 预训练权重：`BEATs_iter3_plus_AS2M.pt`（官方下载）。

## 当前状态与下一步

- 闭环 noisy-playback 实验：合成与 zh ASR 已完成（中间产物在 `eval_out/lombard_suite/noisy_playback/`），
  **en ASR 与最终 CER/WER 矩阵未完成**；
- 已定的主线训练：flow 侧逐句 ranking loss（GO，设计见总纲 §7.4）；
- 其余待办见总结文档 §10。
