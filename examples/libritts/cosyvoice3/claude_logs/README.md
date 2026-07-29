# CosyVoice3 + BEATs 环境/噪音条件 TTS —— 工作日志

> 目标:给 CosyVoice3 的 LLM 加一个**冻结的预训练 BEATs** 作为"环境噪音编码器",让模型能根据环境噪音条件生成对应的 **Lombard 风格**语音(在噪声环境下人会提音量/改韵律)。输出仍是**干净语音**(录音本身是干净的 Lombard 语音,噪音只是耳机里的条件)。

**硬约束:全部增量实现,不修改 CosyVoice 任何原有文件**(只新增 .py / .yaml / .sh)。

---

## 1. 方案设计(已确认)

- **噪音编码器**:冻结的 `BEATs_iter3_plus_AS2M.pt`(768 维),不训练。
- **Adapter**:`nn.Linear(768 → 896)`,把 BEATs 向量投影成**一个前缀 token**,插在 `<sos>` 之后:
  `[sos][noise][instruct][text][task_id][speech]`,noise 位置 target = `IGNORE_ID`(只做条件,不当预测目标)。
- **dB 级别**:不另设显式通路。把噪音波形按 **居中 SPL 缩放**(60dB=×1, 40dB=×0.1, 80dB=×10)后喂 BEATs,级别信息直接编码进向量。
  - 实测验证:5 类型 5-way 可分 acc **0.987**;3 个 dB 档类型内 **acc 1.000** 且沿同一方向单调有序 → **不需要 level_embedding**(保留为默认关闭的兜底开关 `use_level_embedding`)。
- **训练策略**:两组对比
  - **adapter-only**(`freeze_llm=True`):冻结 Qwen2,只训 noise_adapter(**0.689M** 可训练)。
  - **LoRA**(`lora=True`):Qwen2 base 冻结 + LoRA 微调 + adapter(**9.49M** 可训练 = 8.8M LoRA + 0.69M adapter)。
  - LoRA 注入:每层 7 个投影(`q/k/v/o_proj` + `gate/up/down_proj`)× 24 层 = 168 个模块,**r=16, alpha=32, dropout=0.05**,不碰 embedding / 输出头。
- **noise dropout 0.1**:训练时随机把噪音前缀置零,学"无条件"也能跑。
- **BEATs 离线预计算**:每个 (类型×dB) 预先随机裁 K=20 个窗口算 BEATs 向量存 `noise_bank.pt`;训练时按 utt 的条件随机取一个 → 条件内变化、抗记死;训练循环不跑 BEATs。

---

## 2. 新增文件清单

| 文件 | 作用 |
|---|---|
| `cosyvoice/beats/` | vendored BEATs 源码(改相对 import)+ `noise_encoder.py`(`BeatsNoiseEncoder`) |
| `cosyvoice/llm/llm_noise.py` | `CosyVoice3NoiseLM(CosyVoice3LM)`:adapter + 前缀注入 + 冻结/LoRA + `forward`/`inference`/`inference_bistream` override |
| `cosyvoice/dataset/processor_noise.py` | `add_noise_to_batch`(padding 后按 `batch['utts']` 注入噪音)、`dummy_speech_feat`、`noise_vector_from_bank` |
| `tools/extract_noise_bank.py` | 从 5 个 NOISEX wav 生成 `noise_bank.pt` |
| `tools/diagnose_noise_bank.py` | dB / 类型 可分性诊断 |
| `tools/verify_noise_llm.py` | token 级验证:同文本不同噪音条件下 token 是否发散 |
| `examples/.../local/prepare_stage1_noise.py` | 从语料文件名+txt 生成 kaldi 清单 + `utt2noise.json` |
| `examples/.../conf/cosyvoice3_noise.yaml` | adapter-only 训练配置 |
| `examples/.../conf/cosyvoice3_noise_lora.yaml` | LoRA 训练配置 |
| `examples/.../run_noise_train.sh` | 训练启动脚本(`adapter` / `lora`) |

---

## 3. 数据

- **噪音源**:`/data2/niushihao/datasets/lombard/norm.zip` → 5 个 NOISEX(`babble/factory1/factory2/volvo/white`,19980Hz,~235s)。
  → `noise_bank.pt` 在 `/data2/niushihao/datasets/lombard/noise_bank.pt`(15 条件 × 20 裁剪 × 768)。
- **语音语料**:`/data2/niushihao/datasets/lombard/stage1_instruction.zip`(37G,wav+mp4+1 txt)。
  - 解压 wav+txt → `/data2/niushihao/datasets/lombard/stage1_wav/`(17856 wav,44.1k mono;mp4 跳过)。
  - 文件名 = `{id}_{噪音类型}_{db}db_{性别}_{start}_{end}`;文本在 `stage1_instruction_6000.txt`(`{stem}. {文本}`)。
  - 文件名 `vovlo` = noise_bank 的 `volvo`(已映射)。**录音是干净 Lombard 语音**,噪音只是条件标签。
  - 同 id 的 3 个 dB 文本相同(**跨 dB 平行**),每 id 固定一种噪音类型。28.4h。
- **清单**:`examples/.../data/stage1/{wav.scp,text,utt2spk,instruct,utt2noise.json}`(17856,0 缺失)。
- **划分**(按 id 98/2):train 17499 / dev 357。
- **离线特征**:campplus embedding(CPU)+ speech token(GPU3)提取并打进 parquet。
  - train: 18 shards / dev: 1 shard,列含 `speech_token, utt_embedding, spk_embedding, instruct`。
  - **data.list 用绝对路径**:`data/stage1.{train,cv}.data.list`。

> 注:LLM 训练只用 parquet 里的 token/text/instruct;`speech_feat` 被 `dummy_speech_feat` 置零(避免无谓的 mel STFT)。

---

## 4. 训练

**命令**(从 `examples/libritts/cosyvoice3/` 运行):
```bash
bash run_noise_train.sh adapter    # 或 lora
```
脚本要点:`CUDA_VISIBLE_DEVICES=3`(4090);用 `python -m torch.distributed.run`(torchrun 不在后台 PATH);
`--checkpoint <pm>/llm.pt`(让冻结的 speech_embedding/llm_decoder 用预训练值);`--use_amp`;num_workers=8。

**配置关键项**:`max_frames_in_batch: 6000`、`noise_dropout: 0.1`、`freeze_llm`/`lora` 开关、
`noise_bank_path` / `utt2noise_path` 已填、`flow/hift/hifigan: null`(train.py 会 must-match 置空)。

**性能调优**(GPU 利用率从 38% sawtooth → 80–90% steady):
- 去掉两处无用的 mel 计算(`compute_fbank`→`dummy_speech_feat`,删 `compute_whisper_fbank`);
- batch 2000→6000;workers 2→8。瓶颈原是数据加载(机器 load~68)。

**实测**:~**2.3 分钟/epoch**(440 step);epoch0 train loss~1.4 acc~0.27 / CV loss~3.0。
adapter 跑满 100 epoch ≈ ~4h(实际远早于此收敛,可早停验证)。

---

## 5. 验证

```bash
python tools/verify_noise_llm.py --config conf/cosyvoice3_noise.yaml \
  --qwen_pretrain_path <pm>/CosyVoice-BlankEN --llm_ckpt <epoch_ckpt> \
  --conditions white_40 white_80 babble_40 babble_80 volvo_60
```
看同一文本在不同噪音条件下生成的 speech token 序列是否明显发散(尤其同类型不同 dB)。

---

## 6. 当前状态 / 待办

- [x] BEATs wrapper / noise_bank / dB 诊断
- [x] 模型(adapter + LoRA + 注入 + 推理 override)
- [x] 数据全流程(清单 / 提取 / parquet)
- [x] 训练跑通 + GPU 调优;**auto 模式:adapter → LoRA → 验证 依次自动跑,日志落 `logs/`**
- [ ] 全音频 CLI 子类(`CosyVoiceModelNoise`,把 noise 透传到 `llm.inference` 合成音频)——待 token 级验证后补
- [ ] 两组结果对比 + 听感评估

---

## 7. 环境 / 易踩坑

- conda env `cosyvoice`(`/data2/niushihao/miniconda3/envs/cosyvoice/bin/python`),torch 2.3.1+cu121,已装 `peft 0.15.2`。
- 跑脚本需 `PYTHONPATH` 含仓库根 + `third_party/Matcha-TTS`(`path.sh` 已处理)。
- 三个启动坑(均已修):torchrun 不在 PATH;config 缺 flow/hift/hifigan 键;data.list 用了相对路径(根因,导致 0 batch + `KeyError: 'tag'`)。

_(本文件为工作纪要,非逐字聊天记录。)_
