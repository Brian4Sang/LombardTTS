# Qwen3-ASR Decoder 渐进剪枝 — 核心代码快照

> 2026-08-03 从 plaud-funasr 归集,2026-08-06 同步至入库最新版(源码活跃版本在 `codes/plaud-funasr/`,
> 入库目录为 `examples/industrial_data_pretraining/qwen3_asr_{0p6b,1p7b}_prune_kd/`,两机共享版在
> `/efs/train/brianiu/qwen3gemma/plaud-funasr/`;本目录是便于查阅的快照)。
> 实验设计:`codes/Qwen3-ASR-0.6B_Decoder剪枝实验设计说明.md`;
> 过程日志:`codes/剪枝实验日志_2026-07-31.md`;结果:Notion「Qwen3+Gemma3-270M训练记录」。

## recipe/ — 实验脚本(源:examples/industrial_data_pretraining/qwen3_asr_prune/)

| 文件 | 作用 |
|---|---|
| `prune_student.py` | **剪枝构造**。均匀保层公式 `keep[i]=round(i·(L_old-1)/(L_new-1))`(保首末层);切层后重编号 `self_attn.layer_idx`(否则 KV cache 错位);维护到 28 层 teacher 的**累计层映射** teacher_map.json(hidden KD 锚点对齐用);保存后重载校验层数/参数量/前向 |
| `preflight_kd.py` | 训前强制检查:层号/冻结边界/param_groups/GPU 前反向(解冻层梯度非零、冻结层零梯度、三项 loss 有限非零) |
| `finetune_kd.sh` | 训练入口(torchrun 8 卡 + deepspeed ZeRO-1 bf16;`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` 为 torch2.8 resume 兼容) |
| `export_student.py` | 从 KD ckpt(state_dict 带 student./teacher. 前缀)剥出 student 的 HF 目录 |
| `run_eval_prune.sh` / `eval_cer_wer.py` | 中文四集统一评测(CER + 空输出率/复读率/RTF/峰值显存,batch=1) |

## recipe/conf/ — 各级配置

- `kd_d24/d20/d16/d12/d8.yaml`:678h 快筛(20k 步,LR 2e-5+warmup2500 → Noam 衰减下全程有效 ≈1e-5,clip 1.0,bs16/卡);
  student_path 逐级指向上一级恢复版(渐进接力初始化);
- `kd_d8_full.yaml` / `kd_1p7b_d8_full.yaml`:全量数据(wenet 全量+aishell 14.71M 条)1 epoch 版
  (max_steps:0 跑满 epoch,warmup 4000,validate/save 每 10k);
- `kd_d20_full.yaml`:未用(用户改方向前的 D20 万小时方案,留档)。

## funasr_core/ — 框架层改动(源:funasr/)

| 文件 | 改动 |
|---|---|
| `model_kd.py` | **蒸馏模型 Qwen3AsrKD(损失函数在此)**:`L = CE + λ_logit·T²·KL(softmax(t/T)‖softmax(s/T)) + λ_hidden·mean(MSE(LN(h_s),LN(h_t)))`,T=2, λ=0.5/0.1;logit KD 只在转写目标 token 位(labels≠-100),fp32;hidden KD 用 forward hook 抓 4 个锚点层(student 浅/中/深/末,teacher 侧按累计映射对齐);teacher 全冻结常驻 eval;student 只训 decoder layers+final norm;`unfreeze_projector` 补救开关 |
| `trainer_ds.py` | 新增 `train_conf.max_steps`(按跨 epoch 的 batch_total 计数,各 rank 同步 break)和 `optim_conf.param_groups`(正则分组学习率,先声明先匹配,默认组兜底)——stage-2 解冻实验加入,剪枝复用 |
| `qwen3_asr_datasets.py` | **padding bug 修复**(原 funasr/datasets/qwen3_asr_datasets/datasets.py):tokenizer 强制左 padding + label 掩码按 `[左pad区+prefix]` 重算。根因:thinker.forward 的 MRoPE delta 修正按左 padding 语义实现,右 padding 时非等长 batch 位置编码错位,CE 全是噪声(teacher 自测 CE 13.1→修复后 2.49)。**影响所有 Qwen3-ASR SFT recipe,待提 PR** |
| `train_ds.py` | reached_max_steps 跳出外层循环(收官照常 validate/save/avg) |

## chain_scripts/ — 自动化编排(原跑在 B 机 /root/)

| 文件 | 作用 |
|---|---|
| `run_prune_chain.sh` | 链驱动:D16→D12→D8 逐级 preflight→20k 训练→备份 /efs→导出→评测→构造下一级,出错停链留现场 |
| `d8_full_followup.sh` | 守护:链收官后自动接 0.6B-D8 全量 1 epoch(训练+导出+评测) |
| `d8_1p7b_followup.sh` | 守护:0.6B-D8 全量收官后自动接 1.7B-D8(28 直切 8,teacher=1.7B)全量 1 epoch |

## 复现最小路径

```bash
# 1) 构造学生(CPU 即可)
python prune_student.py --src <teacher或上级student的HF目录> --target-layers 24 --out <D24_init>
# 2) preflight(必须 PREFLIGHT_PASSED)
CUDA_VISIBLE_DEVICES=0 python preflight_kd.py --config conf/qwen3_asr_kd_d24.yaml --val-jsonl <val.jsonl>
# 3) 训练(8 卡)
VARIANT=d24 OUTPUT_DIR=<out> bash finetune_kd.sh
# 4) 导出 + 评测
python export_student.py --ckpt <out>/model.pt.avg3 --student-init <D24_init> --out <hf_dir>
MODEL_DIR=<hf_dir> TAG=d24 bash run_eval_prune.sh
```
