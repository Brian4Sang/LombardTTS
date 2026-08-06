"""KD 蒸馏训练 preflight(对应实验设计 §11 工程检查清单)。全绿才允许开跑。

检查:student 层数/layer_idx、teacher_map、冻结边界(只有 decoder layers+norm 可训)、
teacher 冻结+eval、embed/lm_head 共享、GPU 前反向三项 loss 均非零有限、
可训参数梯度非零、冻结参数无梯度、峰值显存。

用法: CUDA_VISIBLE_DEVICES=0 python preflight_kd.py \
        --config conf/qwen3_asr_kd_d24.yaml \
        --val-jsonl /run/ti/opensource/manifests/val_zh_mix.jsonl
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))

import torch
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import logging
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    mc = cfg["model_conf"]
    fails = []
    print("=" * 70)
    print(f"[preflight] student={mc['student_path']}")
    print(f"[preflight] teacher={mc['teacher_path']}")

    from funasr.models.qwen3_asr.model_kd import Qwen3AsrKD

    model = Qwen3AsrKD(**mc)

    # [1] 结构
    n_s = len(model.student.thinker.model.layers)
    n_t = len(model.teacher.thinker.model.layers)
    print(f"[1] student {n_s}L / teacher {n_t}L, map={model.student_to_teacher}")
    for i, layer in enumerate(model.student.thinker.model.layers):
        if layer.self_attn.layer_idx != i:
            fails.append(f"student layer_idx 未重编号: {i}")
    if sorted(set(model.student_to_teacher)) != model.student_to_teacher:
        fails.append("teacher_map 不是严格递增")

    # [2] 冻结边界
    bad = [n for n, p in model.teacher.named_parameters() if p.requires_grad]
    if bad:
        fails.append(f"teacher 有可训参数: {bad[:3]}")
    if model.teacher.training:
        fails.append("teacher 不在 eval 模式")
    allowed = ("thinker.model.layers", "thinker.model.norm")
    if mc.get("unfreeze_projector"):
        allowed = allowed + ("proj",)
    bad = [
        n for n, p in model.student.named_parameters()
        if p.requires_grad and not any(a in n for a in allowed)
    ]
    if bad:
        fails.append(f"student 冻结边界外有可训参数: {bad[:3]}")
    n_train = sum(p.numel() for p in model.student.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.student.parameters() if not p.requires_grad)
    print(f"[2] 冻结边界 OK 与否见末尾;student 可训 {n_train/1e6:.1f}M / 冻结 {n_frozen/1e6:.1f}M")
    print(f"[2] embed/lm_head tied: {model._head_tied}")

    # [3] GPU 前反向冒烟
    print("[3] GPU 前反向冒烟 ...")
    from funasr.datasets.qwen3_asr_datasets.datasets import Qwen3AsrAudioDataset

    ds = Qwen3AsrAudioDataset(
        args.val_jsonl, processor_path=cfg["dataset_conf"]["processor_path"],
        is_training=True,
    )
    batch = ds.collator([ds[0], ds[1]])
    model = model.to(args.device)
    torch.cuda.reset_peak_memory_stats()
    loss, stats, _ = model(**{k: v.to(args.device) for k, v in batch.items()
                              if isinstance(v, torch.Tensor)})
    loss.backward()
    ce, kdl, kdh = (float(stats[k].float().mean()) for k in ("ce", "kd_logit", "kd_hidden"))
    print(f"    loss={float(loss):.4f} = ce {ce:.4f} + λ·kd_logit {kdl:.4f} + λ·kd_hidden {kdh:.4f}")
    for name, v in (("ce", ce), ("kd_logit", kdl), ("kd_hidden", kdh)):
        if not (v > 0 and v == v):
            fails.append(f"{name} 异常: {v}")

    g_train = sum(
        p.grad.float().norm().item()
        for p in model.student.parameters() if p.requires_grad and p.grad is not None
    )
    frozen_grad = [
        n for n, p in list(model.student.named_parameters()) + list(model.teacher.named_parameters())
        if not p.requires_grad and p.grad is not None
    ]
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"    可训参数梯度 norm和={g_train:.4e};冻结参数带梯度数={len(frozen_grad)};峰值 {peak:.2f} GiB")
    if g_train <= 0:
        fails.append("可训参数梯度为零")
    if frozen_grad:
        fails.append(f"冻结参数出现梯度: {frozen_grad[:3]}")

    print("=" * 70)
    if fails:
        print("PREFLIGHT_FAILED:")
        for x in fails:
            print(f"  ✗ {x}")
        sys.exit(1)
    print("PREFLIGHT_PASSED — 可以启动训练")


if __name__ == "__main__":
    main()
