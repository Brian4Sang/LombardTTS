#!/usr/bin/env python
"""Qwen3-ASR decoder 渐进剪枝:从 src(teacher 或上一级 student)构造目标层数的 student。

设计说明见 codes/Qwen3-ASR-0.6B_Decoder剪枝实验设计说明.md。要点:
  - 均匀映射保层 keep[i] = round(i*(L_old-1)/(L_new-1)),始终保首末层;
  - 切层后重编号 self_attn.layer_idx(7 月剪枝实验坑 #1,否则 KV cache 错位);
  - 维护到原始 28 层 Teacher 的累计映射 teacher_map.json(hidden KD 用);
  - 保存后重新加载校验:层数、参数量、文本-only 前向 loss 有限。

用法(CPU 即可):
  python prune_student.py --src <teacher或上级student目录> --target-layers 24 \
      --out /efs/train/brianiu/qwen3gemma/prune/students/D24_init
"""
import argparse
import json
import os
import shutil
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))

EXTRA_FILES = [
    "chat_template.json", "preprocessor_config.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "generation_config.json",
]


def uniform_keep(l_old: int, l_new: int):
    keep = [round(i * (l_old - 1) / (l_new - 1)) for i in range(l_new)]
    assert keep[0] == 0 and keep[-1] == l_old - 1, "必须保留首末层"
    assert len(set(keep)) == len(keep), f"映射出现重复层: {keep}"
    assert keep == sorted(keep)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="teacher 或上一级 student 的 HF 目录")
    ap.add_argument("--target-layers", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from funasr.models.qwen3_asr.processor import (
        Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor,
    )

    print(f"loading {args.src} (cpu, bf16)", flush=True)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(args.src, dtype=torch.bfloat16)
    processor = Qwen3ASRProcessor.from_pretrained(args.src)
    thinker = model.thinker
    all_layers = list(thinker.model.layers)
    l_old, l_new = len(all_layers), args.target_layers
    assert l_new < l_old, f"target {l_new} >= 当前 {l_old}"

    keep = uniform_keep(l_old, l_new)
    dropped = [i for i in range(l_old) if i not in keep]
    print(f"层数 {l_old} -> {l_new},保留(src 编号): {keep}", flush=True)
    print(f"删除(src 编号): {dropped}", flush=True)

    # 累计映射到原始 28 层 teacher:src 若带 teacher_map.json 则复合,否则 src 即 teacher
    src_map_f = os.path.join(args.src, "teacher_map.json")
    if os.path.exists(src_map_f):
        with open(src_map_f) as f:
            src_map = json.load(f)["student_to_teacher"]
        assert len(src_map) == l_old
    else:
        src_map = list(range(l_old))
    new_map = [src_map[i] for i in keep]
    print(f"累计映射到 28 层 teacher: {new_map}", flush=True)

    # ---- 切层 + layer_idx 重编号 ----
    thinker.model.layers = nn.ModuleList([all_layers[i] for i in keep])
    for new_idx, layer in enumerate(thinker.model.layers):
        layer.self_attn.layer_idx = new_idx
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = new_idx
    for cfg in (model.config.thinker_config.text_config,
                thinker.config.text_config, thinker.model.config):
        cfg.num_hidden_layers = l_new

    # generation_config 的 do_sample=False+temperature 冲突,save 前清掉、保存后拷回原件
    for gc in (model.generation_config, getattr(thinker, "generation_config", None)):
        if gc is not None:
            gc.temperature = None
            gc.top_p = None
            gc.top_k = None

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    processor.save_pretrained(args.out)
    for f in EXTRA_FILES:
        src_f, dst_f = os.path.join(args.src, f), os.path.join(args.out, f)
        if os.path.exists(src_f) and (f == "generation_config.json" or not os.path.exists(dst_f)):
            shutil.copy(src_f, dst_f)
    with open(os.path.join(args.out, "teacher_map.json"), "w") as f:
        json.dump({
            "student_to_teacher": new_map,
            "kept_from_src": keep,
            "dropped_from_src": dropped,
            "src": args.src,
        }, f, indent=1)

    # ---- 重新加载校验 ----
    del model
    print("reload & verify ...", flush=True)
    m2 = Qwen3ASRForConditionalGeneration.from_pretrained(args.out, dtype=torch.bfloat16)
    n_layers = len(m2.thinker.model.layers)
    n_params = sum(p.numel() for p in m2.parameters())
    assert n_layers == l_new, f"重载层数 {n_layers} != {l_new}"
    assert m2.thinker.model.config.num_hidden_layers == l_new
    for i, layer in enumerate(m2.thinker.model.layers):
        assert layer.self_attn.layer_idx == i, f"layer_idx 未重编号: {i}"
    # 文本-only 前向冒烟(不带音频,验证解码层与 loss 通路)
    ids = torch.randint(100, 5000, (1, 12))
    labels = ids.clone()
    with torch.no_grad():
        out = m2.thinker(input_ids=ids, attention_mask=torch.ones_like(ids),
                         labels=labels, return_dict=True)
    assert torch.isfinite(out.loss), "前向 loss 非有限"
    print(f"VERIFY_OK layers={n_layers} params={n_params/1e9:.4f}B "
          f"smoke_loss={float(out.loss):.3f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
