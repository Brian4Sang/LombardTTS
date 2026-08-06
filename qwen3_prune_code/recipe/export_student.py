#!/usr/bin/env python
"""从 KD 训练 ckpt(model.pt.avg3 或 deepspeed 目录)导出 student 的 HF 目录。

ckpt 的 state_dict 键带 student./teacher. 前缀;剥离 student. 后灌进
以 student_init 目录为骨架的 HF 模型并 save_pretrained,可直接用 eval_cer_wer.py 评测。

用法:
  python export_student.py --ckpt <model.pt.avg3> \
      --student-init <D24_init目录> --out <D24_hf_avg3目录>
"""
import argparse
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))

EXTRA_FILES = [
    "chat_template.json", "preprocessor_config.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "generation_config.json", "teacher_map.json",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--student-init", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from funasr.models.qwen3_asr.processor import Qwen3ASRForConditionalGeneration

    path = args.ckpt
    if os.path.isdir(path):
        path = os.path.join(path, "mp_rank_00_model_states.pt")
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "module"):
        if isinstance(sd, dict) and key in sd:
            sd = sd[key]
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    student_sd = {k[len("student."):]: v for k, v in sd.items() if k.startswith("student.")}
    assert student_sd, "ckpt 中没有 student.* 键"

    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        args.student_init, dtype=torch.bfloat16
    )
    missing, unexpected = model.load_state_dict(student_sd, strict=False)
    # tied lm_head 权重可能不在 state_dict(共享 embed);其余不允许缺
    missing = [k for k in missing if "lm_head" not in k]
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    assert not missing, f"missing keys: {missing[:5]}"

    for gc in (model.generation_config, getattr(model.thinker, "generation_config", None)):
        if gc is not None:
            gc.temperature = None
            gc.top_p = None
            gc.top_k = None
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    for f in EXTRA_FILES:
        src_f = os.path.join(args.student_init, f)
        if os.path.exists(src_f):
            shutil.copy(src_f, os.path.join(args.out, f))
    n = sum(p.numel() for p in model.parameters())
    print(f"EXPORT_OK layers={len(model.thinker.model.layers)} "
          f"params={n/1e9:.4f}B -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
