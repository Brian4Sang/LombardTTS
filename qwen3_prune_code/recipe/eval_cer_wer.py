#!/usr/bin/env python3
# Copyright 2026 Plaud-AI.
"""Batch-decode a JSONL test set with a Qwen3-ASR HF checkpoint and score CER/WER.

JSONL schema is the same one used by ``Qwen3AsrAudioDataset``:

    {"audio": "/abs/path/utt.wav",
     "text":  "language Chinese<asr_text>对我做了介绍...",
     "prompt": ""}

We:
  1) load the model + processor (same path as infer.py),
  2) iterate batches (groups of `--batch_size`),
  3) build the chat prefix with the per-utt language (parsed out of the ref
     "text" field by default, or forced via --language),
  4) call model.generate(do_sample=False) and strip the prompt prefix,
  5) compute CER (zh) and/or WER (en) — automatic by default based on the
     language tag, or forced via --metric.

Outputs (under --output_dir):
    hyp.txt          tab-sep: <key>\\t<hyp>
    ref.txt          tab-sep: <key>\\t<ref>
    summary.json     {"metric": "CER|WER", "value": float, "n_utts": int, ...}

Usage:
    python eval_cer_wer.py \\
        --model_dir ./outputs/sft_wenetspeech/hf_ep1 \\
        --jsonl     /data3/chenwei/opensource/wenetspeech_funasr/jsonl/dev.jsonl \\
        --output_dir ./outputs/sft_wenetspeech/eval/dev \\
        --metric CER --language Chinese --batch_size 4
"""
import argparse
import json
import os
import re
import string
import sys
import time
from typing import List, Tuple

import librosa
import numpy as np
import torch


_ASR_TAG_RE = re.compile(r"language\s+(\S+)\s*<asr_text>(.*)$", re.S)


def parse_ref(text: str) -> Tuple[str, str]:
    """Return (language, transcript). Falls back to ('', text) if no tag."""
    m = _ASR_TAG_RE.match(text or "")
    if not m:
        return "", (text or "").strip()
    return m.group(1).strip(), m.group(2).strip()


def _load_audio(p, sr=16000):
    wav, _ = librosa.load(p, sr=sr, mono=True)
    return wav.astype(np.float32)


# ---------------- text normalization ----------------

_PUNCT_TABLE = str.maketrans("", "", string.punctuation + "，。！？、；：「」『』《》—…·")


def norm_zh(s: str) -> str:
    s = s.translate(_PUNCT_TABLE)
    return "".join(s.split())  # drop all whitespace


def norm_en(s: str) -> str:
    s = s.lower().translate(_PUNCT_TABLE)
    return " ".join(s.split())


# ---------------- edit-distance metrics ----------------

def edit_distance(ref_units: List[str], hyp_units: List[str]) -> int:
    n, m = len(ref_units), len(hyp_units)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        new = [i] + [0] * m
        ru = ref_units[i - 1]
        for j in range(1, m + 1):
            new[j] = min(
                new[j - 1] + 1,
                dp[j] + 1,
                dp[j - 1] + (0 if ru == hyp_units[j - 1] else 1),
            )
        dp = new
    return dp[m]


def score(metric: str, ref: str, hyp: str) -> Tuple[int, int]:
    """Return (errors, ref_unit_count)."""
    if metric == "CER":
        r, h = norm_zh(ref), norm_zh(hyp)
        return edit_distance(list(r), list(h)), len(r)
    elif metric == "WER":
        r, h = norm_en(ref).split(), norm_en(hyp).split()
        return edit_distance(r, h), len(r)
    raise ValueError(f"unknown metric {metric}")


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True,
                    help="HF dir (Qwen3-ASR-1.7B base, or convert_ckpt.py output).")
    ap.add_argument("--processor_dir", default=None,
                    help="Optional separate dir for processor/tokenizer files. "
                         "Defaults to --model_dir.")
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--metric", default="auto", choices=["auto", "CER", "WER"],
                    help="auto: CER for Chinese/Japanese, WER otherwise (per-utt).")
    ap.add_argument("--language", default=None,
                    help="Force this language tag for the system prompt. "
                         "Default: read from the ref's 'language X<asr_text>' tag.")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_utts", type=int, default=0,
                    help="If >0, only score the first N utts (smoke test).")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--attn_implementation", default="sdpa",
                    choices=["sdpa", "eager", "flash_attention_2"])
    args = ap.parse_args()

    dtype = {"bfloat16": torch.bfloat16,
             "float16": torch.float16,
             "float32": torch.float32}[args.dtype]

    os.makedirs(args.output_dir, exist_ok=True)

    # Trigger Auto* registration for the funasr-vendored Qwen3-ASR.
    import funasr  # noqa: F401
    from funasr.models.qwen3_asr.processor import (  # noqa: F401
        Qwen3ASRForConditionalGeneration,
        Qwen3ASRProcessor,
    )

    # Silence the per-call "Setting `pad_token_id` to `eos_token_id`" spam.
    import transformers
    transformers.logging.set_verbosity_error()

    proc_dir = args.processor_dir or args.model_dir
    print(f"[eval] processor: {proc_dir}")
    processor = Qwen3ASRProcessor.from_pretrained(proc_dir)
    # Force left-padding so that for every sample in a batch the new tokens
    # start at the same absolute index = inputs.input_ids.shape[1]. With the
    # default right-padding (or per-sample slicing via attention_mask.sum),
    # short utterances get chat-template suffix bytes leaked into the hyp.
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    print(f"[eval] model:     {args.model_dir}")
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=dtype, attn_implementation=args.attn_implementation,
    ).to(args.device).eval()

    # Load test items.
    items = []
    with open(args.jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    if args.num_utts > 0:
        items = items[: args.num_utts]
    print(f"[eval] #utts = {len(items)}")

    err_total = ref_total = n = 0
    err_by_metric = {"CER": [0, 0], "WER": [0, 0]}  # [err, units]
    hyp_lines, ref_lines = [], []
    # 稳定性/效率指标(剪枝实验 §7.2/§7.3):空输出、复读、RTF、峰值显存
    n_empty = n_repeat = 0
    audio_sec = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    for i in range(0, len(items), args.batch_size):
        batch = items[i : i + args.batch_size]
        keys = [os.path.splitext(os.path.basename(b["audio"]))[0] for b in batch]

        # Refs + per-utt language tag.
        langs, refs = [], []
        for b in batch:
            lang, r = parse_ref(b.get("text", ""))
            langs.append(args.language or lang or "")
            refs.append(r)

        # Load audios (skip failures).
        audios, keep = [], []
        for idx, b in enumerate(batch):
            try:
                audios.append(_load_audio(b["audio"]))
                audio_sec += len(audios[-1]) / 16000.0
                keep.append(idx)
            except Exception as e:
                print(f"  [skip] {b['audio']}: {e}")
        if not audios:
            continue
        keys  = [keys[k]  for k in keep]
        langs = [langs[k] for k in keep]
        refs  = [refs[k]  for k in keep]

        # Build chat-template prefix.
        messages = [
            [
                {"role": "system",
                 "content": (f"language {lg}" if lg else "")},
                {"role": "user",
                 "content": [{"type": "audio", "audio": None}]},
            ]
            for lg in langs
        ]
        prefix_texts = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = processor(
            text=prefix_texts, audio=audios,
            return_tensors="pt", padding=True,
        ).to(args.device).to(dtype)

        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
            )
        sequences = out.sequences if hasattr(out, "sequences") else out
        # With left-padding, every sample's new tokens start at the same index.
        prompt_len = inputs["input_ids"].shape[1]

        for key, lg, ref, ids in zip(keys, langs, refs, sequences):
            hyp = processor.tokenizer.decode(
                ids[prompt_len:].tolist(), skip_special_tokens=True,
            ).strip()
            # Strip the model's "language X<asr_text>...</asr_text>" wrapper
            # (mirrors parse_ref on the reference side).
            m = _ASR_TAG_RE.match(hyp)
            if m:
                hyp = m.group(2).strip()
            if hyp.endswith("</asr_text>"):
                hyp = hyp[: -len("</asr_text>")].strip()
            # Decide metric.
            if args.metric == "auto":
                metric = "CER" if lg.lower() in ("chinese", "japanese", "korean") else "WER"
            else:
                metric = args.metric

            e, u = score(metric, ref, hyp)
            err_total += e
            ref_total += u
            err_by_metric[metric][0] += e
            err_by_metric[metric][1] += u
            # 稳定性:空输出;复读 = 长度>=4 的子串连续重复>=4 次,或超长(>3×ref 且超 80 单位)
            h_n = norm_zh(hyp) if metric == "CER" else norm_en(hyp)
            r_n = norm_zh(ref) if metric == "CER" else norm_en(ref)
            n_empty += (len(h_n) == 0)
            n_repeat += bool(
                re.search(r"(.{4,}?)\1{3,}", h_n)
                or len(h_n) > max(3 * len(r_n), len(r_n) + 80)
            )
            n += 1
            hyp_lines.append(f"{key}\t{hyp}")
            ref_lines.append(f"{key}\t{ref}")

        if (i // args.batch_size) % 10 == 0:
            el = time.time() - t0
            eta = el / max(1, n) * (len(items) - n)
            cur = err_total / max(1, ref_total) * 100
            print(f"  [{n}/{len(items)}] elapsed={el:.1f}s eta={eta:.1f}s "
                  f"running_err={cur:.3f}%", flush=True)

    el = time.time() - t0
    with open(os.path.join(args.output_dir, "hyp.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(hyp_lines) + "\n")
    with open(os.path.join(args.output_dir, "ref.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(ref_lines) + "\n")

    overall = err_total / max(1, ref_total) * 100
    summary = {
        "model_dir": args.model_dir,
        "jsonl": args.jsonl,
        "n_utts": n,
        "elapsed_sec": el,
        "overall_err_pct": overall,
        "CER": (err_by_metric["CER"][0] / err_by_metric["CER"][1] * 100
                if err_by_metric["CER"][1] else None),
        "CER_n_units": err_by_metric["CER"][1],
        "WER": (err_by_metric["WER"][0] / err_by_metric["WER"][1] * 100
                if err_by_metric["WER"][1] else None),
        "WER_n_units": err_by_metric["WER"][1],
        "empty_rate": n_empty / max(1, n),
        "repeat_rate": n_repeat / max(1, n),
        "audio_sec": audio_sec,
        "rtf": el / max(audio_sec, 1e-6),
        "peak_mem_gib": (torch.cuda.max_memory_allocated() / 2**30
                         if torch.cuda.is_available() else None),
        "batch_size": args.batch_size,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print()
    print(f"== {args.jsonl} ==")
    print(f"  n={n}  elapsed={el:.1f}s")
    if summary["CER"] is not None:
        print(f"  CER = {summary['CER']:.4f}%  (chars={summary['CER_n_units']})")
    if summary["WER"] is not None:
        print(f"  WER = {summary['WER']:.4f}%  (words={summary['WER_n_units']})")
    print(f"  out -> {args.output_dir}/summary.json")


if __name__ == "__main__":
    main()
