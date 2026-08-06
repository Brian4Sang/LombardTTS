#!/usr/bin/env python
"""asr-opensource normalized jsonl → 训练清单(多语种管道)。

输入:一个数据集目录下的若干 shards_XXXX.itn.jsonl(pretty 多行 JSON 拼接,raw_decode 流式解析);
输出:每段一行 {"audio": <B机上的flac路径>, "start": s, "end": e,
              "text": "language {Lang}<asr_text>{文本}", "dur_ms": ...}
  - 单段且覆盖全音频的记录省略 start/end(直接整文件读,librispeech/reazon 大多如此);
  - 文本优先级:qwen3asr.json 的 Qwen3 转写(librispeech 有,大小写/标点与 teacher 一致)
    > original_transcript.normalized > raw;
  - 过滤:空文本 / 时长 <0.3s 或 >30s / load_error 段。

用法:
  python normalized_to_manifest.py --src <本地jsonl目录> --audio-root /run/ti/opensource/multiling/librispeech \
      --language English --out librispeech_train.jsonl [--qwen3asr-dir <目录>]
"""
import argparse
import glob
import json
import os


def iter_records(path):
    dec = json.JSONDecoder()
    buf = open(path, encoding="utf-8").read()
    i, n = 0, len(buf)
    while i < n:
        while i < n and buf[i] in " \r\n\t":
            i += 1
        if i >= n:
            break
        obj, j = dec.raw_decode(buf, i)
        yield obj
        i = j


def load_qwen3asr_texts(qdir, shard_name):
    """librispeech 的 shards_X.ASR.qwen3asr.json → {file_name: 拼接文本}"""
    f = os.path.join(qdir, f"{shard_name}.ASR.qwen3asr.json")
    if not os.path.exists(f):
        return {}
    d = json.load(open(f, encoding="utf-8"))
    out = {}
    for rec in d.get("files", []):
        if rec.get("load_error"):
            continue
        texts = []
        for r in rec.get("results", []):
            res = r.get("result") or {}
            if res.get("status") != "success":
                continue
            for seg in res.get("segments", []):
                t = (seg.get("text") or "").strip()
                if t:
                    texts.append(t)
        if texts:
            out[rec["file_name"]] = " ".join(texts)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="本地含 shards_*.itn.jsonl 的目录")
    ap.add_argument("--audio-root", required=True, help="flac 在训练机上的根(其下为 shards_XXXX/)")
    ap.add_argument("--language", required=True, help="English / Japanese / Chinese")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qwen3asr-dir", default="", help="有 .ASR.qwen3asr.json 时优先用其文本")
    ap.add_argument("--min-sec", type=float, default=0.3)
    ap.add_argument("--max-sec", type=float, default=30.0)
    args = ap.parse_args()

    n_seg = n_drop = n_rec = 0
    tot_ms = 0
    with open(args.out, "w", encoding="utf-8") as fo:
        for jf in sorted(glob.glob(os.path.join(args.src, "shards_*.itn.jsonl"))):
            shard = os.path.basename(jf).split(".")[0]        # shards_00000000
            qtexts = load_qwen3asr_texts(args.qwen3asr_dir, shard) if args.qwen3asr_dir else {}
            for rec in iter_records(jf):
                n_rec += 1
                fname = os.path.basename(rec["audio_path"])   # 000...001.flac
                audio = f"{args.audio_root}/{shard}/{fname}"
                dur = float(rec.get("duration_sec") or 0)
                segs = rec.get("segments") or []
                # 优先整文件级 qwen3asr 文本(仅句级数据集适用:单段且 qtexts 命中)
                qt = qtexts.get(fname)
                for seg in segs:
                    s, e = float(seg["start"]), float(seg["end"])
                    if qt is not None and len(segs) == 1:
                        text = qt
                    else:
                        ot = seg.get("original_transcript") or {}
                        text = (ot.get("normalized") or ot.get("raw") or "").strip()
                    d = e - s
                    if not text or d < args.min_sec or d > args.max_sec:
                        n_drop += 1
                        continue
                    row = {"audio": audio,
                           "text": f"language {args.language}<asr_text>{text}",
                           "prompt": "", "dur_ms": int(d * 1000)}
                    # 单段全覆盖 → 整文件读,省 seek
                    if not (len(segs) == 1 and s <= 0.05 and e >= dur - 0.05):
                        row["start"], row["end"] = round(s, 3), round(e, 3)
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_seg += 1
                    tot_ms += int(d * 1000)
    print(f"DONE {args.out}: records={n_rec} segs={n_seg} dropped={n_drop} "
          f"hours={tot_ms/3.6e6:.1f}", flush=True)


if __name__ == "__main__":
    main()
