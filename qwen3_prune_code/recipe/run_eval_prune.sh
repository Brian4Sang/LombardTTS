#!/usr/bin/env bash
# 剪枝模型统一评测:中文 4 集,4 卡并行,eval_cer_wer.py 口径(batch=1 保证 RTF 可比)。
# 用法: MODEL_DIR=/efs/.../models/Qwen3-ASR-0.6B TAG=d28_baseline bash run_eval_prune.sh
set -e
MODEL_DIR=${MODEL_DIR:?HF 模型目录}
TAG=${TAG:?结果标签,如 d28_baseline / d24_avg3}
workspace=$(cd "$(dirname "$0")"; pwd)
PY=${PY:-/run/ti/envs/asr/bin/python}
MAN=/run/ti/opensource/manifests
OUT=${OUT:-/run/ti/exp/eval_prune_${TAG}}
mkdir -p "$OUT"
export PYTHONUTF8=1 LC_ALL=C.UTF-8

GPU=${GPU_BASE:-0}
for SET in aishell_test ws_test_net ws_test_meeting fleurs_zh_full; do
  CUDA_VISIBLE_DEVICES=$GPU $PY "$workspace/../qwen3_asr/eval_cer_wer.py" \
      --model_dir "$MODEL_DIR" --jsonl "$MAN/$SET.jsonl" \
      --output_dir "$OUT/$SET" --metric CER --batch_size 1 \
      > "$OUT/$SET.log" 2>&1 &
  GPU=$((GPU+1))
done
wait
echo "== $TAG =="
$PY - <<EOF
import json, glob
for f in sorted(glob.glob("$OUT/*/summary.json")):
    s = json.load(open(f))
    name = f.split("/")[-2]
    print(f"RESULT {name} CER {s['CER']:.4f}% empty {s['empty_rate']:.4f} "
          f"repeat {s['repeat_rate']:.4f} RTF {s['rtf']:.4f} n={s['n_utts']}")
EOF
echo "EVAL_PRUNE_DONE $TAG"
