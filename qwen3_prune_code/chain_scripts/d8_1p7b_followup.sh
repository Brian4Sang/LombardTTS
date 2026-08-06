#!/bin/bash
# D8_full(0.6B)收官后自动接力:1.7B-D8 全量蒸馏(preflight → 1 epoch → 备份/导出/评测)。
# 训练/评测脚本复用同级 0.6B 目录(../qwen3_asr_0p6b_prune_kd),本目录只放 1.7B 的 conf;
# /efs 与 /run/ti 为腾讯云训练机路径,按各自环境调整。
set -u
W=/efs/train/brianiu/qwen3gemma/plaud-funasr/examples/industrial_data_pretraining/qwen3_asr_0p6b_prune_kd
C=$(cd "$(dirname "$0")/../conf"; pwd)
PY=/run/ti/envs/asr/bin/python
export PYTHONUTF8=1 LC_ALL=C.UTF-8
# 等 0.6B D8 全量整链(训练+评测)收官
while ! grep -qE "D8_FULL_ALL_DONE|D8_FULL_TRAIN_FAILED" /root/d8_full_followup.log 2>/dev/null; do sleep 300; done
grep -q D8_FULL_TRAIN_FAILED /root/d8_full_followup.log && { echo "0.6B D8 失败,1.7B 接力取消"; exit 1; }
echo "$(date '+%F %T') 0.6B D8 全量收官,开始 1.7B-D8"

cd $W
CUDA_VISIBLE_DEVICES=0 $PY preflight_kd.py --config $C/qwen3_asr_kd_1p7b_d8_full.yaml \
    --val-jsonl /run/ti/opensource/manifests/val_zh_mix.jsonl > /run/ti/preflight_1p7b_d8.log 2>&1
grep -q PREFLIGHT_PASSED /run/ti/preflight_1p7b_d8.log || { echo 1P7B_PREFLIGHT_FAILED; tail -5 /run/ti/preflight_1p7b_d8.log; exit 1; }
echo "$(date '+%F %T') preflight 过,启动训练"

TRAIN_DATA=/run/ti/opensource/manifests/train_zh_full.jsonl \
CONF_PATH=$C VARIANT=1p7b_d8_full OUTPUT_DIR=/run/ti/exp/kd_1p7b_d8_full \
  bash finetune_kd.sh > /run/ti/exp/launcher_kd_1p7b_d8_full.log 2>&1

[ -f /run/ti/exp/kd_1p7b_d8_full/model.pt.avg3 ] || { echo 1P7B_D8_TRAIN_FAILED; tail -5 /run/ti/exp/launcher_kd_1p7b_d8_full.log; exit 1; }
cp /run/ti/exp/kd_1p7b_d8_full/model.pt.avg3 /efs/train/brianiu/qwen3gemma/ckpts/kd_1p7b_d8_full_model.pt.avg3
$PY export_student.py --ckpt /run/ti/exp/kd_1p7b_d8_full/model.pt.avg3 \
    --student-init /efs/train/brianiu/qwen3gemma/prune/students/D8_1p7b_init \
    --out /run/ti/exp/kd_1p7b_d8_full/hf_avg3 > /run/ti/export_1p7b_d8.log 2>&1
MODEL_DIR=/run/ti/exp/kd_1p7b_d8_full/hf_avg3 TAG=1p7b_d8_full bash run_eval_prune.sh > /run/ti/eval_1p7b_d8_full.log 2>&1
grep ^RESULT /run/ti/eval_1p7b_d8_full.log
echo 1P7B_D8_FULL_ALL_DONE
