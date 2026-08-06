#!/bin/bash
# 链完成后自动接力:D8 全量数据(wenet+aishell 14.71M)1 epoch 蒸馏
set -u
W=/efs/train/brianiu/qwen3gemma/plaud-funasr/examples/industrial_data_pretraining/qwen3_asr_prune
STU=/efs/train/brianiu/qwen3gemma/prune/students
# 等链驱动收官
while ! grep -q PRUNE_CHAIN_ALL_DONE /root/prune_chain.log 2>/dev/null; do
  grep -qE "CHAIN_STOPPED|FAILED" /root/prune_chain.log 2>/dev/null && { echo "链中断,D8全量接力取消"; exit 1; }
  sleep 300
done
echo "$(date '+%F %T') 链已完成,准备 D8 全量训练"
# D8@20k 快筛版学生存档(供全量训练起点)
cp -r /run/ti/exp/kd_d8/hf_avg3 $STU/D8_kd20k
[ -f $STU/D8_kd20k/teacher_map.json ] || { echo "D8_kd20k 缺 teacher_map"; exit 1; }
cd $W
export PYTHONUTF8=1 LC_ALL=C.UTF-8
TRAIN_DATA=/run/ti/opensource/manifests/train_zh_full.jsonl \
VARIANT=d8_full OUTPUT_DIR=/run/ti/exp/kd_d8_full \
  bash finetune_kd.sh > /run/ti/exp/launcher_kd_d8_full.log 2>&1
# 训完:备份+导出+评测
[ -f /run/ti/exp/kd_d8_full/model.pt.avg3 ] || { echo "D8_FULL_TRAIN_FAILED"; exit 1; }
cp /run/ti/exp/kd_d8_full/model.pt.avg3 /efs/train/brianiu/qwen3gemma/ckpts/kd_d8_full_model.pt.avg3
/run/ti/envs/asr/bin/python export_student.py --ckpt /run/ti/exp/kd_d8_full/model.pt.avg3 \
    --student-init $STU/D8_kd20k --out /run/ti/exp/kd_d8_full/hf_avg3 > /run/ti/export_d8_full.log 2>&1
MODEL_DIR=/run/ti/exp/kd_d8_full/hf_avg3 TAG=d8_full bash run_eval_prune.sh > /run/ti/eval_d8_full.log 2>&1
grep ^RESULT /run/ti/eval_d8_full.log
echo D8_FULL_ALL_DONE
