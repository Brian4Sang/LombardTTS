#!/bin/bash
# 剪枝链驱动:D16 → D12 → D8,每级 preflight → 20k KD → 备份 → 导出 → 四集评测 → 构造下一级。
# 用户指令:不设门槛卡点,全部跑完记录层数-精度曲线(中文 4 集)。
set -u
W=/efs/train/brianiu/qwen3gemma/plaud-funasr/examples/industrial_data_pretraining/qwen3_asr_prune
PY=/run/ti/envs/asr/bin/python
CKPTS=/efs/train/brianiu/qwen3gemma/ckpts
STU=/efs/train/brianiu/qwen3gemma/prune/students
export PYTHONUTF8=1 LC_ALL=C.UTF-8

run_level() {  # run_level <层数> <variant>
  local N=$1 V=$2
  local OUT=/run/ti/exp/kd_${V}
  echo "$(date '+%F %T') ===== D$N 开始 ====="

  # preflight(失败即停整链)
  cd $W
  CUDA_VISIBLE_DEVICES=0 $PY preflight_kd.py --config conf/qwen3_asr_kd_${V}.yaml \
      --val-jsonl /run/ti/opensource/manifests/val_zh_mix.jsonl > /run/ti/preflight_${V}.log 2>&1
  grep -q PREFLIGHT_PASSED /run/ti/preflight_${V}.log || { echo "D$N PREFLIGHT_FAILED"; tail -5 /run/ti/preflight_${V}.log; return 1; }
  echo "$(date '+%F %T') D$N preflight 过"

  # 训练(前台等待跑完)
  VARIANT=$V OUTPUT_DIR=$OUT bash finetune_kd.sh > /run/ti/exp/launcher_kd_${V}.log 2>&1
  [ -f $OUT/model.pt.avg3 ] || { echo "D$N 训练失败(无 avg3)"; tail -5 /run/ti/exp/launcher_kd_${V}.log; return 1; }
  cp $OUT/model.pt.avg3 $CKPTS/kd_${V}_model.pt.avg3
  echo "$(date '+%F %T') D$N 训完并备份"

  # 导出 + 评测
  $PY export_student.py --ckpt $OUT/model.pt.avg3 --student-init $STU/D${N}_init \
      --out $OUT/hf_avg3 > /run/ti/export_${V}.log 2>&1
  grep -q EXPORT_OK /run/ti/export_${V}.log || { echo "D$N 导出失败"; return 1; }
  MODEL_DIR=$OUT/hf_avg3 TAG=${V} bash run_eval_prune.sh > /run/ti/eval_${V}.log 2>&1
  grep ^RESULT /run/ti/eval_${V}.log
  echo "$(date '+%F %T') D$N 评测完"
  return 0
}

next_student() {  # next_student <当前variant> <当前层数> <目标层数>
  local V=$1 CUR=$2 TGT=$3
  cd $W
  $PY prune_student.py --src /run/ti/exp/kd_${V}/hf_avg3 --target-layers $TGT \
      --out $STU/D${TGT}_init > /run/ti/prune_D${TGT}.log 2>&1
  grep -q VERIFY_OK /run/ti/prune_D${TGT}.log || { echo "D$TGT 构造失败"; return 1; }
  echo "$(date '+%F %T') D$TGT 已构造: $(grep VERIFY_OK /run/ti/prune_D${TGT}.log)"
}

run_level 16 d16 || { echo CHAIN_STOPPED_AT_D16; exit 1; }
next_student d16 16 12 || { echo CHAIN_STOPPED_BUILD_D12; exit 1; }
run_level 12 d12 || { echo CHAIN_STOPPED_AT_D12; exit 1; }
next_student d12 12 8 || { echo CHAIN_STOPPED_BUILD_D8; exit 1; }
run_level 8 d8 || { echo CHAIN_STOPPED_AT_D8; exit 1; }

echo "===== 全链完成,汇总 ====="
for V in d16 d12 d8; do echo "--- $V"; grep ^RESULT /run/ti/eval_${V}.log 2>/dev/null; done
echo PRUNE_CHAIN_ALL_DONE
