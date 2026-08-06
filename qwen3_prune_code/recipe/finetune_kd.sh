#!/usr/bin/env bash
# Qwen3-ASR 剪枝蒸馏恢复训练(腾讯云机器)。
# 用法: VARIANT=d24 setsid nohup bash finetune_kd.sh > /run/ti/exp/launcher_kd_d24.log 2>&1 &
set -e
VARIANT=${VARIANT:?请设置 VARIANT,如 d24}
workspace=$(cd "$(dirname "$0")"; pwd)

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUTF8=1 LC_ALL=C.UTF-8
# torch>=2.6 默认 weights_only=True,deepspeed 0.14 的 optimizer ckpt(含 LossScaler
# 对象)resume 时反序列化被拒;ckpt 是我们自己产出的,信任来源,恢复旧行为
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1,2,3,4,5,6,7"}
gpu_num=$(echo $CUDA_VISIBLE_DEVICES | awk -F "," '{print NF}')

train_data=${TRAIN_DATA:-"/run/ti/opensource/manifests/train_zh_mix.jsonl"}
val_data=${VAL_DATA:-"/run/ti/opensource/manifests/val_zh_mix.jsonl"}

output_dir=${OUTPUT_DIR:-"/run/ti/exp/kd_${VARIANT}"}
mkdir -p "${output_dir}"
log_file="${output_dir}/log_${RANK:-0}.$(date "+%Y-%m-%d_%H-%M").txt"
echo "log_file: ${log_file}"

DISTRIBUTED_ARGS="\
    --nnodes ${WORLD_SIZE:-1} \
    --nproc_per_node ${gpu_num} \
    --node_rank ${RANK:-0} \
    --master_addr ${MASTER_ADDR:-127.0.0.1} \
    --master_port ${MASTER_PORT:-26689}"

PY=${PY:-/run/ti/envs/asr/bin/python}

cd "${workspace}"
${PY} -m torch.distributed.run ${DISTRIBUTED_ARGS} \
    ../../../funasr/bin/train_ds.py \
    --config-path "${CONF_PATH:-${workspace}/conf}" \
    --config-name "qwen3_asr_kd_${VARIANT}.yaml" \
    ++train_data_set_list="'${train_data}'" \
    ++valid_data_set_list="${val_data}" \
    ++output_dir="${output_dir}" \
    "$@" 2>&1 | tee "${log_file}"
