#!/bin/bash
# Train CosyVoice3 + BEATs noise conditioning (Lombard-style TTS).
# Usage:   bash run_noise_train.sh [adapter|lora]
#   adapter -> conf/cosyvoice3_noise.yaml      (freeze Qwen2, train noise_adapter only)
#   lora    -> conf/cosyvoice3_noise_lora.yaml (LoRA on Qwen2 + noise_adapter)
# Run from examples/libritts/cosyvoice3/. Requires the stage1 parquet (with speech_token)
# and noise_bank.pt + utt2noise.json already prepared.
. ./path.sh || exit 1

variant=${1:-adapter}
if [ "$variant" == "lora" ]; then
  config=conf/cosyvoice3_noise_lora.yaml
elif [ "$variant" == "lora_ffn" ]; then
  config=conf/cosyvoice3_noise_lora_ffn.yaml   # LoRA on FFN only (gate/up/down), lr=1e-5
elif [ "$variant" == "lora_ffn_cont" ]; then
  config=conf/cosyvoice3_noise_lora_ffn_cont.yaml   # warm-continue from lora_ffn ep99, lr=5e-5
elif [ "$variant" == "lora_ffn_all" ]; then
  config=conf/cosyvoice3_noise_lora_ffn_all.yaml    # LoRA on full FFN (gate/up/down) r16/a16, lr=1e-4
elif [ "$variant" == "lora_ffn_all_lr2e5" ]; then
  config=conf/cosyvoice3_noise_lora_ffn_all_lr2e5.yaml  # same, lr=2e-5, warm-start from trained adapter
elif [ "$variant" == "k4" ]; then
  config=conf/cosyvoice3_noise_k4.yaml   # E1: K=4 prefix tokens, MLP adapter (hidden 512)
elif [ "$variant" == "k8" ]; then
  config=conf/cosyvoice3_noise_k8.yaml   # E2: K=8 prefix tokens, MLP adapter (hidden 512)
elif [ "$variant" == "flow" ]; then
  config=conf/cosyvoice3_noise_flow.yaml # E-F1: flow-side noise conditioning (spks residual)
else
  config=conf/cosyvoice3_noise.yaml
fi

model=llm
default_ckpt_name=llm.pt
if [ "$variant" == "flow" ]; then
  model=flow
  default_ckpt_name=flow.pt
fi

export CUDA_VISIBLE_DEVICES="${GPUS:-3}"   # override with GPUS=4,5,6
num_gpus=$(($(echo "$CUDA_VISIBLE_DEVICES" | tr -cd ',' | wc -c) + 1))
job_id=1986
pm=../../../pretrained_models/Fun-CosyVoice3-0.5B
PY=/data2/niushihao/miniconda3/envs/cosyvoice/bin/python   # conda env `cosyvoice`

train_list=data/stage1.train.data.list
cv_list=data/stage1.cv.data.list
model_dir=`pwd`/exp/cosyvoice3_noise_${variant}/${model}
tb_dir=`pwd`/tensorboard/cosyvoice3_noise_${variant}/${model}
mkdir -p $model_dir $tb_dir

echo "[run_noise_train] variant=$variant config=$config model_dir=$model_dir"

"$PY" -m torch.distributed.run --nnodes=1 --nproc_per_node=$num_gpus \
    --rdzv_id=$job_id --rdzv_backend="c10d" --rdzv_endpoint="localhost:1234" \
  ../../../cosyvoice/bin/train.py \
  --train_engine torch_ddp \
  --config $config \
  --train_data $train_list \
  --cv_data $cv_list \
  --qwen_pretrain_path $pm/CosyVoice-BlankEN \
  --onnx_path $pm \
  --model $model \
  --checkpoint ${CKPT:-$pm/$default_ckpt_name} \
  --model_dir $model_dir \
  --tensorboard_dir $tb_dir \
  --ddp.dist_backend nccl \
  --num_workers 8 \
  --prefetch 200 \
  --pin_memory \
  --use_amp
