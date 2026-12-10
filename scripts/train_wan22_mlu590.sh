#!/usr/bin/env bash
set -euo pipefail

export LIGHTX2V_PLUGIN_ROOT="${LIGHTX2V_PLUGIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
export LIGHTX2V_TRAIN_ROOT="${LIGHTX2V_TRAIN_ROOT:-/data/wushuo_mlu/LightX2V-mlu-train}"
export PYTHONPATH="${LIGHTX2V_TRAIN_ROOT}/lightx2v_train:${LIGHTX2V_TRAIN_ROOT}:${LIGHTX2V_PLUGIN_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export WAN22_EXPERT="${WAN22_EXPERT:-high}"
train_type="${WAN22_TRAIN_TYPE:-lora}"
profile="${WAN22_PROFILE:-baseline}"

case "$WAN22_EXPERT" in
    high|low) ;;
    *) echo "WAN22_EXPERT must be high or low" >&2; exit 2 ;;
esac
case "$train_type" in
    lora|full) ;;
    *) echo "WAN22_TRAIN_TYPE must be lora or full" >&2; exit 2 ;;
esac

case "$profile" in
    baseline) preset="mlu590_${train_type}.yaml" ;;
    optimized) preset="mlu590_${train_type}_optimized.yaml" ;;
    *) echo "WAN22_PROFILE must be baseline or optimized" >&2; exit 2 ;;
esac

export PLATFORM=cambricon_mlu
export NEUWARE_HOME="${NEUWARE_HOME:-/usr/local/neuware}"
export LD_LIBRARY_PATH="${NEUWARE_HOME}/lib64:${NEUWARE_HOME}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MLU_VISIBLE_DEVICES="${MLU_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_MLU_ALLOC_CONF="${PYTORCH_MLU_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

exec "${TRAIN_PYTHON:-/torch/venv3/pytorch_infer/bin/python}" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
    "${LIGHTX2V_TRAIN_ROOT}/lightx2v_train/train.py" \
    --config "${CONFIG:-${LIGHTX2V_PLUGIN_ROOT}/configs/wan22/${preset}}"
