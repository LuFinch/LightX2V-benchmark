#!/usr/bin/env bash
set -euo pipefail

# Default: MiniMax-H3 4-step DMD LoRA T2AV (CCG-2), 1344x768, 124f @ 24fps (5.17s), 4 steps, Euler, SP4 + TP2 (8 cards).
# AdaLN cache (copied from CUDA baseline): before first run, generate cache once on single card:
#   PLATFORM=intel_xpu ZE_AFFINITY_MASK=0 PYTHONPATH=${LIGHTX2V_PATH} \
#   python "${LIGHTX2V_PATH}/tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py" \
#     --model_cls minimax_h3 --model-variant fl2av \
#     --model_path "${MODELS_DIR}/MiniMax-H3" --config_json "${CONFIGS_DIR}/minimax_h3/minimax_h3_t2av_dmd_lora_4step_8cards.json"
# Note: lora_configs[0].path in minimax_h3_t2av_dmd_lora_4step_8cards.json points to
#       /data/models/Minimax-h3-Turbo/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors.

lightx2v_path=${LIGHTX2V_PATH}
model_path=${MODELS_DIR}/MiniMax-H3
config_json=${CONFIGS_DIR}/minimax_h3/minimax_h3_t2av_dmd_lora_4step_8cards.json
output_path=${OUTPUT_PATH:-${RESULT_PATH}/minimax_h3/output_minimax_h3_t2av_dmd_lora_4step_8cards.mp4}
mkdir -p "$(dirname -- "${output_path}")"

export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0,1,2,3,4,5,6,7}
export PLATFORM=${PLATFORM:-intel_xpu}
export PYTHONFAULTHANDLER=${PYTHONFAULTHANDLER:-1}
export PYTHONPATH=${PYTHONPATH:-}

source "${lightx2v_path}/scripts/base/base.sh"

# workaround for oneccl
export PYTORCH_ALLOC_CONF=""
export PYTORCH_CUDA_ALLOC_CONF=""

torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls minimax_h3 \
  --model-variant fl2av \
  --task t2av \
  --model_path "${model_path}" \
  --config_json "${config_json}" \
  --prompt "${PROMPT:-A cinematic fox walking through a snowy forest, with soft wind and distant birds.}" \
  --seed "${SEED:-42}" \
  --save_result_path "${output_path}"
