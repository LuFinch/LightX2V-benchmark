#!/usr/bin/env bash
set -euo pipefail

# Default: MiniMax-H3 Base T2AV (CCG-1), 960x544, 124f @ 24fps (5.17s), 29 steps.
# AdaLN cache (copied from CUDA baseline): before first run, generate cache once on single card:
#   PLATFORM=intel_xpu ZE_AFFINITY_MASK=0 PYTHONPATH=${LIGHTX2V_PATH} \
#   python "${LIGHTX2V_PATH}/tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py" \
#     --model_cls minimax_h3 --model-variant fl2av \
#     --model_path "${MODELS_DIR}/MiniMax-H3" --config_json "${CONFIGS_DIR}/minimax_h3/minimax_h3_t2av_8cards.json"

lightx2v_path=${LIGHTX2V_PATH}
model_path=${MODELS_DIR}/MiniMax-H3
config_json=${CONFIGS_DIR}/minimax_h3/minimax_h3_t2av_small.json
output_path=${OUTPUT_PATH:-${RESULT_PATH}/minimax_h3/output_minimax_h3_t2av.mp4}
mkdir -p "$(dirname -- "${output_path}")"

export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
export PLATFORM=${PLATFORM:-intel_xpu}
export PYTHONFAULTHANDLER=${PYTHONFAULTHANDLER:-1}
export PYTHONPATH=${PYTHONPATH:-}

source "${lightx2v_path}/scripts/base/base.sh"

python -m lightx2v.infer \
  --model_cls minimax_h3 \
  --model-variant fl2av \
  --task t2av \
  --model_path "${model_path}" \
  --config_json "${config_json}" \
  --prompt "${PROMPT:-A cinematic fox walking through a snowy forest}" \
  --seed "${SEED:-42}" \
  --save_result_path "${output_path}"
