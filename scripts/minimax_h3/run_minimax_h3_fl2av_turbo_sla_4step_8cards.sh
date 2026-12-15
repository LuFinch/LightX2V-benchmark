#!/usr/bin/env bash
set -euo pipefail

# Default: MiniMax-H3 FL2AV 4-step Turbo-SLA, 1344x768, 124f @ 24fps (5.17s), 4 steps, Euler, dynamic_sparse_attn (operator=triton, sparsity=0.85), SP4 + TP2 (8 cards).
# AdaLN cache (copied from CUDA baseline): before first run, generate cache once on single card:
#   PLATFORM=intel_xpu ZE_AFFINITY_MASK=0 PYTHONPATH=${LIGHTX2V_PATH} \
#   python "${LIGHTX2V_PATH}/tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py" \
#     --model_cls minimax_h3 --model-variant fl2av \
#     --model_path "${MODELS_DIR}/MiniMax-H3" --config_json "${CONFIGS_DIR}/minimax_h3/minimax_h3_fl2av_turbo_sla_4step_8cards.json"
# Note: lora_configs[0].path in minimax_h3_fl2av_turbo_sla_4step_8cards.json points to
#       /data/models/Minimax-h3-Turbo-SLA/minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_bf16.safetensors.
# Optional overrides:
#   FIRST_FRAME=... LAST_FRAME=... HEIGHT=768 WIDTH=1344 NUM_FRAMES=124 bash run_minimax_h3_fl2av_turbo_sla_4step_8cards.sh
#   OUTPUT_PATH=... PROMPT="..." SEED=42 bash run_minimax_h3_fl2av_turbo_sla_4step_8cards.sh

extra_args=()
if [[ -n "${HEIGHT:-}" || -n "${WIDTH:-}" ]]; then
  if [[ -z "${HEIGHT:-}" || -z "${WIDTH:-}" ]]; then
    echo "Error: HEIGHT and WIDTH must be set together." >&2
    exit 1
  fi
  extra_args+=(--size "${HEIGHT}" "${WIDTH}")
fi
if [[ -n "${NUM_FRAMES:-}" ]]; then
  extra_args+=(--num_frames "${NUM_FRAMES}")
fi

lightx2v_path=${LIGHTX2V_PATH}
model_path=${MODELS_DIR}/MiniMax-H3
config_json=${CONFIGS_DIR}/minimax_h3/minimax_h3_fl2av_turbo_sla_4step_8cards.json
first_frame=${FIRST_FRAME:-${lightx2v_path}/assets/inputs/imgs/flf2v_input_first_frame-fs8.png}
last_frame=${LAST_FRAME:-${lightx2v_path}/assets/inputs/imgs/flf2v_input_last_frame-fs8.png}
output_path=${OUTPUT_PATH:-${RESULT_PATH}/minimax_h3/output_minimax_h3_fl2av_turbo_sla_4step_8cards.mp4}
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
  --task fl2av \
  --model_path "${model_path}" \
  --config_json "${config_json}" \
  --prompt "${PROMPT:-Create a coherent cinematic transition between the two frames with natural synchronized ambient sound.}" \
  --image_path "${first_frame}" \
  --last_frame_path "${last_frame}" \
  --seed "${SEED:-42}" \
  --save_result_path "${output_path}" \
  "${extra_args[@]}"
