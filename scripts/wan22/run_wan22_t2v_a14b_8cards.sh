#!/usr/bin/env bash
set -euo pipefail

# Testable combinations (all 40 steps @ 16fps; JSON default: 1280x720, 81f):
#   1. Default / CI / Case 2 (1280x720, 81f, 5s):
#        bash run_wan22_t2v_a14b_8cards.sh
#   2. 6-Shape Sweep (832x480 & 1280x720 x 81f / 161f / 241f, 5s / 10s / 15s):
#        HEIGHT=480 WIDTH=832 NUM_FRAMES=81 bash run_wan22_t2v_a14b_8cards.sh
#        HEIGHT=480 WIDTH=832 NUM_FRAMES=161 bash run_wan22_t2v_a14b_8cards.sh
#        HEIGHT=480 WIDTH=832 NUM_FRAMES=241 bash run_wan22_t2v_a14b_8cards.sh
#        HEIGHT=720 WIDTH=1280 NUM_FRAMES=81 bash run_wan22_t2v_a14b_8cards.sh   # same as default
#        HEIGHT=720 WIDTH=1280 NUM_FRAMES=161 bash run_wan22_t2v_a14b_8cards.sh
#        HEIGHT=720 WIDTH=1280 NUM_FRAMES=241 bash run_wan22_t2v_a14b_8cards.sh
#   3. Multi-card High-Res Case 3 (1920x1088, 81f, 5s):
#        HEIGHT=1088 WIDTH=1920 NUM_FRAMES=81 bash run_wan22_t2v_a14b_8cards.sh
# Optional: set OUTPUT_PATH=... to avoid overwriting the default output mp4.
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
model_path=${MODELS_DIR}/Wan2.2-T2V-A14B
config_json=${CONFIGS_DIR}/wan22/wan22_t2v_a14b_8cards.json
output_path=${OUTPUT_PATH:-${RESULT_PATH}/wan22/output_wan22_t2v_a14b_8cards.mp4}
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
  --model_cls wan2.2_moe \
  --task t2v \
  --model_path "${model_path}" \
  --config_json "${config_json}" \
  --prompt "${PROMPT:-Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.}" \
  --negative_prompt "${NEGATIVE_PROMPT:-色调艳丽，过曝，静态，细节模糊不清，字幕，低质量，JPEG压缩残留，畸形，多余的手指，杂乱的背景}" \
  --seed "${SEED:-42}" \
  --save_result_path "${output_path}" \
  "${extra_args[@]}"
