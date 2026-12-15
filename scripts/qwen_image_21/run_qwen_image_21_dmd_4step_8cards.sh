#!/usr/bin/env bash
set -euo pipefail

# Default: Qwen-Image-2.1 + Lightning LoRA (DMD 4-step), T2I, 1024x1024, SP4 + TP2 (8 cards).
# Note: lora_configs[0].path in qwen_image_21_dmd_4step_8cards.json points to
#       /data/models/Qwen-Image-2.1-Lightning/pytorch_lora_weights.safetensors.
# Optional overrides:
#   HEIGHT=1024 WIDTH=1024 bash run_qwen_image_21_dmd_4step_8cards.sh

extra_args=()
if [[ -n "${HEIGHT:-}" || -n "${WIDTH:-}" ]]; then
  if [[ -z "${HEIGHT:-}" || -z "${WIDTH:-}" ]]; then
    echo "Error: HEIGHT and WIDTH must be set together." >&2
    exit 1
  fi
  extra_args+=(--size "${HEIGHT}" "${WIDTH}")
fi

lightx2v_path=${LIGHTX2V_PATH}
model_path=${MODELS_DIR}/Qwen-Image-2.1
config_json=${CONFIGS_DIR}/qwen_image_21/qwen_image_21_dmd_4step_8cards.json
output_path=${OUTPUT_PATH:-${RESULT_PATH}/qwen_image_21/output_qwen_image_21_t2i_dmd_4step_8cards.png}
mkdir -p "$(dirname -- "${output_path}")"

export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0,1,2,3,4,5,6,7}
export PLATFORM=${PLATFORM:-intel_xpu}
export PYTHONFAULTHANDLER=${PYTHONFAULTHANDLER:-1}
export PYTHONPATH=${PYTHONPATH:-}

source "${lightx2v_path}/scripts/base/base.sh"

# workaround for oneccl
export PYTORCH_ALLOC_CONF=""
export PYTORCH_CUDA_ALLOC_CONF=""
export PYTORCH_XPU_ALLOC_CONF=""

default_prompt='A coffee shop entrance with a chalkboard reading "Qwen Coffee, $2 per cup" and a neon sign displaying "通义千问".'

torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls qwen_image_21 \
  --task t2i \
  --model_path "${model_path}" \
  --config_json "${config_json}" \
  --prompt "${PROMPT:-${default_prompt}}" \
  --seed "${SEED:-42}" \
  --save_result_path "${output_path}" \
  "${extra_args[@]}"
