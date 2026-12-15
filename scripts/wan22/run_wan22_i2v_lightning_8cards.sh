#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
image_path=${SCRIPT_DIR}/i2v_input.JPG

lightx2v_path=${LIGHTX2V_PATH}
model_path=${MODELS_DIR}/Wan2.2-I2V-A14B-Lightning
config_json=${CONFIGS_DIR}/wan22/wan22_i2v_lightning_8cards.json
output_path=${RESULT_PATH}/wan22/output_wan22_i2v_lightning_8cards.mp4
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
  --task i2v \
  --model_path "${model_path}" \
  --config_json "${config_json}" \
  --image_path "${image_path}" \
  --prompt "${PROMPT:-A white cat wearing sunglasses sits on a surfboard at the beach. Gentle ocean waves, natural lighting, smooth camera movement.}" \
  --seed "${SEED:-42}" \
  --save_result_path "${output_path}"