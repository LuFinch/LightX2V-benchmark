#!/usr/bin/env bash
set -euo pipefail

# Default: HunyuanImage-3.0-Instruct-Distil T2I, 1024x1024, 8 steps, bot_task=recaption (in JSON).
# Optional overrides:
#   HEIGHT=1024 WIDTH=1024 bash run_hunyuan_image3_distil_t2i.sh
#   OUTPUT_PATH=... PROMPT="..." SEED=1234 bash run_hunyuan_image3_distil_t2i.sh
extra_args=()
if [[ -n "${HEIGHT:-}" || -n "${WIDTH:-}" ]]; then
  if [[ -z "${HEIGHT:-}" || -z "${WIDTH:-}" ]]; then
    echo "Error: HEIGHT and WIDTH must be set together." >&2
    exit 1
  fi
  extra_args+=(--size "${HEIGHT}" "${WIDTH}")
fi

lightx2v_path=${LIGHTX2V_PATH}
model_path=${MODELS_DIR}/HunyuanImage-3.0-Instruct-Distil
config_json=${CONFIGS_DIR}/hunyuan_image3/hunyuan_image3_distil_t2i.json
output_path=${OUTPUT_PATH:-${RESULT_PATH}/hunyuan_image3/output_hunyuan_image3_distil_t2i.png}
mkdir -p "$(dirname -- "${output_path}")"

export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
export PLATFORM=${PLATFORM:-intel_xpu}
export PYTHONFAULTHANDLER=${PYTHONFAULTHANDLER:-1}
export PYTHONPATH=${PYTHONPATH:-}

source "${lightx2v_path}/scripts/base/base.sh"

python -m lightx2v.infer \
  --model_cls hunyuan_image3 \
  --task t2i \
  --model_path "${model_path}" \
  --config_json "${config_json}" \
  --prompt "${PROMPT:-A cinematic portrait of an astronaut resting in a sunlit greenhouse, orchids in the foreground.}" \
  --seed "${SEED:-1234}" \
  --save_result_path "${output_path}" \
  "${extra_args[@]}"
