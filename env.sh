# Edit these paths according to your environment
export LIGHTX2V_PATH=/home/sdp/fengqing/LightX2V
export MODELS_DIR=/data/models

# Get the path of this benchmark directory
_ENV_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)"

export CONFIGS_DIR="${_ENV_DIR}/configs"
export RESULT_PATH="${_ENV_DIR}/results"
