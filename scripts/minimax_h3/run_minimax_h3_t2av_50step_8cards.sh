#!/usr/bin/env bash
set -euo pipefail

# Default: MiniMax-H3 Base T2AV 50-step (DCG-1), 864x480, 124f @ 24fps (5.17s), 50 steps, SP4 + TP2 (8 cards).
# Prompt & seed aligned with LightX2V-XPU/scripts/minimax_h3/xpu/request.t2va.json (seed=1101).
#
# Testable combinations (all 50 steps @ 24fps; JSON default: 864x480, 124f):
#   1. 6-Case Server Sweep (864x480 & 1248x768 x 124f / 243f / 362f, 5s / 10s / 15s):
#        bash run_minimax_h3_t2av_50step_8cards.sh                                              # 864x480, 124f (default)
#        HEIGHT=480 WIDTH=864 NUM_FRAMES=243 bash run_minimax_h3_t2av_50step_8cards.sh
#        HEIGHT=480 WIDTH=864 NUM_FRAMES=362 bash run_minimax_h3_t2av_50step_8cards.sh
#        HEIGHT=768 WIDTH=1248 NUM_FRAMES=124 bash run_minimax_h3_t2av_50step_8cards.sh
#        HEIGHT=768 WIDTH=1248 NUM_FRAMES=243 bash run_minimax_h3_t2av_50step_8cards.sh
#        HEIGHT=768 WIDTH=1248 NUM_FRAMES=362 bash run_minimax_h3_t2av_50step_8cards.sh
#   2. Offline 720p Sweep (1280x736 x 124f / 243f / 362f):
#        HEIGHT=736 WIDTH=1280 NUM_FRAMES=124 bash run_minimax_h3_t2av_50step_8cards.sh
#        HEIGHT=736 WIDTH=1280 NUM_FRAMES=243 bash run_minimax_h3_t2av_50step_8cards.sh
#        HEIGHT=736 WIDTH=1280 NUM_FRAMES=362 bash run_minimax_h3_t2av_50step_8cards.sh
# Optional: set OUTPUT_PATH=... to avoid overwriting the default output mp4.
#
# AdaLN cache: before first run, generate cache once on single card:
  # PLATFORM=intel_xpu ZE_AFFINITY_MASK=0 PYTHONPATH=${LIGHTX2V_PATH} \
  # python "${LIGHTX2V_PATH}/tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py" \
  #   --model_cls minimax_h3 --model-variant fl2av \
  #   --model_path "${MODELS_DIR}/MiniMax-H3" --config_json "${CONFIGS_DIR}/minimax_h3/minimax_h3_t2av_50step_8cards.json"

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

read -r -d '' default_prompt <<'EOF' || true
integrated_multimodal_description: In a beautifully rendered, mystical forest cloaked in snow and twilight, a scene from the video game *Ori and the Will of the Wisps* unfolds. The environment is bathed in a cool, ethereal glow, with a color palette dominated by deep blues, rich purples, and the crisp white of snow. In the center-left of the frame, the protagonist, Ori, a diminutive, bipedal spirit guardian, stands on a snow-dusted log that stretches across a small chasm. Ori is a being of brilliant white light, with a slender body, long, graceful, rabbit-like ears, and large, dark eyes. To the right, occupying a significant portion of the frame, rests a massive, bear-like creature, its thick brown fur and stylized blue-and-white feathered mane partially covered in heavy clumps of snow. The scene begins with the camera exhibiting a slight shake. Ori is initially still, and the creature is fast asleep, its deep, rumbling breath audible. The camera then commences a slow truck to the right with a small amplitude, following as Ori begins to walk cautiously along the log. Each step produces a soft, crunching sound on the snow. As Ori advances, the massive creature stirs. Its colossal head shifts, and it slowly cracks open an eye, its gaze fixing upon the small, luminous being. The air is filled with gently falling snowflakes, some of which are larger and glow with an inner light, adding to the magical ambiance. One such glowing snowflake drifts down and lands softly on the creature's nose before dissipating. The camera's movement, punctuated by another slight shake, continues its slow truck to the right, mirroring Ori's stealthy approach and keeping both characters in a tense composition. As Ori nears the end of the log, closer to the now-watchful beast, the creature lets out a soft but powerful snort. The clip concludes with the sounds of a distinct grunt and a soft thud, suggesting a small jump and landing, as Ori remains poised before the immense, silently observing creature.
overall_soundscape: The soundscape is quiet and atmospheric, dominated by the soft, crunching sound of footsteps on snow. This is layered with the deep, low, rumbling breathing of a large creature. The clip concludes with a short, distinct grunt and a soft thud, suggesting a jump and landing.
non_diegetic_music: N/A
EOF
default_prompt=${default_prompt%$'\n'}

lightx2v_path=${LIGHTX2V_PATH}
model_path=${MODELS_DIR}/MiniMax-H3
config_json=${CONFIGS_DIR}/minimax_h3/minimax_h3_t2av_50step_8cards.json
output_path=${OUTPUT_PATH:-${RESULT_PATH}/minimax_h3/output_minimax_h3_t2av_50step_8cards.mp4}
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
  --prompt "${PROMPT:-${default_prompt}}" \
  --seed "${SEED:-1101}" \
  --save_result_path "${output_path}" \
  "${extra_args[@]}"
