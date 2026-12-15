# LightX2V-benchmark

Baseline benchmark scripts and configurations for LightX2V.

## Directory Structure

```text
LightX2V-benchmark/
├── env.sh          # Environment paths (LIGHTX2V_PATH, MODELS_DIR, CONFIGS_DIR, RESULT_PATH)
├── configs/        # Inference JSON configs organized by model
├── scripts/        # 1-card and 8-card benchmark scripts organized by model
└── results/        # Default output directory (auto-created on run)
```

## Usage

### 1. Configure `env.sh`

Before running any model, edit `env.sh` to match your local environment:

```bash
export LIGHTX2V_PATH=/path/to/LightX2V
export MODELS_DIR=/path/to/models
```

`CONFIGS_DIR` and `RESULT_PATH` are automatically derived from the directory containing `env.sh`.

> **Note:** Some LoRA configs under `configs/minimax_h3/` and `configs/qwen_image_21/` reference paths under `/data/models`. Update those JSON files if your models are stored elsewhere.

### 2. Source `env.sh`

```bash
source env.sh
```

### 3. Run Benchmark Scripts

Run any script directly from `scripts/`:

```bash
# Example: 1-card run
bash scripts/hunyuan_image3/run_hunyuan_image3_distil_t2i.sh

# Example: 8-card run
bash scripts/hunyuan_image3/run_hunyuan_image3_distil_t2i_8cards.sh
```

Most scripts also support optional environment variable overrides (e.g., `HEIGHT`, `WIDTH`, `PROMPT`, `SEED`, `OUTPUT_PATH`, `ZE_AFFINITY_MASK`):

```bash
HEIGHT=480 WIDTH=864 bash scripts/minimax_h3/run_minimax_h3_t2av_10step.sh
```

## Included Models

| Model | Directory | Scripts (1-card / 8-card) |
| --- | --- | --- |
| HunyuanImage 3.0 Distil | `scripts/hunyuan_image3/` | `run_hunyuan_image3_distil_t2i*.sh` |
| MiniMax-H3 | `scripts/minimax_h3/` | `run_minimax_h3_fl2av_turbo_sla_4step*.sh`, `run_minimax_h3_t2av_10step*.sh`, `run_minimax_h3_t2av_20step*.sh`, `run_minimax_h3_t2av_50step*.sh`, `run_minimax_h3_t2av_dmd_lora_4step*.sh`, `run_minimax_h3_t2av_small*.sh` |
| Qwen-Image-2.1 | `scripts/qwen_image_21/` | `run_qwen_image_21_dmd_4step*.sh` |
| Wan 2.2 | `scripts/wan22/` | `run_wan22_i2v_lightning*.sh`, `run_wan22_t2v_a14b*.sh`, `run_wan22_ti2v_t2v*.sh` |
