#!/usr/bin/env bash
#SBATCH --job-name=ecm_act_s
#SBATCH --array=0-5
#SBATCH --partition=gpu,gpu-long
#SBATCH --gres=gpu:a100-40:1
#SBATCH --exclude=xgph3,xgpi0
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/05_train_act_s%a_%A.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/05_train_act_s%a_%A.err

set -euo pipefail

STAGE_ID="${SLURM_ARRAY_TASK_ID:-0}"
PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
PY_BIN="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$DATA_DIR/torch_hub"
mkdir -p "$TORCH_HOME"

echo "=== Training Multi-Camera ACT Baseline | Stage $STAGE_ID on $(hostname) ==="
nvidia-smi

"$PY_BIN" -m ecm_pipeline.train_act \
  --data-root "$DATA_DIR" \
  --ckpt-root "$DATA_DIR/checkpoints/baseline_act" \
  --stages "$STAGE_ID" \
  --chunk-size 50 \
  --sample-stride 3 \
  --batch-size 32 \
  --epochs 35 \
  --lr 1e-4 \
  --kl-weight 10.0 \
  --d-model 256 \
  --num-workers 6 \
  --resume
