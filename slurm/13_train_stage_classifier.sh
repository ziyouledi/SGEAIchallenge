#!/usr/bin/env bash
#SBATCH --job-name=ecm_stg_clf
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:a100-40:1
#SBATCH --exclude=xgph3,xgpi0,xgpj0
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/13_stage_clf_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/13_stage_clf_%j.err

set -euo pipefail

PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
PY_BIN="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$DATA_DIR/torch_hub"

echo "=== Training Standalone 3-Camera Visual Stage Classifiers (v1 & v2) on $(hostname) ==="
nvidia-smi

echo "--- 1. Training v1 Visual Stage Classifier ---"
"$PY_BIN" -m ecm_pipeline.stage_classifier \
  --data-root "$DATA_DIR" \
  --sliced-subdir sliced_full \
  --scheme v1 \
  --out-dir "$DATA_DIR/checkpoints/stage_classifier_v1" \
  --sample-stride 12 \
  --batch-size 64 \
  --epochs 18 \
  --num-workers 6

echo "--- 2. Training v2 Visual Stage Classifier ---"
"$PY_BIN" -m ecm_pipeline.stage_classifier \
  --data-root "$DATA_DIR" \
  --sliced-subdir sliced_full \
  --scheme v2 \
  --out-dir "$DATA_DIR/checkpoints/stage_classifier_v2" \
  --sample-stride 12 \
  --batch-size 64 \
  --epochs 20 \
  --num-workers 6
