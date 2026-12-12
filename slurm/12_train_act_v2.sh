#!/usr/bin/env bash
#SBATCH --job-name=ecm_v2_act
#SBATCH --exclude=xgph3,xgpi0,xgpj0
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/12_v2_act_s%a_%A.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/12_v2_act_s%a_%A.err

set -euo pipefail

STAGE_ID="${SLURM_ARRAY_TASK_ID:-${1:-0}}"
CHUNK_SIZE="${CHUNK_SIZE:-65}"
STRIDE="${STRIDE:-2}"
EPOCHS="${EPOCHS:-35}"
BATCH_SIZE="${BATCH_SIZE:-48}"
BACKBONE="${BACKBONE:-resnet34}"
DROPOUT="${DROPOUT:-0.12}"

PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
PY_BIN="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$DATA_DIR/torch_hub"
mkdir -p "$TORCH_HOME"

echo "=== Structural ACT v2 | Stage $STAGE_ID | backbone=$BACKBONE chunk=$CHUNK_SIZE stride=$STRIDE bs=$BATCH_SIZE on $(hostname) ==="
nvidia-smi

"$PY_BIN" -m ecm_pipeline.train_act \
  --data-root "$DATA_DIR" \
  --sliced-subdir sliced_full \
  --scheme v2 \
  --backbone "$BACKBONE" \
  --ckpt-root "$DATA_DIR/checkpoints/act_full673_v2" \
  --stages "$STAGE_ID" \
  --chunk-size "$CHUNK_SIZE" \
  --sample-stride "$STRIDE" \
  --batch-size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --lr 1e-4 \
  --kl-weight 10.0 \
  --proprio-dropout "$DROPOUT" \
  --d-model 256 \
  --num-workers 6 \
  --resume
