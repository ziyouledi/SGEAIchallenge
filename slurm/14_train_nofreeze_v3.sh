#!/usr/bin/env bash
#SBATCH --job-name=ecm_v3_nf
#SBATCH --exclude=xgph3,xgpi0,xgpj0
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/14_v3_nf_s%a_%A.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/14_v3_nf_s%a_%A.err

set -euo pipefail

STAGE_ID="${SLURM_ARRAY_TASK_ID:-${1:-0}}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
STRIDE="${STRIDE:-2}"
EPOCHS="${EPOCHS:-35}"
BATCH_SIZE="${BATCH_SIZE:-48}"
BACKBONE="${BACKBONE:-resnet18}"
DROPOUT="${DROPOUT:-0.10}"

PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
PY_BIN="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$DATA_DIR/torch_hub"

echo "=== No-Freeze ACT v3 (33-dim pure proprio, NO prev_action) | v2 Stage $STAGE_ID on $(hostname) ==="
nvidia-smi

"$PY_BIN" -m ecm_pipeline.train_act \
  --data-root "$DATA_DIR" \
  --sliced-subdir sliced_full \
  --scheme v2 \
  --backbone "$BACKBONE" \
  --ckpt-root "$DATA_DIR/checkpoints/act_v3_nofreeze" \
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
