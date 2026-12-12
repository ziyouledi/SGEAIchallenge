#!/usr/bin/env bash
#SBATCH --job-name=ecm_full_slice
#SBATCH --partition=normal
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=02:55:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/08_full_slice_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/08_full_slice_%j.err

set -euo pipefail

PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
PY_BIN="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_TELEMETRY=1

echo "=== Full 673-Episode Cache (batch1+batch3+batch4) & 120-GT Slicing -> sliced_full/ on $(hostname) ==="
"$PY_BIN" -m ecm_pipeline.run_batch_slice \
  --data-root "$DATA_DIR" \
  --sliced-subdir sliced_full \
  --num-gt-episodes 120 \
  --batches batch1,batch3,batch4 \
  --max-per-batch 400 \
  --workers 8

du -sh "$DATA_DIR/lerobot" "$DATA_DIR/raw" "$DATA_DIR/sliced_full"
