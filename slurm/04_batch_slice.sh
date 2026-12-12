#!/usr/bin/env bash
#SBATCH --job-name=ecm_slice_data
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nv:1
#SBATCH --constraint=titanrtx|t4
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/04_batch_slice_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/04_batch_slice_%j.err

set -euo pipefail

PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
PY_BIN="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_TELEMETRY=1

echo "=== 1. Verify Sample HDF5 13-Point Slicing ==="
"$PY_BIN" -m ecm_pipeline.slicer \
  --verify-h5 "$DATA_DIR/probe/extracted_b2/ChamberServiceTask_1792554403175855/galbot_success.hdf5"

echo "=== 2. Batch Ground-Truth Slice + Segmenter + Multi-Camera Batch1 Slicing ==="
"$PY_BIN" -m ecm_pipeline.run_batch_slice \
  --data-root "$DATA_DIR" \
  --num-gt-episodes 40 \
  --batches batch1 \
  --max-per-batch 80 \
  --workers 6
