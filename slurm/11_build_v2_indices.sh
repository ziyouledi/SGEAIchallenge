#!/usr/bin/env bash
#SBATCH --job-name=ecm_v2_idx
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/11_v2_idx_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/11_v2_idx_%j.err

set -euo pipefail

PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
PY_BIN="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

"$PY_BIN" -m ecm_pipeline.build_v2_indices --sliced-dir "$DATA_DIR/sliced_full"

# Seed v2 stages 4 & 5 directory with symlinks/copies from v1 best checkpoints so v2 has all 6 stages ready immediately
V1_DIR="$DATA_DIR/checkpoints/act_full673_v1"
V2_DIR="$DATA_DIR/checkpoints/act_full673_v2"
mkdir -p "$V2_DIR/stage_4_v2_s4_install_new_part" "$V2_DIR/stage_5_v2_s5_close_lid"
if [[ -f "$V1_DIR/stage_4_stage_4_install_new_part/best.pt" && ! -f "$V2_DIR/stage_4_v2_s4_install_new_part/best.pt" ]]; then
  cp "$V1_DIR/stage_4_stage_4_install_new_part/best.pt" "$V2_DIR/stage_4_v2_s4_install_new_part/best.pt"
fi
if [[ -f "$V1_DIR/stage_5_stage_5_close_lid/best.pt" && ! -f "$V2_DIR/stage_5_v2_s5_close_lid/best.pt" ]]; then
  cp "$V1_DIR/stage_5_stage_5_close_lid/best.pt" "$V2_DIR/stage_5_v2_s5_close_lid/best.pt"
fi
echo "=== v2 Indices & Stage 4/5 Warm Seeds Ready ==="
