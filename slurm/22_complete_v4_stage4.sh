#!/usr/bin/env bash
#SBATCH --job-name=ecm_v4_s4_finish
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40:1
#SBATCH --exclude=xgph3,xgpi0,xgpj0
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/22_v4_s4_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/22_v4_s4_%j.err
set -euo pipefail
PROJECT=/home/x/xiaox/projects/ecm2027_sim_track
DATA=/home/x/xiaox/data/ecm2027_sim_track
STAGE=stage_4_v2_s4_install_new_part
SOURCE="$DATA/checkpoints/act_v4_r34_bce/$STAGE"
ROOT="$DATA/checkpoints/act_v4_r34_bce_s4_completion"
mkdir -p "$ROOT/$STAGE"
# Independent copies: upstream latest.pt has hard links to other snapshots.
if [[ ! -f "$ROOT/$STAGE/latest.pt" ]]; then
  cp "$SOURCE/best.pt" "$SOURCE/metrics.json" "$ROOT/$STAGE/"
  cp "$SOURCE/latest.pt" "$ROOT/$STAGE/latest.pt"
fi
cd "$PROJECT"
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$DATA/torch_hub"
/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python -m ecm_pipeline.train_act \
  --data-root "$DATA" --sliced-subdir sliced_full --scheme v2 --backbone resnet34 \
  --ckpt-root "$ROOT" --lr 5e-5 --kl-weight 10.0 --proprio-dropout 0.15 \
  --gripper-bce-weight 0.35 --eef-aux-weight 0.15 --spatial-aug --d-model 256 \
  --num-workers 6 --resume --stages 4 --chunk-size 50 --sample-stride 1 \
  --post-pad-frames 20 --batch-size 48 --epochs 16
