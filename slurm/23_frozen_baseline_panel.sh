#!/usr/bin/env bash
# Run on the login node: submit snapshot preparation and four dependent T4 jobs.
set -euo pipefail
PROJECT=/home/x/xiaox/projects/ecm2027_sim_track
DATA=/home/x/xiaox/data/ecm2027_sim_track
SNAP="$DATA/checkpoints/baseline_8pt_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$SNAP"
export PANEL_SNAPSHOT="$SNAP"
cd "$PROJECT"
PREP=$(sbatch --parsable -p gpu --gres=gpu:nv:1 --constraint=t4 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=2 --mem=8G --time=00:15:00 --job-name=ecm_freeze --output="$DATA/logs/23_freeze_%j.out" --error="$DATA/logs/23_freeze_%j.err" --wrap='/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python -m ecm_pipeline.freeze_baseline_panel')
echo "SNAPSHOT=$SNAP PREP=$PREP"
for seed in 42 43 44 45; do
  job=$(sbatch --parsable --dependency="afterok:$PREP" -p gpu --gres=gpu:nv:1 --constraint=t4 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=12 --mem=64G --time=01:30:00 --job-name="ecm_seed_$seed" --output="$DATA/logs/23_panel_%j.out" --error="$DATA/logs/23_panel_%j.err" --export="ALL,EVAL_SEED=$seed,SCHEME=v2,CKPT_NAME=latest.pt,STAGE_CLF=$SNAP/classifier.pt,QUERY_FREQ=5,NO_TE_FLAG=--no-temporal-ensemble,TE_DECAY=0.04,HANDOFF_RELEASE_STEPS=55" --wrap="bash '$SNAP/eval.sh' '$SNAP/weights' 1 1 45 $((50200 + seed))")
  echo "seed=$seed job=$job" | tee -a "$SNAP/jobs.txt"
done
