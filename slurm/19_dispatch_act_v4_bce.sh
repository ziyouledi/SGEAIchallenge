#!/usr/bin/env bash
# Dispatch 6-stage ACT v4 (act_v4_r34_bce) warm-started from act_v3_r34 across 6 heterogeneous GPUs:
# - Whole-vector proprio dropout (p=0.15, preserving exact 7-DoF arm kinematics)
# - Auxiliary 6D Cartesian EEF readout supervision (--eef-aux-weight 0.15)
# - Explicit binary gripper BCE loss (--gripper-bce-weight 0.35)
# - Multi-camera +-5% spatial translation/crop augmentation (--spatial-aug)
# - Expanded Stage 2 window (--pre-pad-frames 50 --post-pad-frames 15) covering box->sponge alignment
set -euo pipefail

PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
CKPT="$DATA_DIR/checkpoints"
PY_BIN="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

COMMON="PYTHONPATH=$PROJECT_ROOT TORCH_HOME=$DATA_DIR/torch_hub $PY_BIN -m ecm_pipeline.train_act --data-root $DATA_DIR --sliced-subdir sliced_full --scheme v2 --backbone resnet34 --ckpt-root $CKPT/act_v4_r34_bce --init-ckpt-root $CKPT/act_v3_r34 --lr 5e-5 --kl-weight 10.0 --proprio-dropout 0.15 --gripper-bce-weight 0.35 --eef-aux-weight 0.15 --spatial-aug --d-model 256 --num-workers 6 --resume"

# 1. Stage 0 (v2_s0_open_lid): chunk=60, stride=1, post_pad=15 on h100-47 #1 (3h x 2)
S0_CMD="$COMMON --stages 0 --chunk-size 60 --sample-stride 1 --post-pad-frames 15 --batch-size 48 --epochs 18"
V4_S0A=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_v4_s0 \
  --output=$DATA_DIR/logs/19_v4_s0_%j.out --error=$DATA_DIR/logs/19_v4_s0_%j.err --wrap="$S0_CMD")
V4_S0B=$(sbatch --parsable --dependency=afterany:$V4_S0A -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_v4_s0 \
  --output=$DATA_DIR/logs/19_v4_s0_%j.out --error=$DATA_DIR/logs/19_v4_s0_%j.err --wrap="$S0_CMD")

# 2. Stage 1 (v2_s1_extract_and_pack): chunk=50, stride=1, post_pad=20 (reinforces box gripper release!) on h100-47 #2 (3h x 2)
S1_CMD="$COMMON --stages 1 --chunk-size 50 --sample-stride 1 --post-pad-frames 20 --batch-size 48 --epochs 18"
V4_S1A=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_v4_s1 \
  --output=$DATA_DIR/logs/19_v4_s1_%j.out --error=$DATA_DIR/logs/19_v4_s1_%j.err --wrap="$S1_CMD")
V4_S1B=$(sbatch --parsable --dependency=afterany:$V4_S1A -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_v4_s1 \
  --output=$DATA_DIR/logs/19_v4_s1_%j.out --error=$DATA_DIR/logs/19_v4_s1_%j.err --wrap="$S1_CMD")

# 3. Stage 2 (v2_s2_pickup_sponge, 4a 360-deg sponge): pre_pad=50 + post_pad=15 + stride=1 on a100-80 (gpu-long 8h)
S2_CMD="$COMMON --stages 2 --chunk-size 50 --sample-stride 1 --pre-pad-frames 50 --post-pad-frames 15 --batch-size 48 --epochs 25"
V4_S2=$(sbatch --parsable -p gpu-long --time=08:00:00 --gres=gpu:a100-80:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_v4_s2 \
  --output=$DATA_DIR/logs/19_v4_s2_%j.out --error=$DATA_DIR/logs/19_v4_s2_%j.err --wrap="$S2_CMD")

# 4. Stage 3 (v2_s3_wipe_five_faces, 4b 5pts): chunk=75, stride=3, pre_pad=15, post_pad=20 on h100-96 (gpu-long 14h)
S3_CMD="$COMMON --stages 3 --chunk-size 75 --sample-stride 3 --pre-pad-frames 15 --post-pad-frames 20 --batch-size 64 --epochs 16"
V4_S3A=$(sbatch --parsable -p gpu-long --time=14:00:00 --gres=gpu:h100-96:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=64G --job-name=ecm_v4_s3 \
  --output=$DATA_DIR/logs/19_v4_s3_%j.out --error=$DATA_DIR/logs/19_v4_s3_%j.err --wrap="$S3_CMD")

# 5. Stage 4 (v2_s4_install_new_part): chunk=50, stride=1, post_pad=20 on a100-40 #1 (3h x 2)
S4_CMD="$COMMON --stages 4 --chunk-size 50 --sample-stride 1 --post-pad-frames 20 --batch-size 48 --epochs 16"
V4_S4A=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:a100-40:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_v4_s4 \
  --output=$DATA_DIR/logs/19_v4_s4_%j.out --error=$DATA_DIR/logs/19_v4_s4_%j.err --wrap="$S4_CMD")
V4_S4B=$(sbatch --parsable --dependency=afterany:$V4_S4A -p gpu --time=03:00:00 --gres=gpu:a100-40:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_v4_s4 \
  --output=$DATA_DIR/logs/19_v4_s4_%j.out --error=$DATA_DIR/logs/19_v4_s4_%j.err --wrap="$S4_CMD")

# 6. Stage 5 (v2_s5_close_lid): chunk=50, stride=1 on a100-40 #2 (3h x 2)
S5_CMD="$COMMON --stages 5 --chunk-size 50 --sample-stride 1 --batch-size 48 --epochs 16"
V4_S5A=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:a100-40:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_v4_s5 \
  --output=$DATA_DIR/logs/19_v4_s5_%j.out --error=$DATA_DIR/logs/19_v4_s5_%j.err --wrap="$S5_CMD")
V4_S5B=$(sbatch --parsable --dependency=afterany:$V4_S5A -p gpu --time=03:00:00 --gres=gpu:a100-40:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_v4_s5 \
  --output=$DATA_DIR/logs/19_v4_s5_%j.out --error=$DATA_DIR/logs/19_v4_s5_%j.err --wrap="$S5_CMD")

echo "V4_S0=$V4_S0A->$V4_S0B | V4_S1=$V4_S1A->$V4_S1B | V4_S2=$V4_S2 | V4_S3=$V4_S3A | V4_S4=$V4_S4A->$V4_S4B | V4_S5=$V4_S5A->$V4_S5B"
squeue -u "$USER" -o "%.12i %.10P %.14j %.4t %.10M %.18b %.22R"
