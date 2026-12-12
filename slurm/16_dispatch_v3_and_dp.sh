#!/usr/bin/env bash
# One-shot dispatcher on soc-cluster:
# 1. Warm-seeds v3 Stage 5 (if not yet saved) and creates hybrid_dp0_actv3/ (DP Stage 0 + ACT v3 Stage 1..5)
# 2. Launches Eval A (pure act_v3_nofreeze) & Eval B (hybrid_dp0_actv3) on 2x T4 gpu-long
# 3. Launches Diffusion Policy Stage 1, 2, 3 and ACT v3 Stage 5 across freed high-end GPUs
set -euo pipefail

SDIR="/home/x/xiaox/projects/ecm2027_sim_track/slurm"
CKPT="/home/x/xiaox/data/ecm2027_sim_track/checkpoints"
CLF_V2="$CKPT/stage_classifier_v2/best.pt"

# Ensure v3 Stage 5 exists for immediate full-loop evaluation (warm seed from v1 if v3 S5 not yet trained)
mkdir -p "$CKPT/act_v3_nofreeze/stage_5_v2_s5_close_lid"
if [[ ! -f "$CKPT/act_v3_nofreeze/stage_5_v2_s5_close_lid/best.pt" && -f "$CKPT/act_full673_v1/stage_5_stage_5_close_lid/best.pt" ]]; then
  cp "$CKPT/act_full673_v1/stage_5_stage_5_close_lid/best.pt" "$CKPT/act_v3_nofreeze/stage_5_v2_s5_close_lid/best.pt"
fi

# Assemble hybrid_dp0_actv3 checkpoint directory (DP Stage 0 + No-Freeze ACT v3 Stage 1..5)
HYB="$CKPT/hybrid_dp0_actv3"
mkdir -p "$HYB"
ln -sfn "$CKPT/dp_v3_nofreeze/stage_0_v2_s0_open_lid" "$HYB/stage_0_v2_s0_open_lid"
ln -sfn "$CKPT/act_v3_nofreeze/stage_1_v2_s1_extract_and_pack" "$HYB/stage_1_v2_s1_extract_and_pack"
ln -sfn "$CKPT/act_v3_nofreeze/stage_2_v2_s2_pickup_sponge" "$HYB/stage_2_v2_s2_pickup_sponge"
ln -sfn "$CKPT/act_v3_nofreeze/stage_3_v2_s3_wipe_five_faces" "$HYB/stage_3_v2_s3_wipe_five_faces"
ln -sfn "$CKPT/act_v3_nofreeze/stage_4_v2_s4_install_new_part" "$HYB/stage_4_v2_s4_install_new_part"
ln -sfn "$CKPT/act_v3_nofreeze/stage_5_v2_s5_close_lid" "$HYB/stage_5_v2_s5_close_lid"

# Eval A (T4 #1): Pure No-Freeze ACT v3 + stage_classifier_v2 (8 episodes)
EVAL_A=$(sbatch --parsable --export=ALL,SCHEME=v2,CKPT_NAME=latest.pt,STAGE_CLF="$CLF_V2",QUERY_FREQ=15,NO_TE_FLAG=--no-temporal-ensemble \
  "$SDIR/10_fast_eval_v1.sh" "$CKPT/act_v3_nofreeze" 8 2 22 50063)

# Eval B (T4 #2): Hybrid Diffusion Policy Stage 0 + No-Freeze ACT v3 Stage 1..5 + stage_classifier_v2 (8 episodes)
EVAL_B=$(sbatch --parsable --export=ALL,SCHEME=v2,CKPT_NAME=best.pt,STAGE_CLF="$CLF_V2",QUERY_FREQ=16,NO_TE_FLAG=--no-temporal-ensemble \
  "$SDIR/10_fast_eval_v1.sh" "$HYB" 8 2 22 50064)

# GPU Training: Diffusion Policy Stage 1 (a100-80), Stage 2 (h100-47), Stage 3 (h100-47 + chain), ACT v3 Stage 5 (a100-40)
DP_S1=$(sbatch --parsable -p gpu-long --time=12:00:00 --gres=gpu:a100-80:1 --array=1 --export=ALL,EPOCHS=40,BATCH_SIZE=48,STRIDE=2 "$SDIR/15_train_dp.sh")
DP_S2A=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --array=2 --export=ALL,EPOCHS=40,BATCH_SIZE=48,STRIDE=2 "$SDIR/15_train_dp.sh")
DP_S2B=$(sbatch --parsable --dependency=afterany:$DP_S2A -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --array=2 --export=ALL,EPOCHS=40,BATCH_SIZE=48,STRIDE=2 "$SDIR/15_train_dp.sh")
DP_S3A=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --array=3 --export=ALL,EPOCHS=25,BATCH_SIZE=64,STRIDE=4 "$SDIR/15_train_dp.sh")
DP_S3B=$(sbatch --parsable --dependency=afterany:$DP_S3A -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --array=3 --export=ALL,EPOCHS=25,BATCH_SIZE=64,STRIDE=4 "$SDIR/15_train_dp.sh")
NF_S5=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:a100-40:1 --array=5 --export=ALL,CHUNK_SIZE=50,STRIDE=2,EPOCHS=35,BATCH_SIZE=48,BACKBONE=resnet18,DROPOUT=0.10 "$SDIR/14_train_nofreeze_v3.sh")

echo "EVAL_A(act_v3)=$EVAL_A | EVAL_B(dp0+act_v3)=$EVAL_B | DP_S1=$DP_S1 | DP_S2=$DP_S2A->$DP_S2B | DP_S3=$DP_S3A->$DP_S3B | NF_S5=$NF_S5"
squeue -u "$USER" -o "%.12i %.10P %.12j %.4t %.10M %.16b %.22R"
