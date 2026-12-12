#!/usr/bin/env bash
# Launch Eval C (act_v3_nofreeze + TE q=5 + sharp gripper + Stage 1 settle patience, no false rollback)
# + 7-GPU ResNet-34 dense refinement across Stages 0..5 -> checkpoints/act_v3_r34/
set -euo pipefail

SDIR="/home/x/xiaox/projects/ecm2027_sim_track/slurm"
CKPT="/home/x/xiaox/data/ecm2027_sim_track/checkpoints"
CLF_V2="$CKPT/stage_classifier_v2/best.pt"

# GPU 1 (nv T4, gpu-long): Eval C (8 episodes)
EVAL_C=$(sbatch --parsable --export=ALL,SCHEME=v2,CKPT_NAME=latest.pt,STAGE_CLF="$CLF_V2",QUERY_FREQ=5,NO_TE_FLAG="" \
  "$SDIR/10_fast_eval_v1.sh" "$CKPT/act_v3_nofreeze" 8 2 22 50065)

# GPU 2 (h100-47 #1, 3h + chain): Stage 0 (open_lid) ResNet-34, dense stride=1, chunk=60
R34_S0A=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_r34_s0 \
  --output=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s0_%j.out --error=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s0_%j.err \
  --wrap="PYTHONPATH=/home/x/xiaox/projects/ecm2027_sim_track TORCH_HOME=/home/x/xiaox/data/ecm2027_sim_track/torch_hub /home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python -m ecm_pipeline.train_act --data-root /home/x/xiaox/data/ecm2027_sim_track --sliced-subdir sliced_full --scheme v2 --backbone resnet34 --ckpt-root $CKPT/act_v3_r34 --stages 0 --chunk-size 60 --sample-stride 1 --batch-size 48 --epochs 25 --lr 1e-4 --kl-weight 10.0 --proprio-dropout 0.12 --d-model 256 --num-workers 6 --resume")
R34_S0B=$(sbatch --parsable --dependency=afterany:$R34_S0A -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_r34_s0 \
  --output=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s0_%j.out --error=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s0_%j.err \
  --wrap="PYTHONPATH=/home/x/xiaox/projects/ecm2027_sim_track TORCH_HOME=/home/x/xiaox/data/ecm2027_sim_track/torch_hub /home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python -m ecm_pipeline.train_act --data-root /home/x/xiaox/data/ecm2027_sim_track --sliced-subdir sliced_full --scheme v2 --backbone resnet34 --ckpt-root $CKPT/act_v3_r34 --stages 0 --chunk-size 60 --sample-stride 1 --batch-size 48 --epochs 25 --lr 1e-4 --kl-weight 10.0 --proprio-dropout 0.12 --d-model 256 --num-workers 6 --resume")

# GPU 3 (h100-47 #2, 3h + chain): Stage 1 (extract_and_pack) ResNet-34, dense stride=1, chunk=50
R34_S1A=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_r34_s1 \
  --output=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s1_%j.out --error=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s1_%j.err \
  --wrap="PYTHONPATH=/home/x/xiaox/projects/ecm2027_sim_track TORCH_HOME=/home/x/xiaox/data/ecm2027_sim_track/torch_hub /home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python -m ecm_pipeline.train_act --data-root /home/x/xiaox/data/ecm2027_sim_track --sliced-subdir sliced_full --scheme v2 --backbone resnet34 --ckpt-root $CKPT/act_v3_r34 --stages 1 --chunk-size 50 --sample-stride 1 --batch-size 48 --epochs 25 --lr 1e-4 --kl-weight 10.0 --proprio-dropout 0.12 --d-model 256 --num-workers 6 --resume")
R34_S1B=$(sbatch --parsable --dependency=afterany:$R34_S1A -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_r34_s1 \
  --output=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s1_%j.out --error=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s1_%j.err \
  --wrap="PYTHONPATH=/home/x/xiaox/projects/ecm2027_sim_track TORCH_HOME=/home/x/xiaox/data/ecm2027_sim_track/torch_hub /home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python -m ecm_pipeline.train_act --data-root /home/x/xiaox/data/ecm2027_sim_track --sliced-subdir sliced_full --scheme v2 --backbone resnet34 --ckpt-root $CKPT/act_v3_r34 --stages 1 --chunk-size 50 --sample-stride 1 --batch-size 48 --epochs 25 --lr 1e-4 --kl-weight 10.0 --proprio-dropout 0.12 --d-model 256 --num-workers 6 --resume")

# GPU 4 (a100-80, gpu-long): Stage 2 (4a pickup_sponge) ResNet-34, dense stride=1, chunk=50
R34_S2=$(sbatch --parsable -p gpu-long --time=12:00:00 --gres=gpu:a100-80:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_r34_s2 \
  --output=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s2_%j.out --error=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s2_%j.err \
  --wrap="PYTHONPATH=/home/x/xiaox/projects/ecm2027_sim_track TORCH_HOME=/home/x/xiaox/data/ecm2027_sim_track/torch_hub /home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python -m ecm_pipeline.train_act --data-root /home/x/xiaox/data/ecm2027_sim_track --sliced-subdir sliced_full --scheme v2 --backbone resnet34 --ckpt-root $CKPT/act_v3_r34 --stages 2 --chunk-size 50 --sample-stride 1 --batch-size 48 --epochs 35 --lr 1e-4 --kl-weight 10.0 --proprio-dropout 0.12 --d-model 256 --num-workers 6 --resume")

# GPU 5 (h100-96, gpu-long): Stage 3 (4b wipe_five_faces) ResNet-34, stride=3, chunk=75
R34_S3=$(sbatch --parsable -p gpu-long --time=18:00:00 --gres=gpu:h100-96:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_r34_s3 \
  --output=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s3_%j.out --error=/home/x/xiaox/data/ecm2027_sim_track/logs/17_r34_s3_%j.err \
  --wrap="PYTHONPATH=/home/x/xiaox/projects/ecm2027_sim_track TORCH_HOME=/home/x/xiaox/data/ecm2027_sim_track/torch_hub /home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python -m ecm_pipeline.train_act --data-root /home/x/xiaox/data/ecm2027_sim_track --sliced-subdir sliced_full --scheme v2 --backbone resnet34 --ckpt-root $CKPT/act_v3_r34 --stages 3 --chunk-size 75 --sample-stride 3 --batch-size 64 --epochs 25 --lr 1e-4 --kl-weight 10.0 --proprio-dropout 0.12 --d-model 256 --num-workers 6 --resume")

# GPU 6 (a100-40 #1, 3h + chain): Stage 4 (install_new_part) ResNet-18 finish to 35 epochs
NF_S4=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:a100-40:1 --array=4 --export=ALL,CHUNK_SIZE=50,STRIDE=2,EPOCHS=35,BATCH_SIZE=48,BACKBONE=resnet18,DROPOUT=0.10 "$SDIR/14_train_nofreeze_v3.sh")

# GPU 7 (a100-40 #2, 3h): Stage 5 (close_lid) ResNet-18 finish to 35 epochs
NF_S5=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:a100-40:1 --array=5 --export=ALL,CHUNK_SIZE=50,STRIDE=2,EPOCHS=35,BATCH_SIZE=48,BACKBONE=resnet18,DROPOUT=0.10 "$SDIR/14_train_nofreeze_v3.sh")

echo "EVAL_C=$EVAL_C | R34_S0=$R34_S0A->$R34_S0B | R34_S1=$R34_S1A->$R34_S1B | R34_S2=$R34_S2 | R34_S3=$R34_S3 | NF_S4=$NF_S4 | NF_S5=$NF_S5"
squeue -u "$USER" -o "%.12i %.10P %.12j %.4t %.10M %.16b %.22R"
