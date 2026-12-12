#!/usr/bin/env bash
# Launch 33-dim pure-proprio Visual Stage Classifier v3 (NO prev_action)
# + ResNet-34 dense refinement for Stage 4 (install_new_part) and Stage 5 (close_lid) -> checkpoints/act_v3_r34/
set -euo pipefail

PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
CKPT="$DATA_DIR/checkpoints"
PY_BIN="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

# Ensure act_v3_r34 Stage 4 & Stage 5 are real directories (not symlinks to act_v3_nofreeze!)
for s in stage_4_v2_s4_install_new_part stage_5_v2_s5_close_lid; do
  if [ -L "$CKPT/act_v3_r34/$s" ]; then
    rm -f "$CKPT/act_v3_r34/$s"
  fi
done

# 1. Stage Classifier v3 (33-dim pure kinematic proprio, NO prev_action, 20% proprio dropout) on a100-40 (3h + chain)
CLF_CMD="PYTHONPATH=$PROJECT_ROOT TORCH_HOME=$DATA_DIR/torch_hub $PY_BIN -m ecm_pipeline.stage_classifier --data-root $DATA_DIR --sliced-subdir sliced_full --scheme v2 --out-dir $CKPT/stage_classifier_v3 --sample-stride 10 --batch-size 64 --epochs 20 --lr 1.5e-4 --proprio-dropout 0.20 --num-workers 6 --resume"
CLF_A=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:a100-40:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_clf_v3 \
  --output=$DATA_DIR/logs/18_clf_v3_%j.out --error=$DATA_DIR/logs/18_clf_v3_%j.err --wrap="$CLF_CMD")
CLF_B=$(sbatch --parsable --dependency=afterany:$CLF_A -p gpu --time=03:00:00 --gres=gpu:a100-40:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_clf_v3 \
  --output=$DATA_DIR/logs/18_clf_v3_%j.out --error=$DATA_DIR/logs/18_clf_v3_%j.err --wrap="$CLF_CMD")

# 2. ResNet-34 Stage 4 (v2_s4_install_new_part, 5cm precision placement): dense stride=1, chunk=50 on h100-47 #1 (3h x 3 chain)
S4_CMD="PYTHONPATH=$PROJECT_ROOT TORCH_HOME=$DATA_DIR/torch_hub $PY_BIN -m ecm_pipeline.train_act --data-root $DATA_DIR --sliced-subdir sliced_full --scheme v2 --backbone resnet34 --ckpt-root $CKPT/act_v3_r34 --stages 4 --chunk-size 50 --sample-stride 1 --batch-size 48 --epochs 25 --lr 1e-4 --kl-weight 10.0 --proprio-dropout 0.12 --d-model 256 --num-workers 6 --resume"
R34_S4A=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_r34_s4 \
  --output=$DATA_DIR/logs/18_r34_s4_%j.out --error=$DATA_DIR/logs/18_r34_s4_%j.err --wrap="$S4_CMD")
R34_S4B=$(sbatch --parsable --dependency=afterany:$R34_S4A -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_r34_s4 \
  --output=$DATA_DIR/logs/18_r34_s4_%j.out --error=$DATA_DIR/logs/18_r34_s4_%j.err --wrap="$S4_CMD")
R34_S4C=$(sbatch --parsable --dependency=afterany:$R34_S4B -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_r34_s4 \
  --output=$DATA_DIR/logs/18_r34_s4_%j.out --error=$DATA_DIR/logs/18_r34_s4_%j.err --wrap="$S4_CMD")

# 3. ResNet-34 Stage 5 (v2_s5_close_lid): dense stride=1, chunk=50 on h100-47 #2 (3h x 2 chain)
S5_CMD="PYTHONPATH=$PROJECT_ROOT TORCH_HOME=$DATA_DIR/torch_hub $PY_BIN -m ecm_pipeline.train_act --data-root $DATA_DIR --sliced-subdir sliced_full --scheme v2 --backbone resnet34 --ckpt-root $CKPT/act_v3_r34 --stages 5 --chunk-size 50 --sample-stride 1 --batch-size 48 --epochs 25 --lr 1e-4 --kl-weight 10.0 --proprio-dropout 0.12 --d-model 256 --num-workers 6 --resume"
R34_S5A=$(sbatch --parsable -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_r34_s5 \
  --output=$DATA_DIR/logs/18_r34_s5_%j.out --error=$DATA_DIR/logs/18_r34_s5_%j.err --wrap="$S5_CMD")
R34_S5B=$(sbatch --parsable --dependency=afterany:$R34_S5A -p gpu --time=03:00:00 --gres=gpu:h100-47:1 --exclude=xgph3,xgpi0,xgpj0 --cpus-per-task=8 --mem=48G --job-name=ecm_r34_s5 \
  --output=$DATA_DIR/logs/18_r34_s5_%j.out --error=$DATA_DIR/logs/18_r34_s5_%j.err --wrap="$S5_CMD")

echo "CLF_V3=$CLF_A->$CLF_B | R34_S4=$R34_S4A->$R34_S4B->$R34_S4C | R34_S5=$R34_S5A->$R34_S5B"
squeue -u "$USER" -o "%.12i %.10P %.14j %.4t %.10M %.18b %.22R"
