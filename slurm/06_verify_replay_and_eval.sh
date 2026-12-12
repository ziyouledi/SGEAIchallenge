#!/usr/bin/env bash
#SBATCH --job-name=ecm_local_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nv:1
#SBATCH --constraint=titanrtx|t4
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:50:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/06_local_eval_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/06_local_eval_%j.err

set -euo pipefail

MODE="${1:-replay_and_policy}"
NUM_EPISODES="${2:-5}"
PORT="${3:-50055}"

PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
SIM_PY="/home/x/xiaox/software/ecm2027-stack/.venv-sim/bin/python"
TRAIN_PY="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

export PATH="/home/x/xiaox/software/ecm2027-stack/bin:$PATH"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=Y
export PYTHON_BIN="$SIM_PY"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/vendor/isaaclab_arena${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT_ROOT"
echo "=== Local Eval on $(hostname) | mode=$MODE ==="
nvidia-smi

if command -v xvfb-run >/dev/null 2>&1; then
  RUN_PREFIX=(xvfb-run -a)
else
  RUN_PREFIX=()
fi

if [[ "$MODE" == "replay_only" || "$MODE" == "replay_and_policy" ]]; then
  SAMPLE_H5="$DATA_DIR/probe/extracted_b2/ChamberServiceTask_1792554403175855/galbot_success.hdf5"
  echo "=== Running Ground-Truth Action Replay Check on $SAMPLE_H5 ==="
  "${RUN_PREFIX[@]}" ./scripts/run_replay_eval.sh "$SAMPLE_H5" action
fi

if [[ "$MODE" == "policy_only" || "$MODE" == "replay_and_policy" ]]; then
  EVAL_OUT="$DATA_DIR/eval_results/run_${SLURM_JOB_ID:-local}"
  mkdir -p "$EVAL_OUT"
  echo "=== Starting Isaac Sim gRPC Evaluator on 127.0.0.1:$PORT ==="
  "${RUN_PREFIX[@]}" ./scripts/run_eval_env.sh \
    --remote_protocol=grpc \
    --eval_env_config "$PROJECT_ROOT/configs/evaluation/chamber_server.cluster.json" \
    --ipc_host=127.0.0.1 \
    --ipc_port="$PORT" \
    --eval_record_dir "$EVAL_OUT/episodes" &
  SIM_PID=$!
  trap 'kill "$SIM_PID" 2>/dev/null || true' EXIT

  echo "=== Launching 6-Stage Chained ACT gRPC Policy Client ($NUM_EPISODES episodes) ==="
  ECM27_EVAL_ENDPOINT="127.0.0.1:$PORT" \
  "$TRAIN_PY" -m ecm_pipeline.grpc_policy_runner \
    --ckpt-root "$DATA_DIR/checkpoints/baseline_act" \
    --endpoint "127.0.0.1:$PORT" \
    --query-freq 5 \
    --max-episodes "$NUM_EPISODES"

  kill "$SIM_PID" 2>/dev/null || true
  wait "$SIM_PID" 2>/dev/null || true

  echo "=== Episode Score Summary ($EVAL_OUT/episodes) ==="
  ls -la "$EVAL_OUT/episodes" || true
  find "$EVAL_OUT/episodes" -name "*.json" -exec head -n 100 {} + || true
fi
