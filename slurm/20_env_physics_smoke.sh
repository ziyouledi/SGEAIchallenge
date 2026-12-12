#!/usr/bin/env bash
#SBATCH --job-name=ecm_env_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nv:1
#SBATCH --constraint=t4
#SBATCH --exclude=xgph3,xgpi0,xgpj0
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/20_env_smoke_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/20_env_smoke_%j.err
# Scene-stability smoke test: does Table291 / sponge stay put?
# 4 variants: {hold, replay Eval F ep0} x {launcher default, --device=cpu}, 1 env, 300 steps each.
set -uo pipefail

STEPS="${STEPS:-300}"
EVENTS="${EVENTS:-/home/x/xiaox/data/ecm2027_sim_track/eval_results/v1_run_1304254/episodes/20261211T074351Z_4f446c1b68/env_0000/episode_000000/events.jsonl}"
PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
SIM_PY="/home/x/xiaox/software/ecm2027-stack/.venv-sim/bin/python"
TRAIN_PY="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

export PATH="/home/x/xiaox/software/ecm2027-stack/bin:$PATH"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y
export PYTHON_BIN="$SIM_PY"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/vendor/isaaclab_arena${PYTHONPATH:+:$PYTHONPATH}"

OUT="$DATA_DIR/eval_results/env_smoke_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
CFG_FILE="$OUT/chamber_server_eval.json"
cp "$PROJECT_ROOT/configs/evaluation/chamber_server.cluster.json" "$CFG_FILE"

cd "$PROJECT_ROOT"
if command -v xvfb-run >/dev/null 2>&1; then RUN_PREFIX=(xvfb-run -a); else RUN_PREFIX=(); fi

run_variant() {
  local name="$1" mode="$2" port="$3"; shift 3
  local vdir="$OUT/$name"
  mkdir -p "$vdir"
  echo "=== [$name] mode=$mode server_extra=[$*] port=$port $(date -u +%T) ==="
  "${RUN_PREFIX[@]}" ./scripts/run_eval_env.sh \
    --remote_protocol=grpc \
    --eval_env_config "$CFG_FILE" \
    --eval_wall_timeout_minutes 30 \
    --eval_metrics_path "$vdir/metrics.json" \
    --ipc_host=127.0.0.1 --ipc_port="$port" \
    --eval_record_dir "$vdir/episodes" "$@" > "$vdir/server.log" 2>&1 &
  local sim_pid=$!
  "$TRAIN_PY" -m ecm_pipeline.env_smoke_client \
    --endpoint "127.0.0.1:$port" --mode "$mode" --events "$EVENTS" --steps "$STEPS" --out "$vdir"
  echo "[$name] client exit=$?"
  grep -E "SimulationCfg\(device=|Environment device" "$vdir/server.log" | cut -c1-160
  kill -INT "$sim_pid" 2>/dev/null; sleep 5; kill "$sim_pid" 2>/dev/null; wait "$sim_pid" 2>/dev/null
}

nvidia-smi -L
run_variant A_hold_default   hold   50071
run_variant B_hold_cpu       hold   50072 --device=cpu
run_variant C_replay_default replay 50073
run_variant D_replay_cpu     replay 50074 --device=cpu
echo "=== done $(date -u +%T) -> $OUT ==="
