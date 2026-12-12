#!/usr/bin/env bash
#SBATCH --job-name=ecm_eval_v1
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:nv:1
#SBATCH --constraint=t4
#SBATCH --exclude=xgph3,xgpi0,xgpj0
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/10_eval_v1_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/10_eval_v1_%j.err

set -euo pipefail

CKPT_DIR="${1:-/home/x/xiaox/data/ecm2027_sim_track/checkpoints/act_full673_v1}"
NUM_EPISODES="${2:-6}"
NUM_ENVS="${3:-1}"
if [[ "$NUM_ENVS" != 1 ]]; then
  echo "Closed-loop evaluation requires num_envs=1; multi-env scene physics is invalid." >&2
  exit 2
fi
EVAL_SEED="${EVAL_SEED:-42}"
[[ "$EVAL_SEED" =~ ^[0-9]+$ ]] || { echo "EVAL_SEED must be a nonnegative integer" >&2; exit 2; }
WALL_TIMEOUT_MIN="${4:-35}"
PORT="${5:-50061}"
SCHEME="${SCHEME:-v1}"
CKPT_NAME="${CKPT_NAME:-latest.pt}"
STAGE_CLF="${STAGE_CLF:-}"
QUERY_FREQ="${QUERY_FREQ:-15}"
NO_TE_FLAG="${NO_TE_FLAG:---no-temporal-ensemble}"
TE_DECAY="${TE_DECAY:-0.04}"
HANDOFF_RELEASE_STEPS="${HANDOFF_RELEASE_STEPS:-55}"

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

EVAL_OUT="$DATA_DIR/eval_results/v1_run_${SLURM_JOB_ID:-local}"
mkdir -p "$EVAL_OUT"

CFG_FILE="$EVAL_OUT/chamber_server_eval.json"
cat > "$CFG_FILE" <<JSON
{
  "task": "ChamberServiceTask",
  "robot": "Galbot-Mobile",
  "layout": "/home/x/xiaox/projects/ecm2027_sim_track/robofinals/data/assets/Scene/scene04_1.usd",
  "scene_backend": "local",
  "task_backend": "local",
  "device": "cpu",
  "num_envs": $NUM_ENVS,
  "seed": $EVAL_SEED,
  "physics_backend": "physx",
  "enable_full_local_scene": true,
  "replay_cfgs": {"add_camera_to_observation": true}
}
JSON

cd "$PROJECT_ROOT"
echo "=== Fast Closed-Loop Eval on $(hostname) | ckpt=$CKPT_DIR | num_envs=$NUM_ENVS | max_ep=$NUM_EPISODES | wall_timeout=${WALL_TIMEOUT_MIN}m ==="
nvidia-smi

if command -v xvfb-run >/dev/null 2>&1; then
  RUN_PREFIX=(xvfb-run -a)
else
  RUN_PREFIX=()
fi

"${RUN_PREFIX[@]}" ./scripts/run_eval_env.sh \
  --remote_protocol=grpc \
  --eval_env_config "$CFG_FILE" \
  --eval_wall_timeout_minutes "$WALL_TIMEOUT_MIN" \
  --eval_metrics_path "$EVAL_OUT/chamber_service_metrics.json" \
  --ipc_host=127.0.0.1 \
  --ipc_port="$PORT" \
  --eval_record_dir "$EVAL_OUT/episodes" \
  --device=cpu &
SIM_PID=$!
trap 'kill "$SIM_PID" 2>/dev/null || true' EXIT

ECM27_EVAL_ENDPOINT="127.0.0.1:$PORT" \
"$TRAIN_PY" -m ecm_pipeline.grpc_policy_runner \
  --ckpt-root "$CKPT_DIR" \
  --scheme "$SCHEME" \
  --ckpt-name "$CKPT_NAME" \
  --stage-classifier-ckpt "$STAGE_CLF" \
  --endpoint "127.0.0.1:$PORT" \
  --query-freq "$QUERY_FREQ" \
  --te-decay "$TE_DECAY" \
  --handoff-release-steps "$HANDOFF_RELEASE_STEPS" \
  $NO_TE_FLAG \
  --done-threshold 0.60 \
  --done-patience 10 \
  --max-episodes "$NUM_EPISODES"

kill -INT "$SIM_PID" 2>/dev/null || true
sleep 5
kill "$SIM_PID" 2>/dev/null || true
wait "$SIM_PID" 2>/dev/null || true

echo "=== Aggregating 13-Point Episode Scores ==="
"$TRAIN_PY" - "$EVAL_OUT" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
ep_jsons = sorted(root.rglob("score.json"))
print(f"Found {len(ep_jsons)} score.json files under {root}:")
scores = []
point_counts = {}
total_eps = 0
skipped_stubs = 0
for jf in ep_jsons:
    try:
        d = json.loads(jf.read_text())
    except Exception:
        continue
    if "process_score" in d and "points" in d:
        ep_steps = d.get("episode_steps")
        end_reason = d.get("end_reason", "")
        if end_reason == "service_shutdown" or (ep_steps is not None and ep_steps <= 0) or ep_steps is None:
            skipped_stubs += 1
            continue
        rel = f"{jf.parent.parent.name}/{jf.parent.name}"
        pts = [k.split("_")[0] for k, v in d["points"].items() if v]
        print(f"  [{rel}] score={d['process_score']}/13 pts={pts} steps={ep_steps} end={end_reason}")
        scores.append(d["process_score"])
        total_eps += 1
        for k, v in d["points"].items():
            point_counts[k] = point_counts.get(k, 0) + int(bool(v))

if skipped_stubs > 0:
    print(f"(Filtered out {skipped_stubs} unexecuted service_shutdown stub episode(s))")

if total_eps > 0:
    mean_sc = sum(scores) / total_eps
    print(f"\n=== SUMMARY OVER {total_eps} EPISODES: Mean Score = {mean_sc:.2f} / 13 ({mean_sc/13*100:.2f}%) | Scores={scores} ===")
    for k, c in point_counts.items():
        print(f"  {k:28s}: {c}/{total_eps} ({c/total_eps*100:.1f}%)")
PY
