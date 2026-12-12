#!/usr/bin/env bash
#SBATCH --job-name=ecm_pose_replay
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nv:1
#SBATCH --constraint=t4
#SBATCH --exclude=xgph3,xgpi0,xgpj0
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/21_pose_replay_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/21_pose_replay_%j.err
set -euo pipefail
PROJECT=/home/x/xiaox/projects/ecm2027_sim_track
DATA=/home/x/xiaox/data/ecm2027_sim_track
EP="$DATA/eval_results/v1_run_1304254/episodes/20261211T074351Z_4f446c1b68"
OUT="$DATA/eval_results/pose_replay_${SLURM_JOB_ID}"
mkdir -p "$OUT"
cp "$DATA/eval_results/v1_run_1304254/chamber_server_eval.json" "$OUT/config.json"
export PATH="/home/x/xiaox/software/ecm2027-stack/bin:$PATH"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y
export PYTHONPATH="$PROJECT:$PROJECT/vendor/isaaclab_arena${PYTHONPATH:+:$PYTHONPATH}"
export ECM_DIAG_POSES="$OUT/poses.jsonl"
cd "$PROJECT"
/home/x/xiaox/software/ecm2027-stack/.venv-sim/bin/python -m ecm_pipeline.diagnose_scene_server --remote_protocol=grpc --ipc_host=127.0.0.1 --ipc_port=50075 --enable_cameras --eval_env_config "$OUT/config.json" --eval_wall_timeout_minutes 30 --eval_metrics_path "$OUT/metrics.json" --eval_record_dir "$OUT/episodes" --device=cpu > "$OUT/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python -m ecm_pipeline.diagnose_replay_client --endpoint 127.0.0.1:50075 --events0 "$EP/env_0000/episode_000000/events.jsonl" --events1 "$EP/env_0001/episode_000000/events.jsonl" --out "$OUT/frames"
kill -INT "$pid" 2>/dev/null || true
wait "$pid" || true
