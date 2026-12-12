#!/usr/bin/env bash
#SBATCH --job-name=ecm_sim_setup
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nv:1
#SBATCH --constraint=titanrtx|t4
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/02_sim_setup_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/02_sim_setup_%j.err

set -euo pipefail

echo "=== Simulator Setup Node Info ==="
hostname
nvidia-smi

STACK_DIR="/home/x/xiaox/software/ecm2027-stack"
PROJECT_ROOT="/home/x/xiaox/projects/ecm2027_sim_track"
DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"

export PATH="$STACK_DIR/bin:$PATH"
export PIP_CACHE_DIR="$DATA_DIR/pip_cache"
export TMPDIR="$DATA_DIR/tmp"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=Y
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

UV_BIN="/home/x/xiaox/software/rua-stack/.venv/bin/uv"
if command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
fi

echo "git-lfs check:"
which git-lfs
git lfs version
git lfs install --skip-repo

if [[ ! -x "$STACK_DIR/.venv-sim/bin/python" ]]; then
  "$UV_BIN" venv --seed --python /usr/bin/python3.12 "$STACK_DIR/.venv-sim"
fi

ln -sfn "$STACK_DIR/.venv-sim" "$PROJECT_ROOT/.venv"
source "$STACK_DIR/.venv-sim/bin/activate"
export PYTHON_BIN="$STACK_DIR/.venv-sim/bin/python"

cd "$PROJECT_ROOT"
bash scripts/install_env.sh
"$PYTHON_BIN" -m pip install -r requirements/policy-grpc.txt
"$PYTHON_BIN" scripts/check_environment.py

cat > "$PROJECT_ROOT/configs/evaluation/chamber_server.cluster.json" <<'JSON'
{
  "task": "ChamberServiceTask",
  "robot": "Galbot-Mobile",
  "layout": "/home/x/xiaox/projects/ecm2027_sim_track/robofinals/data/assets/Scene/scene04_1.usd",
  "scene_backend": "local",
  "task_backend": "local",
  "device": "cpu",
  "num_envs": 1,
  "seed": 42,
  "physics_backend": "physx",
  "enable_full_local_scene": true,
  "replay_cfgs": {"add_camera_to_observation": true}
}
JSON

echo "=== Simulator Setup Complete ==="
