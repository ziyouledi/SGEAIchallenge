#!/usr/bin/env bash
#SBATCH --job-name=ecm_probe_env
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/01_probe_env_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/01_probe_env_%j.err

set -euo pipefail

echo "=== Host & System Info ==="
hostname
uname -a
which python3.12 git-lfs ffmpeg xvfb-run vulkaninfo 2>&1 || true

UV_BIN="/home/x/xiaox/software/rua-stack/.venv/bin/uv"
if command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
fi
echo "Using uv: $UV_BIN"

STACK_DIR="/home/x/xiaox/software/ecm2027-stack"
mkdir -p "$STACK_DIR"

if [[ ! -x "$STACK_DIR/.venv-train/bin/python" ]]; then
  "$UV_BIN" venv --python /usr/bin/python3.12 "$STACK_DIR/.venv-train"
fi

"$UV_BIN" pip install --python "$STACK_DIR/.venv-train/bin/python" \
  torch torchvision \
  numpy scipy h5py pyarrow huggingface_hub \
  opencv-python-headless av pillow \
  grpcio protobuf einops tqdm

echo "=== Train Venv Check ==="
"$STACK_DIR/.venv-train/bin/python" - <<'PY'
import os, tarfile, json
import torch, torchvision, h5py, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download

print("Torch:", torch.__version__, "CUDA built:", torch.version.cuda)
probe_dir = "/home/x/xiaox/data/ecm2027_sim_track/probe"
os.makedirs(probe_dir, exist_ok=True)

# 1. Download 1 batch2 tar.gz (115 MB) to inspect ground-truth HDF5 states/
tar_path = hf_hub_download(
    repo_id="sgeaichallenge/ecm2027_sim_data",
    repo_type="dataset",
    filename="Roco_ChamberTask/batch2/ChamberServiceTask_1792554403175855.tar.gz",
    local_dir=probe_dir,
)
print("Downloaded:", tar_path)
extract_dir = os.path.join(probe_dir, "extracted_b2")
os.makedirs(extract_dir, exist_ok=True)
with tarfile.open(tar_path, "r:gz") as tf:
    members = [m for m in tf.getmembers() if m.name.endswith("galbot_success.hdf5") or m.name.endswith("running_args.json")]
    print("Extracting members:", [m.name for m in members])
    tf.extractall(extract_dir, members=members)

hdf5_files = []
for root, _, files in os.walk(extract_dir):
    for fn in files:
        if fn == "galbot_success.hdf5":
            hdf5_files.append(os.path.join(root, fn))

print("HDF5 file:", hdf5_files[0])
with h5py.File(hdf5_files[0], "r") as f:
    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(f"  [DS] {name}: shape={obj.shape}, dtype={obj.dtype}")
        else:
            print(f"  [GRP] {name}")
            for k, v in obj.attrs.items():
                print(f"    attr {k}: {str(v)[:120]}")
    f.visititems(visitor)

# 2. Download 1 LeRobot_v30 batch1 episode (~52 MB) + matching batch2 LeRobot_v30 parquet
for ep_sub in [
    "Roco_ChamberTask_LeRobot_v30/batch1/ChamberServiceTask_1793172869923601",
    "Roco_ChamberTask_LeRobot_v30/batch2/ChamberServiceTask_1792554403175855",
]:
    p_file = hf_hub_download(
        repo_id="sgeaichallenge/ecm2027_sim_data",
        repo_type="dataset",
        filename=f"{ep_sub}/data/chunk-000/file-000.parquet",
        local_dir=probe_dir,
    )
    table = pq.read_table(p_file)
    print(f"=== Parquet {ep_sub} ===")
    print("num_rows:", table.num_rows, "schema:", table.schema)
PY
echo "=== Probe Complete ==="
