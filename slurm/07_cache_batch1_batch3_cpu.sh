#!/usr/bin/env bash
#SBATCH --job-name=ecm_cache_b1b3
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:55:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/07_cache_b1b3_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/07_cache_b1b3_%j.err

set -euo pipefail

DATA_DIR="/home/x/xiaox/data/ecm2027_sim_track"
PY_BIN="/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python"

export HF_HUB_DISABLE_TELEMETRY=1

echo "=== Pure-CPU Background Dataset Cache (batch1 all 173 + batch3 all 200) on $(hostname) ==="
"$PY_BIN" - <<'PY'
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
from huggingface_hub import HfApi, snapshot_download

REPO_ID = "sgeaichallenge/ecm2027_sim_data"
LEROBOT_ROOT = Path("/home/x/xiaox/data/ecm2027_sim_track/lerobot")
LEROBOT_ROOT.mkdir(parents=True, exist_ok=True)

api = HfApi()
targets = []
for batch in ("batch1", "batch3"):
    prefix = f"Roco_ChamberTask_LeRobot_v30/{batch}"
    entries = api.list_repo_tree(REPO_ID, path_in_repo=prefix, repo_type="dataset")
    eps = sorted([e.path for e in entries if not e.path.endswith(".json")])
    print(f"[List] {batch}: {len(eps)} episodes", flush=True)
    targets.extend(eps)

def is_cached(ep_repo_dir: str) -> bool:
    ep_local = LEROBOT_ROOT / ep_repo_dir
    return (
        (ep_local / "data/chunk-000/file-000.parquet").exists()
        and (ep_local / "videos/observation.images.first_person_camera_rgb/chunk-000/file-000.mp4").exists()
        and (ep_local / "videos/observation.images.left_hand_camera_rgb/chunk-000/file-000.mp4").exists()
        and (ep_local / "videos/observation.images.right_hand_camera_rgb/chunk-000/file-000.mp4").exists()
    )

missing = [p for p in targets if not is_cached(p)]
print(f"[Cache] Total={len(targets)} | Already cached={len(targets) - len(missing)} | To download={len(missing)}", flush=True)

t0 = time.time()
failed = []

def fetch_one(ep_repo_dir: str) -> str:
    for attempt in range(3):
        try:
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                allow_patterns=[f"{ep_repo_dir}/**"],
                local_dir=str(LEROBOT_ROOT),
                max_workers=2,
            )
            return ep_repo_dir
        except Exception as exc:
            if attempt == 2:
                raise
            time.sleep(3.0 * (attempt + 1))
    return ep_repo_dir

with ThreadPoolExecutor(max_workers=6) as pool:
    futs = {pool.submit(fetch_one, p): p for p in missing}
    done = 0
    for fut in as_completed(futs):
        p = futs[fut]
        try:
            fut.result()
            done += 1
            if done % 20 == 0 or done == len(missing):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-3)
                print(f"[Progress] {done}/{len(missing)} downloaded ({elapsed:.1f}s, {rate:.2f} ep/s)", flush=True)
        except Exception as exc:
            failed.append((p, str(exc)))
            print(f"[ERROR] {p}: {exc}", flush=True)

print(f"=== Done! Newly downloaded={done}, Failed={len(failed)}, Elapsed={time.time()-t0:.1f}s ===", flush=True)
if failed:
    raise SystemExit(1)
PY
du -sh "$DATA_DIR/lerobot"
