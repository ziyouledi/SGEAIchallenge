"""Build v2 structural stage indices from `sliced_full/sliced_manifest.json`:

v2 Stage Layout (6 clean physical-macro-state stages):
- v2_s0_open_lid         : [0, b0)         Open lid & release (2 pts)
- v2_s1_extract_and_pack : [b0, b2)        Merged Stage 1+2: extract old disk & pack in box (2 pts, no mid-air switch!)
- v2_s2_pickup_sponge    : [b2, b_sponge)  4a: approach, grasp & lift 360°-rotated sponge (1 pt)
- v2_s3_wipe_five_faces  : [b_sponge, b3)  4b: enter chamber, wipe 5 faces & stow sponge (5 pts)
- v2_s4_install_new_part : [b3, b4)        Unbox & place replacement disk (2 pts)
- v2_s5_close_lid        : [b4, L)         Close chamber lid (1 pt)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from ecm_pipeline.stage_classifier import V2_STAGE_NAMES


def detect_sponge_pickup_done(act20: np.ndarray, b2: int, b3: int, lift_hold_steps: int = 45) -> int:
    """Detect when right gripper closes on the sponge inside [b2, b3) and lifts it clear of the table."""
    L = len(act20)
    search_start = min(b2 + 15, b3 - 10)
    search_end = max(search_start + 1, min(b2 + int(0.45 * (b3 - b2)), L))
    rg = act20[search_start:search_end, 15]

    # Find first sustained closure (>= 15 consecutive steps with right_gripper < 0)
    closed = (rg < 0.0).astype(np.int32)
    win = 15
    if len(closed) >= win:
        conv = np.convolve(closed, np.ones(win, dtype=np.int32), mode="valid")
        hits = np.where(conv >= win)[0]
        if len(hits) > 0:
            t_close = search_start + int(hits[0])
            return int(min(max(t_close + lift_hold_steps, b2 + 40), b3 - 40))

    # Fallback: 12% into wipe_chamber segment (capped to [60, 320] steps)
    fallback = b2 + int(np.clip(0.12 * (b3 - b2), 60, 320))
    return int(min(fallback, max(b2 + 10, b3 - 10)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v2 structural stage indices (merged 1+2, split 3a/3b)")
    parser.add_argument("--sliced-dir", type=str, default="/home/x/xiaox/data/ecm2027_sim_track/sliced_full")
    args = parser.parse_args()

    sliced_dir = Path(args.sliced_dir)
    manifest: dict[str, Any] = json.loads((sliced_dir / "sliced_manifest.json").read_text())
    gt_file = sliced_dir / "gt_batch2_slices.json"
    gt_slices: dict[str, Any] = json.loads(gt_file.read_text()) if gt_file.exists() else {}

    # Validate gripper-closure sponge pickup detector against 120 GT HDF5 episodes first
    gt_diffs = []
    raw_h5_dir = sliced_dir.parent / "raw" / "batch2_h5"
    if gt_slices and raw_h5_dir.exists():
        import h5py
        for ep_id, ginfo in gt_slices.items():
            if ginfo.get("credited_count", 0) < 12:
                continue
            h5p = Path(ginfo["h5_path"])
            if not h5p.exists():
                continue
            with h5py.File(h5p, "r") as f:
                act20 = f["data/demo_0/actions"][:]
            bounds = ginfo["boundaries"]
            pred_b_sp = detect_sponge_pickup_done(act20, int(bounds[3]), int(bounds[4]), lift_hold_steps=45)
            # GT `sponge_pickup_step` is 1cm lift; +25 steps (~0.5s) is clean clearance height
            gt_b_sp = int(ginfo["sponge_pickup_step"]) + 25
            gt_diffs.append(abs(pred_b_sp - gt_b_sp))

    if gt_diffs:
        print(
            f"[Validate 3a/3b Split on {len(gt_diffs)} GT eps] "
            f"Median |pred - gt_lift|: {np.median(gt_diffs):.1f} steps ({np.median(gt_diffs)*0.02:.2f}s)",
            flush=True,
        )

    v2_manifest: dict[str, Any] = {}
    per_stage: dict[str, list[dict[str, Any]]] = {name: [] for name in V2_STAGE_NAMES}

    for ep_id, info in sorted(manifest.items()):
        ep_dir = Path(info["episode_dir"])
        pq_file = ep_dir / "data/chunk-000/file-000.parquet"
        if not pq_file.exists():
            continue
        table = pq.read_table(pq_file, columns=["action"])
        act20 = np.stack(table["action"].to_numpy()).astype(np.float32)
        L = int(info["num_frames"])
        b0, b1, b2, b3, b4 = [int(x) for x in info["boundaries"][1:6]]

        if ep_id in gt_slices and gt_slices[ep_id].get("sponge_pickup_step", -1) > b2:
            b_sponge = int(min(max(gt_slices[ep_id]["sponge_pickup_step"] + 25, b2 + 30), b3 - 30))
        else:
            b_sponge = detect_sponge_pickup_done(act20, b2, b3, lift_hold_steps=45)

        v2_bounds = [0, b0, b2, b_sponge, b3, b4, L]
        for i in range(1, len(v2_bounds)):
            if v2_bounds[i] <= v2_bounds[i - 1]:
                v2_bounds[i] = min(v2_bounds[i - 1] + 1, L)

        stage_entries = {}
        for s_idx, s_name in enumerate(V2_STAGE_NAMES):
            st, en = int(v2_bounds[s_idx]), int(v2_bounds[s_idx + 1])
            entry = {
                "episode_id": ep_id,
                "batch": info["batch"],
                "episode_dir": str(ep_dir),
                "stage_id": s_idx,
                "stage_name": s_name,
                "start": st,
                "end": en,
                "length": en - st,
                "episode_length": L,
                "slice_source": info.get("slice_source", "v2_derived"),
            }
            stage_entries[s_name] = entry
            if en - st >= 10:
                per_stage[s_name].append(entry)

        v2_manifest[ep_id] = {
            "batch": info["batch"],
            "episode_dir": str(ep_dir),
            "num_frames": L,
            "v1_boundaries": info["boundaries"],
            "boundaries": v2_bounds,
            "stages": stage_entries,
        }

    (sliced_dir / "v2_manifest.json").write_text(json.dumps(v2_manifest, indent=2))
    summary = {}
    for s_name, entries in per_stage.items():
        (sliced_dir / f"{s_name}_index.json").write_text(json.dumps(entries, indent=2))
        lens = [e["length"] for e in entries]
        summary[s_name] = {
            "num_segments": len(entries),
            "mean_frames": round(float(np.mean(lens)), 1) if lens else 0.0,
            "min_frames": int(np.min(lens)) if lens else 0,
            "max_frames": int(np.max(lens)) if lens else 0,
        }

    (sliced_dir / "v2_slice_report.json").write_text(json.dumps(summary, indent=2))
    print("=== V2 STRUCTURAL INDICES BUILT ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
