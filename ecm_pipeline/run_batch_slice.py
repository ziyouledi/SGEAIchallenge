"""End-to-end downloader, ground-truth 13-point slicer, BiGRU segmenter trainer, and LeRobot_v30 6-stage indexer."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

import h5py
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ecm_pipeline.slicer import (
    BiGRUStageSegmenter,
    KINEMATIC_JOINT_INDICES,
    STAGE_NAMES,
    boundaries_to_labels,
    extract_hdf5_from_tar,
    extract_sequence_features,
    monotonic_viterbi_decode,
    slice_hdf5_ground_truth,
)

REPO_ID = "sgeaichallenge/ecm2027_sim_data"


class SequenceSliceDataset(Dataset):
    def __init__(self, items: list[tuple[np.ndarray, np.ndarray]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        feats, labels = self.items[idx]
        return torch.from_numpy(feats), torch.from_numpy(labels)


def collate_padded(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    lengths = [x.shape[0] for x, _ in batch]
    max_len = max(lengths)
    feat_dim = batch[0][0].shape[1]
    padded_x = torch.zeros((len(batch), max_len, feat_dim), dtype=torch.float32)
    padded_y = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        L = x.shape[0]
        padded_x[i, :L] = x
        padded_y[i, :L] = y
    return padded_x, padded_y, lengths


def download_and_slice_gt_batch2(data_root: Path, num_episodes: int, workers: int = 4) -> dict[str, Any]:
    api = HfApi()
    entries = api.list_repo_tree(REPO_ID, path_in_repo="Roco_ChamberTask/batch2", repo_type="dataset")
    tar_files = sorted([e.path for e in entries if e.path.endswith(".tar.gz")])[:num_episodes]
    print(f"[GT-Batch2] Found {len(tar_files)} target archives to slice.", flush=True)

    h5_dir = data_root / "raw" / "batch2_h5"
    tmp_dl = data_root / "raw" / "tmp_tar"
    h5_dir.mkdir(parents=True, exist_ok=True)
    tmp_dl.mkdir(parents=True, exist_ok=True)

    def process_one(repo_path: str) -> tuple[str, dict[str, Any]]:
        ep_name = Path(repo_path).name.replace(".tar.gz", "")
        out_h5 = h5_dir / f"{ep_name}.hdf5"
        if not (out_h5.exists() and out_h5.stat().st_size > 1024):
            local_tar = Path(
                hf_hub_download(
                    repo_id=REPO_ID,
                    repo_type="dataset",
                    filename=repo_path,
                    local_dir=str(tmp_dl),
                )
            )
            extract_hdf5_from_tar(local_tar, out_h5)
            try:
                local_tar.unlink()
            except OSError:
                pass
        slice_info = slice_hdf5_ground_truth(out_h5)
        slice_info["h5_path"] = str(out_h5)
        return ep_name, slice_info

    results: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_one, p): p for p in tar_files}
        for i, fut in enumerate(as_completed(futures), 1):
            ep_name, info = fut.result()
            results[ep_name] = info
            if i % 5 == 0 or i == len(tar_files):
                credited_13 = sum(1 for v in results.values() if v["all_13_credited"])
                print(
                    f"[GT-Batch2] {i}/{len(tar_files)} sliced | 13/13 full-credit: {credited_13}/{i}",
                    flush=True,
                )

    shutil.rmtree(tmp_dl, ignore_errors=True)
    return dict(sorted(results.items()))


def train_and_eval_segmenter(
    gt_slices: dict[str, Any], out_dir: Path, device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> tuple[BiGRUStageSegmenter, np.ndarray, np.ndarray, dict[str, Any]]:
    print(f"[Segmenter] Loading kinematic sequences from {len(gt_slices)} GT episodes on {device}...", flush=True)
    raw_items: list[tuple[str, np.ndarray, np.ndarray, list[int]]] = []
    for ep_name, info in gt_slices.items():
        # Only train on clean episodes with >= 11/13 milestones credited
        if info["credited_count"] < 11:
            continue
        with h5py.File(info["h5_path"], "r") as f:
            g = f["data/demo_0"]
            jp = g["obs/joint_pos"][:]
            act = g["actions"][:]
        feats = extract_sequence_features(jp, act)
        labels = boundaries_to_labels(info["boundaries"], len(feats))
        # Downsample by 5x (10 Hz) during BiGRU training for 5x faster sequence training & wider context!
        raw_items.append((ep_name, feats, labels, info["boundaries"]))

    assert len(raw_items) >= 6, f"Need >=6 clean GT episodes, got {len(raw_items)}"
    all_feats_concat = np.concatenate([x[1][::5] for x in raw_items], axis=0)
    feat_mean = all_feats_concat.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(all_feats_concat.std(axis=0), 1e-4).astype(np.float32)

    n_val = max(2, len(raw_items) // 5)
    train_raw = raw_items[:-n_val]
    val_raw = raw_items[-n_val:]

    stride = 5

    def make_ds(subset: list[tuple[str, np.ndarray, np.ndarray, list[int]]]) -> SequenceSliceDataset:
        ds_list = []
        for _, f_arr, l_arr, _ in subset:
            fn = (f_arr[::stride] - feat_mean) / feat_std
            ln = l_arr[::stride]
            ds_list.append((fn, ln))
        return SequenceSliceDataset(ds_list)

    def fit_model(subset: list[tuple[str, np.ndarray, np.ndarray, list[int]]], epochs: int = 45) -> BiGRUStageSegmenter:
        ds = make_ds(subset)
        loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collate_padded)
        model = BiGRUStageSegmenter(in_dim=feat_mean.shape[0], hidden_dim=128, num_stages=6).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        criterion = nn.CrossEntropyLoss(ignore_index=-100)
        model.train()
        for _ in range(epochs):
            for bx, by, _ in loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits.reshape(-1, 6), by.reshape(-1))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        model.eval()
        return model

    # 1. Validation split evaluation
    val_model = fit_model(train_raw, epochs=45)
    frame_correct = 0
    frame_total = 0
    boundary_errors_steps: list[int] = []
    with torch.no_grad():
        for _, f_arr, l_arr, gt_bounds in val_raw:
            fn = torch.from_numpy((f_arr - feat_mean) / feat_std).unsqueeze(0).to(device)
            log_probs = torch.log_softmax(val_model(fn)[0], dim=-1).cpu().numpy()
            pred_bounds = monotonic_viterbi_decode(log_probs)
            pred_labels = boundaries_to_labels(pred_bounds, len(l_arr))
            frame_correct += int((pred_labels == l_arr).sum())
            frame_total += len(l_arr)
            for b_gt, b_pr in zip(gt_bounds[1:-1], pred_bounds[1:-1]):
                boundary_errors_steps.append(abs(int(b_gt) - int(b_pr)))

    val_acc = frame_correct / max(1, frame_total)
    med_err = float(np.median(boundary_errors_steps)) if boundary_errors_steps else 0.0
    mean_err = float(np.mean(boundary_errors_steps)) if boundary_errors_steps else 0.0
    print(
        f"[Segmenter Val] Frame Acc: {val_acc*100:.2f}% | "
        f"Median Boundary Err: {med_err:.1f} steps ({med_err*0.02:.2f}s) | "
        f"Mean Err: {mean_err:.1f} steps ({mean_err*0.02:.2f}s)",
        flush=True,
    )

    # 2. Refit on ALL clean GT episodes for maximum accuracy on LeRobot_v30 batches
    full_model = fit_model(raw_items, epochs=50)
    ckpt_path = out_dir / "segmenter_model.pt"
    torch.save(
        {
            "state_dict": full_model.cpu().state_dict(),
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "in_dim": int(feat_mean.shape[0]),
        },
        ckpt_path,
    )
    full_model.to(device)
    metrics = {
        "num_gt_episodes_used": len(raw_items),
        "val_episodes": len(val_raw),
        "val_frame_accuracy": round(val_acc, 5),
        "val_median_boundary_error_steps": round(med_err, 2),
        "val_median_boundary_error_sec": round(med_err * 0.02, 3),
        "val_mean_boundary_error_steps": round(mean_err, 2),
    }
    return full_model, feat_mean, feat_std, metrics


def download_and_slice_lerobot_batches(
    data_root: Path,
    batches: list[str],
    max_per_batch: int,
    model: BiGRUStageSegmenter,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    gt_slices: dict[str, Any],
    workers: int = 6,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict[str, Any]:
    api = HfApi()
    lerobot_root = data_root / "lerobot"
    lerobot_root.mkdir(parents=True, exist_ok=True)

    target_episodes: list[tuple[str, str]] = []
    for batch_name in batches:
        repo_prefix = f"Roco_ChamberTask_LeRobot_v30/{batch_name}"
        entries = api.list_repo_tree(REPO_ID, path_in_repo=repo_prefix, repo_type="dataset")
        ep_dirs = sorted([e.path for e in entries if not e.path.endswith(".json")])[:max_per_batch]
        for ep_repo_dir in ep_dirs:
            target_episodes.append((batch_name, ep_repo_dir))

    print(f"[LeRobot-v30] Downloading {len(target_episodes)} multi-camera episodes across {batches}...", flush=True)

    def download_ep(item: tuple[str, str]) -> tuple[str, str, Path]:
        batch_name, ep_repo_dir = item
        ep_id = Path(ep_repo_dir).name
        ep_local = lerobot_root / ep_repo_dir
        pq_file = ep_local / "data" / "chunk-000" / "file-000.parquet"
        vid_head = ep_local / "videos" / "observation.images.first_person_camera_rgb" / "chunk-000" / "file-000.mp4"
        if not (pq_file.exists() and vid_head.exists()):
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                allow_patterns=[f"{ep_repo_dir}/**"],
                local_dir=str(lerobot_root),
                max_workers=4,
            )
        return batch_name, ep_id, ep_local

    downloaded: list[tuple[str, str, Path]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(download_ep, item) for item in target_episodes]
        for i, fut in enumerate(as_completed(futs), 1):
            downloaded.append(fut.result())
            if i % 10 == 0 or i == len(target_episodes):
                print(f"[LeRobot-v30] Downloaded {i}/{len(target_episodes)} episodes", flush=True)

    downloaded.sort(key=lambda x: (x[0], x[1]))

    # Slice all downloaded episodes & accumulate normalization statistics
    model.eval()
    episodes_manifest: dict[str, Any] = {}
    per_stage_index: dict[str, list[dict[str, Any]]] = {s: [] for s in STAGE_NAMES}

    proprio_sum = np.zeros(len(KINEMATIC_JOINT_INDICES), dtype=np.float64)
    proprio_sq = np.zeros(len(KINEMATIC_JOINT_INDICES), dtype=np.float64)
    act19_sum = np.zeros(19, dtype=np.float64)
    act19_sq = np.zeros(19, dtype=np.float64)
    act20_sum = np.zeros(20, dtype=np.float64)
    act20_sq = np.zeros(20, dtype=np.float64)
    total_frames = 0

    with torch.no_grad():
        for batch_name, ep_id, ep_local in downloaded:
            pq_file = ep_local / "data" / "chunk-000" / "file-000.parquet"
            table = pq.read_table(pq_file)
            jp = np.stack(table["observation.state"].to_numpy()).astype(np.float32)
            act20 = np.stack(table["action"].to_numpy()).astype(np.float32)
            L = len(jp)

            # Use exact GT boundaries if available (e.g. batch2), otherwise BiGRU + Monotonic Viterbi
            if ep_id in gt_slices and gt_slices[ep_id]["credited_count"] >= 12:
                bounds = [min(b, L) for b in gt_slices[ep_id]["boundaries"]]
                bounds[-1] = L
                source = "ground_truth_hdf5"
            else:
                feats = extract_sequence_features(jp, act20)
                fn = torch.from_numpy((feats - feat_mean) / feat_std).unsqueeze(0).to(device)
                log_probs = torch.log_softmax(model(fn)[0], dim=-1).cpu().numpy()
                bounds = monotonic_viterbi_decode(log_probs)
                source = "bigru_monotonic_viterbi"

            # Convert legacy 20-dim action to native 19-dim [left(7), right(7), lgrip(1), rgrip(1), vx, vy, wz]
            w1, w2, w3, w4 = act20[:, 16], act20[:, 17], act20[:, 18], act20[:, 19]
            base19 = np.stack(
                [(w1 + w2 + w3 + w4) / 4.0, (-w1 + w2 + w3 - w4) / 4.0, (-w1 + w2 - w3 + w4) / 4.0],
                axis=-1,
            )
            act19 = np.concatenate([act20[:, :16], base19], axis=-1).astype(np.float32)

            kin_jp = jp[:, KINEMATIC_JOINT_INDICES]
            proprio_sum += kin_jp.sum(axis=0)
            proprio_sq += (kin_jp.astype(np.float64) ** 2).sum(axis=0)
            act19_sum += act19.sum(axis=0)
            act19_sq += (act19.astype(np.float64) ** 2).sum(axis=0)
            act20_sum += act20.sum(axis=0)
            act20_sq += (act20.astype(np.float64) ** 2).sum(axis=0)
            total_frames += L

            stage_entries = {}
            for s_idx, s_name in enumerate(STAGE_NAMES):
                s_start, s_end = int(bounds[s_idx]), int(bounds[s_idx + 1])
                entry = {
                    "episode_id": ep_id,
                    "batch": batch_name,
                    "episode_dir": str(ep_local),
                    "stage_id": s_idx,
                    "stage_name": s_name,
                    "start": s_start,
                    "end": s_end,
                    "length": s_end - s_start,
                    "episode_length": L,
                    "slice_source": source,
                }
                stage_entries[s_name] = entry
                if s_end - s_start >= 10:
                    per_stage_index[s_name].append(entry)

            episodes_manifest[ep_id] = {
                "batch": batch_name,
                "episode_dir": str(ep_local),
                "num_frames": L,
                "boundaries": bounds,
                "slice_source": source,
                "stages": stage_entries,
            }

    proprio_mean = (proprio_sum / max(1, total_frames)).astype(np.float32)
    proprio_std = np.maximum(np.sqrt(proprio_sq / max(1, total_frames) - proprio_mean**2), 1e-3).astype(np.float32)
    act19_mean = (act19_sum / max(1, total_frames)).astype(np.float32)
    act19_std = np.maximum(np.sqrt(act19_sq / max(1, total_frames) - act19_mean**2), 1e-3).astype(np.float32)
    act20_mean = (act20_sum / max(1, total_frames)).astype(np.float32)
    act20_std = np.maximum(np.sqrt(act20_sq / max(1, total_frames) - act20_mean**2), 1e-3).astype(np.float32)

    norm_stats = {
        "total_frames": int(total_frames),
        "total_episodes": len(episodes_manifest),
        "kinematic_joint_indices": KINEMATIC_JOINT_INDICES.tolist(),
        "proprio_33_mean": proprio_mean.tolist(),
        "proprio_33_std": proprio_std.tolist(),
        "action_19_mean": act19_mean.tolist(),
        "action_19_std": act19_std.tolist(),
        "action_20_mean": act20_mean.tolist(),
        "action_20_std": act20_std.tolist(),
    }

    return {
        "episodes": episodes_manifest,
        "per_stage_index": per_stage_index,
        "norm_stats": norm_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch download and 6-stage slicing pipeline")
    parser.add_argument("--data-root", type=str, default="/home/x/xiaox/data/ecm2027_sim_track")
    parser.add_argument("--num-gt-episodes", type=int, default=40)
    parser.add_argument("--batches", type=str, default="batch1")
    parser.add_argument("--max-per-batch", type=int, default=60)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--sliced-subdir", type=str, default="sliced")
    args = parser.parse_args()

    t0 = time.time()
    data_root = Path(args.data_root)
    sliced_dir = data_root / args.sliced_subdir
    sliced_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ground-truth HDF5 slicing on batch2
    gt_slices = download_and_slice_gt_batch2(data_root, num_episodes=args.num_gt_episodes, workers=min(args.workers, 4))
    (sliced_dir / "gt_batch2_slices.json").write_text(json.dumps(gt_slices, indent=2))

    # 2. Train & validate BiGRU + Monotonic Viterbi sequence segmenter
    model, feat_mean, feat_std, seg_metrics = train_and_eval_segmenter(gt_slices, sliced_dir)
    (sliced_dir / "segmenter_metrics.json").write_text(json.dumps(seg_metrics, indent=2))

    # 3. Download & slice LeRobot_v30 multi-camera episodes
    batches = [b.strip() for b in args.batches.split(",") if b.strip()]
    sliced_bundle = download_and_slice_lerobot_batches(
        data_root=data_root,
        batches=batches,
        max_per_batch=args.max_per_batch,
        model=model,
        feat_mean=feat_mean,
        feat_std=feat_std,
        gt_slices=gt_slices,
        workers=args.workers,
    )

    (sliced_dir / "sliced_manifest.json").write_text(json.dumps(sliced_bundle["episodes"], indent=2))
    (sliced_dir / "norm_stats.json").write_text(json.dumps(sliced_bundle["norm_stats"], indent=2))
    summary_counts = {}
    for s_name, entries in sliced_bundle["per_stage_index"].items():
        (sliced_dir / f"{s_name}_index.json").write_text(json.dumps(entries, indent=2))
        lengths = [e["length"] for e in entries]
        summary_counts[s_name] = {
            "num_segments": len(entries),
            "mean_frames": round(float(np.mean(lengths)), 1) if lengths else 0.0,
            "min_frames": int(np.min(lengths)) if lengths else 0,
            "max_frames": int(np.max(lengths)) if lengths else 0,
        }

    report = {
        "elapsed_sec": round(time.time() - t0, 2),
        "gt_episodes_sliced": len(gt_slices),
        "segmenter_validation": seg_metrics,
        "lerobot_episodes_sliced": len(sliced_bundle["episodes"]),
        "stage_summary": summary_counts,
    }
    (sliced_dir / "slice_report.json").write_text(json.dumps(report, indent=2))
    print("=== SLICING COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
