"""6-Stage Ground-Truth & Monotonic Sequence Slicer for ECM 2027 Chamber Service.

Supports:
1. Exact 13-point milestone & 6-stage physical handoff slicing from `galbot_success.hdf5` (`states/`).
2. Training a Bidirectional GRU + Monotonic Viterbi sequence segmenter on ground-truth HDF5 slices
   (`joint_pos` + `actions` -> `stage_id in {0..5}`) and slicing `Roco_ChamberTask_LeRobot_v30` episodes
   without downloading 1.5 TB of uncompressed raw RGB HDF5 archives.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tarfile
from typing import Any

import h5py
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F


POINT_NAMES = (
    "1a_lid_lifted_1cm",
    "1b_lid_stable_open",
    "2_part_lifted_1cm",
    "3_part_in_box_stable",
    "4a_sponge_picked_up",
    "4b_wipe_wall_x_neg",
    "4b_wipe_wall_x_pos",
    "4b_wipe_wall_y_neg",
    "4b_wipe_wall_y_pos",
    "4b_wipe_floor",
    "5a_new_part_lifted_1cm",
    "5b_new_part_placed_stable",
    "6_lid_closed_stable",
)

STAGE_NAMES = (
    "stage_0_open_lid",
    "stage_1_extract_old_part",
    "stage_2_pack_part_in_box",
    "stage_3_wipe_chamber",
    "stage_4_install_new_part",
    "stage_5_close_lid",
)

# Non-wheel kinematic joint indices out of the 77 joints (excludes 4 wheel drive + 40 passive roller joints).
KINEMATIC_JOINT_INDICES = np.array(
    [0, 5] + list(range(46, 77)), dtype=np.int64
)  # 33 body/head/arm/gripper joints


def slice_hdf5_ground_truth(h5_path: str | Path, dt: float = 0.02) -> dict[str, Any]:
    """Compute exact 13-point scoring milestones and clean 6-stage handoff boundaries from HDF5 `states/`."""
    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as f:
        env_args_raw = f["data"].attrs.get("env_args", "{}")
        g = f["data/demo_0"]
        obs_jp = g["obs/joint_pos"][:].astype(np.float32)
        actions = g["actions"][:].astype(np.float32)
        chamber_jp = g["states/articulation/Chamber001_01/joint_position"][:].astype(np.float32)
        old_pos = g["states/rigid_object/Chamber002/root_pose"][:, :3].astype(np.float32)
        new_pos = g["states/rigid_object/Chamber002_01/root_pose"][:, :3].astype(np.float32)
        sponge_pos = g["states/rigid_object/spongebody/root_pose"][:, :3].astype(np.float32)

    T = len(obs_jp)
    lid_col = int(np.argmax(np.ptp(chamber_jp, axis=0)))
    lid_raw = chamber_jp[:, lid_col]
    span = float(np.pi / 2.0)
    # Lid001_joint range is [-pi/2, 0], where 0 = closed and -pi/2 = open.
    lid_angle = np.clip(np.abs(lid_raw), 0.0, span)
    lid_norm = lid_angle / span

    points = np.zeros(13, dtype=bool)
    point_steps = np.full(13, -1, dtype=int)
    hold = np.zeros(4, dtype=np.float64)
    face_time = np.zeros(5, dtype=np.float64)
    new_min_z = np.inf
    sponge_min_z = np.inf
    old_ref: np.ndarray | None = None
    settle_steps = max(1, int(round(0.5 / dt)))

    # Track physical handoff anchors too:
    # - when old part clears chamber cavity height (+0.08m above resting or exits cavity XY)
    # - when sponge is released/exits cavity after wiping, before picking up replacement part
    t_old_part_cleared = -1

    for t in range(T):
        if t == 0:
            old_speed = new_speed = lid_rate = np.inf
        else:
            old_speed = float(np.linalg.norm(old_pos[t] - old_pos[t - 1]) / dt)
            new_speed = float(np.linalg.norm(new_pos[t] - new_pos[t - 1]) / dt)
            lid_rate = float(abs(lid_angle[t] - lid_angle[t - 1]) / dt)

        new_min_z = min(new_min_z, float(new_pos[t, 2]))
        sponge_min_z = min(sponge_min_z, float(sponge_pos[t, 2]))
        if old_ref is None and (t + 1) >= settle_steps:
            old_ref = old_pos[t].copy()

        def award(idx: int, cond: bool) -> None:
            if cond and not points[idx]:
                points[idx] = True
                point_steps[idx] = t

        # Stage 1 (official): open lid
        lid_rise = 0.698 * float(np.sin(lid_angle[t]))
        award(0, lid_rise >= 0.01)
        cond_1b = bool(points[0]) and (lid_norm[t] >= 0.4) and (lid_rate <= 0.1)
        hold[0] = hold[0] + dt if cond_1b else 0.0
        award(1, bool(points[0]) and hold[0] >= 1.0)
        s1 = bool(points[0] and points[1])

        # Stage 2 (official): extract old part
        if s1 and old_ref is not None:
            award(2, float(old_pos[t, 2]) >= float(old_ref[2]) + 0.01)
            if points[2] and t_old_part_cleared < 0:
                rel_old = old_pos[t] - old_ref
                if rel_old[2] >= 0.10 or abs(rel_old[0]) > 0.344 or abs(rel_old[1]) > 0.347:
                    t_old_part_cleared = t
        s2 = s1 and bool(points[2])

        # Stage 3 (official): pack part into box
        in_box = (
            abs(float(old_pos[t, 0]) - 0.6979) <= 0.175
            and abs(float(old_pos[t, 1]) - (-0.4223)) <= 0.175
            and float(old_pos[t, 2]) < 0.8049
        )
        cond_3 = s2 and in_box and (old_speed <= 0.05)
        hold[1] = hold[1] + dt if cond_3 else 0.0
        award(3, s2 and hold[1] >= 1.0)
        s3 = s2 and bool(points[3])

        # Stage 4 (official): pickup sponge & wipe 5 faces
        award(4, s3 and (float(sponge_pos[t, 2]) >= sponge_min_z + 0.01))
        if s3 and points[4] and old_ref is not None:
            rel = sponge_pos[t] - old_ref
            height = float(rel[2]) + 0.183
            dists = np.array(
                [
                    float(rel[0]) + 0.344,
                    0.344 - float(rel[0]),
                    float(rel[1]) + 0.347,
                    0.347 - float(rel[1]),
                    height,
                ],
                dtype=np.float64,
            )
            nd_idx = int(np.argmin(dists))
            nd = float(dists[nd_idx])
            in_cav = (nd >= -0.01) and (height <= 0.30)
            # In HDF5 states we don't have PhysX contact booleans, so <= 0.08m matches WIPE_FACE_MAX_DISTANCE_M.
            touching = in_cav and (nd <= 0.08)
            for fi in range(5):
                if touching and fi == nd_idx:
                    face_time[fi] += dt
                    if face_time[fi] >= 0.5:
                        award(5 + fi, True)
                else:
                    face_time[fi] = 0.0
        s4 = s3 and bool(np.all(points[4:10]))

        # Stage 5 (official): unbox & place replacement
        award(10, s4 and (float(new_pos[t, 2]) >= new_min_z + 0.01))
        at_tgt = (old_ref is not None) and (float(np.linalg.norm(new_pos[t] - old_ref)) <= 0.05)
        cond_5b = s4 and bool(points[10]) and at_tgt and (new_speed <= 0.05)
        hold[2] = hold[2] + dt if cond_5b else 0.0
        award(11, s4 and bool(points[10]) and hold[2] >= 1.0)
        s5 = s4 and bool(points[10] and points[11])

        # Stage 6 (official): close lid
        cond_6 = s5 and (lid_norm[t] <= 0.005) and (lid_rate <= 0.1)
        hold[3] = hold[3] + dt if cond_6 else 0.0
        award(12, s5 and hold[3] >= 1.0)

    # Determine physical handoff boundaries for the 6 sequential stages:
    # 0: [0, b0)                 open lid & release
    # 1: [b0, b1)                grasp & extract old part clear of chamber
    # 2: [b1, b2)                transport & pack old part in box (stably)
    # 3: [b2, b3)                pick up sponge, wipe 5 faces, and release/stow sponge
    # 4: [b3, b4)                pick up replacement part & place in chamber (stably)
    # 5: [b4, T)                 close chamber lid
    b0 = int(point_steps[1]) if point_steps[1] > 0 else int(0.15 * T)
    if t_old_part_cleared > b0:
        b1 = int(t_old_part_cleared)
    elif point_steps[2] > b0:
        b1 = int(min(point_steps[2] + 60, (point_steps[2] + max(point_steps[3], point_steps[2])) // 2))
    else:
        b1 = int(0.28 * T)

    b2 = int(point_steps[3]) if point_steps[3] > b1 else int(0.38 * T)

    last_wipe = int(np.max(point_steps[4:10]))
    s5_lift = int(point_steps[10]) if point_steps[10] > 0 else int(0.78 * T)
    # Find sponge release (gripper open >= 0) between last_wipe and s5_lift
    b3 = max(last_wipe, b2 + 1)
    if last_wipe > 0 and s5_lift > last_wipe:
        right_grip = actions[last_wipe:s5_lift, 15]
        open_idxs = np.where(right_grip >= 0.0)[0]
        if len(open_idxs) > 0:
            # Give 15 steps after gripper opens so the hand retracts cleanly from the dropped sponge
            b3 = int(min(last_wipe + open_idxs[0] + 15, s5_lift - 10))
        else:
            b3 = int((last_wipe + s5_lift) // 2)

    b4 = int(point_steps[11]) if point_steps[11] > b3 else int(0.88 * T)
    # Also ensure gripper has released replacement disk if it opens shortly after 5b
    if b4 < T - 20:
        post_5b_open = np.where(actions[b4 : min(b4 + 60, T), 15] >= 0.0)[0]
        if len(post_5b_open) > 0:
            b4 = int(min(b4 + post_5b_open[0] + 10, T - 10))

    boundaries = [0, b0, b1, b2, b3, b4, T]
    # Enforce strict monotonicity
    for i in range(1, len(boundaries)):
        if boundaries[i] <= boundaries[i - 1]:
            boundaries[i] = min(boundaries[i - 1] + 1, T)

    stages = {}
    for s_idx, s_name in enumerate(STAGE_NAMES):
        stages[s_name] = {
            "stage_id": s_idx,
            "start": int(boundaries[s_idx]),
            "end": int(boundaries[s_idx + 1]),
            "length": int(boundaries[s_idx + 1] - boundaries[s_idx]),
        }

    # Sub-milestone inside Stage 3 (wipe_chamber): sponge pickup frame
    sponge_pickup_step = int(point_steps[4]) if point_steps[4] > 0 else b2 + 50

    return {
        "episode_length": int(T),
        "all_13_credited": bool(np.all(points)),
        "credited_count": int(np.sum(points)),
        "milestones": {
            name: {"credited": bool(ok), "step": int(st), "time_s": round(float(st * dt), 3)}
            for name, ok, st in zip(POINT_NAMES, points, point_steps)
        },
        "boundaries": [int(x) for x in boundaries],
        "sponge_pickup_step": sponge_pickup_step,
        "stages": stages,
        "env_args_preview": str(env_args_raw)[:200],
    }


def extract_sequence_features(joint_pos: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Build robot-centric kinematic sequence features (T, D) present in BOTH HDF5 and LeRobot_v30."""
    L = min(len(joint_pos), len(actions))
    jp = joint_pos[:L, KINEMATIC_JOINT_INDICES].astype(np.float32)  # (L, 33)
    act = actions[:L].astype(np.float32)  # (L, 20)
    # Decode legacy 20-dim wheel command into smooth body-frame (vx, vy, wz)
    w1, w2, w3, w4 = act[:, 16], act[:, 17], act[:, 18], act[:, 19]
    base_vel = np.stack(
        [(w1 + w2 + w3 + w4) / 4.0, (-w1 + w2 + w3 - w4) / 4.0, (-w1 + w2 - w3 + w4) / 4.0],
        axis=-1,
    )  # (L, 3)
    # Arm command velocities (finite diff of target EEF xyz)
    arm_xyz = np.concatenate([act[:, 0:3], act[:, 7:10]], axis=-1)  # (L, 6)
    arm_vel = np.zeros_like(arm_xyz)
    arm_vel[1:] = (arm_xyz[1:] - arm_xyz[:-1]) * 50.0
    arm_vel = np.clip(arm_vel, -5.0, 5.0)
    # Normalized time progress [0, 1]
    t_norm = np.linspace(0.0, 1.0, L, dtype=np.float32)[:, None]
    feats = np.concatenate([jp, act[:, :16], base_vel, arm_vel, t_norm], axis=-1)  # 33+16+3+6+1 = 59
    return feats


class BiGRUStageSegmenter(nn.Module):
    """Bidirectional GRU sequence tagger for offline trajectory slicing into 6 monotonic stages."""

    def __init__(self, in_dim: int = 59, hidden_dim: int = 128, num_stages: int = 6):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.gru = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        self.head = nn.Linear(hidden_dim * 2, num_stages)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(self.norm(x))
        out, _ = self.gru(h)
        return self.head(out)


def monotonic_viterbi_decode(log_probs: np.ndarray) -> list[int]:
    """Decode exact monotonic boundaries [0, b0, b1, b2, b3, b4, L] for stages 0..5 in O(K * L)."""
    L, K = log_probs.shape
    assert K == 6
    dp = np.full((L, K), -1e18, dtype=np.float64)
    back = np.zeros((L, K), dtype=np.int32)
    dp[0, 0] = float(log_probs[0, 0])
    for t in range(1, L):
        for k in range(K):
            stay = dp[t - 1, k]
            step = dp[t - 1, k - 1] if k > 0 else -1e18
            if step > stay:
                dp[t, k] = step + float(log_probs[t, k])
                back[t, k] = k - 1
            else:
                dp[t, k] = stay + float(log_probs[t, k])
                back[t, k] = k

    # End in final stage K-1 (or best reachable if truncated)
    states = np.zeros(L, dtype=np.int32)
    states[L - 1] = K - 1 if dp[L - 1, K - 1] > -1e15 else int(np.argmax(dp[L - 1]))
    for t in range(L - 1, 0, -1):
        states[t - 1] = back[t, states[t]]

    boundaries = [0]
    for k in range(1, K):
        idxs = np.where(states >= k)[0]
        b = int(idxs[0]) if len(idxs) > 0 else L
        boundaries.append(b)
    boundaries.append(L)
    for i in range(1, len(boundaries)):
        if boundaries[i] <= boundaries[i - 1]:
            boundaries[i] = min(boundaries[i - 1] + 1, L)
    return boundaries


def boundaries_to_labels(boundaries: list[int], length: int) -> np.ndarray:
    labels = np.zeros(length, dtype=np.int64)
    for s_idx in range(6):
        start = min(boundaries[s_idx], length)
        end = min(boundaries[s_idx + 1], length)
        labels[start:end] = s_idx
    if boundaries[-1] < length:
        labels[boundaries[-1] :] = 5
    return labels


def extract_hdf5_from_tar(tar_path: Path, out_h5_path: Path) -> Path:
    """Stream-extract ONLY `galbot_success.hdf5` from a batch2 `.tar.gz` archive (skips broken 90MB galbot.zip)."""
    out_h5_path.parent.mkdir(parents=True, exist_ok=True)
    if out_h5_path.exists() and out_h5_path.stat().st_size > 1024:
        return out_h5_path
    tmp_path = out_h5_path.with_suffix(".hdf5.tmp")
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if member.name.endswith("galbot_success.hdf5"):
                src = tf.extractfile(member)
                assert src is not None
                with open(tmp_path, "wb") as dst:
                    while True:
                        chunk = src.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)
                os.replace(tmp_path, out_h5_path)
                return out_h5_path
    raise FileNotFoundError(f"galbot_success.hdf5 not found inside {tar_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ECM2027 6-stage dataset slicer")
    parser.add_argument("--verify-h5", type=str, default="", help="Verify single galbot_success.hdf5")
    args = parser.parse_args()

    if args.verify_h5:
        info = slice_hdf5_ground_truth(args.verify_h5)
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
