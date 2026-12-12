"""Multi-camera LeRobot_v30 Stage Dataset for ACT / Imitation Learning."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from ecm_pipeline.slicer import KINEMATIC_JOINT_INDICES

CAMERA_KEYS = (
    "observation.images.first_person_camera_rgb",
    "observation.images.left_hand_camera_rgb",
    "observation.images.right_hand_camera_rgb",
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def convert_action20_to_action19(act20: np.ndarray) -> np.ndarray:
    """Convert legacy 20-dim wheel action to native 19-dim [left(7), right(7), lgrip, rgrip, vx, vy, wz]."""
    w1, w2, w3, w4 = act20[..., 16], act20[..., 17], act20[..., 18], act20[..., 19]
    vx = (w1 + w2 + w3 + w4) / 4.0
    vy = (-w1 + w2 + w3 - w4) / 4.0
    wz = (-w1 + w2 - w3 + w4) / 4.0
    base = np.stack([vx, vy, wz], axis=-1)
    return np.concatenate([act20[..., :16], base], axis=-1).astype(np.float32)


def decode_single_frame_av(video_path: str | Path, frame_idx: int, out_hw: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Fast keyframe-seeking H.264 single-frame RGB decoder returning uint8 (H, W, 3)."""
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or 30.0)
        tb = float(stream.time_base) if stream.time_base is not None else (1.0 / 30000.0)
        target_sec = max(0.0, frame_idx / fps)
        target_pts = int(round(target_sec / tb))
        if frame_idx > 2:
            container.seek(max(0, target_pts), stream=stream, backward=True, any_frame=False)

        chosen = None
        for frame in container.decode(stream):
            chosen = frame
            if frame.pts is not None:
                # Allow half-frame tolerance
                if (frame.pts * tb) >= (target_sec - 0.5 / fps):
                    break
        if chosen is None:
            # Fallback decode first frame
            container.seek(0)
            for frame in container.decode(stream):
                chosen = frame
                break
        assert chosen is not None, f"Failed to decode frame {frame_idx} from {video_path}"
        img = chosen.to_ndarray(format="rgb24")
        if (img.shape[0], img.shape[1]) != out_hw:
            img = cv2.resize(img, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_AREA)
        return img


class ChamberStageACTDataset(Dataset):
    """Per-stage dataset yielding (images [3,3,224,224], proprio [52], action_chunk [K,19], is_pad [K], done_target [1])."""

    def __init__(
        self,
        stage_index_path: str | Path,
        norm_stats_path: str | Path,
        chunk_size: int = 50,
        sample_stride: int = 2,
        image_hw: tuple[int, int] = (224, 224),
        augment: bool = True,
        spatial_aug: bool = False,
        pre_pad_frames: int = 0,
        post_pad_frames: int = 0,
        is_val: bool = False,
        val_ratio: float = 0.1,
        use_prev_action: bool = False,
    ):
        super().__init__()
        all_entries: list[dict[str, Any]] = json.loads(Path(stage_index_path).read_text())
        stats = json.loads(Path(norm_stats_path).read_text())

        n_val = max(1, int(round(len(all_entries) * val_ratio))) if len(all_entries) > 4 else 1
        entries = all_entries[-n_val:] if is_val else all_entries[:-n_val]
        if not entries:
            entries = all_entries

        self.chunk_size = chunk_size
        self.image_hw = image_hw
        self.augment = augment and (not is_val)
        self.spatial_aug = spatial_aug and (not is_val)
        self.pre_pad_frames = max(0, int(pre_pad_frames))
        self.post_pad_frames = max(0, int(post_pad_frames))
        self.use_prev_action = use_prev_action

        self.proprio_mean = np.array(stats["proprio_33_mean"], dtype=np.float32)
        self.proprio_std = np.array(stats["proprio_33_std"], dtype=np.float32)
        self.act_mean = np.array(stats["action_19_mean"], dtype=np.float32)
        self.act_std = np.array(stats["action_19_std"], dtype=np.float32)

        # Cache low-dimensional Parquet trajectories in RAM (~2 MB per episode)
        self.episodes: list[dict[str, Any]] = []
        self.samples: list[tuple[int, int]] = []  # (ep_local_idx, frame_t)

        for entry in entries:
            ep_dir = Path(entry["episode_dir"])
            pq_file = ep_dir / "data" / "chunk-000" / "file-000.parquet"
            if not pq_file.exists():
                continue
            table = pq.read_table(pq_file)
            jp77 = np.stack(table["observation.state"].to_numpy()).astype(np.float32)
            act20 = np.stack(table["action"].to_numpy()).astype(np.float32)
            kin33 = jp77[:, KINEMATIC_JOINT_INDICES]
            act19 = convert_action20_to_action19(act20)

            pad_pre = 0 if is_val else self.pre_pad_frames
            pad_post = 0 if is_val else self.post_pad_frames
            s_start = max(0, int(entry["start"]) - pad_pre)
            s_end = min(len(kin33), int(entry["end"]) + pad_post)
            if s_end - s_start < 5:
                continue

            videos = [
                ep_dir / "videos" / cam_key / "chunk-000" / "file-000.mp4"
                for cam_key in CAMERA_KEYS
            ]
            if not all(v.exists() for v in videos):
                continue

            ep_idx = len(self.episodes)
            self.episodes.append(
                {
                    "kin33": kin33,
                    "act19": act19,
                    "start": s_start,
                    "end": s_end,
                    "videos": [str(v) for v in videos],
                }
            )
            for t in range(s_start, s_end, sample_stride):
                self.samples.append((ep_idx, t))

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_images(self, imgs: np.ndarray) -> np.ndarray:
        # imgs: float32 in [0, 1], shape (3, 3, H, W)
        if self.spatial_aug and np.random.rand() < 0.80:
            _, _, H, W = imgs.shape
            pad = max(4, int(round(0.05 * H)))  # +-5% (~11px) random translation/crop jitter
            padded = np.pad(imgs, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="edge")
            cropped = np.empty_like(imgs)
            for c_i in range(imgs.shape[0]):
                y0 = np.random.randint(0, 2 * pad + 1)
                x0 = np.random.randint(0, 2 * pad + 1)
                cropped[c_i] = padded[c_i, :, y0 : y0 + H, x0 : x0 + W]
            imgs = cropped
        # Mild brightness/contrast + per-channel white-balance jitter invariant across the 3 cameras
        alpha = np.random.uniform(0.86, 1.14)
        ch_gain = np.random.uniform(0.95, 1.05, size=(1, 3, 1, 1)).astype(np.float32)
        beta = np.random.uniform(-0.05, 0.05)
        imgs = np.clip(imgs * (alpha * ch_gain) + beta, 0.0, 1.0)
        return imgs

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, t = self.samples[idx]
        ep = self.episodes[ep_idx]
        s_start, s_end = ep["start"], ep["end"]

        # 1. Decode 3 RGB cameras at frame t
        cam_imgs = []
        for v_path in ep["videos"]:
            rgb = decode_single_frame_av(v_path, t, out_hw=self.image_hw)
            cam_imgs.append(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
        imgs = np.stack(cam_imgs, axis=0)  # (3, 3, H, W)
        if self.augment:
            imgs = self._augment_images(imgs)
        imgs = (imgs - IMAGENET_MEAN[None]) / IMAGENET_STD[None]

        # 2. Proprioception: pure 33 kinematic joints (avoids prev_action copycat freezing!)
        kin_norm = (ep["kin33"][t] - self.proprio_mean) / self.proprio_std
        if self.use_prev_action:
            if t > 0:
                prev_act = ep["act19"][t - 1]
                prev_act_norm = (prev_act - self.act_mean) / self.act_std
            else:
                prev_act_norm = np.zeros(19, dtype=np.float32)
            proprio = np.concatenate([kin_norm, prev_act_norm], axis=-1).astype(np.float32)  # (52,)
        else:
            proprio = kin_norm.astype(np.float32)  # (33,)

        # 3. Target action chunk [t : t + K] clamped at stage end `s_end` so sub-policy holds steady at stage boundary!
        avail_end = min(t + self.chunk_size, s_end)
        raw_chunk = ep["act19"][t:avail_end]
        valid_len = len(raw_chunk)
        chunk = np.zeros((self.chunk_size, 19), dtype=np.float32)
        is_pad = np.ones(self.chunk_size, dtype=bool)
        chunk[:valid_len] = raw_chunk
        is_pad[:valid_len] = False
        if valid_len < self.chunk_size:
            # Hold final target pose & zero base velocity at stage completion
            hold_act = raw_chunk[-1].copy()
            hold_act[16:19] = 0.0
            chunk[valid_len:] = hold_act

        chunk_norm = (chunk - self.act_mean[None]) / self.act_std[None]

        # 4. Smooth stage-completion target in [0, 1]: ramps from 0 at (s_end - 50) to 1.0 in last 25 steps
        rem = s_end - 1 - t
        if rem <= 25:
            done_target = 1.0
        elif rem <= 55:
            done_target = float(55 - rem) / 30.0
        else:
            done_target = 0.0

        return {
            "images": torch.from_numpy(imgs),
            "proprio": torch.from_numpy(proprio),
            "actions_norm": torch.from_numpy(chunk_norm),
            "is_pad": torch.from_numpy(is_pad),
            "done_target": torch.tensor([done_target], dtype=torch.float32),
        }
