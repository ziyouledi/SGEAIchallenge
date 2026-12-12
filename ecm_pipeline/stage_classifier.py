"""Standalone 3-Camera Visual Stage & Completion Classifier for Dual-Vote Switching & Failure Retry."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

from ecm_pipeline.dataset import (
    CAMERA_KEYS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    convert_action20_to_action19,
    decode_single_frame_av,
)
from ecm_pipeline.slicer import KINEMATIC_JOINT_INDICES, STAGE_NAMES

V2_STAGE_NAMES = (
    "v2_s0_open_lid",
    "v2_s1_extract_and_pack",
    "v2_s2_pickup_sponge",
    "v2_s3_wipe_five_faces",
    "v2_s4_install_new_part",
    "v2_s5_close_lid",
)


class MultiCameraStageClassifier(nn.Module):
    """Predicts active physical stage (0..5) and current-stage completion logit from 3 RGB views + proprio."""

    def __init__(self, proprio_dim: int = 52, num_stages: int = 6, d_model: int = 256, pretrained: bool = True):
        super().__init__()
        self.num_stages = num_stages
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tvm.resnet18(weights=weights)
        self.visual_trunk = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        # Spatial attention pooling per camera (keeps fine object cues like sponge in gripper / lid angle!)
        self.attn_conv = nn.Conv2d(512, 1, kernel_size=1)
        self.cam_proj = nn.Linear(512 * 3, d_model)
        self.prop_proj = nn.Sequential(
            nn.Linear(proprio_dim, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(d_model + 128),
            nn.Linear(d_model + 128, d_model),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.stage_head = nn.Linear(d_model, num_stages)
        self.done_head = nn.Linear(d_model, 1)

    def forward(self, images: torch.Tensor, proprio: torch.Tensor) -> dict[str, torch.Tensor]:
        B, Cams, C, H, W = images.shape
        feat = self.visual_trunk(images.reshape(B * Cams, C, H, W))  # (B*3, 512, 7, 7)
        attn = torch.softmax(self.attn_conv(feat).flatten(2), dim=-1)  # (B*3, 1, 49)
        pooled = (feat.flatten(2) * attn).sum(dim=-1).reshape(B, Cams * 512)
        v = F.gelu(self.cam_proj(pooled))
        p = self.prop_proj(proprio)
        h = self.fusion(torch.cat([v, p], dim=-1))
        return {
            "stage_logits": self.stage_head(h),
            "done_logit": self.done_head(h),
        }


class GlobalStageClassifierDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        norm_stats_path: str | Path,
        stage_names: tuple[str, ...],
        sample_stride: int = 10,
        is_val: bool = False,
        val_ratio: float = 0.1,
        use_prev_action: bool = False,
        proprio_dropout: float = 0.20,
    ):
        super().__init__()
        manifest: dict[str, Any] = json.loads(Path(manifest_path).read_text())
        stats = json.loads(Path(norm_stats_path).read_text())
        ep_items = sorted(manifest.items())
        n_val = max(1, int(round(len(ep_items) * val_ratio)))
        selected = ep_items[-n_val:] if is_val else ep_items[:-n_val]

        self.is_val = is_val
        self.use_prev_action = use_prev_action
        self.proprio_dropout = float(proprio_dropout)
        self.proprio_mean = np.array(stats["proprio_33_mean"], dtype=np.float32)
        self.proprio_std = np.array(stats["proprio_33_std"], dtype=np.float32)
        self.act_mean = np.array(stats["action_19_mean"], dtype=np.float32)
        self.act_std = np.array(stats["action_19_std"], dtype=np.float32)

        self.episodes: list[dict[str, Any]] = []
        self.samples: list[tuple[int, int, int, float]] = []  # (ep_idx, frame_t, stage_id, done_target)

        for _, ep_info in selected:
            ep_dir = Path(ep_info["episode_dir"])
            pq_file = ep_dir / "data/chunk-000/file-000.parquet"
            if not pq_file.exists():
                continue
            videos = [ep_dir / "videos" / ck / "chunk-000/file-000.mp4" for ck in CAMERA_KEYS]
            if not all(v.exists() for v in videos):
                continue

            table = pq.read_table(pq_file)
            jp77 = np.stack(table["observation.state"].to_numpy()).astype(np.float32)
            act20 = np.stack(table["action"].to_numpy()).astype(np.float32)
            kin33 = jp77[:, KINEMATIC_JOINT_INDICES]
            act19 = convert_action20_to_action19(act20)
            L = len(kin33)

            ep_idx = len(self.episodes)
            self.episodes.append(
                {
                    "kin33": kin33,
                    "act19": act19,
                    "videos": [str(v) for v in videos],
                }
            )

            stages_dict = ep_info["stages"]
            for s_idx, s_name in enumerate(stage_names):
                if s_name not in stages_dict:
                    continue
                st = max(0, int(stages_dict[s_name]["start"]))
                en = min(L, int(stages_dict[s_name]["end"]))
                if en - st < 5:
                    continue
                # Denser sampling near stage completion boundary so transition frames are well-represented!
                step = max(3, sample_stride // 2) if (en - st) < 350 else sample_stride
                for t in range(st, en, step):
                    rem = en - 1 - t
                    done_y = 1.0 if rem <= 25 else (float(55 - rem) / 30.0 if rem <= 55 else 0.0)
                    self.samples.append((ep_idx, t, s_idx, done_y))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, t, s_idx, done_y = self.samples[idx]
        ep = self.episodes[ep_idx]
        imgs = []
        for vp in ep["videos"]:
            rgb = decode_single_frame_av(vp, t, out_hw=(224, 224))
            imgs.append(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
        arr = np.stack(imgs, axis=0)
        if not self.is_val:
            alpha = np.random.uniform(0.85, 1.15)
            beta = np.random.uniform(-0.06, 0.06)
            arr = np.clip(arr * alpha + beta, 0.0, 1.0)
        arr = (arr - IMAGENET_MEAN[None]) / IMAGENET_STD[None]

        kin_norm = (ep["kin33"][t] - self.proprio_mean) / self.proprio_std
        if self.use_prev_action:
            prev_act_norm = (
                ((ep["act19"][t - 1] - self.act_mean) / self.act_std) if t > 0 else np.zeros(19, dtype=np.float32)
            )
            full_prop = np.concatenate([kin_norm, prev_act_norm], axis=-1).astype(np.float32)
        else:
            full_prop = kin_norm.astype(np.float32)

        if not self.is_val and self.proprio_dropout > 0.0 and np.random.rand() < self.proprio_dropout:
            # Drop proprio randomly so the classifier relies primarily on visual scene state!
            proprio = np.zeros_like(full_prop)
        else:
            proprio = full_prop

        return {
            "images": torch.from_numpy(arr),
            "proprio": torch.from_numpy(proprio),
            "stage_id": torch.tensor(s_idx, dtype=torch.long),
            "done_target": torch.tensor([done_y], dtype=torch.float32),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Standalone 3-Camera Visual Stage Classifier")
    parser.add_argument("--data-root", type=str, default="/home/x/xiaox/data/ecm2027_sim_track")
    parser.add_argument("--sliced-subdir", type=str, default="sliced_full")
    parser.add_argument("--scheme", type=str, choices=["v1", "v2"], default="v2")
    parser.add_argument("--out-dir", type=str, default="/home/x/xiaox/data/ecm2027_sim_track/checkpoints/stage_classifier_v2")
    parser.add_argument("--sample-stride", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--use-prev-action", action="store_true", default=False)
    parser.add_argument("--proprio-dropout", type=float, default=0.20)
    parser.add_argument("--resume", action="store_true", default=False)
    args = parser.parse_args()

    os.environ.setdefault("TORCH_HOME", str(Path(args.data_root) / "torch_hub"))
    sliced_dir = Path(args.data_root) / args.sliced_subdir
    manifest_file = sliced_dir / ("v2_manifest.json" if args.scheme == "v2" else "sliced_manifest.json")
    norm_stats_file = sliced_dir / "norm_stats.json"
    stage_names = V2_STAGE_NAMES if args.scheme == "v2" else STAGE_NAMES
    proprio_dim = 52 if args.use_prev_action else 33

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_stats = json.loads(norm_stats_file.read_text())

    train_ds = GlobalStageClassifierDataset(
        manifest_file,
        norm_stats_file,
        stage_names,
        sample_stride=args.sample_stride,
        is_val=False,
        use_prev_action=args.use_prev_action,
        proprio_dropout=args.proprio_dropout,
    )
    val_ds = GlobalStageClassifierDataset(
        manifest_file,
        norm_stats_file,
        stage_names,
        sample_stride=args.sample_stride * 2,
        is_val=True,
        use_prev_action=args.use_prev_action,
        proprio_dropout=0.0,
    )
    print(
        f"[Classifier] scheme={args.scheme} | proprio_dim={proprio_dim} (use_prev_action={args.use_prev_action}) | "
        f"train={len(train_ds)} samples | val={len(val_ds)} samples",
        flush=True,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=max(2, args.num_workers // 2), pin_memory=True, persistent_workers=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model = MultiCameraStageClassifier(proprio_dim=proprio_dim, num_stages=len(stage_names), pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    start_epoch = 0
    best_acc = 0.0
    history = []
    latest_ckpt = out_dir / "latest.pt"
    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            sched.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_acc = float(ckpt.get("best_val_acc", ckpt.get("val_acc", 0.0)))
        metrics_file = out_dir / "metrics.json"
        if metrics_file.exists():
            history = json.loads(metrics_file.read_text())
        print(f"[Classifier] Resumed from epoch {start_epoch}/{args.epochs} (best_acc={best_acc*100:.2f}%)", flush=True)
        if start_epoch >= args.epochs:
            print(f"[Classifier] Already completed {start_epoch}/{args.epochs} epochs, exiting cleanly.", flush=True)
            return

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0
        for batch in train_loader:
            imgs = batch["images"].to(device, non_blocking=True)
            prop = batch["proprio"].to(device, non_blocking=True)
            sid = batch["stage_id"].to(device, non_blocking=True)
            dtgt = batch["done_target"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                out = model(imgs, prop)
                ce = F.cross_entropy(out["stage_logits"], sid)
                bce = F.binary_cross_entropy_with_logits(out["done_logit"], dtgt)
                loss = ce + 0.4 * bce
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tr_loss += float(loss.item()) * len(sid)
            tr_correct += int((out["stage_logits"].argmax(dim=-1) == sid).sum().item())
            tr_total += len(sid)
        sched.step()

        model.eval()
        val_correct = 0
        val_total = 0
        val_done_bce = 0.0
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["images"].to(device, non_blocking=True)
                prop = batch["proprio"].to(device, non_blocking=True)
                sid = batch["stage_id"].to(device, non_blocking=True)
                dtgt = batch["done_target"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    out = model(imgs, prop)
                    bce = F.binary_cross_entropy_with_logits(out["done_logit"], dtgt)
                val_correct += int((out["stage_logits"].argmax(dim=-1) == sid).sum().item())
                val_done_bce += float(bce.item()) * len(sid)
                val_total += len(sid)

        tr_acc = tr_correct / max(1, tr_total)
        val_acc = val_correct / max(1, val_total)
        v_bce = val_done_bce / max(1, val_total)
        dt_s = time.time() - t0
        print(
            f"[StageClf | Ep {epoch+1:02d}/{args.epochs:02d}] "
            f"tr_acc={tr_acc*100:.2f}% | val_acc={val_acc*100:.2f}% val_done_bce={v_bce:.4f} ({dt_s:.1f}s)",
            flush=True,
        )
        history.append({"epoch": epoch, "train_acc": round(tr_acc, 5), "val_acc": round(val_acc, 5), "val_done_bce": round(v_bce, 5)})
        new_best = max(best_acc, val_acc)
        payload = {
            "scheme": args.scheme,
            "stage_names": stage_names,
            "proprio_dim": proprio_dim,
            "use_prev_action": args.use_prev_action,
            "epoch": epoch,
            "val_acc": val_acc,
            "best_val_acc": new_best,
            "norm_stats": norm_stats,
            "model_state_dict": model.state_dict(),
        }
        latest_payload = {
            **payload,
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": sched.state_dict(),
        }
        torch.save(latest_payload, out_dir / "latest.pt")
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(payload, out_dir / "best.pt")
        (out_dir / "metrics.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
