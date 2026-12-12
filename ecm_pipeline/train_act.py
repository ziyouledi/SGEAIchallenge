"""Train per-stage Multi-Camera ACT baseline policy on sliced LeRobot_v30 demonstrations."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ecm_pipeline.act_model import MultiCameraACTPolicy
from ecm_pipeline.dataset import ChamberStageACTDataset
from ecm_pipeline.slicer import STAGE_NAMES
from ecm_pipeline.stage_classifier import V2_STAGE_NAMES


def compute_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    kl_weight: float = 10.0,
    done_weight: float = 0.25,
    gripper_bce_weight: float = 0.0,
    eef_aux_weight: float = 0.0,
    act_mean_t: torch.Tensor | None = None,
    act_std_t: torch.Tensor | None = None,
    proprio_keep_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    pred = out["pred_actions_norm"]  # (B, K, 19)
    target = batch["actions_norm"]  # (B, K, 19)
    is_pad = batch["is_pad"]  # (B, K)
    valid_mask = (~is_pad).unsqueeze(-1).to(pred.dtype)  # (B, K, 1)

    l1_all = F.l1_loss(pred, target, reduction="none")
    denom = torch.clamp(valid_mask.sum() * pred.shape[-1], min=1.0)
    l1_loss = (l1_all * valid_mask).sum() / denom

    done_loss = F.binary_cross_entropy_with_logits(out["done_logit"], batch["done_target"])
    kl_loss = out["kl_loss"]

    grip_bce = torch.zeros((), dtype=pred.dtype, device=pred.device)
    if gripper_bce_weight > 0.0 and act_mean_t is not None and act_std_t is not None:
        pred_raw_grip = pred[..., 14:16] * act_std_t[..., 14:16] + act_mean_t[..., 14:16]
        tgt_raw_grip = target[..., 14:16] * act_std_t[..., 14:16] + act_mean_t[..., 14:16]
        tgt_grip_open = (tgt_raw_grip >= 0.0).to(pred.dtype)
        grip_bce_all = F.binary_cross_entropy_with_logits(pred_raw_grip * 3.0, tgt_grip_open, reduction="none")
        grip_denom = torch.clamp(valid_mask.sum() * 2.0, min=1.0)
        grip_bce = (grip_bce_all * valid_mask).sum() / grip_denom

    eef_aux = torch.zeros((), dtype=pred.dtype, device=pred.device)
    if eef_aux_weight > 0.0 and "pred_eef6_norm" in out:
        eef6_tgt = target[:, 0, [0, 1, 2, 7, 8, 9]]
        eef_err = F.l1_loss(out["pred_eef6_norm"], eef6_tgt, reduction="none").mean(dim=-1, keepdim=True)
        if proprio_keep_mask is not None:
            k_denom = torch.clamp(proprio_keep_mask.sum(), min=1.0)
            eef_aux = (eef_err * proprio_keep_mask).sum() / k_denom
        else:
            eef_aux = eef_err.mean()

    total = (
        l1_loss
        + kl_weight * kl_loss
        + done_weight * done_loss
        + gripper_bce_weight * grip_bce
        + eef_aux_weight * eef_aux
    )
    metrics = {
        "loss": float(total.item()),
        "l1": float(l1_loss.item()),
        "kl": float(kl_loss.item()),
        "done_bce": float(done_loss.item()),
        "grip_bce": float(grip_bce.item()),
        "eef_aux": float(eef_aux.item()),
    }
    return total, metrics


def train_one_stage(args: argparse.Namespace, stage_id: int) -> None:
    stage_names = V2_STAGE_NAMES if args.scheme == "v2" else STAGE_NAMES
    stage_name = stage_names[stage_id]
    sliced_dir = Path(args.data_root) / args.sliced_subdir
    stage_index_path = sliced_dir / f"{stage_name}_index.json"
    norm_stats_path = sliced_dir / "norm_stats.json"
    assert stage_index_path.exists(), f"Missing {stage_index_path}"
    assert norm_stats_path.exists(), f"Missing {norm_stats_path}"

    out_dir = Path(args.ckpt_root) / f"stage_{stage_id}_{stage_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_stats = json.loads(norm_stats_path.read_text())

    os.environ.setdefault("TORCH_HOME", str(Path(args.data_root) / "torch_hub"))

    print(f"\n==========================================", flush=True)
    print(f"[Train ACT] Stage {stage_id}: {stage_name}", flush=True)
    print(f"==========================================", flush=True)

    train_ds = ChamberStageACTDataset(
        stage_index_path=stage_index_path,
        norm_stats_path=norm_stats_path,
        chunk_size=args.chunk_size,
        sample_stride=args.sample_stride,
        augment=True,
        spatial_aug=args.spatial_aug,
        pre_pad_frames=args.pre_pad_frames,
        post_pad_frames=args.post_pad_frames,
        is_val=False,
        use_prev_action=args.use_prev_action,
    )
    val_ds = ChamberStageACTDataset(
        stage_index_path=stage_index_path,
        norm_stats_path=norm_stats_path,
        chunk_size=args.chunk_size,
        sample_stride=max(4, args.sample_stride * 2),
        augment=False,
        spatial_aug=False,
        pre_pad_frames=0,
        post_pad_frames=0,
        is_val=True,
        use_prev_action=args.use_prev_action,
    )
    print(
        f"[Dataset] train_episodes={len(train_ds.episodes)} ({len(train_ds)} samples) | "
        f"val_episodes={len(val_ds.episodes)} ({len(val_ds)} samples)",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        drop_last=(len(train_ds) >= args.batch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(2, args.num_workers // 2),
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    proprio_dim = 52 if args.use_prev_action else 33
    model_cfg = {
        "proprio_dim": proprio_dim,
        "action_dim": 19,
        "chunk_size": args.chunk_size,
        "d_model": args.d_model,
        "nhead": 8,
        "num_encoder_layers": 4,
        "num_decoder_layers": 4,
        "dim_feedforward": args.d_model * 4,
        "latent_dim": 32,
        "num_cameras": 3,
        "backbone_name": args.backbone,
    }
    model = MultiCameraACTPolicy(**model_cfg, pretrained_backbone=True).to(device)

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("visual_trunk.") and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("visual_trunk.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.1},
            {"params": other_params, "lr": args.lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    start_epoch = 0
    best_val_l1 = float("inf")
    latest_ckpt = out_dir / "latest.pt"
    history: list[dict[str, float]] = []
    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_l1 = float(ckpt.get("best_val_l1", best_val_l1))
        metrics_file = out_dir / "metrics.json"
        if metrics_file.exists():
            history = json.loads(metrics_file.read_text())
        print(f"[Resume] Loaded {latest_ckpt} at epoch {start_epoch}, best_val_l1={best_val_l1:.4f}", flush=True)
    elif args.init_ckpt_root:
        init_file = Path(args.init_ckpt_root) / f"stage_{stage_id}_{stage_name}" / "latest.pt"
        if not init_file.exists():
            init_file = Path(args.init_ckpt_root) / f"stage_{stage_id}_{stage_name}" / "best.pt"
        if init_file.exists():
            init_ckpt = torch.load(init_file, map_location=device, weights_only=False)
            src_sd = init_ckpt["model_state_dict"]
            dst_sd = model.state_dict()
            matched = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
            model.load_state_dict(matched, strict=False)
            print(
                f"[WarmStart] Initialized {len(matched)}/{len(dst_sd)} tensors from {init_file}",
                flush=True,
            )

    act_mean_t = torch.tensor(norm_stats["action_19_mean"], dtype=torch.float32, device=device).view(1, 1, 19)
    act_std_t = torch.tensor(norm_stats["action_19_std"], dtype=torch.float32, device=device).view(1, 1, 19)

    for epoch in range(start_epoch, args.epochs):
        t_ep = time.time()
        model.train()
        tr_sums = {"loss": 0.0, "l1": 0.0, "kl": 0.0, "done_bce": 0.0, "grip_bce": 0.0, "eef_aux": 0.0}
        tr_steps = 0

        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            keep_mask = None
            if args.proprio_dropout > 0.0:
                # Per-sample WHOLE-VECTOR proprio dropout (preserves exact 7-DoF arm kinematics when kept!)
                keep_mask = (
                    torch.rand((batch["proprio"].shape[0], 1), device=device) >= args.proprio_dropout
                ).to(batch["proprio"].dtype)
                batch["proprio"] = batch["proprio"] * keep_mask
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                out = model(
                    images=batch["images"],
                    proprio=batch["proprio"],
                    actions_norm=batch["actions_norm"],
                    is_pad=batch["is_pad"],
                )
                loss, m = compute_loss(
                    out,
                    batch,
                    kl_weight=args.kl_weight,
                    gripper_bce_weight=args.gripper_bce_weight,
                    eef_aux_weight=args.eef_aux_weight,
                    act_mean_t=act_mean_t,
                    act_std_t=act_std_t,
                    proprio_keep_mask=keep_mask,
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            for k in tr_sums:
                tr_sums[k] += m[k]
            tr_steps += 1

        scheduler.step()

        # Validation
        model.eval()
        val_l1_sum = 0.0
        val_done_sum = 0.0
        val_grip_sum = 0.0
        val_steps = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    out = model(images=batch["images"], proprio=batch["proprio"])
                    _, m = compute_loss(
                        out,
                        batch,
                        kl_weight=0.0,
                        gripper_bce_weight=args.gripper_bce_weight,
                        act_mean_t=act_mean_t,
                        act_std_t=act_std_t,
                    )
                val_l1_sum += m["l1"]
                val_done_sum += m["done_bce"]
                val_grip_sum += m["grip_bce"]
                val_steps += 1

        tr_avg = {k: v / max(1, tr_steps) for k, v in tr_sums.items()}
        val_l1 = val_l1_sum / max(1, val_steps)
        val_done = val_done_sum / max(1, val_steps)
        val_grip = val_grip_sum / max(1, val_steps)
        dt_ep = time.time() - t_ep

        rec = {
            "epoch": epoch,
            "train_loss": round(tr_avg["loss"], 5),
            "train_l1": round(tr_avg["l1"], 5),
            "train_kl": round(tr_avg["kl"], 5),
            "train_done_bce": round(tr_avg["done_bce"], 5),
            "train_grip_bce": round(tr_avg["grip_bce"], 5),
            "train_eef_aux": round(tr_avg["eef_aux"], 5),
            "val_l1": round(val_l1, 5),
            "val_done_bce": round(val_done, 5),
            "val_grip_bce": round(val_grip, 5),
            "sec": round(dt_ep, 2),
        }
        history.append(rec)
        print(
            f"[Stage {stage_id} | Ep {epoch+1:03d}/{args.epochs:03d}] "
            f"tr_l1={tr_avg['l1']:.4f} grip={tr_avg['grip_bce']:.4f} eef={tr_avg['eef_aux']:.4f} done={tr_avg['done_bce']:.4f} | "
            f"val_l1={val_l1:.4f} val_grip={val_grip:.4f} val_done={val_done:.4f} ({dt_ep:.1f}s)",
            flush=True,
        )

        payload = {
            "stage_id": stage_id,
            "stage_name": stage_name,
            "epoch": epoch,
            "best_val_l1": min(best_val_l1, val_l1),
            "val_l1": val_l1,
            "model_cfg": model_cfg,
            "norm_stats": norm_stats,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        torch.save(payload, latest_ckpt)
        if val_l1 <= best_val_l1:
            best_val_l1 = val_l1
            # Save inference-light best checkpoint (without optimizer state)
            best_payload = {k: v for k, v in payload.items() if not k.endswith("_state_dict") or k == "model_state_dict"}
            torch.save(best_payload, out_dir / "best.pt")

        (out_dir / "metrics.json").write_text(json.dumps(history, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Multi-Camera ACT baseline per stage")
    parser.add_argument("--data-root", type=str, default="/home/x/xiaox/data/ecm2027_sim_track")
    parser.add_argument("--sliced-subdir", type=str, default="sliced")
    parser.add_argument("--scheme", type=str, choices=["v1", "v2"], default="v1")
    parser.add_argument("--backbone", type=str, choices=["resnet18", "resnet34"], default="resnet18")
    parser.add_argument("--ckpt-root", type=str, default="/home/x/xiaox/data/ecm2027_sim_track/checkpoints/baseline_act")
    parser.add_argument("--stages", type=str, default="0,1,2,3,4,5")
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--sample-stride", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=10.0)
    parser.add_argument("--proprio-dropout", type=float, default=0.0)
    parser.add_argument("--gripper-bce-weight", type=float, default=0.0)
    parser.add_argument("--eef-aux-weight", type=float, default=0.0)
    parser.add_argument("--spatial-aug", action="store_true", default=False)
    parser.add_argument("--pre-pad-frames", type=int, default=0)
    parser.add_argument("--post-pad-frames", type=int, default=0)
    parser.add_argument("--init-ckpt-root", type=str, default="")
    parser.add_argument("--use-prev-action", action="store_true", default=False)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    stage_ids = [int(s.strip()) for s in args.stages.split(",") if s.strip()]
    for sid in stage_ids:
        train_one_stage(args, sid)


if __name__ == "__main__":
    main()
