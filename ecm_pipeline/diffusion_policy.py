"""Multi-Camera FiLM-Conditioned 1D-UNet Diffusion Policy (DDPM train / DDIM eval) for ECM 2027."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.models as tvm

from ecm_pipeline.dataset import ChamberStageACTDataset
from ecm_pipeline.slicer import STAGE_NAMES
from ecm_pipeline.stage_classifier import V2_STAGE_NAMES


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=x.device, dtype=torch.float32) * -emb)
        emb = x[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class CondResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad), nn.GroupNorm(8, out_ch), nn.Mish())
        self.conv2 = nn.Sequential(nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad), nn.GroupNorm(8, out_ch), nn.Mish())
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        scale, bias = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)
        h = self.conv2(h)
        return h + self.skip(x)


class ConditionalUNet1D(nn.Module):
    def __init__(self, action_dim: int = 19, cond_dim: int = 512, base_ch: int = 256):
        super().__init__()
        t_dim = 128
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(t_dim), nn.Linear(t_dim, t_dim * 2), nn.Mish(), nn.Linear(t_dim * 2, t_dim))
        full_cond = cond_dim + t_dim

        self.in_conv = nn.Conv1d(action_dim, base_ch, kernel_size=3, padding=1)
        self.down1 = CondResBlock1D(base_ch, base_ch, full_cond)
        self.ds1 = nn.Conv1d(base_ch, base_ch, kernel_size=3, stride=2, padding=1)
        self.down2 = CondResBlock1D(base_ch, base_ch * 2, full_cond)
        self.ds2 = nn.Conv1d(base_ch * 2, base_ch * 2, kernel_size=3, stride=2, padding=1)

        self.mid1 = CondResBlock1D(base_ch * 2, base_ch * 2, full_cond)
        self.mid2 = CondResBlock1D(base_ch * 2, base_ch * 2, full_cond)

        self.us2 = nn.ConvTranspose1d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)
        self.up2 = CondResBlock1D(base_ch * 4, base_ch, full_cond)
        self.us1 = nn.ConvTranspose1d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)
        self.up1 = CondResBlock1D(base_ch * 2, base_ch, full_cond)

        self.out_conv = nn.Sequential(nn.GroupNorm(8, base_ch), nn.Mish(), nn.Conv1d(base_ch, action_dim, kernel_size=1))

    def forward(self, noisy_act: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        # noisy_act: (B, K, A) where K is divisible by 4 (e.g. 48 or 64)
        x = noisy_act.transpose(1, 2)  # (B, A, K)
        cond = torch.cat([global_cond, self.time_mlp(timestep)], dim=-1)

        h0 = self.in_conv(x)
        h1 = self.down1(h0, cond)
        h2 = self.down2(self.ds1(h1), cond)
        m = self.mid2(self.mid1(self.ds2(h2), cond), cond)

        u2 = self.us2(m)
        if u2.shape[-1] != h2.shape[-1]:
            u2 = F.interpolate(u2, size=h2.shape[-1], mode="nearest")
        u2 = self.up2(torch.cat([u2, h2], dim=1), cond)

        u1 = self.us1(u2)
        if u1.shape[-1] != h1.shape[-1]:
            u1 = F.interpolate(u1, size=h1.shape[-1], mode="nearest")
        u1 = self.up1(torch.cat([u1, h1], dim=1), cond)

        return self.out_conv(u1).transpose(1, 2)  # (B, K, A)


class MultiCameraDiffusionPolicy(nn.Module):
    def __init__(
        self,
        proprio_dim: int = 33,
        action_dim: int = 19,
        chunk_size: int = 48,
        cond_dim: int = 512,
        num_train_steps: int = 100,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.proprio_dim = proprio_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.num_train_steps = num_train_steps

        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        bb = tvm.resnet18(weights=weights)
        self.visual_trunk = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool, bb.layer1, bb.layer2, bb.layer3, bb.layer4)
        self.spatial_attn = nn.Conv2d(512, 1, kernel_size=1)
        self.cond_proj = nn.Sequential(
            nn.Linear(512 * 3 + proprio_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.Mish(),
            nn.Linear(cond_dim, cond_dim),
            nn.Mish(),
        )
        self.done_head = nn.Linear(cond_dim, 1)
        self.unet = ConditionalUNet1D(action_dim=action_dim, cond_dim=cond_dim, base_ch=256)

        # Squared-cosine beta schedule
        steps = num_train_steps + 1
        t = torch.linspace(0, num_train_steps, steps, dtype=torch.float64) / num_train_steps
        alphas_cumprod = torch.cos((t + 0.008) / 1.008 * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = torch.clip(1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1]), 1e-4, 0.999)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0).float()
        self.register_buffer("alphas_cumprod", abar)
        self.register_buffer("sqrt_abar", torch.sqrt(abar))
        self.register_buffer("sqrt_one_minus_abar", torch.sqrt(1.0 - abar))

    def encode_obs(self, images: torch.Tensor, proprio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, Cams, C, H, W = images.shape
        feat = self.visual_trunk(images.reshape(B * Cams, C, H, W))
        attn = torch.softmax(self.spatial_attn(feat).flatten(2), dim=-1)
        vis = (feat.flatten(2) * attn).sum(dim=-1).reshape(B, Cams * 512)
        cond = self.cond_proj(torch.cat([vis, proprio], dim=-1))
        done_logit = self.done_head(cond)
        return cond, done_logit

    def compute_loss(self, images: torch.Tensor, proprio: torch.Tensor, actions_norm: torch.Tensor, is_pad: torch.Tensor, done_target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B = images.shape[0]
        cond, done_logit = self.encode_obs(images, proprio)
        t = torch.randint(0, self.num_train_steps, (B,), device=images.device, dtype=torch.long)
        noise = torch.randn_like(actions_norm)
        s1 = self.sqrt_abar[t].view(B, 1, 1)
        s2 = self.sqrt_one_minus_abar[t].view(B, 1, 1)
        noisy = s1 * actions_norm + s2 * noise
        pred_noise = self.unet(noisy, t, cond)

        valid = (~is_pad).unsqueeze(-1).to(pred_noise.dtype)
        mse = ((pred_noise - noise) ** 2 * valid).sum() / torch.clamp(valid.sum() * self.action_dim, min=1.0)
        done_bce = F.binary_cross_entropy_with_logits(done_logit, done_target)
        loss = mse + 0.25 * done_bce
        return loss, {"loss": float(loss.item()), "mse": float(mse.item()), "done_bce": float(done_bce.item())}

    @torch.no_grad()
    def sample_ddim(self, images: torch.Tensor, proprio: torch.Tensor, num_inference_steps: int = 16) -> dict[str, torch.Tensor]:
        B = images.shape[0]
        cond, done_logit = self.encode_obs(images, proprio)
        x = torch.randn((B, self.chunk_size, self.action_dim), device=images.device, dtype=torch.float32)
        ts = torch.linspace(self.num_train_steps - 1, 0, num_inference_steps, device=images.device).long()
        for i in range(len(ts)):
            t_cur = ts[i].expand(B)
            eps = self.unet(x, t_cur, cond)
            abar_t = self.alphas_cumprod[ts[i]]
            x0 = (x - torch.sqrt(1.0 - abar_t) * eps) / torch.sqrt(abar_t)
            x0 = torch.clamp(x0, -6.0, 6.0)
            if i == len(ts) - 1:
                x = x0
            else:
                abar_prev = self.alphas_cumprod[ts[i + 1]]
                x = torch.sqrt(abar_prev) * x0 + torch.sqrt(1.0 - abar_prev) * eps
        return {"pred_actions_norm": x, "done_logit": done_logit}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Multi-Camera 1D-UNet Diffusion Policy (no prev_action freeze)")
    parser.add_argument("--data-root", type=str, default="/home/x/xiaox/data/ecm2027_sim_track")
    parser.add_argument("--sliced-subdir", type=str, default="sliced_full")
    parser.add_argument("--scheme", type=str, choices=["v1", "v2"], default="v2")
    parser.add_argument("--ckpt-root", type=str, default="/home/x/xiaox/data/ecm2027_sim_track/checkpoints/dp_v3_nofreeze")
    parser.add_argument("--stage-id", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=48)
    parser.add_argument("--sample-stride", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--num-workers", type=int, default=6)
    args = parser.parse_args()

    os.environ.setdefault("TORCH_HOME", str(Path(args.data_root) / "torch_hub"))
    stage_names = V2_STAGE_NAMES if args.scheme == "v2" else STAGE_NAMES
    stage_name = stage_names[args.stage_id]
    sliced_dir = Path(args.data_root) / args.sliced_subdir
    stage_idx_file = sliced_dir / f"{stage_name}_index.json"
    norm_stats_file = sliced_dir / "norm_stats.json"
    norm_stats = json.loads(norm_stats_file.read_text())

    out_dir = Path(args.ckpt_root) / f"stage_{args.stage_id}_{stage_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ChamberStageACTDataset(stage_idx_file, norm_stats_file, chunk_size=args.chunk_size, sample_stride=args.sample_stride, augment=True, is_val=False, use_prev_action=False)
    val_ds = ChamberStageACTDataset(stage_idx_file, norm_stats_file, chunk_size=args.chunk_size, sample_stride=args.sample_stride * 2, augment=False, is_val=True, use_prev_action=False)
    print(f"[DP] Stage {args.stage_id} ({stage_name}) | train={len(train_ds)} | val={len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=max(2, args.num_workers // 2), pin_memory=True, persistent_workers=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model_cfg = {"proprio_dim": 33, "action_dim": 19, "chunk_size": args.chunk_size, "cond_dim": 512, "num_train_steps": 100}
    model = MultiCameraDiffusionPolicy(**model_cfg, pretrained_backbone=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    start_ep = 0
    best_val = float("inf")
    latest = out_dir / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        start_ep = int(ck["epoch"]) + 1
        best_val = float(ck.get("best_val_mse", best_val))
        print(f"[DP Resume] epoch={start_ep}, best_val={best_val:.4f}", flush=True)

    history = []
    for epoch in range(start_ep, args.epochs):
        t0 = time.time()
        model.train()
        tr_mse, tr_steps = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                loss, m = model.compute_loss(batch["images"], batch["proprio"], batch["actions_norm"], batch["is_pad"], batch["done_target"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_mse += m["mse"]
            tr_steps += 1
        sched.step()

        model.eval()
        val_mse, val_steps = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    _, m = model.compute_loss(batch["images"], batch["proprio"], batch["actions_norm"], batch["is_pad"], batch["done_target"])
                val_mse += m["mse"]
                val_steps += 1

        tr_m = tr_mse / max(1, tr_steps)
        va_m = val_mse / max(1, val_steps)
        dt_s = time.time() - t0
        print(f"[DP Stage {args.stage_id} | Ep {epoch+1:02d}/{args.epochs:02d}] tr_mse={tr_m:.4f} | val_mse={va_m:.4f} ({dt_s:.1f}s)", flush=True)
        history.append({"epoch": epoch, "train_mse": round(tr_m, 5), "val_mse": round(va_m, 5), "sec": round(dt_s, 1)})
        payload = {
            "policy_type": "diffusion",
            "stage_id": args.stage_id,
            "stage_name": stage_name,
            "epoch": epoch,
            "val_mse": va_m,
            "best_val_mse": min(best_val, va_m),
            "model_cfg": model_cfg,
            "norm_stats": norm_stats,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": sched.state_dict(),
        }
        torch.save(payload, latest)
        if va_m <= best_val:
            best_val = va_m
            best_p = {k: v for k, v in payload.items() if not k.endswith("_state_dict") or k == "model_state_dict"}
            torch.save(best_p, out_dir / "best.pt")
        (out_dir / "metrics.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
