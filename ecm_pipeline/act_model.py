"""Multi-Camera ACT (Action Chunking with Transformers + CVAE + Stage-Done Head) for Galbot Chamber Service."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


def build_2d_sincos_pos_embed(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
    """Return (1, h*w, dim) 2D sine-cosine positional embedding."""
    assert dim % 4 == 0
    quarter = dim // 4
    omega = torch.arange(quarter, device=device, dtype=torch.float32) / quarter
    omega = 1.0 / (10000.0**omega)
    y = torch.arange(h, device=device, dtype=torch.float32)
    x = torch.arange(w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)
    emb = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return emb.unsqueeze(0)


class MultiCameraACTPolicy(nn.Module):
    """ACT policy with ResNet-18 visual encoder, CVAE latent style encoder, and stage-completion head."""

    def __init__(
        self,
        proprio_dim: int = 52,
        action_dim: int = 19,
        chunk_size: int = 50,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        latent_dim: int = 32,
        num_cameras: int = 3,
        backbone_name: str = "resnet18",
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.proprio_dim = proprio_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.num_cameras = num_cameras
        self.backbone_name = backbone_name

        # 1. Shared ResNet-18 / ResNet-34 visual trunk (both output 512 x 7 x 7 for 224x224 input)
        if backbone_name == "resnet34":
            weights = tvm.ResNet34_Weights.IMAGENET1K_V1 if pretrained_backbone else None
            backbone = tvm.resnet34(weights=weights)
        else:
            weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None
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
        self.vis_proj = nn.Conv2d(512, d_model, kernel_size=1)
        self.cam_embed = nn.Embedding(num_cameras, d_model)

        # 2. Proprioception & latent projections
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Auxiliary Cartesian FK readout head (forces proprio token to explicitly encode base-frame L/R EEF xyz!)
        self.eef_aux_head = nn.Linear(d_model, 6)
        self.latent_out_proj = nn.Linear(latent_dim, d_model)
        self.extra_token_embed = nn.Embedding(2, d_model)  # [latent_z_token, proprio_token]

        # 3. CVAE Encoder (training only: encodes proprio + future action chunk -> mu, logvar)
        self.cvae_cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.cvae_proprio_proj = nn.Linear(proprio_dim, d_model)
        self.cvae_action_proj = nn.Linear(action_dim, d_model)
        cvae_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=0.1, activation="gelu", batch_first=True
        )
        self.cvae_encoder = nn.TransformerEncoder(cvae_layer, num_layers=2)
        self.cvae_latent_head = nn.Linear(d_model, latent_dim * 2)
        self.register_buffer(
            "cvae_pos_embed",
            self._build_1d_sincos(chunk_size + 2, d_model),
            persistent=False,
        )

        # 4. Main ACT Transformer Encoder & Decoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)

        # Query embeddings: chunk_size action queries + 1 stage-done readout query
        self.query_embed = nn.Embedding(chunk_size + 1, d_model)
        self.action_head = nn.Linear(d_model, action_dim)
        self.done_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    @staticmethod
    def _build_1d_sincos(length: int, dim: int) -> torch.Tensor:
        pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe = torch.zeros(length, dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)

    def encode_cvae(
        self, proprio: torch.Tensor, actions_norm: torch.Tensor, is_pad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = proprio.shape[0]
        cls_tok = self.cvae_cls_token.expand(B, -1, -1)
        prop_tok = self.cvae_proprio_proj(proprio).unsqueeze(1)
        act_tok = self.cvae_action_proj(actions_norm)
        seq = torch.cat([cls_tok, prop_tok, act_tok], dim=1) + self.cvae_pos_embed[:, : self.chunk_size + 2]
        pad_mask = torch.cat(
            [torch.zeros((B, 2), dtype=torch.bool, device=proprio.device), is_pad],
            dim=1,
        )
        enc = self.cvae_encoder(seq, src_key_padding_mask=pad_mask)
        stats = self.cvae_latent_head(enc[:, 0])
        mu, logvar = stats.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -10.0, 10.0)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        return z, mu, logvar

    def forward(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
        actions_norm: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        images: (B, Cams=3, 3, H=224, W=224)
        proprio: (B, 52)
        """
        B, Cams, C, H, W = images.shape
        if actions_norm is not None and is_pad is not None and self.training:
            z, mu, logvar = self.encode_cvae(proprio, actions_norm, is_pad)
            kl_loss = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
        else:
            z = torch.zeros((B, self.latent_dim), dtype=proprio.dtype, device=proprio.device)
            kl_loss = torch.zeros((), dtype=proprio.dtype, device=proprio.device)

        # Visual tokens
        flat_imgs = images.reshape(B * Cams, C, H, W)
        feat = self.vis_proj(self.visual_trunk(flat_imgs))  # (B*Cams, D, fh, fw)
        _, D, fh, fw = feat.shape
        pos2d = build_2d_sincos_pos_embed(fh, fw, D, feat.device)  # (1, fh*fw, D)
        feat = feat.flatten(2).transpose(1, 2).reshape(B, Cams, fh * fw, D)
        cam_emb = self.cam_embed(torch.arange(Cams, device=feat.device)).view(1, Cams, 1, D)
        vis_tokens = (feat + pos2d.unsqueeze(1) + cam_emb).reshape(B, Cams * fh * fw, D)

        # Latent + proprio tokens
        z_tok = self.latent_out_proj(z).unsqueeze(1) + self.extra_token_embed.weight[0].view(1, 1, D)
        p_raw = self.proprio_proj(proprio)
        pred_eef6_norm = self.eef_aux_head(p_raw)
        p_tok = p_raw.unsqueeze(1) + self.extra_token_embed.weight[1].view(1, 1, D)
        memory_in = torch.cat([z_tok, p_tok, vis_tokens], dim=1)
        memory = self.encoder(memory_in)

        # Decoder queries
        queries = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        tgt = torch.zeros_like(queries)
        dec_out = self.decoder(tgt + queries, memory)

        pred_actions = self.action_head(dec_out[:, : self.chunk_size])
        done_logit = self.done_head(dec_out[:, self.chunk_size])  # (B, 1)

        return {
            "pred_actions_norm": pred_actions,
            "done_logit": done_logit,
            "pred_eef6_norm": pred_eef6_norm,
            "kl_loss": kl_loss,
        }


def sanitize_action19_batch(actions: np.ndarray) -> np.ndarray:
    """Enforce simulator numerical & unit-quaternion validity guarantees on (N, 19) float32 batch."""
    out = np.nan_to_num(actions.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    # Clip arm target positions cleanly inside +-10m simulator safety box
    out[:, 0:3] = np.clip(out[:, 0:3], -4.0, 4.0)
    out[:, 7:10] = np.clip(out[:, 7:10], -4.0, 4.0)
    # Normalize left & right quaternions [qx, qy, qz, qw]
    for q_slice in (slice(3, 7), slice(10, 14)):
        q = out[:, q_slice]
        norms = np.linalg.norm(q, axis=-1, keepdims=True)
        bad = norms[:, 0] < 1e-4
        if np.any(bad):
            q[bad] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            norms[bad] = 1.0
        out[:, q_slice] = q / norms
    # Gripper sign stabilization (-1 close, +1 open)
    out[:, 14:16] = np.clip(out[:, 14:16], -1.5, 1.5)
    # Base body-frame velocity [vx, vy, wz] inside +-10 limit
    out[:, 16:19] = np.clip(out[:, 16:19], -3.0, 3.0)
    return out
