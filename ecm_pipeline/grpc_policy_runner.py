"""6-Stage Chained Multi-Camera ACT gRPC Policy Client for ECM 2027 Chamber Service.

Complies strictly with `ecm27.policy.v1.Policy` protocol:
- Connects to `ECM27_EVAL_ENDPOINT`
- Supports dynamic batch size `N` environments with independent per-env state resets
- Uses Temporal Ensembling with quaternion hemisphere sign-alignment
- Uses learned `done_logit` + min/max step guardrails to chain Stages 0 -> 5 seamlessly
"""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
from typing import Any

import cv2
import grpc
import numpy as np
import torch

from ecm_pipeline.act_model import MultiCameraACTPolicy, sanitize_action19_batch
from ecm_pipeline.dataset import IMAGENET_MEAN, IMAGENET_STD
from ecm_pipeline.diffusion_policy import MultiCameraDiffusionPolicy
from ecm_pipeline.slicer import KINEMATIC_JOINT_INDICES, STAGE_NAMES
from ecm_pipeline.stage_classifier import MultiCameraStageClassifier, V2_STAGE_NAMES
from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient


FIELD_SHAPES = {
    "first_person_camera_rgb": (np.uint8, (480, 640, 3)),
    "left_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "right_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "actions": (np.dtype("<f4"), (19,)),
    "joint_pos": (np.dtype("<f4"), (77,)),
    "joint_vel": (np.dtype("<f4"), (77,)),
    "eef_pos": (np.dtype("<f4"), (2, 3)),
    "eef_quat": (np.dtype("<f4"), (2, 4)),
    "gripper_pos": (np.dtype("<f4"), (2,)),
}

# Per-stage guardrails (in 0.02s simulation steps) for v1 and v2 stage schemes
STAGE_MIN_STEPS_MAP = {
    "v1": (80, 60, 60, 250, 100, 60),
    "v2": (80, 140, 80, 350, 100, 60),
}
STAGE_MAX_STEPS_MAP = {
    "v1": (1600, 1200, 1200, 4600, 2000, 1400),
    "v2": (1600, 2200, 1400, 4400, 2000, 1400),
}

# Ground-truth world-frame anchors (measured from batch2_h5 obs/eef_pos & chamber_service_task.py):
# - t=1a pre-lid dual-hand midpoint : [-0.540, -0.759, 1.304]
# - b2   pre-sponge dual-hand midpt : [+0.358, -0.607, 1.328]
# - Box291 world XY center          : [+0.6979, -0.4223] (half-width 0.175m)
PRE_LID_ANCHOR_XY = np.array([-0.53, -0.76], dtype=np.float64)
PRE_EXTRACT_ANCHOR_XY = np.array([-0.53, -0.74], dtype=np.float64)
PRE_SPONGE_ANCHOR_XY = np.array([0.36, -0.61], dtype=np.float64)
BOX291_CENTER_XY = np.array([0.6979, -0.4223], dtype=np.float64)
BOX291_SAFE_HALF_W = 0.145
DEFAULT_SAFE_ARM14 = np.array(
    [
        0.28, 0.31, 1.28, 0.004, -0.992, -0.128, 0.018,
        0.30, -0.29, 1.30, 0.096, -0.983, 0.127, 0.087,
    ],
    dtype=np.float32,
)


def compute_world_midpoint_and_homing_base(
    obs: dict[str, np.ndarray],
    target_xy_w: np.ndarray,
    max_v: float = 0.52,
    max_w: float = 0.38,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute world-frame dual-hand midpoint (3,) and body-frame [vx, vy, wz] toward target_xy_w facing +Y_w."""
    eef_w = obs["eef_pos"].astype(np.float64)  # (2, 3) in scene frame (body_pos_w - env_origins)
    p_mid3 = 0.5 * (eef_w[0] + eef_w[1])
    d_lr = eef_w[0, :2] - eef_w[1, :2]
    norm_lr = float(np.linalg.norm(d_lr))
    if norm_lr < 0.15 or not np.all(np.isfinite(eef_w)):
        return p_mid3.astype(np.float32), np.zeros(3, dtype=np.float32), 999.0

    # In robot body frame, left_hand - right_hand points along +y_body; +x_body is -90 deg CW from +y_body.
    u_y = d_lr / norm_lr
    u_x = np.array([u_y[1], -u_y[0]], dtype=np.float64)
    err_xy = np.asarray(target_xy_w, dtype=np.float64) - p_mid3[:2]
    dist = float(np.linalg.norm(err_xy))

    vx = float(np.clip(1.6 * np.dot(err_xy, u_x), -max_v, max_v))
    vy = float(np.clip(1.6 * np.dot(err_xy, u_y), -max_v, max_v))
    # Align +x_body toward +Y_w = (0, 1): signed angle error = atan2(u_x[0], u_x[1])
    yaw_err = float(np.arctan2(u_x[0], u_x[1]))
    wz = float(np.clip(1.2 * yaw_err, -max_w, max_w))
    if dist < 0.03:
        vx, vy = 0.0, 0.0
    if abs(yaw_err) < 0.025:
        wz = 0.0
    return p_mid3.astype(np.float32), np.array([vx, vy, wz], dtype=np.float32), dist


def decode_observation(observation: Any) -> dict[str, np.ndarray]:
    return {
        name: np.frombuffer(getattr(observation, name), dtype=dtype).reshape(shape).copy()
        for name, (dtype, shape) in FIELD_SHAPES.items()
    }


def preprocess_single_obs(
    obs: dict[str, np.ndarray],
    proprio_mean: np.ndarray,
    proprio_std: np.ndarray,
    act_mean: np.ndarray,
    act_std: np.ndarray,
    proprio_dim: int = 33,
) -> tuple[np.ndarray, np.ndarray]:
    head = cv2.resize(obs["first_person_camera_rgb"], (224, 224), interpolation=cv2.INTER_AREA)
    lwrist = obs["left_hand_camera_rgb"]
    rwrist = obs["right_hand_camera_rgb"]
    imgs = np.stack([head, lwrist, rwrist], axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    imgs = (imgs - IMAGENET_MEAN[None]) / IMAGENET_STD[None]

    kin33 = obs["joint_pos"][KINEMATIC_JOINT_INDICES].astype(np.float32)
    kin_norm = (kin33 - proprio_mean) / proprio_std
    if proprio_dim == 52:
        prev_act = obs["actions"].astype(np.float32)
        if np.linalg.norm(prev_act) < 1e-6:
            prev_act_norm = np.zeros(19, dtype=np.float32)
        else:
            prev_act_norm = (prev_act - act_mean) / act_std
        proprio = np.concatenate([kin_norm, prev_act_norm], axis=-1).astype(np.float32)
    else:
        proprio = kin_norm.astype(np.float32)
    return imgs, proprio


def ensemble_chunks(candidates: list[np.ndarray], decay: float = 0.015) -> np.ndarray:
    """Exponentially-weighted average of overlapping 19-dim action predictions with quaternion sign alignment.

    candidates: ordered oldest -> newest, each shape (19,)
    """
    if len(candidates) == 1:
        return candidates[0].copy()
    arr = np.stack(candidates, axis=0).astype(np.float64)  # (M, 19), index -1 is newest
    M = arr.shape[0]
    ages = np.arange(M - 1, -1, -1, dtype=np.float64)
    weights = np.exp(-decay * ages)
    weights /= weights.sum()

    out = np.zeros(19, dtype=np.float64)
    # Linear fields (arm xyz + base vel)
    lin_idx = [0, 1, 2, 7, 8, 9, 16, 17, 18]
    out[lin_idx] = (arr[:, lin_idx] * weights[:, None]).sum(axis=0)
    # Grippers: NEVER average across chunks (prevents crossing 0.0 and dropping lid/sponge mid-lift!)
    out[14:16] = arr[-1, 14:16]

    # Quaternion fields with hemisphere alignment relative to newest prediction
    for q_slice in (slice(3, 7), slice(10, 14)):
        qs = arr[:, q_slice].copy()
        q_ref = qs[-1]
        dots = (qs * q_ref[None, :]).sum(axis=-1)
        qs[dots < 0.0] *= -1.0
        q_mean = (qs * weights[:, None]).sum(axis=0)
        nrm = np.linalg.norm(q_mean)
        out[q_slice] = (q_mean / nrm) if nrm > 1e-6 else np.array([0.0, 0.0, 0.0, 1.0])

    return out.astype(np.float32)


class EnvRuntimeState:
    def __init__(self, chunk_size: int):
        self.chunk_size = chunk_size
        self.reset()

    def reset(self) -> None:
        self.stage_id: int = 0
        self.stage_step: int = 0
        self.total_step: int = 0
        self.done_streak: int = 0
        self.rollback_streak: int = 0
        self.retries_used: dict[int, int] = {}
        self.right_close_steps: int = 0
        self.right_grasped_in_stage: bool = False
        self.right_open_after_grasp_steps: int = 0
        self.box_stall_steps: int = 0
        self.handoff_hold_remaining: int = 0
        self.handoff_reposition_remaining: int = 0
        self.handoff_reposition_xy: np.ndarray | None = None
        self.handoff_reset_step: int = 0
        self.handoff_target_stage: int = -1
        self.handoff_action: np.ndarray | None = None
        self.safe_arm14: np.ndarray = DEFAULT_SAFE_ARM14.copy()
        # Buffer of (query_stage_step, chunk_array [K, 19])
        self.chunk_history: deque[tuple[int, np.ndarray]] = deque(maxlen=80)

    def reset_for_next_stage(self, next_stage: int, init_stage_step: int = 0) -> None:
        self.stage_id = next_stage
        self.stage_step = init_stage_step
        self.done_streak = 0
        self.rollback_streak = 0
        self.right_close_steps = 0
        self.right_grasped_in_stage = False
        self.right_open_after_grasp_steps = 0
        self.box_stall_steps = 0
        self.handoff_hold_remaining = 0
        self.handoff_reposition_remaining = 0
        self.handoff_reposition_xy = None
        self.handoff_reset_step = 0
        self.handoff_target_stage = -1
        self.handoff_action = None
        self.chunk_history.clear()


class ChainedACTPolicyOrchestrator:
    def __init__(
        self,
        ckpt_root: str | Path,
        scheme: str = "v1",
        ckpt_name: str = "best.pt",
        stage_classifier_ckpt: str = "",
        query_freq: int = 5,
        use_temporal_ensemble: bool = True,
        te_decay: float = 0.04,
        handoff_release_steps: int = 55,
        enable_recovery: bool = True,
        enable_rollback: bool = False,
        done_threshold: float = 0.62,
        done_patience: int = 12,
        device: str | None = None,
    ):
        self.ckpt_root = Path(ckpt_root)
        self.scheme = scheme
        self.stage_names = V2_STAGE_NAMES if scheme == "v2" else STAGE_NAMES
        self.min_steps = STAGE_MIN_STEPS_MAP[scheme]
        self.max_steps = STAGE_MAX_STEPS_MAP[scheme]
        self.query_freq = max(1, query_freq)
        self.use_temporal_ensemble = use_temporal_ensemble
        self.te_decay = float(te_decay)
        self.handoff_release_steps = max(0, int(handoff_release_steps))
        self.enable_recovery = bool(enable_recovery)
        self.enable_rollback = enable_rollback
        self.done_threshold = done_threshold
        self.done_patience = done_patience
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.stage_clf: MultiCameraStageClassifier | None = None
        self.stage_clf_proprio_dim: int = 33
        if stage_classifier_ckpt and Path(stage_classifier_ckpt).exists():
            clf_payload = torch.load(stage_classifier_ckpt, map_location=self.device, weights_only=False)
            clf_pdim = int(
                clf_payload.get("proprio_dim")
                or clf_payload["model_state_dict"]["prop_proj.0.weight"].shape[1]
            )
            self.stage_clf_proprio_dim = clf_pdim
            self.stage_clf = MultiCameraStageClassifier(
                proprio_dim=clf_pdim, num_stages=len(self.stage_names), pretrained=False
            ).to(self.device)
            self.stage_clf.load_state_dict(clf_payload["model_state_dict"])
            self.stage_clf.eval()
            print(
                f"[Orchestrator] Loaded Standalone Visual Stage Classifier ({stage_classifier_ckpt}, "
                f"proprio_dim={clf_pdim}, val_acc={clf_payload.get('val_acc', 0)*100:.2f}%)",
                flush=True,
            )

        self.models: dict[int, MultiCameraACTPolicy] = {}
        self.model_proprio_dims: dict[int, int] = {}
        self.stats: dict[int, dict[str, np.ndarray]] = {}
        self.chunk_size = 50

        for s_idx, s_name in enumerate(self.stage_names):
            stage_dir = self.ckpt_root / f"stage_{s_idx}_{s_name}"
            ckpt_file = stage_dir / ckpt_name
            if not ckpt_file.exists():
                ckpt_file = stage_dir / "best.pt"
            if not ckpt_file.exists():
                ckpt_file = stage_dir / "latest.pt"
            if not ckpt_file.exists():
                print(f"[Orchestrator] WARNING: No checkpoint found for stage {s_idx} ({stage_dir})", flush=True)
                continue

            ckpt = torch.load(ckpt_file, map_location=self.device, weights_only=False)
            cfg = ckpt["model_cfg"]
            self.chunk_size = int(cfg["chunk_size"])
            self.model_proprio_dims[s_idx] = int(cfg.get("proprio_dim", 52))
            if ckpt.get("policy_type") == "diffusion":
                model = MultiCameraDiffusionPolicy(**cfg, pretrained_backbone=False).to(self.device)
                model.load_state_dict(ckpt["model_state_dict"])
            else:
                model = MultiCameraACTPolicy(**cfg, pretrained_backbone=False).to(self.device)
                missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
                assert not unexpected and all(k.startswith("eef_aux_head.") for k in missing), (missing, unexpected)
            model.eval()
            self.models[s_idx] = model

            ns = ckpt["norm_stats"]
            self.stats[s_idx] = {
                "proprio_mean": np.array(ns["proprio_33_mean"], dtype=np.float32),
                "proprio_std": np.array(ns["proprio_33_std"], dtype=np.float32),
                "act_mean": np.array(ns["action_19_mean"], dtype=np.float32),
                "act_std": np.array(ns["action_19_std"], dtype=np.float32),
            }
            print(
                f"[Orchestrator] Loaded Stage {s_idx} ({s_name}) from {ckpt_file.name} "
                f"(backbone={cfg.get('backbone_name', 'resnet18')}, chunk={cfg.get('chunk_size')}, "
                f"epoch={ckpt.get('epoch')}, val_l1={ckpt.get('val_l1', -1):.4f})",
                flush=True,
            )

        assert len(self.models) > 0, f"No stage checkpoints found under {self.ckpt_root}"
        self.max_loaded_stage = max(self.models.keys())
        self.env_states: dict[int, EnvRuntimeState] = {}

    def _ensure_env(self, env_idx: int) -> EnvRuntimeState:
        if env_idx not in self.env_states:
            self.env_states[env_idx] = EnvRuntimeState(self.chunk_size)
        return self.env_states[env_idx]

    def reset(self, env_index: int) -> None:
        if env_index in self.env_states:
            self.env_states[env_index].reset()

    @torch.no_grad()
    def act(self, observations: list[dict[str, np.ndarray]]) -> np.ndarray:
        N = len(observations)
        actions_out = np.zeros((N, 19), dtype=np.float32)
        actions_out[:, 6] = 1.0
        actions_out[:, 13] = 1.0

        # Group environments that need a fresh model query at this step by their active stage_id
        to_query_by_stage: dict[int, list[int]] = {}
        for i in range(N):
            st = self._ensure_env(i)
            if st.handoff_hold_remaining > 0 or st.handoff_reposition_remaining > 0:
                continue
            # Fall back to closest available stage if an intermediate stage isn't trained yet
            active_stage = st.stage_id if st.stage_id in self.models else min(self.models.keys(), key=lambda k: abs(k - st.stage_id))
            need_query = (st.stage_step % self.query_freq == 0) or (len(st.chunk_history) == 0)
            if need_query:
                to_query_by_stage.setdefault(active_stage, []).append(i)

        for s_id, env_indices in to_query_by_stage.items():
            model = self.models[s_id]
            ns = self.stats[s_id]
            p_dim = self.model_proprio_dims[s_id]
            imgs_batch = []
            prop_batch = []
            prop_clf_batch = []
            for i in env_indices:
                imgs, prop = preprocess_single_obs(
                    observations[i],
                    ns["proprio_mean"],
                    ns["proprio_std"],
                    ns["act_mean"],
                    ns["act_std"],
                    proprio_dim=p_dim,
                )
                imgs_batch.append(imgs)
                prop_batch.append(prop)
                if self.stage_clf is not None:
                    if self.stage_clf_proprio_dim == p_dim:
                        prop_clf_batch.append(prop)
                    else:
                        _, p_clf = preprocess_single_obs(
                            observations[i],
                            ns["proprio_mean"],
                            ns["proprio_std"],
                            ns["act_mean"],
                            ns["act_std"],
                            proprio_dim=self.stage_clf_proprio_dim,
                        )
                        prop_clf_batch.append(p_clf)

            imgs_t = torch.from_numpy(np.stack(imgs_batch, axis=0)).to(self.device)
            prop_t = torch.from_numpy(np.stack(prop_batch, axis=0)).to(self.device)
            if isinstance(model, MultiCameraDiffusionPolicy):
                out = model.sample_ddim(images=imgs_t, proprio=prop_t, num_inference_steps=16)
            else:
                out = model(images=imgs_t, proprio=prop_t)
            pred_norm = out["pred_actions_norm"].cpu().numpy()  # (B, K, 19)
            done_probs = torch.sigmoid(out["done_logit"]).squeeze(-1).cpu().numpy()  # (B,)

            clf_next_probs = None
            clf_prev_probs = None
            if self.stage_clf is not None:
                p_clf_t = torch.from_numpy(np.stack(prop_clf_batch, axis=0)).to(self.device)
                clf_out = self.stage_clf(imgs_t, p_clf_t)
                s_probs = torch.softmax(clf_out["stage_logits"], dim=-1).cpu().numpy()  # (B, 6)
                c_done = torch.sigmoid(clf_out["done_logit"]).squeeze(-1).cpu().numpy()
                # Probability world has reached stage > s_id OR current stage is visually done
                next_mass = s_probs[:, s_id + 1 :].sum(axis=-1) if (s_id + 1) < s_probs.shape[1] else np.zeros(len(env_indices))
                clf_next_probs = np.maximum(next_mass, np.atleast_1d(c_done))
                clf_prev_probs = s_probs[:, :s_id].sum(axis=-1) if s_id > 0 else np.zeros(len(env_indices))

            for b_pos, env_i in enumerate(env_indices):
                st = self.env_states[env_i]
                chunk_raw = pred_norm[b_pos] * ns["act_std"][None, :] + ns["act_mean"][None, :]
                st.chunk_history.append((st.stage_step, chunk_raw))

                # Update dual-vote stage transition detector
                dp = float(np.atleast_1d(done_probs)[b_pos])
                if clf_next_probs is not None:
                    dp = 0.5 * dp + 0.5 * float(clf_next_probs[b_pos])
                # In v2 placement stages (Stage 1: pack old disk, Stage 4: place new disk),
                # require that the right gripper actually grasped the disk before accumulating done_streak.
                grasp_ready = True
                if self.scheme == "v2" and s_id in (1, 4) and not st.right_grasped_in_stage:
                    grasp_ready = False
                if grasp_ready and st.stage_step >= self.min_steps[s_id] and dp >= self.done_threshold:
                    st.done_streak += self.query_freq
                else:
                    st.done_streak = max(0, st.done_streak - 1)

                # Optional slip/failure rollback check (during early steps of stage > 0)
                if clf_prev_probs is not None and s_id > 0 and 40 <= st.stage_step <= 250:
                    if float(clf_prev_probs[b_pos]) >= 0.85 and st.retries_used.get(s_id - 1, 0) < 2:
                        st.rollback_streak += self.query_freq
                    else:
                        st.rollback_streak = 0

        # Assemble temporally-ensembled action per environment and advance stage counters
        for i in range(N):
            st = self.env_states[i]
            # Phase 1 of transition/recovery: stationary gripper-release hold
            if st.handoff_hold_remaining > 0 and st.handoff_action is not None:
                actions_out[i] = st.handoff_action
                st.handoff_hold_remaining -= 1
                st.total_step += 1
                if st.handoff_hold_remaining == 0 and st.handoff_reposition_remaining == 0:
                    nxt = st.handoff_target_stage
                    rst_step = st.handoff_reset_step
                    print(
                        f"[Env {i}] Handoff release complete -> Stage {nxt} at total_step={st.total_step}",
                        flush=True,
                    )
                    st.reset_for_next_stage(nxt, init_stage_step=rst_step)
                continue

            # Phase 2 of transition/recovery: lift arms clear & home base toward target stage anchor
            if st.handoff_reposition_remaining > 0 and st.handoff_reposition_xy is not None:
                _, base_cmd, dist = compute_world_midpoint_and_homing_base(
                    observations[i], st.handoff_reposition_xy
                )
                rep_act = np.zeros(19, dtype=np.float32)
                rep_act[:14] = st.safe_arm14
                rep_act[14] = 1.0
                rep_act[15] = 1.0
                rep_act[16:19] = base_cmd
                actions_out[i] = rep_act
                st.handoff_reposition_remaining -= 1
                st.total_step += 1
                # Finish early once aligned (< 4.5cm) after at least 18 arm-lift clearance steps
                if st.handoff_reposition_remaining == 0 or (dist < 0.045 and st.handoff_reposition_remaining <= 122):
                    nxt = st.handoff_target_stage
                    rst_step = st.handoff_reset_step
                    print(
                        f"[Env {i}] Homing reposition complete (dist={dist:.3f}m) -> Stage {nxt} "
                        f"(stage_step={rst_step}) at total_step={st.total_step}",
                        flush=True,
                    )
                    st.reset_for_next_stage(nxt, init_stage_step=rst_step)
                continue

            candidates = []
            for q_step, chunk in st.chunk_history:
                offset = st.stage_step - q_step
                if 0 <= offset < chunk.shape[0]:
                    candidates.append(chunk[offset])
            if candidates:
                actions_out[i] = (
                    ensemble_chunks(candidates, decay=self.te_decay) if self.use_temporal_ensemble else candidates[-1]
                )
            elif len(st.chunk_history) > 0:
                actions_out[i] = st.chunk_history[-1][1][-1]

            # Capture genuine policy neutral high-clearance arm quaternions during early Stage 0 walk
            if st.stage_id == 0 and 15 <= st.stage_step <= 40:
                arm_cand = actions_out[i, :14].copy()
                arm_cand[0] = 0.28
                arm_cand[1] = 0.31
                arm_cand[2] = max(float(arm_cand[2]), 1.28)
                arm_cand[7] = 0.31
                arm_cand[8] = -0.29
                arm_cand[9] = max(float(arm_cand[9]), 1.31)
                st.safe_arm14 = arm_cand

            p_mid_w, _, _ = compute_world_midpoint_and_homing_base(observations[i], PRE_LID_ANCHOR_XY)

            # Guardrail 1: Prevent Stage 0 lateral +vy runaway past the chamber (GT lid X_w = -0.54, min = -0.66)
            if self.enable_recovery and self.scheme == "v2" and st.stage_id == 0:
                if float(p_mid_w[0]) < -0.68 and float(actions_out[i, 17]) > 0.0:
                    actions_out[i, 17] = 0.0

            # Track right-gripper grasp -> release lifecycle within current stage
            if float(actions_out[i, 15]) < 0.0:
                st.right_close_steps += 1
                if st.right_close_steps >= 10:
                    st.right_grasped_in_stage = True
                st.right_open_after_grasp_steps = 0
            elif st.right_grasped_in_stage:
                st.right_open_after_grasp_steps += 1

            # Track Stage 1 motionless-in-box stall ONLY when right hand is physically inside Box291 XY!
            r_eef_w = observations[i]["eef_pos"][1].astype(np.float64)
            right_hand_over_box = (
                abs(float(r_eef_w[0] - BOX291_CENTER_XY[0])) <= BOX291_SAFE_HALF_W
                and abs(float(r_eef_w[1] - BOX291_CENTER_XY[1])) <= BOX291_SAFE_HALF_W
            )
            if (
                self.enable_recovery
                and self.scheme == "v2"
                and st.stage_id == 1
                and st.right_grasped_in_stage
                and st.stage_step >= 400
                and right_hand_over_box
                and float(actions_out[i, 15]) < 0.0
                and float(actions_out[i, 9]) < 1.24
                and float(np.linalg.norm(actions_out[i, 16:19])) < 0.05
            ):
                st.box_stall_steps += 1
            else:
                st.box_stall_steps = max(0, st.box_stall_steps - 1)

            st.stage_step += 1
            st.total_step += 1

            # Check in-stage stall retry, slip rollback, or stage handoff condition
            s_cur = st.stage_id
            if self.scheme == "v2" and s_cur in (1, 4):
                req_patience = 25
            elif self.scheme == "v2" and s_cur == 0:
                req_patience = max(18, self.done_patience)
            else:
                req_patience = self.done_patience

            # Guardrail 2: Stage 0 in-stage homing retry (never blindly enter Stage 1 with a closed lid!)
            if (
                self.enable_recovery
                and self.scheme == "v2"
                and s_cur == 0
                and st.stage_step >= 760
                and st.done_streak < req_patience
                and float(p_mid_w[2]) < 1.47
                and st.retries_used.get(0, 0) < 2
            ):
                st.retries_used[0] = st.retries_used.get(0, 0) + 1
                st.handoff_hold_remaining = 0
                st.handoff_reposition_remaining = 140
                st.handoff_reposition_xy = PRE_LID_ANCHOR_XY.copy()
                st.handoff_target_stage = 0
                st.handoff_reset_step = 150
                print(
                    f"[Env {i}] Stage 0 RETRY #{st.retries_used[0]} at total_step={st.total_step} "
                    f"(p_mid_w=({p_mid_w[0]:+.2f},{p_mid_w[1]:+.2f},{p_mid_w[2]:+.2f})) -> homing to pre-lid anchor",
                    flush=True,
                )
                continue

            # Guardrail 2b: Stage 1 in-stage homing retry if old disk was never grasped by step 700
            if (
                self.enable_recovery
                and self.scheme == "v2"
                and s_cur == 1
                and st.stage_step >= 700
                and not st.right_grasped_in_stage
                and st.retries_used.get(1, 0) < 2
            ):
                st.retries_used[1] = st.retries_used.get(1, 0) + 1
                st.handoff_hold_remaining = 0
                st.handoff_reposition_remaining = 140
                st.handoff_reposition_xy = PRE_EXTRACT_ANCHOR_XY.copy()
                st.handoff_target_stage = 1
                st.handoff_reset_step = 0
                print(
                    f"[Env {i}] Stage 1 RETRY #{st.retries_used[1]} at total_step={st.total_step} "
                    f"(p_mid_w=({p_mid_w[0]:+.2f},{p_mid_w[1]:+.2f})) -> homing to chamber extract anchor",
                    flush=True,
                )
                continue

            # Guardrail 3: Stage 2 (4a sponge pickup) in-stage homing retry if no grasp by step 420 (GT median=180)
            if (
                self.enable_recovery
                and self.scheme == "v2"
                and s_cur == 2
                and st.stage_step >= 420
                and not st.right_grasped_in_stage
                and st.retries_used.get(2, 0) < 2
            ):
                st.retries_used[2] = st.retries_used.get(2, 0) + 1
                st.handoff_hold_remaining = 0
                st.handoff_reposition_remaining = 140
                st.handoff_reposition_xy = PRE_SPONGE_ANCHOR_XY.copy()
                st.handoff_target_stage = 2
                st.handoff_reset_step = 0
                print(
                    f"[Env {i}] Stage 2 RETRY #{st.retries_used[2]} at total_step={st.total_step} "
                    f"(p_mid_w=({p_mid_w[0]:+.2f},{p_mid_w[1]:+.2f})) -> re-centering on sponge anchor",
                    flush=True,
                )
                continue

            if self.enable_rollback and s_cur > 0 and st.rollback_streak >= 25 and (s_cur - 1) in self.models:
                st.retries_used[s_cur - 1] = st.retries_used.get(s_cur - 1, 0) + 1
                print(
                    f"[Env {i}] ROLLBACK Stage {s_cur} -> {s_cur - 1} at total_step={st.total_step} "
                    f"(retry #{st.retries_used[s_cur - 1]})",
                    flush=True,
                )
                st.reset_for_next_stage(s_cur - 1)
            elif s_cur < 5 and (s_cur + 1) in self.models:
                early_box_done = (s_cur == 1 and st.box_stall_steps >= 90)
                if st.done_streak >= req_patience or early_box_done or st.stage_step >= self.max_steps[s_cur]:
                    if st.done_streak >= req_patience:
                        reason = "done_head"
                    elif early_box_done:
                        reason = "box_stall_release"
                    else:
                        reason = "max_steps_watchdog"

                    need_release_hold = (
                        self.scheme == "v2"
                        and s_cur in (1, 4)
                        and st.right_grasped_in_stage
                        and self.handoff_release_steps > 0
                        and st.right_open_after_grasp_steps < self.handoff_release_steps
                    )
                    # After Stage 1 drops old disk in box (+0.70, -0.42), lift arm & step left to GT b2 sponge anchor (+0.36, -0.61)
                    need_sponge_reposition = (
                        self.enable_recovery and self.scheme == "v2" and s_cur == 1
                    )
                    if need_release_hold or need_sponge_reposition:
                        rem_hold = (
                            max(0, self.handoff_release_steps - st.right_open_after_grasp_steps)
                            if need_release_hold
                            else 0
                        )
                        hold_act = actions_out[i].copy()
                        hold_act[15] = 1.0
                        hold_act[16:19] = 0.0
                        st.handoff_action = hold_act
                        st.handoff_hold_remaining = rem_hold
                        st.handoff_reposition_remaining = 140 if need_sponge_reposition else 0
                        st.handoff_reposition_xy = PRE_SPONGE_ANCHOR_XY.copy() if need_sponge_reposition else None
                        st.handoff_target_stage = s_cur + 1
                        st.handoff_reset_step = 0
                        if rem_hold > 0:
                            actions_out[i] = hold_act
                        print(
                            f"[Env {i}] Stage {s_cur} -> {s_cur + 1} starting {rem_hold}-step release + "
                            f"{st.handoff_reposition_remaining}-step reposition at total_step={st.total_step} "
                            f"(stage_step={st.stage_step}, reason={reason}, open_steps={st.right_open_after_grasp_steps})",
                            flush=True,
                        )
                    else:
                        print(
                            f"[Env {i}] Stage {s_cur} -> {s_cur + 1} at total_step={st.total_step} "
                            f"(stage_step={st.stage_step}, reason={reason})",
                            flush=True,
                        )
                        st.reset_for_next_stage(s_cur + 1)

        return sanitize_action19_batch(actions_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="ECM 2027 Chained ACT gRPC Policy Client")
    parser.add_argument(
        "--ckpt-root",
        type=str,
        default=os.environ.get("ECM27_CKPT_ROOT", "/home/x/xiaox/data/ecm2027_sim_track/checkpoints/baseline_act"),
    )
    parser.add_argument("--endpoint", type=str, default=os.environ.get("ECM27_EVAL_ENDPOINT", "127.0.0.1:50000"))
    parser.add_argument("--scheme", type=str, choices=["v1", "v2"], default=os.environ.get("ECM27_SCHEME", "v1"))
    parser.add_argument("--ckpt-name", type=str, default=os.environ.get("ECM27_CKPT_NAME", "best.pt"))
    parser.add_argument("--stage-classifier-ckpt", type=str, default=os.environ.get("ECM27_STAGE_CLF_CKPT", ""))
    parser.add_argument("--query-freq", type=int, default=5)
    parser.add_argument("--no-temporal-ensemble", action="store_true", default=False)
    parser.add_argument("--te-decay", type=float, default=float(os.environ.get("ECM27_TE_DECAY", "0.04")))
    parser.add_argument(
        "--handoff-release-steps",
        type=int,
        default=int(os.environ.get("ECM27_HANDOFF_RELEASE_STEPS", "55")),
    )
    parser.add_argument("--no-recovery", action="store_true", default=False)
    parser.add_argument("--enable-rollback", action="store_true", default=False)
    parser.add_argument("--done-threshold", type=float, default=0.62)
    parser.add_argument("--done-patience", type=int, default=12)
    parser.add_argument("--max-episodes", type=int, default=0, help="0 = run until server closes (official eval mode)")
    args = parser.parse_args()

    policy = ChainedACTPolicyOrchestrator(
        ckpt_root=args.ckpt_root,
        scheme=args.scheme,
        ckpt_name=args.ckpt_name,
        stage_classifier_ckpt=args.stage_classifier_ckpt,
        query_freq=args.query_freq,
        use_temporal_ensemble=(not args.no_temporal_ensemble),
        te_decay=args.te_decay,
        handoff_release_steps=args.handoff_release_steps,
        enable_recovery=(not args.no_recovery),
        enable_rollback=args.enable_rollback,
        done_threshold=args.done_threshold,
        done_patience=args.done_patience,
    )

    print(f"[gRPC Client] Connecting to {args.endpoint} ...", flush=True)
    channel = grpc.insecure_channel(
        args.endpoint,
        options=[
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
        ],
    )
    grpc.channel_ready_future(channel).result(timeout=300 * 60)
    client = PolicyClient(channel)

    episodes_completed = 0
    transition = client.get_observation(pb.Empty(), timeout=300 * 60)
    print(f"[gRPC Client] Connected! Active environments N={len(transition.observations)}", flush=True)

    while True:
        for i, (terminated, truncated) in enumerate(zip(transition.terminated, transition.truncated)):
            if terminated or truncated:
                policy.reset(i)
                episodes_completed += 1
                print(
                    f"[gRPC Client] Env {i} episode finished (terminated={terminated}, truncated={truncated}) "
                    f"| total completed={episodes_completed}",
                    flush=True,
                )
                if args.max_episodes > 0 and episodes_completed >= args.max_episodes:
                    print(f"[gRPC Client] Reached --max-episodes={args.max_episodes}, exiting cleanly.", flush=True)
                    return

        observations = [decode_observation(obs) for obs in transition.observations]
        action_rows = policy.act(observations)
        request = pb.ActionBatch(actions=[pb.Action(values=row.tolist()) for row in action_rows])
        try:
            transition = client.step(request, timeout=300 * 60)
        except grpc.RpcError as error:
            if error.code() == grpc.StatusCode.FAILED_PRECONDITION:
                transition = client.get_observation(pb.Empty(), timeout=300 * 60)
                continue
            if error.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.CANCELLED) and args.max_episodes > 0:
                print(f"[gRPC Client] Server closed connection ({error.code()}), exiting.", flush=True)
                return
            raise


if __name__ == "__main__":
    main()
