"""Render annotated 3-camera (Head + Left/Right Wrist + HUD) MP4 clips from recorded Isaac Sim eval episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np


def load_episode_events(ep_dir: Path) -> tuple[dict[int, list[float]], list[tuple[int, str]], dict[str, Any]]:
    score = json.loads((ep_dir / "score.json").read_text())
    actions_by_step: dict[int, list[float]] = {}
    score_events: list[tuple[int, str]] = []
    with open(ep_dir / "events.jsonl", "r") as f:
        for line in f:
            obj = json.loads(line)
            t = obj.get("type")
            if t == "action":
                actions_by_step[int(obj["step"])] = obj["values"]
            elif t == "score_point":
                st = int(round(float(obj.get("sim_time_s", 0.0)) / 0.02))
                score_events.append((st, str(obj.get("point", ""))))
    score_events.sort(key=lambda x: x[0])
    return actions_by_step, score_events, score


def iter_decoded_rgb(video_path: Path):
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            yield frame.to_ndarray(format="rgb24")


def render_clip(
    ep_dir: Path,
    out_mp4: Path,
    title: str,
    start_step: int,
    end_step: int,
    stride: int = 4,
    out_fps: int = 30,
) -> None:
    actions_by_step, score_events, score = load_episode_events(ep_dir)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    head_iter = iter_decoded_rgb(ep_dir / "first_person_camera_rgb.mp4")
    left_iter = iter_decoded_rgb(ep_dir / "left_hand_camera_rgb.mp4")
    right_iter = iter_decoded_rgb(ep_dir / "right_hand_camera_rgb.mp4")

    # Canvas: HUD bar (68px) + [Head 640x480 | Left+Right wrists 240x240 stacked] = 880 x 548 (even dims for H.264)
    W, H = 880, 548
    out_container = av.open(str(out_mp4), mode="w")
    out_stream = out_container.add_stream("libx264", rate=out_fps)
    out_stream.width = W
    out_stream.height = H
    out_stream.pix_fmt = "yuv420p"
    out_stream.options = {"crf": "23", "preset": "fast"}

    written = 0
    for idx, (h_rgb, l_rgb, r_rgb) in enumerate(zip(head_iter, left_iter, right_iter)):
        if idx < start_step:
            continue
        if idx > end_step:
            break
        if (idx - start_step) % stride != 0:
            continue

        # Resize panels
        h_img = cv2.resize(h_rgb, (640, 480), interpolation=cv2.INTER_AREA)
        l_img = cv2.resize(l_rgb, (240, 240), interpolation=cv2.INTER_AREA)
        r_img = cv2.resize(r_rgb, (240, 240), interpolation=cv2.INTER_AREA)

        # Label wrist cameras
        cv2.putText(l_img, "LEFT WRIST", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        cv2.putText(r_img, "RIGHT WRIST", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(h_img, "HEAD CAMERA", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        body = np.concatenate([h_img, np.concatenate([l_img, r_img], axis=0)], axis=1)  # (480, 880, 3)

        # Build HUD bar
        hud = np.full((68, W, 3), 24, dtype=np.uint8)
        earned = [pt.split("_")[0] for st, pt in score_events if st <= idx]
        act = actions_by_step.get(idx + 1) or actions_by_step.get(idx)

        line1 = f"{title} | step={idx:4d} ({idx*0.02:5.1f}s) | score={len(earned)}/{score.get('process_score', 0)} pts={','.join(earned) if earned else '-'}"
        cv2.putText(hud, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        if act is not None:
            lx, ly, lz = act[0], act[1], act[2]
            rx, ry, rz = act[7], act[8], act[9]
            gl, gr = act[14], act[15]
            vx, vy, wz = act[16], act[17], act[18]
            g_str = "CLOSED" if gr < 0.0 else "OPEN"
            g_col = (255, 90, 90) if gr < 0.0 else (90, 255, 120)
            line2 = f"L=({lx:+.2f},{ly:+.2f},{lz:+.2f}) R=({rx:+.2f},{ry:+.2f},{rz:+.2f}) | base=({vx:+.2f},{vy:+.2f},{wz:+.2f})"
            cv2.putText(hud, line2, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(hud, f"gR={gr:+.2f} ({g_str})", (650, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, g_col, 2, cv2.LINE_AA)

        canvas = np.concatenate([hud, body], axis=0)  # (548, 880, 3) RGB
        av_frame = av.VideoFrame.from_ndarray(canvas, format="rgb24")
        for packet in out_stream.encode(av_frame):
            out_container.mux(packet)
        written += 1

    for packet in out_stream.encode():
        out_container.mux(packet)
    out_container.close()
    print(f"[Rendered] {out_mp4.name}: {written} frames ({written/out_fps:.1f}s @ {out_fps}fps) from steps [{start_step}..{end_step}]", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Eval F annotated success/failure clips")
    parser.add_argument("--eval-dir", type=str, required=True, help="Path to episodes/<run_ts> dir")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for rendered MP4s")
    parser.add_argument("--stride", type=int, default=4, help="Frame subsampling stride (4 = ~4x speed)")
    args = parser.parse_args()

    ep_root = Path(args.eval_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Curated Success vs Failure clips from Eval F (1304254)
    specs = [
        ("01_s0_s1_SUCCESS_env0_ep0.mp4", "env_0000/episode_000000", "S0+S1 SUCCESS (4/13)", 0, 1650),
        ("02_s0_FAIL_env0_ep1.mp4", "env_0000/episode_000001", "S0 FAIL open_lid (0/13)", 0, 1750),
        ("03_s1_FAIL_empty_grasp_env1_ep0.mp4", "env_0001/episode_000000", "S1 FAIL empty grasp (2/13)", 1800, 3100),
        ("04_s1_FAIL_box_miss_env1_ep3.mp4", "env_0001/episode_000003", "S1 FAIL box miss (3/13)", 1450, 3800),
        ("05_s2_FAIL_sponge_empty_grasp_env0_ep0.mp4", "env_0000/episode_000000", "S2 FAIL sponge grasp (4/13)", 1550, 3300),
        ("06_s2_FAIL_sponge_stall_env0_ep3.mp4", "env_0000/episode_000003", "S2 FAIL sponge stall (4/13)", 3350, 5000),
    ]

    for fname, rel_ep, title, st, en in specs:
        ep_dir = ep_root / rel_ep
        if not ep_dir.exists():
            print(f"[Skip] Missing {ep_dir}", flush=True)
            continue
        render_clip(ep_dir, out_dir / fname, title, st, en, stride=args.stride)


if __name__ == "__main__":
    main()
