"""Short gRPC smoke client for checking scene stability (table / sponge) in the eval env.

Modes:
  hold   : repeat one fixed arm/gripper target with zero base velocity.
  replay : open-loop replay of the first N actions from a recorded events.jsonl.

Writes the head-camera stream to <out>/head.mp4 and robot proprio to <out>/proprio.npz.
Does not touch simulator physics or scoring; it is only a policy-side client.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import grpc
import numpy as np

from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient

FIELD_SHAPES = {
    "first_person_camera_rgb": (np.uint8, (480, 640, 3)),
    "eef_pos": (np.dtype("<f4"), (2, 3)),
    "gripper_pos": (np.dtype("<f4"), (2,)),
}


def decode(obs):
    return {k: np.frombuffer(getattr(obs, k), dtype=dt).reshape(sh).copy() for k, (dt, sh) in FIELD_SHAPES.items()}


def load_actions(path: Path, n: int) -> np.ndarray:
    rows = []
    with path.open() as fh:
        for line in fh:
            if '"type": "action"' not in line:
                continue
            rows.append(json.loads(line)["values"])
            if len(rows) >= n:
                break
    return np.asarray(rows, dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True)
    p.add_argument("--mode", choices=("hold", "replay"), required=True)
    p.add_argument("--events", type=Path, required=True, help="events.jsonl used for replay / hold pose")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    recorded = load_actions(args.events, args.steps)
    if args.mode == "hold":
        hold = recorded[0].copy()
        hold[16:19] = 0.0  # zero base velocity
        actions = np.repeat(hold[None], args.steps, axis=0)
    else:
        actions = recorded

    channel = grpc.insecure_channel(args.endpoint, options=[
        ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ("grpc.max_send_message_length", 64 * 1024 * 1024),
    ])
    grpc.channel_ready_future(channel).result(timeout=60 * 60)
    client = PolicyClient(channel)
    tr = client.get_observation(pb.Empty(), timeout=60 * 60)

    writer = cv2.VideoWriter(str(args.out / "head.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50, (640, 480))
    eef, grip = [], []
    for t in range(len(actions)):
        o = decode(tr.observations[0])
        writer.write(cv2.cvtColor(o["first_person_camera_rgb"], cv2.COLOR_RGB2BGR))
        if t in (0, 60, 120, 299):
            cv2.imwrite(str(args.out / f"head_{t:04d}.png"), cv2.cvtColor(o["first_person_camera_rgb"], cv2.COLOR_RGB2BGR))
        eef.append(o["eef_pos"])
        grip.append(o["gripper_pos"])
        row = actions[t]
        tr = client.step(pb.ActionBatch(actions=[pb.Action(values=row.tolist())] * len(tr.observations)),
                         timeout=60 * 60)
        if t % 50 == 0:
            print(f"[smoke] step={t} eefL={o['eef_pos'][0].round(3)} eefR={o['eef_pos'][1].round(3)}", flush=True)
    writer.release()
    np.savez(args.out / "proprio.npz", eef_pos=np.asarray(eef), gripper_pos=np.asarray(grip), actions=actions)
    print(f"[smoke] done -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
