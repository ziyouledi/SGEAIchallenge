"""Replay both recorded environment action streams for a short diagnostic."""
import argparse
from pathlib import Path
import grpc
from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient
from ecm_pipeline.env_smoke_client import decode, load_actions
import cv2

p = argparse.ArgumentParser()
p.add_argument("--endpoint", required=True)
p.add_argument("--events0", type=Path, required=True)
p.add_argument("--events1", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
rows = [load_actions(a.events0, 300), load_actions(a.events1, 300)]
if any(len(x) != 300 for x in rows):
    raise RuntimeError("Each environment must have 300 recorded actions")
channel = grpc.insecure_channel(a.endpoint, options=[("grpc.max_receive_message_length", 64 * 1024 * 1024), ("grpc.max_send_message_length", 64 * 1024 * 1024)])
grpc.channel_ready_future(channel).result(timeout=1800)
client = PolicyClient(channel)
tr = client.get_observation(pb.Empty(), timeout=300)
if len(tr.observations) != 2:
    raise RuntimeError("Expected exactly two environments")
for step in range(301):
    if step in (0, 60, 120, 299, 300):
        for env in range(2):
            rgb = decode(tr.observations[env])["first_person_camera_rgb"]
            cv2.imwrite(str(a.out / f"env{env}_step{step:03}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if step < 300:
        tr = client.step(pb.ActionBatch(actions=[pb.Action(values=rows[i][step].tolist()) for i in range(2)]), timeout=300)
print("Completed 300 actions in each environment", flush=True)
