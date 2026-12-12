#!/usr/bin/env bash
#SBATCH --job-name=ecm_slice_chk
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/home/x/xiaox/data/ecm2027_sim_track/logs/03_slice_chk_%j.out
#SBATCH --error=/home/x/xiaox/data/ecm2027_sim_track/logs/03_slice_chk_%j.err

set -euo pipefail

/home/x/xiaox/software/ecm2027-stack/.venv-train/bin/python - <<'PY'
import numpy as np
import h5py
import pyarrow.parquet as pq

JOINT_DEFAULT_POS = np.array([
    0.9300000071525574, 0.0, 0.0, 0.0, 0.0, 2.5,
    *([0.0] * 40),
    1.559999942779541, 0.0, 0.0, 0.0,
    1.1344640254974365, -1.1344640254974365, 0.3499999940395355,
    -1.3089970350265503, 1.3089970350265503,
    -0.5235987901687622, 0.5235987901687622,
    -1.5707963705062866, 1.5707963705062866,
    *([0.0] * 18)
], dtype=np.float32)

h5_path = "/home/x/xiaox/data/ecm2027_sim_track/probe/extracted_b2/ChamberServiceTask_1792554403175855/galbot_success.hdf5"
pq_path = "/home/x/xiaox/data/ecm2027_sim_track/probe/Roco_ChamberTask_LeRobot_v30/batch2/ChamberServiceTask_1792554403175855/data/chunk-000/file-000.parquet"

with h5py.File(h5_path, "r") as f:
    g = f["data/demo_0"]
    obs_jp = g["obs/joint_pos"][:]
    state_jp = g["states/articulation/robot/joint_position"][:]
    actions = g["actions"][:]
    proc_actions = g["processed_actions"][:]
    eef_pos = g["obs/eef_pos"][:]
    eef_quat = g["obs/eef_quat"][:]
    grip_pos = g["obs/gripper_pos"][:]
    chamber_jp = g["states/articulation/Chamber001_01/joint_position"][:]
    chamber_root = g["states/articulation/Chamber001_01/root_pose"][:]
    robot_root = g["states/articulation/robot/root_pose"][:]
    old_pose = g["states/rigid_object/Chamber002/root_pose"][:]
    new_pose = g["states/rigid_object/Chamber002_01/root_pose"][:]
    sponge_pose = g["states/rigid_object/spongebody/root_pose"][:]

table = pq.read_table(pq_path)
pq_state = np.stack(table["observation.state"].to_numpy())
pq_act = np.stack(table["action"].to_numpy())
pq_ts = table["timestamp"].to_numpy()

print("T_h5:", len(obs_jp), "T_pq:", len(pq_state))
print("max |obs_jp[0] - state_jp[0]|:", np.max(np.abs(obs_jp[0] - state_jp[0])))
print("max |obs_jp[0] - (state_jp[0] - JOINT_DEFAULT_POS)|:", np.max(np.abs(obs_jp[0] - (state_jp[0] - JOINT_DEFAULT_POS))))
print("obs_jp[0] indices [0,5,46,50,51,52,53,54]:", obs_jp[0, [0,5,46,50,51,52,53,54]])
print("state_jp[0] indices [0,5,46,50,51,52,53,54]:", state_jp[0, [0,5,46,50,51,52,53,54]])
print("max |pq_state - obs_jp[:-1]|:", np.max(np.abs(pq_state - obs_jp[:-1])))
print("max |pq_act - actions[:-1]|:", np.max(np.abs(pq_act - actions[:-1])))
print("max |actions - proc_actions|:", np.max(np.abs(actions - proc_actions)))
print("pq timestamps[:5], dt:", pq_ts[:5], np.median(np.diff(pq_ts)))

print("chamber_jp min/max per col:", chamber_jp.min(axis=0), chamber_jp.max(axis=0))
print("chamber_root[0]:", chamber_root[0])
print("robot_root[0]:", robot_root[0])
print("old_pose[0,:3] -> [-1,:3]:", old_pose[0, :3], old_pose[-1, :3])
print("new_pose[0,:3] -> [-1,:3]:", new_pose[0, :3], new_pose[-1, :3])
print("sponge_pose[0,:3] -> min/max:", sponge_pose[0, :3], sponge_pose[:, :3].min(axis=0), sponge_pose[:, :3].max(axis=0))
print("eef_pos[0]:", eef_pos[0], "actions[0, :14]:", actions[0, :14])
print("left gripper action min/max:", actions[:, 14].min(), actions[:, 14].max())
print("right gripper action min/max:", actions[:, 15].min(), actions[:, 15].max())

# Exact 13-point milestone simulation on states/
T = len(obs_jp)
dt = 0.02
lid_col = int(np.argmax(chamber_jp.ptp(axis=0)))
lid_raw = chamber_jp[:, lid_col]
print(f"lid_col={lid_col}, lid_raw[0]={lid_raw[0]:.4f}, min={lid_raw.min():.4f}, max={lid_raw.max():.4f}")
# Range -pi/2 to 0 -> norm: 0 closed, 1 open
# Check whether 0 is closed at t=0:
if abs(lid_raw[0]) < 0.05:
    # closed at 0, opens toward -pi/2 or +pi/2
    span = np.pi / 2.0
    lid_angle = np.clip(np.abs(lid_raw), 0.0, span)
    lid_norm = lid_angle / span
else:
    span = np.pi / 2.0
    lid_norm = np.clip((lid_raw - lid_raw[0]) / (-lid_raw[0]), 0.0, 1.0)
    lid_angle = lid_norm * span

old_pos = old_pose[:, :3]
new_pos = new_pose[:, :3]
sponge_pos = sponge_pose[:, :3]

points = np.zeros(13, dtype=bool)
first_step = np.full(13, -1, dtype=int)
hold = np.zeros(4, dtype=np.float64)
face_time = np.zeros(5, dtype=np.float64)
new_min_z = np.inf
sponge_min_z = np.inf
old_ref = None

for t in range(T):
    if t == 0:
        old_speed = new_speed = lid_rate = np.inf
    else:
        old_speed = np.linalg.norm(old_pos[t] - old_pos[t-1]) / dt
        new_speed = np.linalg.norm(new_pos[t] - new_pos[t-1]) / dt
        lid_rate = abs(lid_angle[t] - lid_angle[t-1]) / dt
    new_min_z = min(new_min_z, new_pos[t, 2])
    sponge_min_z = min(sponge_min_z, sponge_pos[t, 2])
    if old_ref is None and (t + 1) >= 25:
        old_ref = old_pos[t].copy()

    def award(idx, cond):
        if cond and not points[idx]:
            points[idx] = True
            first_step[idx] = t

    # Stage 1
    lid_rise = 0.698 * np.sin(lid_angle[t])
    award(0, lid_rise >= 0.01)
    cond_1b = points[0] and (lid_norm[t] >= 0.4) and (lid_rate <= 0.1)
    hold[0] = hold[0] + dt if cond_1b else 0.0
    award(1, points[0] and hold[0] >= 1.0)
    s1 = points[0] and points[1]

    # Stage 2
    if s1 and old_ref is not None:
        award(2, old_pos[t, 2] >= old_ref[2] + 0.01)
    s2 = s1 and points[2]

    # Stage 3
    in_box = (abs(old_pos[t, 0] - 0.6979) <= 0.175) and (abs(old_pos[t, 1] - (-0.4223)) <= 0.175) and (old_pos[t, 2] < 0.8049)
    cond_3 = s2 and in_box and (old_speed <= 0.05)
    hold[1] = hold[1] + dt if cond_3 else 0.0
    award(3, s2 and hold[1] >= 1.0)
    s3 = s2 and points[3]

    # Stage 4
    award(4, s3 and (sponge_pos[t, 2] >= sponge_min_z + 0.01))
    if s3 and points[4] and old_ref is not None:
        rel = sponge_pos[t] - old_ref
        height = rel[2] + 0.183
        dists = np.array([
            rel[0] + 0.344,
            0.344 - rel[0],
            rel[1] + 0.347,
            0.347 - rel[1],
            height,
        ])
        nd_idx = int(np.argmin(dists))
        nd = dists[nd_idx]
        in_cav = (nd >= -0.01) and (height <= 0.30)
        # Geometric contact proxy (sponge half-thickness ~ 0.03-0.06m, check <= 0.08m)
        touching = in_cav and (nd <= 0.065)
        for fi in range(5):
            if touching and fi == nd_idx:
                face_time[fi] += dt
                if face_time[fi] >= 0.5:
                    award(5 + fi, True)
            else:
                face_time[fi] = 0.0
    s4 = s3 and all(points[4:10])

    # Stage 5
    award(10, s4 and (new_pos[t, 2] >= new_min_z + 0.01))
    at_tgt = (old_ref is not None) and (np.linalg.norm(new_pos[t] - old_ref) <= 0.05)
    cond_5b = s4 and points[10] and at_tgt and (new_speed <= 0.05)
    hold[2] = hold[2] + dt if cond_5b else 0.0
    award(11, s4 and points[10] and hold[2] >= 1.0)
    s5 = s4 and points[10] and points[11]

    # Stage 6
    cond_6 = s5 and (lid_norm[t] <= 0.005) and (lid_rate <= 0.1)
    hold[3] = hold[3] + dt if cond_6 else 0.0
    award(12, s5 and hold[3] >= 1.0)

POINT_NAMES = (
    "1a_lid_lifted_1cm", "1b_lid_stable_open", "2_part_lifted_1cm", "3_part_in_box_stable",
    "4a_sponge_picked_up", "4b_wipe_wall_x_neg", "4b_wipe_wall_x_pos", "4b_wipe_wall_y_neg",
    "4b_wipe_wall_y_pos", "4b_wipe_floor", "5a_new_part_lifted_1cm", "5b_new_part_placed_stable",
    "6_lid_closed_stable",
)
print("=== Milestone Triggers ===")
for name, ok, st in zip(POINT_NAMES, points, first_step):
    print(f"  {name:28s}: {str(ok):5s} at step {st:5d} ({st*dt:6.2f}s)")
PY
