# SGEAIchallenge (ECM 2027 Chamber Service) — Project Context & Live Progress

**Last Updated**: 2026-12-11 20:42 (UTC+8)  
**Competition Deadline**: 2026-12-31 (Online Simulation Track, 20 episodes × 13 pts = 260 pts; Onsite Grand Finals: 2027-03-20 Singapore)  
**Team ID Status**: Applied, awaiting official `ECM-xxx` Team ID (submission deferred until received; `ecm_pipeline/Dockerfile.policy` is ready).

---

## 1. Cluster Environment & Operational Rules (`soc-cluster`)

* **SSH**: Non-interactive alias `soc-cluster` (`xlogin2`); login node lightweight only, all compute/training/sim via Slurm.
* **Paths on `soc-cluster`**:
  * Repo & custom pipeline: `/home/x/xiaox/projects/ecm2027_sim_track` (`ecm_pipeline/`, `slurm/`)
  * Training venv (PyTorch 2.15 + CUDA 13.2, PyAV, PyArrow, HDF5, gRPC): `/home/x/xiaox/software/ecm2027-stack/.venv-train`
  * Simulator venv (Isaac Sim 6.0.1 + patched Isaac Lab `28a37ce` + Git LFS assets, 100% `check_environment.py` OK): `/home/x/xiaox/software/ecm2027-stack/.venv-sim`
  * Data, slices, checkpoints, eval logs: `/home/x/xiaox/data/ecm2027_sim_track/`
* **QOS `normal` 8-GPU Heterogeneous Limits (`MaxTRESPU`)**:
  * Total: `cpu=256`, `gres/gpu=8`
  * Per-type caps: `a100-40=2`, `a100-80=1`, `h100-47=2`, `h100-96=1`, `h200-141=1`, `h200-71=1`, `nv=8`
* **Known Cluster Pitfalls & Blacklisted Nodes**:
  * **Exclude nodes**: `--exclude=xgph3,xgpi0,xgpj0` (`xgph3` broken driver; `xgpi0` CUDA illegal memory access; `xgpj0` transient NFS libtorch hiccup; `xgpe2` no GPU device).
  * **Isaac Sim 6.0.1 rendering**: Use `--gres=gpu:nv:1 --constraint=t4` (`xgpf*` Turing RT-Core nodes, natively headless without `xvfb-run`).
  * **Partition tip**: `-p gpu` (3h limit) has idle `xgph[10,12]` (`a100-40`) and `xgpi[11-15]` (`h100-47`) not present in `gpu-long`; chain 3h runs with `--dependency=afterany` + `--resume`.

---

## 2. Dataset & Slicing Status

* **Dataset Discovery**: Official Hugging Face `sgeaichallenge/ecm2027_sim_data` contains `Roco_ChamberTask_LeRobot_v30/` with H.264 3-camera MP4s + fixed dynamic `observation.state (77)` + `action (20)` verified at `0.0` error vs `galbot_success.hdf5` (~35 MB/ep instead of 2.9 GB/ep!).
* **Cached Locally (`~/data/ecm2027_sim_track/lerobot`, 23 GB total)**: All **673** multi-camera episodes (`batch1` 173 + `batch3` 200 + `batch4` 300) + **120** ground-truth `batch2` HDF5s (`states/`).
* **v1 6-Stage Slicing (`sliced_full/`)**: BiGRU + Monotonic Viterbi trained on 117 clean GT HDF5s -> **89.67% frame accuracy**, **0.48s (24 steps) median boundary error**.
* **v2 Structural 6-Stage Slicing (`sliced_full/v2_manifest.json`)**:
  * `v2_s0_open_lid` (673 segs, mean 385f)
  * `v2_s1_extract_and_pack` (672 segs, mean 399f — **merged Stage 1+2**, eliminates mid-air handoff jitter)
  * `v2_s2_pickup_sponge` (673 segs, mean 189f — **isolated `4a`**, validated on 117 GT eps with **0.12s / 6 steps median error**)
  * `v2_s3_wipe_five_faces` (673 segs, mean 2869f — **isolated `4b`**)
  * `v2_s4_install_new_part` (672 segs, mean 613f)
  * `v2_s5_close_lid` (673 segs, mean 378f)

---

## 3. Experiment Log & Key Engineering Discoveries

### Closed-Loop Isaac Sim 6.0.1 Evaluations (13-Point Official Scorer)
| Run / Job | Policy Config | Episodes | Mean Score | Milestone Breakdown & Key Insight |
| :--- | :--- | :---: | :---: | :--- |
| `replay` (`1287267`) | Open-loop GT HDF5 action replay | 1 | **10 / 13** | `1a, 1b, 2, 3, 4a` + all 5 `4b` faces credited; confirms local physics & contact scoring match official rubric. |
| `v1_run_1288680` | `act_full673_v1` (`best.pt`, 52-dim w/ `prev_action`, TE `q=5`, no clf) | 8 | **0.625 / 13** (4.81%) | `1a`: **5/8 (62.5%)**, `1b`: **0/8**. **Root cause found via `events.jsonl` vs GT**: `prev_action` in `proprio` caused Copycat Freezing at `L_x=+0.24` (never pushed lid forward to `L_x=+0.66`). |
| `v1_run_1295019` (Eval A) | `act_v3_nofreeze` (`latest.pt`, 33-dim no-freeze, `--no-TE`, `q=15`, + `stage_classifier_v2`) | 8 (+2 shutdown stubs) | **1.125 / 13** (8.65%; raw 0.90/10) | **Peak 4/13!** `1a`: 3/8, `1b`: 3/8, **`2_part_lifted_1cm`: 2/8**, **`3_part_in_box_stable`: 1/8**. False `Stage 1->0` rollback wasted steps; `q=15` no-TE hurt lid approach (`1a` 3/8). |
| `v1_run_1295020` (Eval B) | `hybrid_dp0_actv3` (Diffusion Policy Stage 0 + ACT v3 Stage 1..5) | 8 (+2 stubs) | **0.125 / 13** (raw 0.10/10) | `1a`: 1/8, `1b`: 0/8. Global-pooled DP lost 2D spatial precision vs ACT 2D tokens; main line focuses on ACT. |
| `v1_run_1299210` (Eval C) | `act_v3_nofreeze` (`latest.pt`, TE `q=5` `decay=0.015`, sharp gripper, no false rollback) | 8 (+2 shutdown stubs) | **1.375 / 13** (10.58%; raw 1.10/10) | **Best verified mean!** Valid 8-ep scores `[0, 1, 1, 1, 3, 2, 3, 0]`: `1a` **6/8 (75.0%)**, `1b` 3/8 (37.5%), `2_part_lifted_1cm` 2/8 (25.0%). **Root causes diagnosed from `events.jsonl`**: (1) `1a->1b` stalled at `L_x=0.45–0.55m` vs GT `0.663m` (+ high lag from `TE decay=0.015`); (2) in `env_0001/ep0`, `Stage 1->2` fired at `step 1712` while `gR=-1.00`, and Stage 2's simultaneous `gR=+1.0` + `R_z +20cm` jump at `step 1715` yanked the disk out before `1.0s` box settle. |
| `v1_run_1301028` (Eval D) | `act_v3_r34_eval_d` (`latest.pt`, ResNet-34 S0–S3 + S4–S5 nofreeze, TE `q=5` `decay=0.04`, 55-step Stage 1/4 stationary release hold, `wall_timeout=35m`) | 8 (+2 filtered) | **1.75 / 13** (13.46%) | **New best mean (+27% vs Eval C)!** Scores `[0, 1, 4, 3, 0, 0, 4, 2]`: `1a` 5/8 (62.5%), **`1b` 4/8 (50.0%, 80% `1a->1b` conversion!)**, **`2_part_lifted` 3/8 (37.5%)**, **`3_part_in_box_stable` 2/8 (25.0%, two 4/13 eps!)**. Root causes found for remaining losses: (1) Stage 0 lateral `+vy` runaway past `X_w=-0.54` (`vy_sum=+200`) & blind 1600-step watchdog switch without retry; (2) Stage 1->2 finished at the box (`X_w≈+0.85`) instead of GT `b2` pre-sponge anchor `(+0.36, -0.61)`. |
| `v1_run_1302950` (Eval E) | `act_v3_r34_eval_e` (all 6 stages ResNet-34 + 33-dim `stage_classifier_v3/best.pt` + Stage 0 lateral clamp & retry + Stage 1 `box_stall_release` + `b2` reposition, `wall_timeout=42m`) | 8 (+2 filtered) | **1.88 / 13** (14.42%) | **New best mean! Zero `0/13` episodes!** Scores `[1, 1, 3, 3, 2, 1, 2, 2]`: **`1a` 8/8 (100.0%!)**, **`1b` 5/8 (62.5%!)**, `2_part_lifted` 2/8 (25.0%), `3_part_in_box` 0/8. Stage 0 retry rescued 2 failed lids (`ep0, ep2`) cleanly (`dist<=0.039m`). **Bug found in `box_stall_release`**: checked `p_mid_w[0] > 0.05` (hand midpoint) instead of right-hand `obs["eef_pos"][1]` inside `Box291` (`(0.698, -0.422) ± 0.14`), causing `env_0000/ep2,ep3` to release the old disk early at `R_x_w≈+0.37` (right onto the sponge table!) before reaching the box. |
| `v1_run_1304254` (Eval F) | `act_v4_r34_bce_eval_f` (mid-training S0 ep12, S1 ep10, S2 ep11, S3 ep3, S4 ep5, S5 ep9 + 33-dim `stage_classifier_v3/best.pt` + exact `Box291` right-hand XY check + Stage 0/1/2 homing retry `140` steps, `wall_timeout=45m`) | 8 (+2 filtered) | **2.38 / 13** (18.27%) | **MAJOR NEW BEST (+26.6% vs Eval E, +36% vs Eval D)!** Scores `[4, 0, 1, 4, 2, 3, 2, 3]`: **`1a` 7/8 (87.5%)**, **`1b` 6/8 (75.0%!)**, **`2_part_lifted` 4/8 (50.0%!)**, **`3_part_in_box_stable` 2/8 (25.0%, two 4/13 eps)**. Exact `Box291` right-hand check restored `4/13` cleanly; `4a_sponge_picked_up` still `0/2` — log shows Stage 2 walked left from `X_w=+0.36` to `+0.04..-0.07` (overshooting sponge at `X_w=+0.37`!). |

### Trained Models & Checkpoints (`~/data/ecm2027_sim_track/checkpoints/`)
1. **`act_full673_v1`** (52-dim proprio, ResNet-18, all 6 stages COMPLETED): `S0 val_l1=0.1909`, `S1=0.2336`, `S2=0.1646`, `S3=0.1393`, `S4=0.1707`, `S5=0.2353`.
2. **`stage_classifier_v1`** (COMPLETED/saved): **94.27% val acc**, `val_done_bce=0.1076`.
3. **`stage_classifier_v2`** (`1291833`, COMPLETED 8/8 ep, 52-dim w/ `prev_action`): **93.53% val acc**, `val_done_bce=0.1312`.
4. **`stage_classifier_v3`** (`1301051->1301052`, 13/20 ep TIMEOUT-saved, 33-dim pure kinematic proprio — **NO `prev_action`**, `proprio_dropout=0.20`): **`val_acc=93.19%`**, `train_acc=99.90%`, `val_done_bce=0.1488` (`best.pt` ready!).
5. **`dp_v3_nofreeze`** (`1291827_0`, **COMPLETED 40/40 ep**, 33-dim pure proprio, 1D-UNet DDPM/DDIM): `Stage 0 (v2_s0_open_lid)` **`best_val_mse=0.0298`, `last_train_mse=0.0144`**.
6. **`act_v3_nofreeze`** (33-dim pure kinematic proprio — **NO `prev_action`**, v2 stages, all 6 stages trained):
   * `Stage 0` (`v2_s0_open_lid`): 26 ep (`best_val_l1=0.2093`, `last_tr=0.0777`)
   * `Stage 1` (`v2_s1_extract_and_pack`): 26+ ep (`best_val_l1=0.2372`, `last_tr=0.0601`)
   * `Stage 2` (`v2_s2_pickup_sponge`): 32 ep (`best_val_l1=0.1756`, `last_tr=0.0495`)
   * `Stage 3` (`v2_s3_wipe_five_faces`): **COMPLETED** 25/25 ep (`best_val_l1=0.1887`, `last_tr=0.0756`)
   * `Stage 4` (`v2_s4_install_new_part`): 25+ ep (`best_val_l1=0.2211` @ep 19, `last_tr=0.0553`)
   * `Stage 5` (`v2_s5_close_lid`): **COMPLETED** 35/35 ep (`best_val_l1=0.2738` @ep 21, `last_tr=0.0637`)
7. **`act_v3_r34`** (33-dim pure proprio, **ResNet-34**, `--proprio-dropout 0.12`, dense `stride=1` on S0–S2 & S4–S5, `stride=3` on S3 — **ALL 6 STAGES COMPLETED**):
   * `Stage 0` (`1299212`, `chunk=60`): **COMPLETED** 25/25 ep (`val_l1=0.2211`, `last_tr=0.0586`)
   * `Stage 1` (`1299214`, `chunk=50`): **COMPLETED** 25/25 ep (`val_l1=0.2380`, `last_tr=0.0436`)
   * `Stage 2` (`1299215`, `chunk=50`): **COMPLETED** 35/35 ep (`val_l1=0.1807`, `last_tr=0.0337`)
   * `Stage 3` (`1299216`, `chunk=75, stride=3`): **COMPLETED** 25/25 ep (`val_l1=0.2062`)
   * `Stage 4` (`1301055`, `chunk=50, stride=1`): **COMPLETED** 25/25 ep (`val_l1=0.2222`, `last_tr=0.0384`)
   * `Stage 5` (`1301056->1301057`, `chunk=50, stride=1`): **COMPLETED** 24/25 ep (`val_l1=0.2754`, `last_tr=0.0508`)
8. **`act_v4_r34_bce`** (Warm-started from `act_v3_r34`, **whole-vector** proprio dropout `0.15`, 6D Cartesian `eef_aux_head` `0.15`, explicit binary gripper BCE `0.35`, `±5%` multi-camera spatial crop aug, expanded Stage 2 `[b2-50, b_sponge+15)` window — **5/6 STAGES COMPLETED, S3 AT 12/16 EP**):
   * `Stage 0` (`1303034`): **COMPLETED** 18/18 ep (**`val_l1=0.2202` — new best!**, `val_grip_bce=0.0485`)
   * `Stage 1` (`1303036`): **COMPLETED** 18/18 ep (**`val_l1=0.2357`**, `val_grip_bce=0.1181`)
   * `Stage 2` (`1303037`): **COMPLETED** 25/25 ep (**`val_l1=0.1755`**, `train_l1=0.0433`)
   * `Stage 3` (`1303060`, `xgpi10` `h100-96`): **RUNNING** 12/16 ep (`val_l1=0.2007`, `val_grip_bce=0.1201`, ~2.5h left)
   * `Stage 4` (`1303041`): **10/16 ep saved** (`val_l1=0.2192`, beats v3 `0.2212`)
   * `Stage 5` (`1303043`): **COMPLETED** 16/16 ep (**`val_l1=0.2746` — new best!**, `val_grip_bce=0.0504`)

---

## 4. Immediate Next Actions (Day 3 | 2026-12-11)

1. **Break through `4a_sponge_picked_up` (unlocking 6-pt Phase 2 Wipe Chamber!)**:
   * Inspect `env_0000/ep0` & `env_0000/ep3` (`4/13` eps in Eval F `1304254`) in Stage 2: why did Stage 2 walk left from `(+0.36, -0.61)` to `X_w=+0.04..-0.07` past the sponge `(0.37, -0.50)`? Fix the `PRE_SPONGE_ANCHOR_XY` (remember `p_mid_w` vs `R_eef_w`: when right hand is over sponge `R_x_w=+0.37`, `p_mid_w_x = +0.37 - 0.31 = +0.06`!! `Stage 2` WAS TRYING TO CENTER THE **RIGHT HAND** OVER THE SPONGE AT `R_x_w=+0.37` -> `p_mid_w_x=+0.06`, AND OUR RETRY KEPT PULLING IT BACK AWAY FROM `+0.06` TO `+0.36`!!).
   * Launch **Eval G** on idle T4 with **final-epoch `act_v4_r34_bce`** (S0 18ep, S1 18ep, S2 25ep, S3 12+ep, S5 16ep) + fixed sponge right-hand alignment!
2. **Utilize 7 idle GPUs**: Finish `act_v4` Stage 4 (remaining 6 epochs) and start `./scripts/run_rerender.sh` multi-background augmentation for Phase 2 robustness.
3. **Phase 2 Multi-Background Augmentation**: Launch `./scripts/run_rerender.sh` batch synthesis on freed GPUs once `act_v4_r34_bce` converges.

### CPU physics short smoke check (job 1308119)
Existing completed job `1308119` ran 300 steps (6 simulated seconds) per case at `/home/x/xiaox/data/ecm2027_sim_track/eval_results/env_smoke_1308119/`. In `B_hold_cpu`, explicit `--device=cpu` logged `Environment device : cpu`; head-camera frames 0 and 299 show the table and sponge still together. This is a short stationary observation, not a full policy evaluation or a measured object pose. The job's `A_hold_default` also logged CPU, so this comparison does not establish that omitting the flag caused GPU physics in earlier evaluations. Local and remote `slurm/10_fast_eval_v1.sh` already contain `--device=cpu`. Next: investigate earlier eval logs and configurations before attributing the reported table disappearance to GPU physics.

### Eval A–F device audit
Job logs `1295019`, `1295020`, `1299210`, `1301028`, `1302950`, and `1304254` each show saved `chamber_server_eval.json` with `device: cpu` and subsequently report `Environment device : cpu`. The earlier `Parsing configuration from: ... SimulationCfg(device='cuda:0'...)` is a configuration print, not evidence of the instantiated environment device; current `env_server.py` assigns `env_cfg.sim.device = cfg.device` after compiling the configuration. Therefore the claim that all these evaluations actually used GPU physics is unsupported and contradicted by the runtime device logs. The source comment about GPU table drift exists but does not establish the cause of the reported video appearance. Preserve the explicit CPU flag; investigate recorded scene/object state and rendering before claiming the table or sponge fell.

### Eval F recording audit
Original run `1304254`, `episodes/20261211T074351Z_4f446c1b68/env_0000/episode_000000`: original first-person camera frames 0, 120, 1550 and 2570 show the white tabletop present initially and absent from view by frame 120, while a mint object appears against the blue floor. Composited clip `05_s2_FAIL_sponge_empty_grasp_env0_ep0.mp4` is generated from recorded camera MP4s (not re-simulation) by `ecm_pipeline/render_eval_clips.py`, starting at source frame 1550; apparent disappearance also exists in the original video. Manifest records 7333 steps and 7335 frames, so frame-to-step alignment is approximate. `events.jsonl` records actions and milestones, not table/sponge poses; it cannot establish physical coordinates or cause. Smoke job `1308119` D replayed first 300 actions with CPU and one environment; its frame 120 still shows the table, but original used two environments, so it is not a matched reproduction. Next investigate two-env seed/reset/scene setup and record table and sponge world poses in a controlled CPU replay; do not alter scoring or simulator physics.

### Active diagnostic job
Submitted `1308593` (`ecm_pose_replay`, PENDING resources at submission check): CPU PhysX, two T4-rendered environments, 300 recorded actions per environment from Eval F job `1304254`, original saved JSON seed/config. Output `/home/x/xiaox/data/ecm2027_sim_track/eval_results/pose_replay_1308593/`, Slurm logs `21_pose_replay_1308593.{out,err}`. Independent diagnostic code logs USD world transforms and available rigid-object physics positions and saves selected camera frames; USD transforms alone may not reflect Fabric physics state, so verify data source and prim validity before concluding. Inspect sacct, logs, `poses.jsonl`, and frames after completion; a submitted job is not a result.

### Dual-env pose replay result: 1308593
Job `1308593` COMPLETED 0:0; CPU physics, two environments, 300 actions each. `/home/x/xiaox/data/ecm2027_sim_track/eval_results/pose_replay_1308593/poses.jsonl` contains 301 snapshots. Physics `scene.rigid_objects` root positions show Table291 env0/env1 world X starts +50/-50 m and becomes approximately 0/0 after the first step, while sponge Z starts 0.876 m, falls to ~0.133 m at step 20 and ~0.015 m by step 30, in both environments. This reproduces the lost table and dropped sponge under CPU physics; likely multi-env origin/reset handling, exact code cause still unverified. USD world transforms stayed unchanged and do not reflect the dynamic physics positions; do not use them to assess movement. Next locate and fix the origin handling responsible for table's first-step jump, then rerun matched validation (and single-env control), without altering scoring or physics.

### Env-setup audit after 1308593 (2026-12-12)
* Our eval JSON (`slurm/10_fast_eval_v1.sh`) matches official `configs/evaluation/chamber_server.cluster.json` / `.example.json` **except `num_envs`: official = 1, Eval D/E/F (`1301028`, `1302950`, `1304254`) used 2**. Single-env smoke `1308119` (hold + replay, with/without `--device=cpu`) kept table and sponge on the table through step 299 → the table bug is a 2-env artifact, not part of the official 1-env setup. `--device=cpu` has no effect (all runs log `Environment device : cpu`).
* Code checked, all add `env_origins` correctly: Isaac Lab `reset_scene_to_default` (`.deps/IsaacLab/.../envs/mdp/events.py:2056`), `orchestrate.reset_root_state`, task `_apply_sponge_init_to_sim`, arena `set_object_pose*`. Table291 `RigidObjectCfg.init_state` = USD local pos (≈0,0,0.378). In `1308593` both tables read ±50 at step 0 (write correct) and are both at ≈(±0.005, −0.025, 0.3756) after the first physics step (the two tables overlap and push apart), while sponge falls freely (no reset at step 1). So PhysX itself holds both nested `Scene/Table291/Table291` bodies at the env-0-local pose; likely multi-env cloning/physics replication of a rigid body nested inside the referenced Scene USD. Exact line not found; not worth patching since it is framework/harness code and the official evaluator uses 1 env.
* **Decision proposal**: all closed-loop evals use `num_envs=1` (official); parallelize with multiple 1-env jobs, each with a **distinct `seed`** (same seed per job would duplicate episodes). Eval D/E/F stage-2+ results (sponge, Stage 2 "overshoot" diagnosis) are invalid and must be re-measured; stage 0/1 scores were also taken with an OOD view (no table) from ~step 60.

### Single-env baseline started: 1311874
User approved first single-env full-episode baseline, then parallel evaluation only after confirming scene stability. Submitted `1311874`, PENDING (Priority) on first check: gpu partition, T4, excludes xgph3/xgpi0/xgpj0, 90-minute job limit. Fixed `act_v4_r34_bce_eval_f/latest.pt`, stage_classifier_v3/best.pt, current unchanged policy runner SHA256 `28b36505b5845c9bdbfc582e238273cb730a51896007cac29fd241763cf54946`; scheme v2, q=5, no temporal ensemble, decay=.04, release hold=55, seed=42, 1 env, 1 episode, 45-minute episode wall timeout, port=50142. Note existing launcher `${NO_TE_FLAG:---no-temporal-ensemble}` treats empty as default too, so historical docs describing TE may not reflect effective launch flags. This run explicitly preserves no-TE launcher behavior; do not claim an exact historical policy comparison without archived command/source verification.
Output `/home/x/xiaox/data/ecm2027_sim_track/eval_results/v1_run_1311874/`; logs `logs/10_eval_v1_1311874.{out,err}`. Updated launcher default/guard to num_envs=1, configurable EVAL_SEED, and blacklist; bash syntax passed. No policy/model changes. Next inspect sacct, episode manifest timestamps (wall duration), events/score and camera footage through Stage 2/end; if scene remains stable, launch a fixed seed panel of independent single-env jobs (distinct ports) and report valid episode timing and score. Do not launch parallel panel before that check. No result claimed yet.

### Stage 3/4 completion audit and continuation
Stage 3 job `1303060` verified COMPLETED 0:0 (9h45m); `act_v4_r34_bce/stage_3_v2_s3_wipe_five_faces/metrics.json` contains all 16 epochs, latest epoch index 15, final val_l1=0.20141, val_grip_bce=0.12126. Existing latest.pt is the completed output; no additional Stage 3 job needed.
Stage 4 job `1303041` TIMEOUT after 3h; metrics contains 10/16 epochs (index 9, val_l1=0.21919). Submitted A100-40 continuation chain `1311891 -> 1311892` (`afterany`, 3h each, resume) using unchanged original parameters, epoch target 16, batch 48, chunk 50, stride 1, post-pad 20, ResNet34, lr 5e-5, KL 10, proprio dropout .15, gripper BCE .35, EEF .15, spatial augmentation. Output root `/home/x/xiaox/data/ecm2027_sim_track/checkpoints/act_v4_r34_bce_s4_completion/`; script `slurm/22_complete_v4_stage4.sh`; logs `logs/22_v4_s4_<job>.{out,err}`. Independent file copies are made inside Slurm before resume because upstream latest.pt has hard links; original and Eval F checkpoint paths remain untouched. Training source matches local SHA256 e6dd94dc267348302e41d6f07ca6fe4edc256f0090af04a83170c40d547f67dd. Next verify resume at epoch 10, final metrics/checkpoint epoch 15, and job states. Submitted continuation is not yet a completed checkpoint result.

### Single-env result 1311874: 8/13, checkpoint identity correction
`1311874` COMPLETED 0:0 in 46m05s. One valid episode (plus filtered shutdown stub): 8/13, 9766 steps / 195.32 simulated seconds, ended wall_clock_timeout at ~45m01s wall duration. Artifact `/home/x/xiaox/data/ecm2027_sim_track/eval_results/v1_run_1311874/episodes/20261212T072230Z_1db034ecfe/env_0000/episode_000000/`. Points: lid 2, old part lift 1, box 1, sponge pickup 1, wipe x_neg/x_pos/floor 3. Missing y_neg/y_pos blocks downstream official scoring. Sponge pickup at sim 57.6s; last point at 76.34s; policy switched Stage 3->4 via watchdog at step 7275 despite incomplete wipe. Source head-camera frames 120/2800/3800 show table present, sponge on table near pickup, then sponge in right gripper inside chamber. Local PNGs `visual_diagnostics/eval_1311874/`.
IMPORTANT correction: checkpoint directory name `_eval_f` was not an immutable historical snapshot. Runtime logs actually loaded epochs (zero-based) 17,17,24,15,9,15 for stages 0..5, unlike original Eval F. Prior claim of preserving original F weights is incorrect (hard links were observed). Thus this is a single-env newer-weight baseline, not an environment-only ablation. Next create independent checkpoint copies/hash manifests before comparative panels. One episode does not establish a mean success rate. At observed ~3.62 steps/s, 45m wall cap truncates well before the official 900s simulation limit; timing cap must be explicit and matched across comparisons.

### Stage 4 completion verified during experiment review
Chain `1311891` TIMEOUT after completing epoch 15/16, then `1311892` COMPLETED 0:0 in 33m51s, resumed at epoch index 15 and logged 16/16. Final metrics: val_l1=0.21744, train_l1=0.04415, val_grip_bce=0.17052. Output `/home/x/xiaox/data/ecm2027_sim_track/checkpoints/act_v4_r34_bce_s4_completion/stage_4_v2_s4_install_new_part/`; latest.pt is full-training output, best_val_l1 remains ~0.2143 from earlier training, so latest is not proven better than best. No active user jobs at audit. Recommended priorities: immutable model/code/flag manifests; matched single-env multi-seed baseline; inspect missing y-wall wipes and watchdog handoff; separate short-budget tests from official-horizon verification; then test Stage 4 latest vs best once prior scoring gates can be passed.

### Four-seed baseline authorized, blocked before submission
User approved freezing the 1311874 configuration and running four independent T4 single-env episodes, seeds 42–45, 45m wall cap each, distinct ports. Two noninteractive SSH attempts returned `Connection closed by UNKNOWN port 65535`; no remote files were changed and no jobs submitted. Local prepared scripts: `ecm_pipeline/freeze_baseline_panel.py` and `slurm/23_frozen_baseline_panel.sh`, Python AST/bash syntax checked. Preparation runs via Slurm, creates independent weight copies, verifies expected zero-based epochs [17,17,24,15,9,15] and policy hash, copies classifier/code, and saves SHA256 manifest; four evaluations depend afterok on preparation. No historical checkpoint hashes exist, so epoch match is not byte-level proof of historical identity. Next after SSH recovers: inspect remote paths and relevant source hashes, sync only these new scripts, submit dispatch once, record PREP/four job IDs and confirm states. Prior authorization persists. Do not submit duplicate panels on retry.

### Four-seed panel submitted after SSH recovery
Successfully submitted snapshot preparation `1314266` and afterok-dependent single-env T4 evaluations: seed42=`1314267`, seed43=`1314268`, seed44=`1314269`, seed45=`1314270`. Snapshot root `/home/x/xiaox/data/ecm2027_sim_track/checkpoints/baseline_8pt_20261212T125721Z/`. Prep verifies stage epochs [17,17,24,15,9,15], copies weights (not hard links), classifier and policy package, and writes SHA256 manifest. Frozen runner uses Python -P plus snapshot-first PYTHONPATH to avoid current-directory code shadowing. Conditions: one episode/job, num_envs=1, CPU physics, q5 no TE, release55, 45min wall cap, ports50242–50245, 90min Slurm limits, blacklisted nodes excluded. Logs `logs/23_freeze_1314266.{out,err}`, `logs/23_panel_<job>.{out,err}`; outputs `eval_results/v1_run_<job>/`. Next check prep manifest/completion, runtime Loaded Stage lines, then four score.json/manifest/events/videos; exclude shutdown stubs and report per-seed scores/wall times and common failure points. Submission is not a result.
