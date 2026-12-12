# SGEAIchallenge — ECM 2027 Chamber Service Pipeline

Multi-stage data slicing, Multi-Camera ACT baseline training, and gRPC closed-loop evaluation pipeline for the **Singapore Embodied AI Challenge for Manufacturing (ECM 2027)**, deployed on `soc-cluster`.

## Cluster Layout (`soc-cluster`)

- **Simulator & Pipeline Code**: `/home/x/xiaox/projects/ecm2027_sim_track` (custom pipeline in `ecm_pipeline/`, Slurm jobs in `slurm/`)
- **Python Environments**:
  - Training venv: `/home/x/xiaox/software/ecm2027-stack/.venv-train` (Python 3.12, PyTorch + CUDA 13, PyAV, PyArrow, HDF5, gRPC)
  - Simulator venv: `/home/x/xiaox/software/ecm2027-stack/.venv-sim` (Python 3.12, Isaac Sim 6.0.1 + patched Isaac Lab)
- **Datasets, Slices, Checkpoints & Eval Logs**: `/home/x/xiaox/data/ecm2027_sim_track/`
  - `raw/batch2_h5/`: Ground-truth `galbot_success.hdf5` trajectories with 3D rigid/articulated `states/`
  - `lerobot/`: Multi-camera H.264 + Parquet `Roco_ChamberTask_LeRobot_v30` trajectories
  - `sliced/`: 6-stage indices (`stage_0..5_index.json`), `norm_stats.json`, `segmenter_model.pt`, and `slice_report.json`
  - `checkpoints/baseline_act/`: Per-stage `best.pt`, `latest.pt`, and `metrics.json`
  - `eval_results/`: Closed-loop Isaac Sim gRPC 13-point evaluation episode reports

## Local Repository Files

- `ecm_pipeline/slicer.py`: Exact 13-point ground-truth HDF5 milestone slicer + Bidirectional GRU & Monotonic Viterbi sequence segmenter.
- `ecm_pipeline/run_batch_slice.py`: Parallel Hugging Face downloader, GT slicer, segmenter trainer, and `LeRobot_v30` 6-stage indexer.
- `ecm_pipeline/dataset.py`: Keyframe-seeking 3-camera RGB + 33-DoF non-wheel kinematic proprioception dataset (`19`-dim native actions).
- `ecm_pipeline/act_model.py`: Multi-Camera ACT (ResNet-18 + CVAE + 8-layer Transformer + stage-completion `done_logit` head + quaternion guardrails).
- `ecm_pipeline/train_act.py`: Mixed-precision (`bf16`) per-stage trainer with resumable checkpoints.
- `ecm_pipeline/grpc_policy_runner.py`: Multi-environment batch gRPC client (`ecm27.policy.v1.Policy`) with hemisphere-aligned quaternion Temporal Ensembling and 6-stage skill chaining.
- `ecm_pipeline/Dockerfile.policy`: Submission container template once Team ID is issued.
- `slurm/01_probe_and_train_env.sh` .. `slurm/06_verify_replay_and_eval.sh`: End-to-end Slurm workflow scripts.
