# AGENTS.md

## Scope and context

This Mac repository is the source of truth for source-code changes (`ecm_pipeline/`, `slurm/`). NUS SoC Slurm (`soc-cluster`) runs data slicing, GPU training, and Isaac Sim 6.0.1 closed-loop evaluations.

- Read [CONTEXT.md](CONTEXT.md) before planning or executing: live cluster paths, node blacklists, dataset/slicing status, checkpoints, closed-loop 13-point scores, and immediate next actions.
- Read [PLAN.md](PLAN.md) for the official 13-point sequential scoring rubric, 8-GPU slot allocation, and Phase 0–4 roadmap.
- Use [README.md](README.md) for local module and cluster directory layout.

Current user instructions and verified new results supersede stale dates or status in those documents.

## Cluster operations

- Use the `soc-cluster` SSH alias only for lightweight login-node work: inspect files and jobs, sync code/configuration, submit Slurm jobs, and read logs or small results. Submit slicing, training, GPU work, and Isaac Sim evaluations through Slurm. Do not SSH directly into compute nodes.
- Use only non-interactive SSH from the agent:

  ```bash
  ssh -o BatchMode=yes -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no soc-cluster '<remote command>'
  ```

  The first cluster operation in a task may check `hostname` and `squeue -u "$USER"` this way. A header-only queue means no active jobs. If the check fails, report the failure and continue with local work; do not request credentials or alter authentication settings. Never read, print, store, or attempt to obtain credentials or private keys.
- Keep login-node work lightweight. Inspect active jobs with `squeue -u "$USER"`; inspect finished jobs with a job-scoped `sacct -j <JOB_ID>` and their stdout/stderr. Submit with `sbatch` only when the task or plan authorizes that run. Cancel only a specific job belonging to the current work when justified; broad cancellation requires explicit user instruction.
- Follow the active cluster constraints in [CONTEXT.md](CONTEXT.md): exclude blacklisted nodes (currently `--exclude=xgph3,xgpi0,xgpj0`), run headless Isaac Sim 6.0.1 eval/rendering on Turing RT-Core nodes (`--gres=gpu:nv:1 --constraint=t4`), respect `QOS normal` per-GPU-type caps, and chain 3h `-p gpu` jobs with `--dependency=afterany` and `--resume`.
- Before syncing source files over `/home/x/xiaox/projects/ecm2027_sim_track`, inspect both sides if remote edits may exist. Preserve completed slices, checkpoints, and eval logs under `/home/x/xiaox/data/ecm2027_sim_track/` (outside Git).

## Experiment execution

1. Identify the target stage or pipeline component (e.g., `v2_s0..s5`, stage classifier, or closed-loop eval), policy/checkpoint config, GPU/partition/exclusion request, acceptance criteria, and output path before submitting a job. Keep evaluation seeds and episode counts fixed when comparing policy variants.
2. Review the local diff and run appropriate lightweight checks. Sync only required files. Submit the Slurm script; record its job ID and configuration, and confirm submission succeeded.
3. Treat jobs as asynchronous. Do not occupy a terminal with `tail -f` or a long sleep while training or simulation runs. On a later invocation, inspect `sacct`, stdout/stderr, training metrics, and closed-loop eval reports (`events.jsonl` and 13-point milestone breakdowns) before marking a result complete.
4. Diagnose failures by layer: SSH/network, Slurm/node/NFS/driver, code/runtime (PyTorch, gRPC, or Isaac Sim), training convergence, or closed-loop policy behavior. Inspect evidence before resubmitting. `COMPLETED`, `FAILED`, `TIMEOUT`, `OUT_OF_MEMORY`, and `CANCELLED` require different responses. Record failed attempts as well as successful ones.

The official ECM 2027 rubric in `chamber_service_task.py` and the gRPC interface (`ecm27.policy.v1.Policy`) are fixed competition constraints. Never alter simulator physics, scoring logic, or evaluation harnesses to inflate local scores. Fix clear implementation or infrastructure errors within the assigned task; ask before changing modeling assumptions, stage boundaries, or submission packaging. Do not build/push external submissions until the official `ECM-xxx` Team ID is issued and the user explicitly authorizes submission.

## Code and reporting

- Inspect relevant code and conventions before editing. Keep changes scoped; avoid unrelated refactors. After editing, inspect the diff and verify behavior in proportion to the risk. Distinguish existing failures from new ones.
- Store code (`ecm_pipeline/`), Slurm scripts (`slurm/`), small result summaries, and documentation in Git. Leave datasets (`lerobot/`, `raw/`), slices, `.pt`/`.pth` checkpoints, videos, full logs, Docker tarballs, and caches on the cluster. Check staged files before committing.
- Update [CONTEXT.md](CONTEXT.md) when new evidence changes active jobs, trained checkpoints, closed-loop 13-point scores, node blacklists, or immediate next actions. Cite the Slurm job ID and artifact or eval path for any completion claim. A submitted job or written script alone is not an experimental result.

## Save Context to Memory
Sessions stay one task long. When a task finishes and context is past ~100k, or the next request is unrelated to it, end the reply by suggesting `/clear`. Mid-task past ~200k, save the state and suggest `/clear`. Keep multi-step plans in a file so each step can start in a fresh session. Before suggesting `/clear`, first save the state yourself in the same turn (project memory's state note for done/next/decisions; a file for a plan too big for it), then say it is saved; never make the user ask. Suggest `/clear` only at those moments, once, not after every reply, so state is written only when it is needed.
