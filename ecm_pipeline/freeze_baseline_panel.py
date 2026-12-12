"""Slurm-only snapshot preparation for the four-seed single-env baseline."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import torch

project = Path('/home/x/xiaox/projects/ecm2027_sim_track')
data = Path('/home/x/xiaox/data/ecm2027_sim_track')
out = Path(os.environ['PANEL_SNAPSHOT'])
source = data / 'checkpoints/act_v4_r34_bce_eval_f'
expected = [17, 17, 24, 15, 9, 15]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

assert digest(project / 'ecm_pipeline/grpc_policy_runner.py') == '28b36505b5845c9bdbfc582e238273cb730a51896007cac29fd241763cf54946', 'Policy changed since 8-point run'
manifest = {'parameters': {'num_envs': 1, 'episodes_per_job': 1, 'wall_timeout_minutes': 45, 'query_freq': 5, 'temporal_ensemble': False, 'handoff_release_steps': 55, 'scheme': 'v2'}, 'reference_job': 1311874, 'seeds': [42, 43, 44, 45], 'epochs_zero_based': expected, 'files': {}}
for stage, epoch in enumerate(expected):
    matches = list(source.glob(f'stage_{stage}_*/latest.pt'))
    assert len(matches) == 1
    src = matches[0]
    dst = out / 'weights' / src.parent.name / src.name
    dst.parent.mkdir(parents=True)
    shutil.copy2(src, dst)  # Never hard-link checkpoints.
    assert src.stat().st_ino != dst.stat().st_ino
    assert digest(src) == digest(dst)
    checkpoint = torch.load(dst, map_location='cpu', weights_only=False)
    assert checkpoint['epoch'] == epoch, (stage, checkpoint['epoch'], epoch)
    manifest['files'][str(dst.relative_to(out))] = digest(dst)
    del checkpoint
shutil.copy2(data / 'checkpoints/stage_classifier_v3/best.pt', out / 'classifier.pt')
shutil.copytree(project / 'ecm_pipeline', out / 'code/ecm_pipeline', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
script = (project / 'slurm/10_fast_eval_v1.sh').read_text()
needle = '"$TRAIN_PY" -m ecm_pipeline.grpc_policy_runner'
assert script.count(needle) == 1
# -P prevents the live working directory from shadowing the frozen package.
script = script.replace(needle, f'PYTHONPATH="{out}/code:$PYTHONPATH" "$TRAIN_PY" -P -m ecm_pipeline.grpc_policy_runner')
(out / 'eval.sh').write_text(script)
for path in out.rglob('*'):
    if path.is_file() and path.name != 'jobs.txt':
        manifest['files'][str(path.relative_to(out))] = digest(path)
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(manifest, indent=2), flush=True)
