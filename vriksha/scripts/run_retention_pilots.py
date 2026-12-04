"""Run a fixed, resumable retained-classifier comparison without parallel GPU jobs."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'vriksha/src'))
from vriksha.data import manifest_digest
from vriksha.external import file_sha256

output = root / 'cropcare/artifacts/retention-pilot'
output.mkdir(parents=True, exist_ok=True)
lock = (output / 'campaign.lock').open('a')
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit('A retention-pilot supervisor already holds the campaign lock')
teacher = root / 'cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt'
features = root / 'cropcare/artifacts/balance-pilot/adapted/fixed-features-03546b691515a380.npy'
manifest = root / 'cropcare/artifacts/tomato-training.csv'
parent = root / 'cropcare/artifacts/disease-training.csv'
identity = {
    'recipe': 'retained-block1-controlled-pilot-v1',
    'teacher_sha256': file_sha256(teacher),
    'manifest': manifest_digest(manifest), 'parent': manifest_digest(parent),
    'features_sha256': file_sha256(features),
    'trainer_sha256': file_sha256(root / 'vriksha/src/vriksha/adaptation.py'),
    'weight_code_sha256': file_sha256(root / 'vriksha/src/vriksha/balancing.py'),
    'protected': {name: manifest_digest(root / 'cropcare/artifacts' / name) for name in ['plantwild-evaluation.csv','cds-reserved.csv']},
    'seed': 42, 'epochs': 2, 'blocks': 1, 'max_per_class': 100, 'batch_size': 4, 'accumulation': 8,
    'runs': [('block1-ce', .25, 0.), ('block1-kd', .25, .5), ('block1-old-only', 0., 0.)],
}
# JSON representation must also match after a supervisor restart.
identity = json.loads(json.dumps(identity))
if '--dry-run' in sys.argv:
    print(json.dumps(identity, indent=2))
    raise SystemExit(0)
for name in ['head-ce','head-kd','head-old-only']:
    verification = json.loads((output / name / 'export-verification.json').read_text())
    if not verification['pass']:
        raise SystemExit(f'Head export verification failed for {name}')
path = output / 'campaign.json'
if path.exists():
    previous = json.loads(path.read_text())
    if previous['identity'] != identity:
        raise SystemExit('Campaign inputs or trainer changed; inspect before starting a different study')
    runs = previous.get('runs', {})
    for previous_name, run in runs.items():
        if run.get('state') == 'running':
            cmdline = Path(f"/proc/{run['pid']}/cmdline")
            try:
                arguments = cmdline.read_bytes().decode().split('\0')
            except FileNotFoundError:
                arguments = []
            if {'vriksha.cli', 'cropcare.cli'}.intersection(arguments) and str(output / previous_name) in arguments:
                raise SystemExit(f'Preserving live child {run["pid"]}; inspect its progress before resuming the supervisor')
else:
    runs = {}
status = {'identity': identity, 'supervisor_pid': os.getpid(), 'state': 'running', 'started_unix': time.time(), 'runs': runs, 'external_evaluated': False, 'candidate_promoted': False}

def save():
    status['updated_unix'] = time.time()
    temporary = path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(status, indent=2))
    temporary.replace(path)

save()
try:
    for name, alpha, penalty in identity['runs']:
        directory = output / name
        command = [sys.executable, '-u', '-m', 'vriksha.cli', 'adapt-dino', '--manifest', str(manifest), '--parent-manifest', str(parent), '--initialization', str(teacher), '--output', str(directory), '--head-initialization', 'retain', '--blocks', '1', '--resolution', '336', '--views', 'full_leaf', '--profile', 'resolution', '--new-data-weight', str(alpha), '--teacher-penalty', str(penalty), '--features', str(features), '--epochs', '2', '--batch-size', '4', '--accumulation', '8', '--max-per-class', '100']
        with (root / 'scratch/cropcare' / f'{name}.log').open('a') as log:
            child = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
            status['current_run'] = name
            runs[name] = {'state': 'running', 'pid': child.pid, 'started_unix': time.time(), 'command': command}
            save()
            code = child.wait()
            runs[name].update(returncode=code, finished_unix=time.time())
            if code:
                runs[name]['state'] = 'failed'
                raise RuntimeError(f'{name} exited with status {code}')
            progress = json.loads((directory / 'progress.json').read_text())
            bundle = progress['bundle']
            verify_command = [sys.executable, '-m', 'vriksha.cli', 'verify-export', '--manifest', str(manifest), '--bundle', bundle, '--output', str(directory / 'export-verification.json')]
            subprocess.run(verify_command, cwd=root, stdout=log, stderr=log, check=True)
            verification = json.loads((directory / 'export-verification.json').read_text())
            if not verification['pass']:
                raise RuntimeError(f'{name} exported predictions differ')
            runs[name].update(state='complete', bundle=bundle, best_epoch=progress.get('best_epoch'), export=verification)
            if file_sha256(teacher) != identity['teacher_sha256']:
                raise RuntimeError('Parent teacher changed')
            for name0, digest in identity['protected'].items():
                if manifest_digest(root / 'cropcare/artifacts' / name0) != digest:
                    raise RuntimeError('Protected cohort changed')
            save()
    status['state'] = 'complete'
    status['finished_unix'] = time.time()
except Exception as error:
    status.update(state='failed', error=str(error), finished_unix=time.time())
    save()
    raise
save()
