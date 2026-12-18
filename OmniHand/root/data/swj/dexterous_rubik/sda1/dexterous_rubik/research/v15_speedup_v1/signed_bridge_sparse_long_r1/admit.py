"""Wait for finished physical preflight and available capacity on the requested GPU."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

preflight = Path(sys.argv[1])
config = json.loads(preflight.read_text())
evidence = Path(config['output'])
output = evidence.with_name('signed_bridge_sparse_long_gpu3_001')
output.mkdir(exist_ok=False)
uuid = config['gpu_uuid']
cases = tuple(config['cases'])
storage = preflight.parents[2] / 'manifests/check_storage.py'
registration = preflight.with_name(output.name + '_registration.json')
launcher = Path(__file__).resolve()

def publish(state, **details):
    payload = dict(state=state, at=datetime.now(timezone.utc).isoformat(), cases=cases, **details)
    tmp = output / 'admission.tmp'
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(output / 'admission.json')

def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def available():
    result = subprocess.check_output(
        ['nvidia-smi', '-i', uuid, '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
        text=True)
    return tuple(map(int, result.strip().split(',')))

def storage_ok():
    return json.loads(subprocess.check_output(['python3', str(storage)]))['ok']

pending = set(cases)
while pending:
    for case in sorted(pending):
        status = evidence / case / 'status.json'
        data = json.loads(status.read_text()) if status.exists() else {}
        if data.get('state') == 'complete':
            if len(data['rows']) != 2 or not all(row['full_skill_pass'] is True and not row['unsafe'] for row in data['rows']):
                publish('preflight_failed', failed_case=case, result=str(status))
                sys.exit(2)
            pending.remove(case)
        else:
            unit = f'v15-signed-long-smoke001-{case}.service'
            state = subprocess.run(['systemctl', '--user', 'is-active', unit],
                                   capture_output=True, text=True).stdout.strip()
            if state in ('failed', 'inactive', 'unknown'):
                publish('preflight_missing_terminal', failed_case=case, unit_state=state)
                sys.exit(2)
    if pending:
        publish('physical_preflight', pending=sorted(pending))
        time.sleep(15)

stable = 0
while True:
    if (output/'stop_requested.json').exists():
        publish('stopped_before_launch')
        sys.exit()
    memory, utilization = available()
    stable = stable + 1 if memory >= 32768 and utilization <= 60 and storage_ok() else 0
    publish('waiting_gpu3', free_mib=memory, gpu_utilization_percent=utilization,
            passing_consecutive_samples=stable, sample_interval_s=30, required_samples=3)
    if stable >= 3:
        break
    time.sleep(30)

assert len(cases)==11
config.update(mode='train',run=output.name,output=str(output), attempt=1, source_preflight=str(preflight))
freeze = [preflight, launcher, *(evidence/case/'status.json' for case in cases)]
config['identity'].update({str(f):digest(f) for f in freeze})
assert all(digest(path)==expected for path,expected in config['identity'].items())
with registration.open('x') as f:
    json.dump(config, f, indent=2)
units = {}
for case in cases:
    unit = f'v15-signed-sparse-long-gpu3-001-{case}.service'
    cmd = [
        'systemd-run','--user',f'--unit={unit}','-p','CPUQuota=100%','-p','MemoryMax=3G',
        '/usr/bin/env', 'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
        'PYTHONDONTWRITEBYTECODE=1',f'CUDA_VISIBLE_DEVICES={uuid}',
        sys.executable,'-B',config['train_source'],str(registration),case,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    units[case] = dict(unit=unit, created=result.returncode==0, detail=result.stderr.strip())
started=all(v['created'] for v in units.values())
publish('units_created' if started else 'launch_incomplete', registration=str(registration), units=units,
        prelaunch_free_mib=memory, prelaunch_utilization_percent=utilization)
sys.exit(0 if started else 3)
