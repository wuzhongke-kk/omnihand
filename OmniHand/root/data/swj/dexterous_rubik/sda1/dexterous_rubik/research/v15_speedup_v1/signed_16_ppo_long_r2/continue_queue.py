"""Admit each phase-2 case behind its completed, verified phase-1 checkpoint."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

registration=Path(sys.argv[1])
cfg=json.loads(registration.read_text())
previous=Path(cfg['predecessor_output'])
out=Path(cfg['output'])
uid=cfg['gpu_uuid']
python='/data/swj/ops/v15_speedup_v1_20261111/env_rl/bin/python'
queued=set(cfg['cases'])
blocked={}
submitted={}

def store():
    temp=out/'queue_status.tmp'
    temp.write_text(json.dumps(dict(target_per_group=cfg['decisions_per_case'],waiting=sorted(queued),
                                    submitted=submitted,blocked=blocked),indent=2)+'\n')
    temp.replace(out/'queue_status.json')

def info(prefix, key):
    raw=subprocess.check_output(['systemctl','--user','show',prefix+key,'-p','MainPID','-p','ActiveState'],text=True)
    return dict(line.split('=',1) for line in raw.splitlines())

def stopped():
    return (out/'stop_requested.json').exists() or (previous/'stop_requested.json').exists()

store()
while queued and not stopped():
    base={key:info(cfg['predecessor_unit_prefix'],key) for key in cfg['cases']}
    ours=[x['MainPID'] for x in base.values() if x['MainPID']!='0']
    for key in submitted:
        row=info(cfg['unit_prefix'],key)
        if row['MainPID']!='0':ours.append(row['MainPID'])
    active=set(subprocess.check_output(['nvidia-smi','-i',uid,'--query-compute-apps=pid',
                                      '--format=csv,noheader,nounits'],text=True).split())
    if active-set(ours):
        time.sleep(15)
        continue
    for key in sorted(queued):
        if stopped(): break
        unit=base[key]
        if unit['MainPID']!='0' or unit['ActiveState'] in ('active','activating','deactivating'):
            continue
        path=previous/key/'status.json'
        if not path.is_file():
            blocked[key]='predecessor exited without status'
            queued.remove(key)
            continue
        status=json.loads(path.read_text())
        if status['state']!='short_complete' or status['decisions']!=cfg['predecessor_decisions']:
            blocked[key]=f'predecessor ended {status["state"]} at {status["decisions"]}'
            queued.remove(key)
            continue
        if not json.loads(subprocess.check_output(['python3','/data/sda1/dexterous_rubik/manifests/check_storage.py']))['ok']:
            blocked[key]='storage check failed; awaiting recovery'
            continue
        step=previous/key/'latest.zip'
        if not step.is_file():
            blocked[key]='predecessor terminal checkpoint missing'
            queued.remove(key)
            continue
        with step.open('rb') as file:
            digest=hashlib.file_digest(file,'sha256').hexdigest()
        record=dict(source=str(step),checkpoint_sha256=digest,decisions=status['decisions'])
        admission=out/'admission'/f'{key}.json'
        admission.write_text(json.dumps(record,indent=2)+'\n')
        label=cfg['unit_prefix']+key
        result=subprocess.run(['systemd-run','--user','--unit='+label,'-p','CPUQuota=100%','-p','MemoryMax=3G',
            '/usr/bin/env','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
            'PYTHONDONTWRITEBYTECODE=1','CUDA_VISIBLE_DEVICES='+uid,
            python,'-B',cfg['launch_source'],str(registration),key],capture_output=True,text=True)
        if result.returncode:
            blocked[key]=result.stderr.strip()
        else:
            submitted[key]=record
            blocked.pop(key,None)
        queued.remove(key)
        store()
    store()
    if queued:time.sleep(15)
store()
