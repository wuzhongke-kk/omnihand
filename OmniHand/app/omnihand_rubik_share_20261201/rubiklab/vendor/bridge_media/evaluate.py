import hashlib
import json
from pathlib import Path
import sys

import numpy as np

spec=json.loads(Path(sys.argv[1]).read_text())
cfg=Path(spec['evaluation_config'])
script=Path(spec['trainer'])
assert hashlib.sha256(script.read_bytes()).hexdigest()==spec['trainer_sha256']
sys.path.insert(0,str(script.parent))
key=sys.argv[2]
policy=Path(spec['models'][key]['path'])
assert hashlib.sha256(policy.read_bytes()).hexdigest()==spec['models'][key]['sha256']
sys.argv[1]=str(cfg)
ns={'__name__':'pair_evaluation','__file__':str(script)}
exec(compile(script.read_text().split('\nif audit_only:\n    rows=[]')[0],str(script),'exec'),ns)
test=ns['test']
model=ns['PPO'].load(str(policy),device='cpu')
report=[]
for mode in ['zero','actor']:
    row=ns['evaluate'](model if mode=='actor' else None,mode)
    trace=np.asarray(test.run.qtrace)
    steps=np.asarray(test.run.trace_steps)
    end=int(test.run.steps)
    if steps[-1]<end:
        trace=np.vstack((trace,test.d.qpos.copy()))
        steps=np.r_[steps,end]
    if report:
        with np.load(ns['out']/'zero.npz') as z:
            assert np.array_equal(z['qpos'][0],trace[0]), 'paired starting poses differ'
    np.savez_compressed(ns['out']/f'{mode}.npz',qpos=trace,steps=steps)
    report.append({k:row[k] for k in ('mode','reason','full_skill_pass','unsafe','time_ms','tail_physics')})
(ns['out']/'pair.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
