"""Evaluate the unchanged 05→01 actor on qualified F/U turn outputs only."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

cfg = json.loads(Path(sys.argv[1]).read_text())
for name, sha in cfg['identity'].items():
    with open(name, 'rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=sha:
            raise RuntimeError(f'Frozen input changed: {name}')
parent = Path(cfg['output'])
out = parent/'05_to_01'
source = Path(cfg['actor_trainer'])
text = source.read_text().split('\nstarted=time.monotonic()',1)[0]
text = text.replace("out=Path(cfg['output'])", f'out=Path({str(out)!r})')
sys.path.insert(0,str(source.parent))
ns={'__file__':str(source)}
exec(compile(text,str(source),'exec'),ns)
ns['started']=time.monotonic()
ns['cfg']['max_wall_seconds']=None
from snapshot_io import integration_state, load_snapshot, save_snapshot

def stopped():
    return (parent/'stop_requested.json').exists() or (out/'stop_requested.json').exists()

ns['stopped']=stopped
torch.set_num_threads(1)
env=ns['DirectEnv']()
actor=torch.nn.Sequential(torch.nn.Linear(len(env.obs()),96),torch.nn.Tanh(),torch.nn.Linear(96,96),
                         torch.nn.Tanh(),torch.nn.Linear(96,3))
actor.load_state_dict(torch.load(cfg['actor_weights'],map_location='cpu',weights_only=True)['actor'])
actor.eval()
signed=json.loads(Path(cfg['signed_ports']).read_text())['references']
rows=[]
seen=set()
physics=0

def report(state):
    ns['write'](out/'status.json',dict(state=state,rows=rows,physics=physics,training_decisions=0,
        checkpoint_input_size=len(env.obs()),waiting_on_live_rows=len(cfg['cases']['01_to_05'])-len(seen)))

def terminal(path):
    if not path.is_file():return None
    try: d=json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError): return None
    return d if d.get('state') in ('passed','failed') else None

report('policy_loaded_waiting_live_F_U')
while not stopped() and len(seen)<len(cfg['cases']['01_to_05']):
    for label, spec in cfg['cases']['01_to_05'].items():
        if label in seen or stopped():
            continue
        dpath=parent/'01_to_05'/label
        end=terminal(dpath/'result.json')
        if end is None: continue
        seen.add(label)
        here=spec['face']
        dest={'F':'U','U':'F'}[here]
        sign={'F':'+','U':'-'}[here]
        row=dict(source_turn='05'+spec['next_sign'],target_flip='01'+sign,work_face=here,capture=label)
        if end['state']!='passed':
            rows.append(dict(row,disposition='no_qualified_live_turn_exit',reason=end['reason']))
            report('dependent_admission')
            continue
        output_port=next(p for p in end['ports'] if p['interface']=='05_exit')
        snap=dpath/output_port['path']
        env.source,env.meta=load_snapshot(snap)
        env.expected=output_port['facelets']
        obs=env.reset()
        p=env.goal_center.copy()
        rot=env.goal
        correct_source=signed[here]
        row['initial_FU_center_error_mm']=float(np.linalg.norm(np.asarray(correct_source['cube_center_m'])-p)*1000)
        orientation=Rotation.from_matrix(correct_source['cube_world_rotation'])
        row['initial_FU_orientation_error_deg']=float((orientation*rot.inv()).magnitude()*180/np.pi)
        # The legacy actor sees an entry-relative observation. Only the real
        # signed carry goal is supplied to the terminal geometry check.
        env.carry_goal=Rotation.from_matrix(signed[dest]['cube_world_rotation'])
        env.carry_center=np.asarray(signed[dest]['cube_center_m'])
        info={}
        for _ in range(100):
            if stopped(): break
            with torch.no_grad():
                action=actor(torch.as_tensor(obs)).tanh().numpy()
            obs,_,done,spent,info=env.step_policy(action)
            physics+=spent
            if done:break
        final_error,_,point,_=env.metrics()
        root_error=float(np.linalg.norm(point-np.asarray(correct_source['cube_center_m']))*1000.)
        orientation_now=Rotation.from_matrix(env.data.xmat[env.cube.root].reshape(3,3))
        root_angle=float((orientation*orientation_now.inv()).magnitude()*180/np.pi)
        qualified=bool(info.get('passed',False) and root_error<=3. and root_angle<=3.)
        if qualified:
            save_snapshot(out/f'{label}_01_entrance.npz',dict(integration=integration_state(env.model,env.data),
                qpos64=env.data.qpos.copy(),qvel64=env.data.qvel.copy(),command=env.control.command.copy()),
                dict(chest_history=env.meta['chest_history'],passed=True,source=str(snap),target=dest))
        rows.append(dict(row,disposition='01_entry_passed' if qualified else '01_entry_not_qualified',
            final_FU_center_error_mm=root_error,final_FU_orientation_error_deg=root_angle,legacy_result=info))
        report('dependent_admission')
    if len(seen)<len(cfg['cases']['01_to_05']) and not stopped():
        unit=subprocess.check_output(['systemctl','--user','show','v15-signed-01-to-05-short001','-p','ActiveState','--value'],text=True).strip()
        if unit not in ('activating','active'):
            for label in cfg['cases']['01_to_05']:
                if label not in seen: rows.append(dict(capture=label,disposition='producer_exited_without_qualified_record'))
            break
        time.sleep(2)
report('stopped' if stopped() else 'transfer_checked')
