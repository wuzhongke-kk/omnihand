"""Pair real transition branches at a common controller state and equal duration."""
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
from torch import nn

from joint_reward import progress_reward, quality
from snapshot_io import integration_state

here = Path(__file__).resolve().parent
cfg = json.loads((here/'audit_registration.json').read_text())
for name, digest in cfg['identity'].items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
        raise RuntimeError(f'Frozen identity changed: {name}')
source = here/'train.py'
out=Path(cfg['output'])
code = source.read_text().split('\nstarted=time.monotonic()',1)[0]
assert code.count("out=Path(cfg['output'])")==1
code=code.replace("out=Path(cfg['output'])",f"out=Path({str(out)!r})")
namespace={'__file__':str(source)}
exec(compile(code,str(source),'exec'),namespace)
namespace['started']=time.monotonic()
namespace['cfg']['max_wall_seconds']=240
torch.set_num_threads(1)
env=namespace['DirectEnv']()


def as_quality(angle=2., retreat=25., load=0., free=1., left=2., stable=0):
    return quality(left_load_n=left,supported_fraction=1.,right_load_n=load,free_fraction=free,
        retreat_mm=retreat,cube_displacement_mm=1.,angle_deg=angle,stable_ms=stable)


recovered=as_quality(angle=2.8)
fault=as_quality(angle=5.5)
regripped=as_quality(angle=2.8,retreat=5.,load=4.,free=0.)
assert sum(progress_reward(fault,recovered).values()) > 0
assert sum(progress_reward(fault,regripped).values()) < 0
assert sum(as_quality(angle=4.).values()) > sum(fault.values())
assert sum(as_quality(left=0.).values()) == 0.
assert sum(as_quality(retreat=7.,load=0.,free=1.).values()) > sum(as_quality(retreat=5.,load=4.,free=0.).values())

tracks={}
physical=0

def step(action):
    global physical
    obs,reward,done,n,info=env.step_policy(np.asarray(action))
    physical+=n
    score=sum(v for k,v in info['reward_terms'].items() if k!='terminal')
    return obs,done,dict(info,step=env.elapsed,score=score,integrated=n)

def keep(label, data):
    tracks[label]=data
    namespace['write'](out/'tracks.json',tracks)

# The original positive control is repeated with the native 3-dimensional mapping.
for tag, unload, radial in [('hold',0.,0.),('unload',1.,0.),('unload_retreat',1.,1.)]:
    if namespace['stopped'](): break
    env.reset()
    rows=[]
    for i in range(49):
        move=radial if i>=16 and float((env.data.xpos[env.wrists[1]]-env.right_anchor)@env.outward)<.022 else 0.
        _,done,row=step([move,unload,0.])
        rows.append(row)
        if done:break
    keep(tag,rows)

def actor(path):
    network=nn.Sequential(nn.Linear(len(env.obs()),96),nn.Tanh(),nn.Linear(96,96),nn.Tanh(),nn.Linear(96,3))
    network.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['actor'])
    network.eval()
    return network

def policy(model, obs):
    with torch.no_grad():
        return model(torch.as_tensor(obs)).tanh().numpy()

branches={}
for family, choice in [('unstable_retreat','18000'),('stable_grip','96000')]:
    if namespace['stopped'](): break
    model=actor(cfg['actors'][choice])
    modes=('original','keep_released','less_left_grip','more_left_grip','regrip') if family=='unstable_retreat' else ('original','release_retreat')
    branches[family]={}
    for mode in modes:
        if namespace['stopped'](): break
        obs=env.reset()
        prefix=None
        for i in range(82 if family=='unstable_retreat' else 20):
            obs,done,row=step(policy(model,obs))
            if done:break
            if family=='unstable_retreat' and row['right_retreat_mm']>=20 and row['orientation_error_deg']>3.2:
                prefix=row
                break
            if family=='stable_grip' and i==19:
                prefix=row
        if prefix is None:
            continue
        state=hashlib.sha256(integration_state(env.model,env.data).tobytes()+
                             env.grips.tobytes()+env.target.tobytes()).hexdigest()
        samples=[]
        for i in range(19 if family=='stable_grip' else min(15,(2000-env.elapsed)//20)):
            action=policy(model,obs)
            displacement=float((env.data.xpos[env.wrists[1]]-env.right_anchor)@env.outward)
            if mode in ('keep_released','more_left_grip','less_left_grip','release_retreat'):
                action[1]=1.
                action[0]=.8 if displacement < .023 and (i>=8 or family=='unstable_retreat') else 0.
                if mode=='more_left_grip': action[2]=1.
                if mode=='less_left_grip': action[2]=-1.
            if mode=='regrip': action[:2]=[-.6,-1.]
            obs,done,row=step(action)
            samples.append(row)
            if done:break
        branches[family][mode]=dict(state=state,prefix=prefix,suffix=samples)
        namespace['write'](out/'branches.json',branches)

fixed={}
for horizon in (500,700,900,980):
    fixed[str(horizon)]={name:sum(.995**i*r['score'] for i,r in enumerate(seq) if r['step']<=horizon)
                         for name,seq in tracks.items() if seq and seq[-1]['step']>=horizon}
result=dict(physical_steps=physical,training_steps=0,synthetic_checks=5,fixed=fixed,
            fixed_terminal={k:{a:v[-1][a] for a in ('passed','right_retreat_mm','orientation_error_deg','step')} for k,v in tracks.items()},
            branches={})
for family,modes in branches.items():
    common=min((len(row['suffix']) for row in modes.values()),default=0)
    result['branches'][family]=dict(equal_inputs=len({r['state'] for r in modes.values()})==1,common_decisions=common,
        rows={name:dict(score=sum(.995**i*r['score'] for i,r in enumerate(data['suffix'][:common])),
                        prefix={k:data['prefix'][k] for k in ('step','right_retreat_mm','position_error_mm','orientation_error_deg')},
                        last={k:data['suffix'][common-1][k] for k in
                              ('step','right_retreat_mm','right_free_steps','orientation_error_deg','position_error_mm','best_stable_ms','passed','reason')})
              for name,data in modes.items() if common})
namespace['write'](out/'summary.json',result)
print(json.dumps(result),flush=True)
