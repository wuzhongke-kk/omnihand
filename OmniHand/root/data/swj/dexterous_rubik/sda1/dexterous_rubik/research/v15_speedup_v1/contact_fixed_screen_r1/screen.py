"""Distinct training-entry screening; original sweep resources, no training."""
import json,time,hashlib,fcntl,shutil
from pathlib import Path
import numpy as np
from environment import StageEnv
from fast_reference import FastSpatialResidual
from jsonutil import dumps
HERE=Path(__file__).parent
ROOT=Path('/data/swj/runs/v15_speedup_v1_20261111/contact_fixed_screen_001')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
 t=p.with_name(p.name+'.tmp');t.write_text(dumps(d,indent=2)+'\n');t.replace(p)
def main():
 contract=json.loads((HERE/'contract.json').read_text())
 for n,h in contract['source_sha256'].items():
  if sha(HERE/n)!=h:raise RuntimeError('Source identity '+n)
 lock=open(ROOT.parent/'contact_fixed_sweep.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if shutil.disk_usage(ROOT.parent).free<10*1024**3:raise RuntimeError('Space admission')
 ROOT.mkdir(exist_ok=False);write(ROOT/'identity.json',contract)
 overall={'status':'running','training_steps':0,'tasks':{}};write(ROOT/'status.json',overall)
 for task,spec in contract['screening'].items():
  cfg=json.loads((HERE/(task+'.json')).read_text());cp=contract['tasks'][task]
  for n,h in cp['input_sha256'].items():
   if sha(Path(cfg['baseline'])/n)!=h:raise RuntimeError('Input identity '+n)
  for n,h in cp['backend_sha256'].items():
   if sha(Path(cfg['source_root'])/n)!=h:raise RuntimeError('Backend identity '+n)
  out=ROOT/task;out.mkdir();start=time.monotonic();env=StageEnv(cfg,out/'environment','training');episodes=[];reason=None
  def state(status):return dict(status=status,task=task,episodes=episodes,screen_physics_steps=env.total_physics_steps,cumulative_physics_steps=spec['prior_physics_steps']+env.total_physics_steps,screen_wall_seconds=time.monotonic()-start,cumulative_wall_seconds=spec['prior_wall_seconds']+time.monotonic()-start,training_steps=0,stop_reason=reason,denominator='five distinct registered training entries per multiplier; screening only')
  try:
   for alpha in spec['multipliers']:
    env.specs['alpha_max']=alpha;wrapped=FastSpatialResidual(env,alpha)
    zero=np.zeros(wrapped.action_space.shape,np.float32);direct=np.zeros(env.action_space.shape,np.float32);direct[0]=1
    if not np.array_equal(wrapped.action(zero),direct):raise RuntimeError('Zero residual command mismatch')
    for entry in contract['entries']:
     if spec['prior_physics_steps']+env.total_physics_steps+6010>500000 or spec['prior_wall_seconds']+time.monotonic()-start>=3600:raise RuntimeError('Resource limit')
     wrapped.reset(seed=0,options={'entry_id':entry});done=False;trace=[]
     while not done:
      before=env.phi;bt=env.elapsed
      obs,reward,term,trunc,info=wrapped.step(zero);done=term or trunc
      effective=(env.phi-before)*.001/max(env.elapsed-bt,1e-12)
      diag=info.get('current_stability') or {}
      trace.append([env.elapsed,env.phi,env.alpha,effective,env.stable,diag.get('position_error_m',0),diag.get('orientation_error_deg',0),diag.get('relative_linear_speed_m_s',0),diag.get('relative_angular_speed_rad_s',0)])
      if spec['prior_wall_seconds']+time.monotonic()-start>=3600 or shutil.disk_usage(ROOT).free<10*1024**3:raise RuntimeError('Runtime guard')
     episodes.append(dict(multiplier=alpha,entry=entry,zero_command_equivalent=True,**info))
     np.savez_compressed(out/f'alpha_{round(alpha*10):03}_{entry}.npz',trace=np.asarray(trace))
     write(out/'status.json',state('running'))
   reason='registered_candidates_complete';result=state('completed')
   result['candidates']=[dict(multiplier=a,successes=sum(bool(e['is_success']) for e in episodes if e['multiplier']==a),trials=5,successful_times_s=[e['elapsed_s'] for e in episodes if e['multiplier']==a and e['is_success']],failures=[e['failure'] for e in episodes if e['multiplier']==a and not e['is_success']]) for a in spec['multipliers']]
   write(out/'result.json',result);write(out/'status.json',result);overall['tasks'][task]=result;write(ROOT/'status.json',overall)
  except BaseException as e:
   reason=f'{type(e).__name__}: {e}';write(out/'status.json',state('failed'));overall.update(status='needs_inspection',error=reason);write(ROOT/'status.json',overall);raise
  finally:env.close()
 overall['status']='completed';write(ROOT/'result.json',overall);write(ROOT/'status.json',overall)
if __name__=='__main__':main()
