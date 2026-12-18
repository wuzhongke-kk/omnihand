import json,hashlib,os,sys,time
from pathlib import Path
root=Path('/data/sda1/dexterous_rubik')
source=root/'research/v15_speedup_v1/direct_01_entry_r7_cont100k001/train.py'
out=root/'runs/v15_speedup_v1/direct_01_carry_four001'
prior=out.with_name('direct_01_entry_cont100k001')
checkpoint=prior/'policy_100000.pt'
snapshot=prior/'deterministic_entry_100000.npz'
stable_limit=100
limit=32000
code=source.read_text().split('\nstarted=time.monotonic()')[0]
key="out=Path(cfg['output'])"
assert code.count(key)==1
code=code.replace(key,"out=Path("+repr(str(out))+")")
ns={'__file__':str(source)}
sys.path.insert(0,str(source.parent))
exec(compile(code,str(source),'exec'),ns)
import mujoco,numpy as np,torch
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
from a3_rubik.mission import SolveMission, PlanningFailure
from snapshot_io import load_snapshot, integration_state, save_snapshot
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(out/'registration.json').write_text(json.dumps(dict(source=str(snapshot),weights=str(checkpoint),source_sha=digest(snapshot),weights_sha=digest(checkpoint),validator_sha=digest(Path(__file__)),budget_physics=limit+5000,stage='one frozen entry restoration; four continuous whole-cube carries U,F,U,F with live replanning',target='U,F,U,F working orientations',training=0,acceptance='same 54 without any move; cube position <=3mm; rotation <=3deg; left thumb/index >=0.5N; right hand no cube contact; joint ratio <=0.05 for 100ms'),indent=2))
ns['started']=time.monotonic()
ns['cfg']['max_wall_seconds']=360
env=ns['DirectEnv']()
device='cuda:0'
torch.set_num_threads(1)
actor=torch.nn.Sequential(torch.nn.Linear(len(env.obs()),96),torch.nn.Tanh(),torch.nn.Linear(96,96),torch.nn.Tanh(),torch.nn.Linear(96,15)).to(device)
actor.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['actor'])
replay=0
for i in range(250):
 with torch.no_grad(): action=torch.tanh(actor(torch.as_tensor(env.obs(),device=device))).cpu().numpy()
 obs,reward,done,used,info=env.step(action)
 replay+=used
 if done:break
saved,meta=load_snapshot(snapshot)
m,d,c=env.model,env.data,env.control
exact=dict(qpos=float(np.max(np.abs(d.qpos-saved['qpos64']))),qvel=float(np.max(np.abs(d.qvel-saved['qvel64']))))
print('entry replay',replay,info['passed'],exact,flush=True)
result=dict(replay_physical_steps=replay,replay_max_difference=exact,replay_pass=info['passed'])
def save(**fields):
 result.update(fields)
 ns['write'](out/'result.json',result)
if not info['passed'] or exact['qpos']>0.005 or exact['qvel']>0.1:
 ## Require a passing deterministic policy replay before restoring the frozen snapshot.
 # Restore the authoritative terminal integration state if CPU/GPU arithmetic
 # diverged in the replay. Use reproduced grip parameters only when aligned.
 save(status='entry_replay_mismatch')
 sys.exit(1)
# Execute from the frozen terminal snapshot and the recovered policy grip setting.
ns['refresh'](m,d,saved['integration'])
c.command[:]=saved['command']
start_center=d.xpos[env.cube.root].copy()
start_R=Rotation.from_matrix(d.xmat[env.cube.root].reshape(3,3))
rel=start_R.inv().apply(d.xpos[env.wrists[0]]-start_center)
wr=start_R.inv()*Rotation.from_matrix(d.xmat[env.wrists[0]].reshape(3,3))
arc=(env.carry_goal*start_R.inv()).as_rotvec()
def object_goal(t):
 center=start_center+(env.carry_center-start_center)*t
 R=Rotation.from_rotvec(t*arc)*start_R
 return center,R.as_matrix()
def goals(t):
 center,R=object_goal(t)
 pose=Rotation.from_matrix(R)
 return {'l':(center+pose.apply(rel),(pose*wr).as_matrix())}
target=d.qpos.copy()
target[c.actq]=saved['command']
result['carry_started_from_frozen_integration']=True
result['left_grip_replay_reconstruction']=float(env.grips[0])
clock=0
trace_step=[0]
stages=[]
stable=0
peak=0.
peak_pen=0.
peak_layer=0.
initial_q=d.qpos.copy()
trace=[initial_q.copy()]
right_load_max=0.
goal_position_error=goal_angle_error=face_angle=None
def advance(n):
 global clock,stable,peak,peak_pen,goal_position_error,goal_angle_error,face_angle,peak_layer
 for _ in range(n):
  if ns['stopped']() or clock>=limit:
   raise RuntimeError('stop_requested_or_budget')
  site=d.site_xpos[env.sites[0]]
  axis=site[0]-site[1];axis/=max(np.linalg.norm(axis),1e-9)
  grip=env.grips[0]
  c.tip_forces={f'l_{name}_grip':sign*4*grip*axis+np.array([0.,0.,.46*grip])
                for name,sign in [('thumb',-1.),('index',1.)]}
  c.step(target)
  clock+=1
  mujoco.mj_forward(m,d)
  if clock%40==0:
   trace.append(d.qpos.copy())
   trace_step.append(clock)
  speed=float(np.max(np.abs(d.qvel[env.dof])/env.vmax))
  peak=max(peak,speed)
  q=d.qpos[env.qpos]
  if speed>1.05 or np.any(q<env.lower-.01) or np.any(q>env.upper+.01):
   raise RuntimeError('native_limit')
  center=d.xpos[env.cube.root].copy()
  rel_center=center-env.shoulder
  if not (.18<=rel_center[0]<=.46 and abs(rel_center[1])<=.12 and -.205<=rel_center[2]<=-.045):
   raise RuntimeError('workspace')
  for contact in d.contact:
   a,b=contact.geom
   if env.cube_geoms[a]!=env.cube_geoms[b]:
    other=b if env.cube_geoms[a] else a
    if env.names[other].startswith(('R_','right_')):
     raise RuntimeError('right_hand_cube_contact')
   if not env.cube_geoms[a] and not env.cube_geoms[b] and m.geom_bodyid[a] and m.geom_bodyid[b]:
    peak_pen=max(peak_pen,float(-contact.dist))
  if peak_pen>.002:
   raise RuntimeError('robot_penetration')
  state,face_angle=env.cube.decode(d,tolerance_deg=3.)
  peak_layer=max(peak_layer,float(face_angle))
  if state!=env.expected:
   raise RuntimeError('facelets_not_preserved')
  orientation=Rotation.from_matrix(d.xmat[env.cube.root].reshape(3,3))
  goal_position_error=float(np.linalg.norm(center-env.carry_center))*1000
  goal_angle_error=np.rad2deg((env.carry_goal*orientation.inv()).magnitude())
  ready=goal_position_error<=3 and goal_angle_error<=3 and speed<=.05 and min(env.pads()[:2])>=.5
  stable=stable+1 if ready else 0

U_center=env.carry_center.copy()
U_rotation=env.carry_goal
F_center=env.goal_center.copy()
F_rotation=env.goal
ctx=SimpleNamespace(m=m,d=d,control=c,cube=env.cube,target=target,events=[],workspace_center=lambda _:None,forces=lambda _:None,advance=advance,stage=lambda label:None)
mission=SolveMission(ctx,None)
mission.closed['r']=False
failure=None
for number,(label,dest,rot) in enumerate((('U',U_center,U_rotation),('F',F_center,F_rotation),('U',U_center,U_rotation),('F',F_center,F_rotation)),1):
 start_step=clock
 start_center=d.xpos[env.cube.root].copy()
 start_R=Rotation.from_matrix(d.xmat[env.cube.root].reshape(3,3))
 rel=start_R.inv().apply(d.xpos[env.wrists[0]]-start_center)
 wr=start_R.inv()*Rotation.from_matrix(d.xmat[env.wrists[0]].reshape(3,3))
 env.carry_center=dest
 env.carry_goal=rot
 arc=(rot*start_R.inv()).as_rotvec()
 stable=0
 try:
  path=mission.plan(goals,['l'],object_goal=object_goal,samples=41)
  print('stage',number,label,'path planned',len(path),'rotation',np.rad2deg(np.linalg.norm(arc)),flush=True)
  mission.execute(path,['l'],seconds=5.)
  if stable<100:advance(300)
  if stable<100:failure='target_not_stable'
 except (RuntimeError,PlanningFailure,ValueError) as err:
  failure=str(err)
 state,face_angle=env.cube.decode(d,tolerance_deg=3.)
 stage=dict(index=number,target=label,passed=failure is None,failure=failure,
     first_step=start_step,last_step=clock,stable_ms=stable,
     goal_position_error_mm=goal_position_error,goal_angle_error_deg=goal_angle_error,
     facelets_match=state==env.expected,facelet_angle_deg=face_angle,
     pads_n=env.pads().tolist(),requested_rotation_deg=float(np.rad2deg(np.linalg.norm(arc))),
     actual_rotation_deg=float(np.rad2deg((Rotation.from_matrix(d.xmat[env.cube.root].reshape(3,3))*start_R.inv()).magnitude())))
 stages.append(stage)
 print(json.dumps(stage,ensure_ascii=False),flush=True)
 save(status='running' if not failure else 'failed',stages=stages,physical_steps=clock)
 if failure:break
success=failure is None and len(stages)==4
if trace_step[-1]!=clock:
 trace_step.append(clock)
 trace.append(d.qpos.copy())
save(status='passed' if success else 'failed',passed=success,failure=failure,stages=stages,
     physical_steps=clock,completed=sum(x['passed'] for x in stages),facelets_match=state==env.expected,
     max_layer_angle_deg=peak_layer,native_speed_peak=peak,peak_penetration_mm=1000*peak_pen,
     resets_between_carries=0,training=0)
np.savez_compressed(out/'trace.npz',qpos=np.array(trace),steps=np.array(trace_step))
save_snapshot(out/'carry_end_snapshot.npz',dict(integration=integration_state(m,d),qpos64=d.qpos.copy(),qvel64=d.qvel.copy(),command=c.command.copy()),dict(source=str(snapshot),**result))
print(json.dumps(result,ensure_ascii=False),flush=True)
