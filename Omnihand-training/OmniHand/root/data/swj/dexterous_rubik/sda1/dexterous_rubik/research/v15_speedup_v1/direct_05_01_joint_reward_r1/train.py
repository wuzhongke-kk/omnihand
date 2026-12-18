"""01-to-01 entry PPO. Second carry is a geometric check in scratch data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

HOME = Path(__file__).resolve().parent
mode_config='registration_probe.json' if '--probe' in sys.argv else 'registration_long_prepared.json' if '--long' in sys.argv else 'registration.json'
cfg=json.loads((HOME/mode_config).read_text())
if not cfg.get('launch_allowed',True):
    raise SystemExit('prepared configuration: launch approval and checkpoint identity required')
from entry_reward import potential as entry_potential, reward_terms, GAMMA, GAE_LAMBDA
from joint_reward import quality, progress_reward
sys.path[:0]=[cfg['backend']+'/src',str(HOME)]
from types import SimpleNamespace
from a3_rubik.control import Controller
from a3_rubik.mission import SolveMission, PlanningFailure
from a3_rubik.cube import CubeState,facelets,logical_cubies
from a3_rubik.passive import install_detents
from snapshot_io import load_snapshot,refresh

def write(path,record):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record,ensure_ascii=False,indent=2))
    temporary.replace(path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

out=Path(cfg['output'])
out.mkdir(exist_ok=False)
def log(row):
    with (out/'history.jsonl').open('a') as file:
        file.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(row,ensure_ascii=False),flush=True)

def status(name):
    write(out/'status.json',dict(state=name,pid=os.getpid(),decisions=decisions,updates=updates,
          physical_steps=physical,evaluation_physical_steps=globals().get('eval_physics',0),episodes=episodes,successes=successes,wall_s=time.monotonic()-started))

def stopped():
    return (out/'stop_requested.json').exists() or (cfg['max_wall_seconds'] is not None and time.monotonic()-started>=cfg['max_wall_seconds'])

for path,sha in cfg['identity'].items():
    if digest(path)!=sha:
        raise RuntimeError('identity changed: '+path)

class DirectEnv:
    def __init__(self):
        self.model=mujoco.MjModel.from_binary_path(cfg['model'])
        self.data=mujoco.MjData(self.model)
        m,d=self.model,self.data
        self.control=Controller(m,d)
        self.cube=CubeState(m)
        install_detents(m,self.control.cfg['passive_detent'],guide_stiffness=self.control.cfg['passive_axis_guide'])
        with np.load(cfg['initial']) as init:
            for side in ('l','r'):
                for finger,point in zip(('thumb','index'),init[f'{side}_contact_sites']):
                    m.site_pos[m.site(f'{side}_{finger}_grip').id]=point
        self.source,self.meta=load_snapshot(HOME/cfg['source'])
        self.carry_goal=Rotation.from_matrix(np.array(cfg['carry_goal_rotation']))
        self.carry_center=np.array(cfg['carry_goal_center'])
        self.expected=facelets(logical_cubies(self.meta['chest_history']))[0]
        self.arms=np.r_[self.control.armq['l'],self.control.armq['r']]
        self.arms_v=np.r_[m.jnt_dofadr[self.control.armj['l']],m.jnt_dofadr[self.control.armj['r']]]
        self.wrists=[m.body(f'{s}_wrist').id for s in ('l','r')]
        self.sites=[[m.site(f'{s}_{f}_grip').id for f in ('thumb','index')] for s in ('l','r')]
        limits=list(self.control.limits)
        joints=[m.joint(n) for n in limits]
        self.qpos=[j.qposadr[0] for j in joints]
        self.dof=[j.dofadr[0] for j in joints]
        self.lower,self.upper,self.vmax=(np.array([self.control.limits[n][key] for n in limits]) for key in ('lower','upper','velocity'))
        self.names=[m.body(int(v)).name or '' for v in m.geom_bodyid]
        self.cube_geoms=np.array([name.startswith('cube:') for name in self.names])
        self.right_cube_pairs=[(a,int(b)) for a,name in enumerate(self.names)
            if name.startswith(('R_','right_')) for b in np.flatnonzero(self.cube_geoms)
            if (m.geom_contype[a]&m.geom_conaffinity[b]) or (m.geom_contype[b]&m.geom_conaffinity[a])]
        self.reset()

    def reset(self):
        m,d,c=self.model,self.data,self.control
        refresh(m,d,self.source['integration'])
        c.command[:]=d.qpos[c.actq]
        self.target=d.qpos.copy()
        self.rest=d.qpos.copy()
        self.goal=Rotation.from_matrix(d.xmat[self.cube.root].reshape(3,3))
        self.goal_center=d.xpos[self.cube.root].copy()
        self.right_anchor=d.xpos[self.wrists[1]].copy()
        self.left_anchor=d.xpos[self.wrists[0]].copy()
        self.left_rotation=Rotation.from_matrix(d.xmat[self.wrists[0]].reshape(3,3))
        self.left_arm_lo,self.left_arm_hi=c.qbounds(c.armq['l'])
        self.left_residual=np.zeros(6)
        outward=self.right_anchor-self.goal_center
        self.outward=outward/np.linalg.norm(outward)
        self.retreat_target = cfg['retreat_target_m']
        self.grips=np.full(2, .60)
        self.max_retreat = 0.
        self.max_cube_displacement = 0.
        self.left_hold_steps = 0
        self.right_free_steps = 0
        self.best_stable = 0
        self.open_direction=[]
        for side,sites in zip(('l','r'),self.sites):
            points=d.site_xpos[sites].copy()
            axis=points[0]-points[1]
            axis/=max(1e-9,np.linalg.norm(axis))
            fitted,_=c.fit_points(side,points+np.array([[.008],[-.008]])*axis,d.qpos.copy(),arm=False)
            hand=c.handq[side]
            self.open_direction.append(fitted[hand]-d.qpos[hand])
        self.elapsed=self.stable=0
        self.peak_speed=self.peak_pen=0.
        self.shoulder=np.mean([d.xanchor[m.joint(f'{s}_shoulder_pitch_joint').id] for s in ('left','right')],axis=0)
        face,_=self.cube.decode(d,tolerance_deg=3.)
        if face!=self.expected:
            raise RuntimeError('bad source facelets')
        self.last_plan_step=-1000
        self.plan_checks=0
        self.plan_failure=None
        self.baseline_potential=self.metrics()[1]
        pads = self.pads()
        self.progress_quality = quality(
            left_load_n=min(pads[:2]), supported_fraction=1.,
            right_load_n=sum(pads[2:]), free_fraction=0., retreat_mm=0.,
            cube_displacement_mm=0., angle_deg=0., stable_ms=0,
        )
        return self.obs()

    def pads(self):
        f=np.zeros(6)
        values=np.zeros(4)
        for k,contact in enumerate(self.data.contact):
            a,b=contact.geom
            if self.cube_geoms[a]==self.cube_geoms[b]:
                continue
            name=self.names[b if self.cube_geoms[a] else a]
            for i,prefix in enumerate(('L_thumb_','L_index_','R_thumb_','R_index_')):
                if name.startswith(prefix):
                    mujoco.mj_contactForce(self.model,self.data,k,f)
                    values[i]+=max(0.,f[0])
        return values

    def metrics(self):
        d=self.data
        center=d.xpos[self.cube.root].copy()
        current=Rotation.from_matrix(d.xmat[self.cube.root].reshape(3,3))
        error=(self.goal*current.inv()).as_rotvec()
        pos=np.linalg.norm(center-self.goal_center)
        pads=self.pads()
        retreat=float((d.xpos[self.wrists[1]]-self.right_anchor)@self.outward)
        left_support=float(min(pads[0],pads[1],1.5))
        right_load=float(pads[2:].sum())
        potential=entry_potential(pos,float(np.linalg.norm(error)),left_support,
                                   right_load,retreat,self.retreat_target)
        return (error,potential,center,pads)

    def obs(self):
        d=self.data
        error,_,center,pads=self.metrics()
        return np.r_[d.qpos[self.arms],d.qvel[self.arms_v]*.25,
            (d.xpos[self.wrists]-center).ravel()*6.,error,
            (self.goal_center-center)*20.,(d.xpos[self.wrists[1]]-self.right_anchor)*20.,
            [(self.retreat_target-(d.xpos[self.wrists[1]]-self.right_anchor)@self.outward)*40.],
            pads/5.,self.grips,
            np.minimum(d.qpos[self.arms[:7]]-self.left_arm_lo,
                       self.left_arm_hi-d.qpos[self.arms[:7]])*3.,
            [min(self.stable,100)/100.],self.left_residual,
            (self.target[self.arms]-d.qpos[self.arms])*5.].astype(np.float32)

    def carry_possible(self):
        m,d=self.model,self.data
        scratch=mujoco.MjData(m)
        scratch.qpos[:]=d.qpos
        mujoco.mj_kinematics(m,scratch)
        ctrl=Controller(m,scratch)
        mission=SolveMission(SimpleNamespace(m=m,d=scratch,control=ctrl,cube=self.cube,
            target=scratch.qpos.copy()),None)
        mission.closed['r']=False
        cube_start=d.xpos[self.cube.root].copy()
        rotation=Rotation.from_matrix(d.xmat[self.cube.root].reshape(3,3))
        relative=rotation.inv().apply(d.xpos[self.wrists[0]]-cube_start)
        wrist=rotation.inv()*Rotation.from_matrix(d.xmat[self.wrists[0]].reshape(3,3))
        arc=(self.carry_goal*rotation.inv()).as_rotvec()
        def object_goal(t):
            center=cube_start+(self.carry_center-cube_start)*t
            orientation=Rotation.from_rotvec(t*arc)*rotation
            return center,orientation.as_matrix()
        def goals(t):
            center,R=object_goal(t)
            pose=Rotation.from_matrix(R)
            return {'l':(center+pose.apply(relative),(pose*wrist).as_matrix())}
        try:
            path=mission.plan(goals,['l'],object_goal=object_goal,samples=41)
        except PlanningFailure as exc:
            return False,str(exc)
        return bool(len(path)==41),None

    def step_policy(self, action):
        right_radial, right_unload, left_grip = action
        jacobian = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jacobian, None, self.wrists[1])
        radial = self.outward @ jacobian[:, self.arms_v[7:]]
        native = np.zeros(15)
        native[6:13] = .33 * right_radial * radial / max(np.linalg.norm(radial), 1e-9)
        native[13] = .25 * left_grip
        native[14] = -.25 * right_unload
        return self.step(native)

    def step(self, action):
        m,d,c=self.model,self.data,self.control
        # Left Cartesian residual is relative to the initial holding wrist.
        # Action is absolute within this box, rather than a cumulative joint delta.
        self.left_residual += np.clip(action[:6]-self.left_residual,-.12,.12)
        desired_p=self.left_anchor+.006*self.left_residual[:3]
        desired_R=Rotation.from_rotvec(np.deg2rad(8.)*self.left_residual[3:])*self.left_rotation
        wrist=self.wrists[0]
        left_Jp,left_Jr=np.zeros((3,m.nv)),np.zeros((3,m.nv))
        mujoco.mj_jacBody(m,d,left_Jp,left_Jr,wrist)
        J=np.vstack((left_Jp[:,self.arms_v[:7]], .12*left_Jr[:,self.arms_v[:7]]))
        wrist_R=Rotation.from_matrix(d.xmat[wrist].reshape(3,3))
        error=np.r_[desired_p-d.xpos[wrist], .12*(desired_R*wrist_R.inv()).as_rotvec()]
        weights=np.clip(np.minimum(d.qpos[self.arms[:7]]-self.left_arm_lo,
                  self.left_arm_hi-d.qpos[self.arms[:7]])/.12,.12,1.)
        JT=weights[:,None]*J.T
        delta=JT@np.linalg.solve(J@JT+np.eye(6)*.0018,error)
        left_target=d.qpos[self.arms[:7]]+np.clip(.55*delta,-.014,.014)
        left_target=np.clip(left_target,self.left_arm_lo+.002,self.left_arm_hi-.002)
        joint_delta=np.r_[np.zeros(7),action[6:13]*.010]
        previous_stable=self.stable
        # Feed back the measured retreat to prevent persistent outward motor commands.
        # The policy still controls both grips and all joint actions.
        right_jacobian = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, right_jacobian, None, self.wrists[1])
        axial_jacobian = self.outward @ right_jacobian[:, self.arms_v[7:]]
        axial_norm = float(axial_jacobian @ axial_jacobian)
        retreat = float((d.xpos[self.wrists[1]] - self.right_anchor) @ self.outward)
        right_delta = joint_delta[7:]
        commanded_radial_motion = float(axial_jacobian @ right_delta)
        if retreat > self.retreat_target and commanded_radial_motion > 0.:
            right_delta -= axial_jacobian * commanded_radial_motion / (axial_norm + 1e-8)
        # Dampen overshoot in the radial direction after the hand passes the target.
        excess = max(0., retreat - self.retreat_target)
        correction = min(.0009, .18 * excess)
        right_delta -= np.clip(axial_jacobian * correction / (axial_norm + .002), -.005, .005)
        self.target[self.arms] += joint_delta
        self.target[self.arms[:7]]=left_target
        lo,hi=c.qbounds(self.arms)
        self.target[self.arms]=np.clip(self.target[self.arms],lo,hi)
        self.target[self.arms]=d.qpos[self.arms]+np.clip(self.target[self.arms]-d.qpos[self.arms],-.12,.12)
        self.grips=np.clip(self.grips+action[13:15]*.055,[.40,0.],[1.,1.])
        fail=None
        native_detail=None
        before_free = self.right_free_steps
        before_left_hold = self.left_hold_steps
        integrated=0
        for _ in range(cfg['decision_stride']):
            if stopped():
                fail='stop_requested'
                break
            forces={}
            for i,(side,sites) in enumerate(zip(('l','r'),self.sites)):
                grip=self.grips[i]
                point=d.site_xpos[sites]
                direction=point[0]-point[1]
                direction/=max(1e-9,np.linalg.norm(direction))
                hand=c.handq[side]
                self.target[hand]=self.rest[hand]+np.clip((.50-grip)/.50,0,1)*self.open_direction[i]
                force=4.*grip
                for label,sign in [('thumb',-1.),('index',1.)]:
                    forces[f'{side}_{label}_grip']=sign*force*direction+np.array([0.,0.,.46*grip])
            c.tip_forces=forces
            c.step(self.target)
            self.elapsed+=1
            integrated+=1
            mujoco.mj_forward(m,d)
            ratio=float(np.max(np.abs(d.qvel[self.dof])/self.vmax))
            self.peak_speed=max(ratio,self.peak_speed)
            q=d.qpos[self.qpos]
            if not np.all(np.isfinite(d.qpos)):
                fail='numerical'
            elif ratio>1.05 or np.any(q<self.lower-.01) or np.any(q>self.upper+.01):
                fail='native_limit'
                speed_index=int(np.argmax(np.abs(d.qvel[self.dof])/self.vmax))
                excess=np.maximum(self.lower-q,q-self.upper)
                pos_index=int(np.argmax(excess))
                limit_names=list(c.limits)
                native_detail=dict(speed_joint=limit_names[speed_index],speed_ratio=ratio,
                    position_joint=limit_names[pos_index],position_excess_rad=float(excess[pos_index]))
            else:
                center=d.xpos[self.cube.root]-self.shoulder
                if not (.18<=center[0]<=.46 and abs(center[1])<=.12 and -.205<=center[2]<=-.045):
                    fail='workspace'
                deepest=max((float(-x.dist) for x in d.contact if not self.cube_geoms[x.geom[0]]
                       and not self.cube_geoms[x.geom[1]] and all(m.geom_bodyid[g] for g in x.geom)),default=0.)
                self.peak_pen=max(self.peak_pen,deepest)
                if deepest>.002:fail='robot_penetration'
            if fail:
                break
            error,_,center,pads=self.metrics()
            theta=np.rad2deg(np.linalg.norm(error))
            distance=np.linalg.norm(center-self.goal_center)
            stickers,layer=self.cube.decode(d,tolerance_deg=3.)
            if stickers is not None and stickers!=self.expected:
                fail='unintended_layer_turn'
                break
            retreat=float((d.xpos[self.wrists[1]]-self.right_anchor)@self.outward)
            contact=any((self.cube_geoms[a] and self.names[b].startswith(('R_','right_'))) or
                        (self.cube_geoms[b] and self.names[a].startswith(('R_','right_')))
                        for a,b in (contact.geom for contact in d.contact))
            self.max_retreat = max(self.max_retreat, retreat)
            self.max_cube_displacement = max(self.max_cube_displacement, float(distance))
            self.left_hold_steps += int(min(pads[:2]) >= .5)
            self.right_free_steps += int(not contact)
            good=(theta<=3. and distance<=.003 and stickers==self.expected and layer<=3.
                  and min(pads[:2])>=.5 and not contact and retreat>=.020 and ratio<=.05)
            if good:
                closest=min((mujoco.mj_geomDistance(m,d,a,b,.02,np.zeros(6))
                     for a,b in self.right_cube_pairs),default=.02)
                good=closest>=.003
            self.stable=self.stable+1 if good else 0
            self.best_stable=max(self.best_stable,self.stable)
        error,potential,center,pads=self.metrics()
        angle=float(np.rad2deg(np.linalg.norm(error)))
        distance=float(np.linalg.norm(center-self.goal_center))
        stickers,layer=self.cube.decode(d,tolerance_deg=3)
        if fail is None and stickers is not None and stickers!=self.expected:
            fail='unintended_layer_turn'
        success=False
        if self.stable>=100 and fail is None and self.elapsed-self.last_plan_step>=300:
            self.last_plan_step=self.elapsed
            self.plan_checks+=1
            success,self.plan_failure=self.carry_possible()
        timeout=self.elapsed>=cfg['episode_physical']
        terms=reward_terms(self.baseline_potential,potential,position_m=distance,
            angle_deg=angle,stable_ms=self.stable,last_stable_ms=previous_stable,
            effort=float(np.square(action).mean()),success=success,
            failure=fail not in (None,'stop_requested'),timeout=timeout)
        retreat_mm = float((d.xpos[self.wrists[1]] - self.right_anchor) @ self.outward) * 1000.
        measured_fraction = max(integrated, 1)
        next_quality = quality(
            left_load_n=min(pads[:2]),
            supported_fraction=(self.left_hold_steps-before_left_hold)/measured_fraction,
            right_load_n=sum(pads[2:]), free_fraction=(self.right_free_steps-before_free)/measured_fraction,
            retreat_mm=retreat_mm, cube_displacement_mm=distance*1000., angle_deg=angle, stable_ms=self.stable,
        )
        for key in ("right_unload", "supported_unload", "retreat", "dwell"):
            terms.pop(key)
        terms.update({f"joint_{key}": value for key,value in
                      progress_reward(self.progress_quality,next_quality).items()})
        self.progress_quality = next_quality
        self.baseline_potential=potential
        reward=sum(terms.values())
        return self.obs(),float(reward),success or fail is not None or timeout,integrated,dict(
            passed=success,reason=fail or ('timeout' if timeout else None),native_detail=native_detail,orientation_error_deg=angle,
            position_error_mm=distance*1000,facelets_match=stickers==self.expected,pads_n=pads.tolist(),
            stable_ms=self.stable,peak_speed=self.peak_speed,penetration_mm=self.peak_pen*1000,
            plan_checks=self.plan_checks,plan_failure=self.plan_failure,
            right_retreat_mm=float((d.xpos[self.wrists[1]]-self.right_anchor)@self.outward)*1000,
            best_stable_ms=self.best_stable,max_right_retreat_mm=self.max_retreat*1000,
            max_cube_displacement_mm=self.max_cube_displacement*1000,
            left_hold_steps=self.left_hold_steps,right_free_steps=self.right_free_steps,
            joint_quality=next_quality,reward_terms=terms)

started=time.monotonic()
physical=decisions=updates=episodes=successes=0
torch.set_num_threads(1)
torch.manual_seed(cfg['seed'])
device=torch.device('cuda:0')
torch.cuda.set_per_process_memory_fraction(cfg['gpu_allocator_fraction'], device)

status('gpu_ready')
env=DirectEnv()
obs=env.obs()
actor=nn.Sequential(nn.Linear(len(obs),96),nn.Tanh(),nn.Linear(96,96),nn.Tanh(),nn.Linear(96,3)).to(device)
critic=nn.Sequential(nn.Linear(len(obs),96),nn.Tanh(),nn.Linear(96,96),nn.Tanh(),nn.Linear(96,1)).to(device)
nn.init.zeros_(actor[-1].bias)
nn.init.orthogonal_(actor[-1].weight,.02)
opt=torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=3e-4)
if cfg.get('resume_checkpoint'):
    previous=torch.load(cfg['resume_checkpoint'],map_location='cpu',weights_only=True)
    actor.load_state_dict(previous['actor'])
    critic.load_state_dict(previous['critic'])
    opt.load_state_dict(previous['optimizer'])
    torch.set_rng_state(previous['torch_rng'])
    if previous.get('cuda_rng') is not None:
        torch.cuda.set_rng_state(previous['cuda_rng'],device)
    log(dict(kind='resumed_checkpoint',checkpoint=cfg['resume_checkpoint'],
             prior_decisions=previous['decisions'],prior_updates=previous['updates']))
episode_totals={}
episode_reward=0.
episode_decisions=0
status('ppo_sampling')
log(dict(kind='sampling_started',gpu=cfg['gpu'],source=cfg['source'],obs=len(obs),action=3,no_rule_gate=True))
next_evaluation=min(cfg['max_decisions'],cfg['evaluation_every'])
eval_physics=0
while decisions<cfg['max_decisions'] and not stopped() and physical<cfg['max_physical']:
    batch=[]
    for i in range(min(256,cfg['max_decisions']-decisions,next_evaluation-decisions)):
        if stopped() or physical>=cfg['max_physical']:break
        x=torch.as_tensor(obs,device=device)
        with torch.no_grad():
            dist=torch.distributions.Normal(actor(x),cfg['exploration_std'])
            raw=dist.sample()
            old=float(dist.log_prob(raw).sum())
            val=float(critic(x).item())
        following,reward,done,used,info=env.step_policy(np.tanh(raw.cpu().numpy()))
        physical+=used
        if info['reason']=='stop_requested':break
        decisions+=1
        episode_decisions+=1
        episode_reward+=reward
        for key,value in info['reward_terms'].items():
            episode_totals[key]=episode_totals.get(key,0.)+value
        batch.append((obs,raw.cpu().numpy(),old,val,reward,done))
        obs=following
        if done:
            if info['passed']:
                from snapshot_io import integration_state,save_snapshot
                save_snapshot(out/f'entry_{episodes:04d}.npz',
                    dict(integration=integration_state(env.model,env.data),
                         qpos64=env.data.qpos.copy(),qvel64=env.data.qvel.copy(),command=env.control.command.copy(),grips=env.grips.copy()),
                    dict(source=cfg['source'],chest_history=env.meta['chest_history'],phase='before_01_carry',**info))
            episodes+=1
            successes+=int(info['passed'])
            log(dict(kind='episode',steps=env.elapsed,decisions=episode_decisions,return_sum=episode_reward,reward_totals=episode_totals,**info))
            episode_totals={}
            episode_reward=0.
            episode_decisions=0
            obs=env.reset()
        if decisions%32==0:status('ppo_sampling')
    if not batch:break
    o,a,old,v,r,end=zip(*batch)
    with torch.no_grad(): next_v=float(critic(torch.as_tensor(obs,device=device)).item())
    adv=np.zeros(len(batch),dtype=np.float32)
    gae=0.
    for j in reversed(range(len(batch))):
        continuation=1.-float(end[j])
        gae=r[j]+GAMMA*next_v*continuation-v[j]+GAMMA*GAE_LAMBDA*continuation*gae
        adv[j]=gae
        next_v=v[j]
    target=torch.as_tensor(np.array(v,dtype=np.float32)+adv,device=device)
    advantages=torch.as_tensor((adv-adv.mean())/(adv.std()+1e-8),device=device)
    obs_tensor=torch.as_tensor(np.stack(o),device=device)
    actions=torch.as_tensor(np.stack(a),device=device)
    old_tensor=torch.as_tensor(old,dtype=torch.float32,device=device)
    for _ in range(4):
        for ids in torch.randperm(len(batch),device=device).split(64):
            prob=torch.distributions.Normal(actor(obs_tensor[ids]),cfg['exploration_std']).log_prob(actions[ids]).sum(-1)
            ratio=(prob-old_tensor[ids]).exp()
            gain=torch.minimum(ratio*advantages[ids],ratio.clamp(.8,1.2)*advantages[ids])
            loss=-gain.mean()+.5*(critic(obs_tensor[ids]).flatten()-target[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*actor.parameters(),*critic.parameters()],.5)
            opt.step()
    updates+=1
    temp=out/'policy.tmp'
    torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),optimizer=opt.state_dict(),
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),physical=physical,
        decisions=decisions,updates=updates,episodes=episodes,successes=successes),temp)
    temp.replace(out/'latest.pt')
    log(dict(kind='ppo_update',updates=updates,decisions=decisions,actual_physical_steps=physical,episodes=episodes,
             successes=successes,cuda_memory=torch.cuda.memory_allocated(device),last_loss=float(loss)))
    status('ppo_updated')
    if decisions==next_evaluation:
        import shutil
        shutil.copyfile(out/'latest.pt',out/f'policy_{decisions:06d}.pt')
        eval_env=DirectEnv()
        eval_obs=eval_env.obs()
        done=False
        total=0.
        start_eval=eval_physics
        while not done and not stopped() and eval_physics<cfg['max_evaluation_physical']:
            with torch.no_grad():
                action=actor(torch.as_tensor(eval_obs,device=device)).cpu().numpy()
            eval_obs,reward,done,used,metrics=eval_env.step_policy(np.tanh(action))
            eval_physics+=used
            total+=reward
        if done and metrics['reason']!='stop_requested':
            log(dict(kind='deterministic_source_eval',training_decisions=decisions,
                eval_physical=eval_physics-start_eval,eval_physical_total=eval_physics,
                return_sum=total,**metrics))
            if metrics['passed']:
                from snapshot_io import integration_state,save_snapshot
                save_snapshot(out/f'deterministic_entry_{decisions:06d}.npz',
                    dict(integration=integration_state(eval_env.model,eval_env.data),
                         qpos64=eval_env.data.qpos.copy(),qvel64=eval_env.data.qvel.copy(),
                         command=eval_env.control.command.copy(),grips=eval_env.grips.copy()),
                    dict(source=cfg['source'],chest_history=eval_env.meta['chest_history'],
                         phase='before_01_carry',**metrics))
        next_evaluation=min(cfg['max_decisions'],next_evaluation+cfg['evaluation_every'])
status('stopped' if stopped() else 'long_complete')
