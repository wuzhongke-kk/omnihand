"""One-window MuJoCo time-scaling pilot; baseline and physics remain frozen."""
import json
from pathlib import Path
import numpy as np
import mujoco
import gymnasium as gym
from scipy.spatial.transform import Rotation
from a3_rubik.model import ROOT
from a3_rubik.control import Controller, rotation_error
from a3_rubik.cube import CubeState
from a3_rubik.chest import ChestMotion
from a3_rubik.passive import install_detents
from a3_rubik.snapshot import save_snapshot, restore_snapshot

class TransitBaseEnv(gym.Env):
    metadata={}
    def __init__(self, config, output):
        super().__init__();self.cfg=config;self.specs=config['stage'];self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.baseline=Path(config['baseline']);self.m=mujoco.MjModel.from_binary_path(str(self.baseline/'model.mjb'));self.d=mujoco.MjData(self.m)
        self.c=Controller(self.m,self.d);self.cube=CubeState(self.m)
        self.chest=ChestMotion(ROOT/'assets/motion/smooth-arm-handover.npz',self.m,self.d,self.cube,10);self.a=self.chest.arm_tracking
        self.acc=np.gradient(self.a.v,self.m.opt.timestep,axis=0)
        self.wrist=self.m.body('r_wrist').id
        self.robot_names=list(self.c.limits);j=np.array([self.m.joint(n).id for n in self.robot_names]);self.rq=self.m.jnt_qposadr[j];self.rv=self.m.jnt_dofadr[j]
        self.limits=np.array([[self.c.limits[n]['lower'],self.c.limits[n]['upper']] for n in self.robot_names]);self.speeds=np.array([self.c.limits[n]['velocity'] for n in self.robot_names])
        self.dt=self.m.opt.timestep;self.scratch=mujoco.MjData(self.m);self.M=np.empty((self.m.nv,self.m.nv));self.robot_geom=np.array([self.m.geom_bodyid[g]!=0 and not (self.m.body(int(self.m.geom_bodyid[g])).name or '').startswith('cube:') for g in range(self.m.ngeom)])
        self.start=self.specs['start_tick'];self.goal=self.specs['goal_tick'];self.end=self.specs['downstream_end_tick'];self.snapshot=self.output/'entry_snapshot.npz'
        self.action_space=gym.spaces.Box(-1.,1.,shape=(1,),dtype=np.float32)
        self._install()
        # Build the entry only through continuous original dynamics; no pose injection beyond original initialization.
        if (self.baseline/'entry_snapshot.npz').exists():
            restore_snapshot(self.baseline/'entry_snapshot.npz',self.m,self.d,self.chest)
            completed=json.loads((self.baseline/'entry_metadata.json').read_text())['completed']
            self.prefix_equivalence={'reused_continuous_entry':True,'identity_file':str(self.baseline/'checksums.json')}
        else:
            raise RuntimeError('Prepare and verify the continuous nominal entry first')
        with np.load(self.baseline/'raw.npz') as raw:endpoint=raw['qpos'][self.goal].copy()
        (self.output/'prefix_equivalence.json').write_text(json.dumps(self.prefix_equivalence,indent=2)+'\n')
        save_snapshot(self.snapshot,self.m,self.d,self.chest,self.start)
        self.entry_completed=completed.copy();self.entry_expected=self.cube.decode(self.d)[0]
        self.scratch.qpos[:]=endpoint;mujoco.mj_forward(self.m,self.scratch);self.target_p,self.target_R=self._relative(self.scratch)
        self.phi=float(self.start);self.alpha=1.;self.last_action=0.;self.elapsed=0.;self.stable=0.;self.settled=False;self.goal_stability=None;self.events=[];self.completed=[]
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,shape=self._obs().shape,dtype=np.float32)
        self.total_physics_steps=0;self.episodes=0;self.last_info={}
    def _install(self):install_detents(self.m,self.c.cfg['passive_detent'],guide_stiffness=self.c.cfg['passive_axis_guide'])
    def _post(self,t):
        if t%20==0:mujoco.mj_forward(self.m,self.d)
        else:mujoco.mj_kinematics(self.m,self.d)
    def _relative(self,d):
        core=self.cube.root;R=d.xmat[core].reshape(3,3);return R.T@(d.xpos[self.wrist]-d.xpos[core]),R.T@d.xmat[self.wrist].reshape(3,3)
    def _contacts(self):
        forces=np.zeros(2);force=np.zeros(6)
        for k,con in enumerate(self.d.contact):
            names=[self.m.body(int(self.m.geom_bodyid[g])).name or '' for g in con.geom]
            if not any(n.startswith('cube:') for n in names):continue
            mujoco.mj_contactForce(self.m,self.d,k,force)
            for h,prefix in enumerate(('L_','R_')):
                if any(n.startswith(prefix) for n in names):forces[h]+=max(0.,force[0])
        return forces
    def _obs(self):
        i=min(int(self.phi),len(self.a.q)-1);p,R=self._relative(self.d)
        return np.r_[self.d.qpos[self.rq],self.d.qvel[self.rv],self.a.q[i]-self.d.qpos[self.a.q_addr],self.a.v[i]-self.d.qvel[self.a.v_addr],p-self.target_p,Rotation.from_matrix(R@self.target_R.T).as_rotvec(),self.d.xpos[self.cube.root],self.d.xmat[self.cube.root].ravel(),self.d.qvel,self.a.adjust,self._contacts(),(self.phi-self.start)/(self.end-self.start),self.alpha,self.last_action].astype(np.float32)
    def reset(self,seed=None,options=None):
        super().reset(seed=seed);self._install();restore_snapshot(self.snapshot,self.m,self.d,self.chest)
        self.phi=float(self.start);self.alpha=1.;self.last_action=0.;self.elapsed=0.;self.stable=0.;self.settled=False;self.goal_stability=None;self.events=[];self.completed=self.entry_completed.copy();self.episodes+=1;self.last_feedback_interval=self.chest.interval-1;self.max_speed_ratio=0.;self.max_penetration=0.;self.max_angle=0.
        return self._obs(),{}
    def _warp_step(self,alpha,adot):
        i=int(self.phi);f=self.phi-i;hi=min(i+1,len(self.a.q)-1);interp=lambda x:(1-f)*x[i]+f*x[hi]
        if f==0 and alpha==1 and adot==0 and not np.any(self.residual_target) and not np.any(self.residual_velocity):
            self.chest.step(i)
            if i==self.chest.start or i%10==0:self.last_feedback_interval=self.chest.interval
            return
        pg,vg,frames,response,axial,axis,thumb,left_force,right_force=self.a.schedule[self.chest.interval]
        # Feedback uses physical 10 ms updates. Source contact references remain on their native 10 ms grid.
        if round(self.d.time/self.dt)%10==0 or self.last_feedback_interval!=self.chest.interval:
            self.last_feedback_interval=self.chest.interval
            mujoco.mj_kinematics(self.m,self.d);k=min(round(self.phi/10),len(self.a.body)-1);adjust=np.zeros(self.m.nu)
            quat=interp(self.chest.cube_quat);quat/=np.linalg.norm(quat)
            world_axis=Rotation.from_quat(quat,scalar_first=True).apply(axis) if np.any(axial) else None
            for side,motors in enumerate(self.a.arms):
                body=self.a.body[k,side];angle=rotation_error(self.d.xmat[body].reshape(3,3)@self.a.rot[k,side].T);error=self.d.xpos[body]-self.a.pos[k,side]+np.cross(angle,self.a.rad[k,side]);gain=frames[side,0 if self.a.loaded[k,side] else 1];dx=gain*error
                if axial[side]:dx=dx+world_axis*axial[side]*.001
                adjust[motors]=np.clip(self.a.jac[k,side]@np.r_[dx,gain*angle],-.12,.12)
            ff=self.a.fingers;adjust[ff]=thumb*self.a.thumb[k,ff]+left_force*self.a.pinch[k,ff]+right_force*self.a.loaded[k,1]*self.a.right_pinch[k,ff]
            self.a.adjust+=response*(adjust-self.a.adjust)
        q=interp(self.a.q)+self.residual_target;v=interp(self.a.v)+self.residual_velocity;acc=interp(self.acc)
        # Preserve empirical baseline feedforward; add servo velocity and local inertia corrections for time scaling.
        # This is a local dynamics approximation, not a new exact inverse-dynamics trajectory.
        self.scratch.qpos[:]=self.d.qpos;self.scratch.qvel[:]=self.d.qvel;mujoco.mj_forward(self.m,self.scratch);mujoco.mj_fullM(self.m,self.scratch,self.M)
        da=np.zeros(self.m.nv);da[self.a.v_addr]=(alpha*alpha-1)*acc+adot*v
        feed=interp(self.chest.command)+self.a.damping*(alpha-1)*v+(self.M@da)[self.a.v_addr]/self.m.actuator_gainprm[:,0]
        self.d.ctrl[:]=np.clip(feed+pg*(q-self.d.qpos[self.a.q_addr])+vg*(alpha*v-self.d.qvel[self.a.v_addr])+self.a.adjust,self.a.low,self.a.high)
        self.chest.reference_tick=i;mujoco.mj_step(self.m,self.d)
    def step(self,action):
        desired=float(np.clip(np.asarray(action).reshape(-1)[0],-1,1));requested=1+((self.specs['alpha_max']-1) if desired>=0 else .5)*desired
        if self.phi>=self.specs['free_action_end_tick']-self.specs.get('brake_guard_ticks',200) or (self.cfg['task'] in ('transit_acceleration','approach') and self._contacts()[1]>.1):requested=1.
        previous=self.alpha;target=self.next_alpha(requested,previous);reward=0.;failure=None;terminated=False
        for k in range(10):
            alpha=previous+(target-previous)*(k+1)/10;adot=(target-previous)/.01
            # Retime only the free part. Fixed-rate contact suffix still flows through real dynamics.
            if self.phi>=self.specs['free_action_end_tick']:alpha=1.;adot=0.
            end=min(self.end,self.chest.meta['intervals'][self.chest.interval]['end']);self._warp_step(alpha,adot);self.total_physics_steps+=1;self.elapsed+=self.dt;self._post(round(self.d.time/self.dt));self.phi=min(float(end),self.phi+alpha)
            q=self.d.qpos[self.rq];v=abs(self.d.qvel[self.rv]);ratio=float(np.max(v/self.speeds));self.max_speed_ratio=max(self.max_speed_ratio,ratio)
            pairs=self.d.contact.geom;pen=-float(self.d.contact.dist[self.robot_geom[pairs].all(axis=1)].min(initial=0.));self.max_penetration=max(self.max_penetration,pen)
            state,angle=self.cube.decode(self.d);self.max_angle=max(self.max_angle,float(angle));reward-=self.dt*(1+.05*(angle/3)**2+.1*max(0.,ratio-.85)**2)
            if not np.isfinite(self.d.qpos).all() or not np.isfinite(self.d.qvel).all() or any(w.number for w in self.d.warning):failure='numerical'
            elif np.any(q<self.limits[:,0]-.01) or np.any(q>self.limits[:,1]+.01):failure='joint_position'
            elif np.any(v>self.speeds+.03):failure='native_joint_speed'
            elif pen>.002:failure='robot_collision'
            expected=self.chest.center[min(int(self.phi),len(self.chest.center)-1)];center=self.d.xpos[self.cube.root];offset=center-np.array([.0103,0,1.588818])
            if np.any(offset<np.array([.18,-.12,-.205])) or np.any(offset>np.array([.46,.12,-.045])):failure='workspace'
            if center[2]<expected[2]-.08 or np.linalg.norm(center-expected)>.12:failure='drop_or_displacement'
            p,R=self._relative(self.d);pose_ok=np.linalg.norm(p-self.target_p)<=.003 and np.linalg.norm(Rotation.from_matrix(R@self.target_R.T).as_rotvec())<=np.deg2rad(3)
            # Full body velocities are available; relative wrist twist from kinematic Jacobians.
            jp=np.zeros((3,self.m.nv));jr=jp.copy();cp=jp.copy();cr=jp.copy();mujoco.mj_jacBody(self.m,self.d,jp,jr,self.wrist);mujoco.mj_jacBody(self.m,self.d,cp,cr,self.cube.root)
            relv=(jp-cp)@self.d.qvel-np.cross(cr@self.d.qvel,self.d.xpos[self.wrist]-center);relw=(jr-cr)@self.d.qvel
            self.stable=self.stable+self.dt if pose_ok and np.linalg.norm(relv)<=.03 and np.linalg.norm(relw)<=.15 else 0.
            self.stability_diagnostics={'position_error_m':float(np.linalg.norm(p-self.target_p)),'orientation_error_deg':float(np.linalg.norm(Rotation.from_matrix(R@self.target_R.T).as_rotvec())*180/np.pi),'relative_linear_speed_m_s':float(np.linalg.norm(relv)),'relative_angular_speed_rad_s':float(np.linalg.norm(relw)),'continuous_stable_s':self.stable}
            if self.phi==end:
                self.chest.observe(end,self.events,self.completed)
                if end==self.goal:self.settled=self.stable>=.1;self.goal_stability=dict(self.stability_diagnostics)
                if end==self.end:terminated=True
            if failure or terminated:break
        self.alpha=1. if self.phi>=self.specs['free_action_end_tick'] else target;self.last_action=desired
        truncated=self.elapsed>6.;terminated=terminated or failure is not None
        success=terminated and failure is None and self.settled and self.cube.decode(self.d)[0]==self.entry_expected and self._contacts()[1]>.1
        if terminated or truncated:reward+=20. if success else -20.
        self.last_info={'is_success':bool(success),'failure':failure,'elapsed_s':self.elapsed,'reference_tick':self.phi,'settled_before_handoff':self.settled,'original_milestone_failures':sum(not e.get('passed',True) for e in self.events),'max_native_speed_ratio':self.max_speed_ratio,'max_robot_penetration_m':self.max_penetration,'max_alignment_error_deg':self.max_angle,'physics_steps_total':self.total_physics_steps}
        self.last_info.update(goal_stability=self.goal_stability,current_stability=getattr(self,'stability_diagnostics',None))
        if (terminated or truncated) and not success and failure is None:self.last_info['failure']='not_settled_before_handoff' if not self.settled else 'cube_state_or_right_contact_not_accepted'
        return self._obs(),float(reward),bool(terminated),bool(truncated),self.last_info
    def close(self):mujoco.set_mjcb_passive(None)
