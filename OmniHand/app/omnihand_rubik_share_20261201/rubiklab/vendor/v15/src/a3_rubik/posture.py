"""Posture-aware scratch IK; native dynamics and motor limits are retained."""
from __future__ import annotations
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .control import Controller

class PostureController(Controller):
    def __init__(self,model,data,profile):
        super().__init__(model,data)
        self.profile=profile
        self.station=Rotation.from_rotvec(np.radians(profile.get('station_rotvec_deg',[0.,0.,0.]))).as_matrix()
        self.knuckles={s:[model.body(f'{s.upper()}_{finger}_abad').id for finger in ('index','middle','ring','pinky')] for s in ('l','r')}
        self.roll_sectors={}
        self.ff_velocity=np.zeros(model.nu)
        if 'arm_command_speed' in profile:
            for a,j in enumerate(self.actj):
                name=model.joint(int(j)).name
                if name.startswith(('left_','right_')):
                    self.rate[a]=min(float(profile['arm_command_speed']),.8*self.limits[name]['velocity'])
        self.preferred={s:np.radians([-35,sign*25,0,0,0,0,0]) for s,sign in [('l',1),('r',-1)]}
        self.posture_weight=np.array([.7,.8,.6,1.2,1.5,2.,1.2])

    def station_grasp(self, calibration):
        """Place the calibrated contact geometry at the station before integration."""
        model, data = self.m, self.d
        initial = {key: calibration[key].copy() for key in calibration if key != 'right_arm_path'}
        mujoco.mj_kinematics(model, data)
        center = data.xpos[model.body('cube:middle').id].copy()
        delta = np.array(self.profile['station_offset_m'])
        rotation = self.station
        for side in ('l', 'r'):
            wrist = model.body(side+'_wrist').id
            point = center + delta + rotation @ (data.xpos[wrist]-center)
            orientation = rotation @ data.xmat[wrist].reshape(3,3)
            indices = self.armq[side]
            joints, e, er = self.arm_ik(side, point, orientation, data.qpos[indices], attempts=8)
            if e > .0001 or er > .001:
                raise ValueError(f'{side} initial grasp residual {e} m / {er} rad')
            initial['qpos'][indices] = joints
            key = 'targets_'+side
            initial[key] = center + delta + (initial[key]-center) @ rotation.T
        initial['center'] = center + delta
        for axis, value in zip('xyz', delta):
            initial['qpos'][model.joint('cube:cube:t'+axis).qposadr] += value
        start = model.joint('cube:cube:rot').qposadr[0]
        quat = initial['qpos'][start:start+4]
        quat[:] = np.roll((Rotation.from_matrix(rotation)*Rotation.from_quat(np.roll(quat,-1))).as_quat(),1)
        return initial

    def arm_bounds(self,side):
        lo,hi=super().qbounds(self.armq[side]);margin=np.radians(self.profile.get('joint_margin_degrees',[3,3,3,3,8,8,8]))
        lo,hi=lo+margin,hi-margin
        if 'wrist_roll_limit_degrees' in self.profile:
            limit=np.radians(self.profile['wrist_roll_limit_degrees'])
            lo[4]=max(lo[4],-limit);hi[4]=min(hi[4],limit)
        if side in self.roll_sectors:
            minimum,maximum=np.radians(self.roll_sectors[side])
            lo[4]=max(lo[4],minimum)
            hi[4]=min(hi[4],maximum)
        return lo,hi

    def posture_values(self,side,qpos):
        k=self.fk(qpos);sign=1 if side=='l' else -1;word='left' if side=='l' else 'right'
        elbow=k.xpos[self.m.body(word+'_elbow_Link').id]
        shoulder=k.xpos[self.m.body(word+'_shoulder_roll_Link').id]
        return np.array([max(0.,elbow[2]-shoulder[2]+.04),max(0.,.12-sign*elbow[1])])

    def posture_cost(self,side,joints):
        q=self.d.qpos.copy();q[self.armq[side]]=joints
        return float(np.sum((self.posture_weight*(joints-self.preferred[side]))**2)+100*np.sum(self.posture_values(side,q)**2))

    def arm_ik(self,side,pos,rot,seed,attempts=1):
        if not self.profile.get('natural_ik',True):return super().arm_ik(side,pos,rot,seed,attempts)
        idx=self.armq[side];lo,hi=self.arm_bounds(side);bid=self.m.body(side+'_wrist').id
        word='left' if side=='l' else 'right';elbow=self.m.body(word+'_elbow_Link').id;shoulder=self.m.body(word+'_shoulder_roll_Link').id;sign=1 if side=='l' else -1
        base=self.d.qpos.copy();home=self.preferred[side];weight=self.posture_weight
        def residual(q,regularize=True):
            self.k.qpos[:]=base;self.k.qpos[idx]=q;mujoco.mj_kinematics(self.m,self.k)
            R=self.k.xmat[bid].reshape(3,3)
            values=np.r_[250*(self.k.xpos[bid]-pos),12*Rotation.from_matrix(rot@R.T).as_rotvec()]
            if not regularize:return values
            e=self.k.xpos[elbow];sh=self.k.xpos[shoulder]
            if self.profile.get('anatomical_ik'):
                shoulder_anchor,elbow_point,wrist=self.k.xanchor[self.armj[side][[1,3,5]]]
                upper=elbow_point-shoulder_anchor
                forearm=wrist-elbow_point
                palm=self.k.xpos[self.knuckles[side]].mean(axis=0)-self.k.xpos[self.m.body(side.upper()+'_palm').id]
                return np.r_[values,.27*(forearm/np.linalg.norm(forearm)-palm/np.linalg.norm(palm)),
                             .31*(upper/np.linalg.norm(upper)+[0,0,1]),.035*(q-seed),.015*weight*(q-home)]
            return np.r_[values,.035*weight*(q-home),.018*(q-seed),
                6*max(0.,e[2]-sh[2]+.04),6*max(0.,.12-sign*e[1])]
        candidates=[seed,home,(np.clip(seed,lo,hi)+np.clip(home,lo,hi))/2]
        rng=np.random.default_rng(133 if side=='l' else 134)
        candidates.extend(np.clip(home+rng.normal(0,.7,7),lo,hi) for _ in range(max(0,attempts-3)))
        best=None
        for initial in candidates[:max(1,attempts)]:
            sol=least_squares(residual,np.clip(initial,lo+1e-6,hi-1e-6),bounds=(lo+1e-6,hi-1e-6),max_nfev=90,ftol=1e-8,xtol=1e-8,gtol=1e-8)
            # Recover exact pose after optimizing the redundant posture.
            exact=least_squares(lambda x:np.r_[residual(x,False),.002*(x-sol.x)],sol.x,bounds=(lo+1e-6,hi-1e-6),max_nfev=70,ftol=1e-9,xtol=1e-9,gtol=1e-9)
            error=residual(exact.x,False);e=np.linalg.norm(error[:3])/250;er=np.linalg.norm(error[3:])/12
            score=e*1e4+er*100+self.posture_cost(side,exact.x)*.005
            result=(score,exact.x,float(e),float(er))
            if best is None or score<best[0]:best=result
            if attempts==1:break
        return best[1:]

    def step(self,target):
        # Velocity feed-forward compensates the existing position servo's
        # velocity damping. It adds motor effort under the original caps.
        desired=np.clip(target[self.actq],self.bounds[:,0],self.bounds[:,1]);previous=self.command.copy()
        self.command+=np.clip(desired-self.command,-self.rate*self.m.opt.timestep,self.rate*self.m.opt.timestep)
        alpha=np.exp(-self.m.opt.timestep/.012)
        self.ff_velocity=alpha*self.ff_velocity+(1-alpha)*(self.command-previous)/self.m.opt.timestep
        offset=np.where(np.isin(self.actv,self.armv),self.m.actuator_biasprm[:,2]*(-self.ff_velocity),0.)
        for name,force in self.tip_forces.items():
            jac=np.zeros((3,self.m.nv));mujoco.mj_jacSite(self.m,self.d,jac,None,self.m.site(name).id);tau=jac.T@force;offset+=tau[self.actv]
            for _,v,a,slope,_ in self.mimics:offset[a]+=slope*tau[v]
        offset+=np.where(np.isin(self.actv,self.armv),self.d.qfrc_bias[self.actv],0.)
        kp=self.m.actuator_gainprm[:,0];self.d.ctrl[:]=np.clip(self.command+offset/kp,self.m.actuator_ctrlrange[:,0],self.m.actuator_ctrlrange[:,1]);self.d.qfrc_applied[:]=0;self.d.xfrc_applied[:]=0;mujoco.mj_step(self.m,self.d)
