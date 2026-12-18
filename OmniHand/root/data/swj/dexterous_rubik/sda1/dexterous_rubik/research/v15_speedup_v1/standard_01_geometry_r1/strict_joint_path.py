import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from a3_rubik.mission import PlanningFailure

def joint_path(self,side,goal,carried=False,max_nodes=1600,base=None):
    """Collision checking may attach the cube on scratch data only.

    The returned joint trajectory is executed with real frictional grasps;
    no attachment, cube transform or constraint is added to dynamics.
    """
    base=self.d.qpos.copy() if base is None else base.copy();idx=self.c.armq[side];start=base[idx].copy();lo,hi=(self.c.arm_bounds(side) if hasattr(self.c,'arm_bounds') and (self.c.profile.get('wrist_roll_limit_degrees') or side in self.c.roll_sectors) else self.c.qbounds(idx))
    pw,Rw=self.wrist(side);pc,Rc=self.cube_pose();relative_p=Rw.T@(pc-pw);relative_R=Rw.T@Rc
    qa=self.m.joint('cube:cube:rot').qposadr[0];qt=[self.m.joint('cube:cube:t'+a).qposadr[0] for a in 'xyz']
    shoulder=np.mean([self.d.xanchor[self.m.joint(f'{s}_shoulder_pitch_joint').id]
                      for s in ('left','right')],axis=0)
    def state(arm,collision=True):
        free_clearance=-.0006+.0046*min(np.linalg.norm(arm-start)/.15,1.)
        q=base.copy();q[idx]=arm;self.k.qpos[:]=q;mujoco.mj_kinematics(self.m,self.k)
        w=self.m.body(side+'_wrist').id;R=self.k.xmat[w].reshape(3,3);p=self.k.xpos[w]
        center=pc
        if carried:
            center=p+R@relative_p;root=R@relative_R
            rel=center-shoulder
            if not (.183<=rel[0]<=.457 and abs(rel[1])<=.117 and -.202<=rel[2]<=-.048):
                return None
            self.k.qpos[qa:qa+4]=np.roll(Rotation.from_matrix(root).as_quat(),1)
            self.k.qpos[qt]=center-self.m.body_pos[self.cube.root]
            mujoco.mj_kinematics(self.m,self.k)
        if not collision:return center.copy()
        cm=self.clearance_model
        mujoco.mj_comPos(cm,self.k);mujoco.mj_collision(cm,self.k)
        for con in self.k.contact:
            bodies=self.m.geom_bodyid[con.geom]
            if 0 in bodies:continue
            flags=self.cube_geom[con.geom]
            names=[self.m.body(int(b)).name or '' for b in bodies]
            moving_prefix=('L_','left_') if side=='l' else ('R_','right_')
            clearance=free_clearance if not carried and any(n.startswith(moving_prefix) for n in names) else -.0008
            if not np.any(flags) and con.dist<clearance:return None
            if flags[0]!=flags[1]:
                name=names[1] if flags[0] else names[0]
                if name.startswith(('left_','right_')) and con.dist<-.0005:return None
                for s,prefix in (('l','L_'),('r','R_')):
                    if name.startswith(prefix) and not self.closed[s] and con.dist<(min(free_clearance,.003) if not carried else .003):return None
        return center.copy()
    def edge(a,b):
        n=max(2,int(np.ceil(np.max(np.abs(b-a))/.045)))
        return all(state(a+(b-a)*t) is not None for t in np.linspace(0,1,n+1))
    if state(goal) is None:raise PlanningFailure('joint-space endpoint collision')
    if edge(start,goal):points=[start,goal]
    else:
        rng=np.random.default_rng(391);nodes=[start];parents=[-1];found=None
        scale=np.maximum(hi-lo,.1)
        for iteration in range(max_nodes):
            sample=goal if iteration%5==0 else rng.uniform(lo+.015,hi-.015)
            near=int(np.argmin([np.linalg.norm((q-sample)/scale) for q in nodes]))
            delta=sample-nodes[near];q=nodes[near]+delta*min(1.,.24/max(np.linalg.norm(delta),1e-8))
            if not edge(nodes[near],q):continue
            nodes.append(q);parents.append(near)
            if np.linalg.norm(q-goal)<1.4 and edge(q,goal):found=len(nodes)-1;break
        if found is None:raise PlanningFailure('joint-space RRT exhausted without a collision-free path')
        points=[goal]
        while found>=0:points.append(nodes[found]);found=parents[found]
        points=points[::-1]
        for _ in range(100):
            if len(points)<3:break
            a,b=sorted(rng.choice(len(points),2,replace=False))
            if b>a+1 and edge(points[a],points[b]):points=points[:a+1]+points[b:]
    dense=[]
    for a,b in zip(points[:-1],points[1:]):
        n=max(2,int(np.ceil(np.max(np.abs(b-a))/.035)))
        dense.extend(a+(b-a)*t for t in np.linspace(0,1,n,endpoint=False))
    dense.append(points[-1]);path=np.asarray(dense)
    u=np.linspace(0,1,len(path))
    def center_goal(t):
        arm=np.array([np.interp(t,u,path[:,j]) for j in range(path.shape[1])])
        return state(arm,collision=False)
    return path,center_goal

