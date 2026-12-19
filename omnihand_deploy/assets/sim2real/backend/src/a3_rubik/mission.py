"""Continuous contact-only solve using native opposed grasps and arm motions.

All scene state changes used for planning are confined to scratch MjData.
Execution writes the robot motor targets and contact-force requests only.
"""
from __future__ import annotations
import copy,json
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .model import ROOT
from .cube import SCRAMBLE,FACES,NORMALS,logical_cubies,facelets,inverse
from .planning import layer_reference


class PlanningFailure(RuntimeError):pass


def smooth(t):return t*t*t*(10+t*(-15+6*t))


def face_frames(face):
    n=NORMALS[FACES.index(face)]
    return [np.column_stack([x,np.cross(n,x),n]) for x in NORMALS if abs(np.dot(x,n))<.5]


class SolveMission:
    def __init__(self,ctx,initial,force=2.):
        self.ctx=ctx;self.m=ctx.m;self.d=ctx.d;self.c=ctx.control;self.cube=ctx.cube;self.target=ctx.target
        self.station=np.eye(3)
        self.history=SCRAMBLE;self.top='D';self.right_face='D';self.right_spin=180.;self.force=force
        self.closed={'l':True,'r':True};self.strength={'l':force,'r':force};self.weight={'l':.46,'r':.46}
        self.closed_hand={s:self.target[self.c.handq[s]].copy() for s in ('l','r')}
        self.grasps={}
        mirror=np.diag([1.,-1.,1.])
        # The initial grasp's native cylinder parameters remain fixed for the
        # entire execution, including every release and regrasp.
        saved_grasps=json.loads((ROOT/'assets/calibration/opposed_grasps.json').read_text())
        for s,entry in saved_grasps.items():
            g=entry['geometry'];height=entry['height']
            Q=np.array(g['cube_rotation_in_wrist']);C=np.array(g['cube_center_in_wrist'])
            if s=='l':Q=mirror@Q@mirror;C=mirror@C
            self.grasps[s]=(Q,C,height)
        self.k=mujoco.MjData(self.m)
        # Inflate detection on a separate model for unloaded-arm planning.
        # The dynamics model and its physical contact margins stay unchanged.
        self.clearance_model=copy.copy(self.m)
        self.clearance_model.geom_margin[:]+=.004
        self.cube_geom=np.array([(self.m.body(int(b)).name or '').startswith('cube:') for b in self.m.geom_bodyid])
        self.clearance_model.geom_margin[self.cube_geom]=self.m.geom_margin[self.cube_geom]

    def stage(self,label):self.ctx.stage(label)

    def wrist(self,s):
        b=self.m.body(s+'_wrist').id
        return self.d.xpos[b].copy(),self.d.xmat[b].reshape(3,3).copy()

    def cube_pose(self):return self.d.xpos[self.cube.root].copy(),self.d.xmat[self.cube.root].reshape(3,3).copy()

    def pressure(self):
        forces={}
        for s in ('l','r'):
            if not self.closed[s]:continue
            a,b=[self.m.site(f'{s}_{f}_grip').id for f in ('thumb','index')]
            n=self.d.site_xpos[a]-self.d.site_xpos[b];n/=max(np.linalg.norm(n),1e-9)
            up=np.array([0.,0.,self.weight[s]/2])
            forces[s+'_thumb_grip']=-n*self.strength[s]+up
            forces[s+'_index_grip']=n*self.strength[s]+up
        self.ctx.forces(forces)

    def advance(self,n=20):
        self.pressure();self.ctx.advance(n)
        if self.d.time>1200:raise RuntimeError('solve exceeded 1200 simulated seconds')

    def hold(self,seconds):
        for _ in range(max(1,round(seconds/(20*self.m.opt.timestep)))):self.advance()

    def expected(self,history=None):return facelets(logical_cubies(history or self.history))[0]

    def expect(self,label,history=None,seconds=1.5):
        expected=self.expected(history);deadline=self.d.time+seconds
        while True:
            state,error=self.cube.decode(self.d)
            if state==expected:
                self.ctx.events.append(dict(t=float(self.d.time),kind=label,passed=True,actual=state,expected=expected,angle_error_deg=error))
                return
            if self.d.time>=deadline:raise RuntimeError(f'{label}: cube state mismatch; angle error={error:.3f} deg')
            self.hold(.1)

    def frame(self,face):
        _,root=self.cube_pose()
        return min((root@C for C in face_frames(face)),key=lambda R:np.linalg.norm(Rotation.from_matrix(self.station.T@R).as_rotvec()))

    def grasp_goal(self,s,face,spin):
        center,_=self.cube_pose();A=self.frame(face);Q,C,height=self.grasps[s]
        R=A@Rotation.from_euler('z',spin,degrees=True).as_matrix()@Q.T
        return center-R@C+A[:,2]*height,R

    def plan(self,goals,moving,object_goal=None,layer=None,samples=41,free=False,base=None,tolerance=(.0025,.025),escape=False):
        base=self.d.qpos.copy() if base is None else base.copy()
        path=[];seeds={s:base[self.c.armq[s]].copy() for s in moving}
        moving_prefixes=tuple(p for s in moving for p in (('L_','left_') if s=='l' else ('R_','right_')))
        center,root=self.cube_pose();initial_pen=0.
        for index,t in enumerate(np.linspace(0,1,samples)):
            free_clearance=-.0006+.0046*min(t/.2,1.)
            q=base.copy()
            if layer is not None:
                face,angle=layer;q,active=layer_reference(self.m,base,face,angle*t)
            if object_goal is not None:
                p,R=object_goal(t);qa=self.m.joint('cube:cube:rot').qposadr[0]
                q[qa:qa+4]=np.roll(Rotation.from_matrix(R).as_quat(),1)
                for axis,value in zip('xyz',p-self.m.body_pos[self.cube.root]):q[self.m.joint('cube:cube:t'+axis).qposadr]=value
            for s,(p,R) in goals(t).items():
                joint,e,er=self.c.arm_ik(s,p,R,seeds[s])
                if e>tolerance[0] or er>tolerance[1]:raise PlanningFailure(f'{s} arm path unreachable at {t:.3f}: {e*1000:.2f} mm / {er:.3f} rad')
                if index and np.max(np.abs(joint-seeds[s]))>.25:
                    raise PlanningFailure(f'{s} IK branch discontinuity')
                q[self.c.armq[s]]=joint;seeds[s]=joint
            collision_model=self.clearance_model if free or object_goal is not None else self.m
            self.k.qpos[:]=q;mujoco.mj_kinematics(collision_model,self.k);mujoco.mj_comPos(collision_model,self.k);mujoco.mj_collision(collision_model,self.k)
            for con in self.k.contact:
                b=self.m.geom_bodyid[con.geom]
                if 0 in b:continue
                cross=self.cube_geom[con.geom[0]]!=self.cube_geom[con.geom[1]]
                names=[self.m.body(int(i)).name or '' for i in b]
                if not any(self.cube_geom[g] for g in con.geom):
                    clearance=free_clearance if free and any(n.startswith(moving_prefixes) for n in names) else -.0008
                    if con.dist<clearance:raise PlanningFailure(f'robot clearance in path: {names}, {con.dist*1000:.2f} mm')
                elif cross:
                    other=1 if self.cube_geom[con.geom[0]] else 0
                    name=names[other]
                    if object_goal is not None:
                        for side,prefix in (('l','L_'),('r','R_')):
                            if not self.closed[side] and name.startswith(prefix) and con.dist<.003:
                                raise PlanningFailure(f'unloaded hand in cube carry path: {name}, {con.dist*1000:.2f} mm')
                    if name.startswith(('left_','right_')) and con.dist<-.0005:raise PlanningFailure('forearm/cube collision')
                    cube_clearance=-.0007 if escape else min(free_clearance,.003)
                    if free and index>1 and con.dist<cube_clearance and any(name.startswith(('L_' if s=='l' else 'R_')) for s in moving):
                        raise PlanningFailure(f'free hand/cube clearance: {name}, {con.dist*1000:.2f} mm')
                    if layer is not None and con.dist<-.0005:
                        cube_body=b[1-other]
                        if (name.startswith('L_') and cube_body in active) or (name.startswith('R_') and cube_body not in active):
                            raise PlanningFailure(f'cross-layer interference: {name}, {-con.dist*1000:.2f} mm')
            path.append(np.concatenate([q[self.c.armq[s]] for s in moving]))
        return np.asarray(path)

    def execute(self,path,moving,seconds=3.,center_goal=None,free=False):
        ids=np.concatenate([self.c.armq[s] for s in moving])
        # Keep the planned joint rate below the controller's existing arm
        # rate limit; a time change does not change any geometric target.
        slope=float(np.max(np.abs(np.diff(path,axis=0))))*(len(path)-1)
        seconds=max(seconds,1.95*slope/(.35 if free else .9))
        self.ctx.events.append(dict(t=float(self.d.time),kind='motor trajectory',hands=moving,duration=seconds,nodes=len(path)))
        blocks=max(1,round(seconds/.02));u=np.linspace(0,1,len(path))
        for i in range(blocks):
            t=smooth((i+1)/blocks)
            self.target[ids]=[np.interp(t,u,path[:,j]) for j in range(path.shape[1])]
            if center_goal is not None:self.ctx.workspace_center(center_goal(t))
            self.advance()
        self.hold(.4)

    def move_wrist(self,s,pos,rot,seconds=2.,free=False):
        p0,R0=self.wrist(s);rv=Rotation.from_matrix(rot@R0.T).as_rotvec()
        def goals(t):return {s:(p0+(pos-p0)*t,Rotation.from_rotvec(rv*t).as_matrix()@R0)}
        path=self.plan(goals,[s],free=free)
        self.execute(path,[s],seconds,free=free)

    def finger_move(self,s,qgoal,seconds=1.):
        ids=self.c.handq[s];start=self.target[ids].copy()
        seconds=max(seconds,1.95*float(np.max(np.abs(qgoal-start)))/.65)
        blocks=max(1,round(seconds/.02))
        for i in range(blocks):
            self.target[ids]=start+(qgoal-start)*smooth((i+1)/blocks);self.advance()
        self.hold(.3)

    def release(self,s):
        self.stage(f'release {s} grasp')
        other='r' if s=='l' else 'l'
        self.weight[other]=.92;self.weight[s]=0.;self.strength[s]=0.;self.hold(.3)
        points=self.d.site_xpos[[self.m.site(s+'_'+f+'_grip').id for f in ('thumb','index')]].copy()
        n=points[0]-points[1];n/=np.linalg.norm(n)
        best=None
        for extra in (.020,.014,.010,.007):
            targets=points+np.array([1,-1])[:,None]*n*(extra/2)
            q,error=self.c.fit_points(s,targets,self.d.qpos.copy(),arm=False,max_nfev=150)
            if error<.002:best=q[self.c.handq[s]];break
        if best is None:raise PlanningFailure(f'{s} fingers cannot open with native coupling')
        self.closed[s]=False
        self.finger_move(s,best,1.2)
        self.expect('state preserved during release')
        p,R=self.wrist(s);center,_=self.cube_pose();direction=p-center;direction/=np.linalg.norm(direction)
        for distance in (.055,.04,.025,.015):
            try:
                path=self.plan(lambda t:{s:(p+direction*distance*t,R)},[s],free=True,escape=True)
                self.execute(path,[s],2.,free=True);return
            except PlanningFailure:continue
        raise PlanningFailure(f'no collision-free {s} retreat')

    def approach(self,s,face,spins):
        endpoints={}
        def endpoint_valid(spin,p,R):
            if spin in endpoints:return endpoints[spin]
            goal,e,er=self.c.arm_ik(s,p,R,self.d.qpos[self.c.armq[s]],attempts=16)
            if e>.0025 or er>.025:endpoints[spin]=False;return False
            base=self.d.qpos.copy();base[self.c.armq[s]]=goal
            base[self.c.handq[s]]=self.closed_hand[s];self.c.couple(base)
            try:self.plan(lambda t:{s:(p,R)},[s],base=base,samples=2)
            except PlanningFailure:endpoints[spin]=False;return False
            endpoints[spin]=True;return True
        def finish_path(p,R,far,path):
            base=self.d.qpos.copy();base[self.c.armq[s]]=path[-1]
            endpath=self.plan(lambda t:{s:(far+(p-far)*t,R)},[s],base=base)
            # Closing is checked with the opposite hand still in its current
            # support posture, before any free-arm motion is executed.
            base[self.c.armq[s]]=endpath[-1]
            base[self.c.handq[s]]=self.closed_hand[s];self.c.couple(base)
            self.plan(lambda t:{s:(p,R)},[s],base=base,samples=2)
            return endpath
        selected=None
        for spin in spins:
            p,R=self.grasp_goal(s,face,spin);center,_=self.cube_pose();direction=p-center;direction/=np.linalg.norm(direction)
            if not endpoint_valid(spin,p,R):continue
            for clearance in (.055,.04,.025):
                far=p+direction*clearance
                try:
                    start_p,start_R=self.wrist(s);rv=Rotation.from_matrix(R@start_R.T).as_rotvec()
                    path=self.plan(lambda t:{s:(start_p+(far-start_p)*t,Rotation.from_rotvec(rv*t).as_matrix()@start_R)},[s],free=True)
                    finish_path(p,R,far,path)
                    selected=(spin,p,R,far,path);break
                except PlanningFailure:continue
            if selected:break
        if selected is None:
            # Cartesian orientation interpolation may exhaust wrist range
            # even though a free arm can reach the pose on another branch.
            for spin in spins:
                p,R=self.grasp_goal(s,face,spin);center,_=self.cube_pose();direction=p-center;direction/=np.linalg.norm(direction)
                if not endpoint_valid(spin,p,R):continue
                for clearance in (.055,.04,.025):
                    far=p+direction*clearance
                    goal,e,er=self.c.arm_ik(s,far,R,self.d.qpos[self.c.armq[s]],attempts=16)
                    if e>.0025 or er>.025:continue
                    try:path,_=self.joint_path(s,goal,carried=False)
                    except PlanningFailure:continue
                    try:finish_path(p,R,far,path)
                    except PlanningFailure:continue
                    selected=(spin,p,R,far,path);break
                if selected:break
        if selected is None:raise PlanningFailure(f'no native {s} approach pose for {face}')
        spin,p,R,far,path=selected;self.stage(f'approach {s} {face} grasp {spin:g}')
        self.execute(path,[s],3.,free=True)
        p,R=self.grasp_goal(s,face,spin)
        self.move_wrist(s,p,R,2.,free=False)
        self.finger_move(s,self.closed_hand[s],1.2)
        self.closed[s]=True;self.strength[s]=self.force
        self.weight={'l':.46,'r':.46};self.hold(.7)
        self.expect('regrasp')
        return spin

    def regrip_left(self,face):
        self.release('l');self.approach('l',face,(-90.,90.,0.,180.))

    def right_ready(self,face,clockwise):
        desired=180. if clockwise else 90.
        if self.right_face==face and abs(self.right_spin-desired)<.1 and self.closed['r']:return
        if self.closed['r']:self.release('r')
        spin=self.approach('r',face,(desired,))
        self.right_face=face;self.right_spin=spin

    def workspace_reachable(self,center):
        """Reserve both the next operator arc and the new support pose."""
        for side,spins in (('r',np.linspace(180.,90.,9)),('l',[-90.])):
            Q,C,height=self.grasps[side];seed=self.d.qpos[self.c.armq[side]].copy()
            for i,spin in enumerate(spins):
                R=Rotation.from_euler('z',spin,degrees=True).as_matrix()@Q.T
                p=center-R@C+np.array([0.,0.,height])
                seed,e,er=self.c.arm_ik(side,p,R,seed,attempts=8 if i==0 else 1)
                if e>.0005 or er>.005:return False
        return True

    def check_carry_orientation(self,face,desired,error):
        if error>.12:
            raise RuntimeError(f'whole-cube orientation slipped by {np.degrees(error):.2f} degrees')

    def orient(self,face,allow_park=True):
        self.stage(f'orient whole cube for {face}')
        center,root=self.cube_pose();moving=[s for s in ('l','r') if self.closed[s]]
        wrists={s:self.wrist(s) for s in moving}
        choices=[];reachable={}
        for C in face_frames(face):
            desired=self.station@C.T
            G=desired@root.T;rv=Rotation.from_matrix(G).as_rotvec()
            for delta in (np.zeros(3),np.array([.025,0,0]),np.array([-.025,0,0]),np.array([0,0,-.025]),np.array([0,0,.025])):
                key=tuple(delta)
                if key not in reachable:reachable[key]=self.workspace_reachable(center+delta)
                if not reachable[key]:continue
                def object_goal(t,rv=rv,delta=delta):return center+delta*t,Rotation.from_rotvec(rv*t).as_matrix()@root
                def goals(t,rv=rv,delta=delta):
                    R=Rotation.from_rotvec(rv*t).as_matrix();p=center+delta*t
                    return {s:(p+R@(wrists[s][0]-center),R@wrists[s][1]) for s in moving}
                try:
                    path=self.plan(goals,moving,object_goal=object_goal,samples=49)
                    score=np.linalg.norm(rv)+float(np.max(np.abs(np.diff(path,axis=0))))*10+np.linalg.norm(delta)*5
                    choices.append((score,path,desired,center+delta))
                except PlanningFailure:continue
        if not choices and len(moving)==1:
            return self.orient_joint_space(face,moving[0],allow_park=allow_park)
        if not choices:raise PlanningFailure(f'no reachable whole-cube rotation for {face}')
        _,path,desired,goal_center=min(choices,key=lambda x:x[0])
        self.execute(path,moving,6.,center_goal=lambda t:center+(goal_center-center)*t)
        self.expect('whole-cube carry',seconds=2.)
        _,actual=self.cube_pose();error=np.linalg.norm(Rotation.from_matrix(desired@actual.T).as_rotvec())
        self.check_carry_orientation(face,desired,error)
        self.ctx.events.append(dict(t=float(self.d.time),kind='whole-cube orientation',face=face,error_deg=float(np.degrees(error))))
        self.top=face

    def joint_path(self,side,goal,carried=False,max_nodes=1600,base=None):
        """Collision checking may attach the cube on scratch data only.

        The returned joint trajectory is executed with real frictional grasps;
        no attachment, cube transform or constraint is added to dynamics.
        """
        base=self.d.qpos.copy() if base is None else base.copy();idx=self.c.armq[side];start=base[idx].copy();lo,hi=(self.c.arm_bounds(side) if hasattr(self.c,'arm_bounds') and (self.c.profile.get('wrist_roll_limit_degrees') or side in self.c.roll_sectors) else self.c.qbounds(idx))
        pw,Rw=self.wrist(side);pc,Rc=self.cube_pose();relative_p=Rw.T@(pc-pw);relative_R=Rw.T@Rc
        qa=self.m.joint('cube:cube:rot').qposadr[0];qt=[self.m.joint('cube:cube:t'+a).qposadr[0] for a in 'xyz']
        def state(arm,collision=True):
            free_clearance=-.0006+.0046*min(np.linalg.norm(arm-start)/.15,1.)
            q=base.copy();q[idx]=arm;self.k.qpos[:]=q;mujoco.mj_kinematics(self.m,self.k)
            w=self.m.body(side+'_wrist').id;R=self.k.xmat[w].reshape(3,3);p=self.k.xpos[w]
            center=pc
            if carried:
                center=p+R@relative_p;root=R@relative_R
                if center[2]<.9 or center[2]>1.9 or center[0]<.20 or center[0]>.85 or abs(center[1])>.5:return None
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

    def park_free_arm(self,side):
        if self.closed[side]:raise PlanningFailure('cannot park a loaded arm')
        sign=1 if side=='l' else -1
        goal=np.array([-.6,sign*.4,0.,1.1,0.,0.,0.])
        lo,hi=(self.c.arm_bounds(side) if side in getattr(self.c,'roll_sectors',{}) else self.c.qbounds(self.c.armq[side]));goal=np.clip(goal,lo+1e-5,hi-1e-5)
        path,_=self.joint_path(side,goal,carried=False)
        self.stage('park unloaded '+side+' arm clear of carry workspace')
        self.execute(path,[side],4.,free=True)
        self.expect('state preserved during arm parking')

    def orient_joint_space(self,face,side,allow_park=True):
        center,root=self.cube_pose();p0,R0=self.wrist(side);candidates=[];reachable={}
        for C in face_frames(face):
            desired=self.station@C.T;G=desired@root.T
            for delta in (np.zeros(3),np.array([.04,0,0]),np.array([0,0,-.04]),np.array([.08,0,-.04]),
                          np.array([-.05,0,-.08]),np.array([0,.08,-.08]),
                          np.array([.10,.10,-.12]),np.array([-.10,0,.05])):
                key=tuple(delta)
                if key not in reachable:reachable[key]=self.workspace_reachable(center+delta)
                if not reachable[key]:continue
                p=center+delta+G@(p0-center);R=G@R0
                q,e,er=self.c.arm_ik(side,p,R,self.d.qpos[self.c.armq[side]],attempts=16)
                if e>.0025 or er>.025:continue
                candidates.append((np.linalg.norm(q-self.d.qpos[self.c.armq[side]]),q,desired))
        for _,q,desired in sorted(candidates,key=lambda x:x[0]):
            try:path,center_goal=self.joint_path(side,q,carried=True)
            except PlanningFailure:continue
            self.stage('native joint-space whole-cube carry '+face)
            self.execute(path,[side],8.,center_goal=center_goal)
            self.expect('whole-cube single-hand carry',seconds=2.)
            _,actual=self.cube_pose();error=np.linalg.norm(Rotation.from_matrix(desired@actual.T).as_rotvec())
            self.check_carry_orientation(face,desired,error)
            self.top=face;return
        if allow_park and side=='l' and not self.closed['r']:
            self.park_free_arm('r')
            return self.orient(face,allow_park=False)
        raise PlanningFailure(f'no native joint-space carry for {face}')

    def stroke_path(self,face,clockwise,delta=None,base=None):
        center,_=self.cube_pose();A=self.frame(face);axis=A[:,2];p0,R0=self.wrist('r')
        delta=np.zeros(3) if delta is None else np.asarray(delta)
        angle=(-1 if clockwise else 1)*np.pi/2
        def goals(t):
            R=Rotation.from_rotvec(axis*angle*t).as_matrix()
            return {'r':(center+delta+R@(p0-center),R@R0)}
        return self.plan(goals,['r'],layer=(face,angle),samples=49,base=base,tolerance=(.0005,.005))

    def prepare_stroke(self,face,clockwise):
        try:return self.stroke_path(face,clockwise)
        except PlanningFailure:pass
        center,root=self.cube_pose();wrists={s:self.wrist(s) for s in ('l','r')}
        # A small, physical two-hand translation restores wrist margin after
        # frictional carries. Every candidate includes the complete layer arc.
        for delta in (np.array([0.,-.01,0.]),np.array([-.01,-.01,0.]),
                      np.array([0.,-.02,0.]),np.array([-.02,-.02,0.]),
                      np.array([0.,.01,0.]),np.array([0.,0.,-.015])):
            try:
                path=self.plan(lambda t:{s:(p+delta*t,R) for s,(p,R) in wrists.items()},
                               ['l','r'],object_goal=lambda t:(center+delta*t,root))
                candidate=self.d.qpos.copy()
                for j,s in enumerate(('l','r')):candidate[self.c.armq[s]]=path[-1,j*7:(j+1)*7]
                for ax,x in zip('xyz',delta):candidate[self.m.joint('cube:cube:t'+ax).qposadr]+=x
                self.stroke_path(face,clockwise,delta=delta,base=candidate)
            except PlanningFailure:continue
            self.stage('restore native wrist margin '+face)
            self.execute(path,['l','r'],2.,center_goal=lambda t:center+delta*t)
            self.expect('state preserved during wrist positioning')
            return self.stroke_path(face,clockwise)
        raise PlanningFailure('no collision-free native wrist sector for '+face)

    def quarter(self,face,clockwise):
        path=self.prepare_stroke(face,clockwise)
        self.stage('physical '+face+('' if clockwise else "'"))
        angle=(-1 if clockwise else 1)*np.pi/2
        self.execute(path,['r'],6.)
        token=face+('' if clockwise else "'");history=self.history+' '+token
        try:self.expect('layer '+token,history=history,seconds=2.)
        except RuntimeError:
            # Reduce the operating pinch through its motors to let the
            # existing passive detents settle; no cube state is corrected.
            old=self.strength['r'];self.strength['r']=.35
            try:self.expect('layer '+token,history=history,seconds=2.)
            finally:self.strength['r']=old
        self.history=history;self.right_spin+=np.degrees(angle)

    def solve(self,moves=10,start=0):
        solution=inverse(SCRAMBLE).split()
        self.pressure();self.hold(.3);self.expect('initial grasp')
        for token in solution[start:moves]:
            face=token[0]
            if face!=self.top:
                # The support grip is below the operating layer. Let the
                # released operating hand wait clear of the cube while the
                # support arm carries it into the next orientation.
                if self.closed['r']:self.release('r')
                self.orient(face)
                # Slightly angled temporary pinches can pass a support thumb
                # after a carry. The operator is reset to its verified sector
                # after the support hand has moved below the active layer.
                spin=self.approach('r',face,(180.,90.,0.,270.,275.,265.,185.,175.,95.,85.))
                self.right_face=face;self.right_spin=spin
                self.regrip_left(face)
            # Reuse the verified 180 -> 90 degree wrist sector. Three forward
            # quarter turns implement an inverse move without requiring the
            # wrist to rotate through the unavailable opposite sector.
            quarters=2 if token.endswith('2') else 3 if token.endswith("'") else 1
            clockwise=True
            for _ in range(quarters):
                self.right_ready(face,clockwise)
                self.quarter(face,clockwise)
            self.ctx.completed.append(token)
            self.ctx.events.append(dict(t=float(self.d.time),kind='completed move',move=token,completed=len(self.ctx.completed)))
        self.stage('solved hold' if moves==10 else 'verified prefix hold');self.hold(1.)
        self.expect('final state')
