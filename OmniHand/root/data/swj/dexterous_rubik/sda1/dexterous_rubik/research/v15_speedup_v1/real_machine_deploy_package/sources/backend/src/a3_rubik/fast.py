"""Timed simulation-only solve, reusing native contact mechanics and guards."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .mission import SolveMission,PlanningFailure,smooth,face_frames
from .cube import SCRAMBLE,inverse
from .model import ROOT

class FastMission(SolveMission):
    def __init__(self,ctx,initial,force=2.):
        super().__init__(ctx,initial,force)
        self.profile=ctx.control.profile
        self.station=ctx.control.station
        if self.profile.get('grasps'):
            saved=json.loads((ROOT/self.profile['grasps']).read_text());M=np.diag([1.,-1.,1.])
            for s,g in saved.items():
                Q=np.array(g['geometry']['cube_rotation_in_wrist']);C=np.array(g['geometry']['cube_center_in_wrist'])
                if s=='l':Q=M@Q@M;C=M@C
                self.grasps[s]=(Q,C,g['height'])
        self.phase=self.profile.get('operator_phase',180.)
        self.right_spin=self.phase
        self.workspace_seed={s:initial["qpos"][self.c.armq[s]].copy() for s in ("l","r")} 

    def advance(self,n=5):
        self.pressure();self.ctx.advance(n)
        if round(self.d.time/self.m.opt.timestep)*self.m.opt.timestep>self.profile.get('duration_limit',180.)+1e-9:raise RuntimeError('simulation duration exceeded requested limit')

    def hold(self,seconds):
        # Holds are settling intervals, not a replay time scale: real dt is retained.
        duration=min(.15,max(.025,seconds*.12))
        for _ in range(max(1,round(duration/(5*self.m.opt.timestep)))):self.advance()

    def execute(self,path,moving,seconds=1.,center_goal=None,free=False):
        ids=np.concatenate([self.c.armq[s] for s in moving]);diff=np.max(np.abs(np.diff(path,axis=0)),axis=1)
        arc=np.r_[0.,np.cumsum(diff)];length=arc[-1]
        keep=np.r_[True,np.diff(arc)>1e-9];path=path[keep];arc=arc[keep]
        if length<1e-8:self.hold(.2);return
        u=arc/length
        speed=self.profile.get('arm_path_speed',1.15)
        if center_goal is not None:
            speed=self.profile.get('carry_path_speed',speed)
        near=getattr(self,'_contact_motion',False)
        if near:speed=.4
        accel=self.profile.get('arm_acceleration',5.)
        duration=max(.6 if near else .22,1.90*length/speed,np.sqrt(5.8*float(np.max(np.abs(path[-1]-path[0])))/accel))
        blocks=max(1,round(duration/.005));self.ctx.events.append(dict(t=float(self.d.time),kind='motor trajectory',hands=moving,duration=blocks*.005,nodes=len(path)))
        for i in range(blocks):
            t=smooth((i+1)/blocks);self.target[ids]=[np.interp(t,u,path[:,j]) for j in range(path.shape[1])]
            if center_goal is not None:self.ctx.workspace_center(center_goal(t))
            self.advance()
        self.hold(.4)

    def finger_move(self,s,qgoal,seconds=.3):
        ids=self.c.handq[s];start=self.target[ids].copy();v=self.profile.get('finger_path_speed',1.4)
        duration=max(.35,1.9*float(np.max(np.abs(qgoal-start)))/v);blocks=max(1,round(duration/.005))
        for i in range(blocks):self.target[ids]=start+(qgoal-start)*smooth((i+1)/blocks);self.advance()
        self.hold(.2)

    def regrip_left(self,face):
        settings=getattr(self,'support_recovery',None)
        if not settings:return super().regrip_left(face)
        self.release('l')
        try:
            self.approach('l',face,(-90.,90.,0.,180.))
            return
        except PlanningFailure:
            if self.closed['l']:raise
        center,root=self.cube_pose()
        logical_frame=root.T@self.frame(face)
        yaw=self.next_phase-self.right_spin
        working=self.c.station@Rotation.from_euler('z',yaw,degrees=True).as_matrix()
        self.stage('bring operating pinch into central workspace '+face)
        self.joint_carry_fallback=True
        current=self.frame(face)
        fraction=settings.get('fraction',1.)
        working=Rotation.from_rotvec(fraction*Rotation.from_matrix(working@current.T).as_rotvec()).as_matrix()@current
        self.carry_to('r',working@logical_frame.T,center+fraction*(np.asarray(settings['center'])-center))
        self.station=working
        self.approach('l',face,(-90.,-85.,-95.,90.,0.,180.))

    def right_ready(self,face,clockwise):
        desired=self.phase if clockwise else self.phase-90.
        if self.right_face==face and abs(self.right_spin-desired)<.1 and self.closed['r']:return
        if self.closed['r'] and self.right_face==face and getattr(self,'support_recovery',None):
            try:self.stroke_path(face,clockwise)
            except PlanningFailure:pass
            else:return
        if self.closed['r'] and self.right_face==face and getattr(self,'inclined_spin',False):
            self.inclined_spin=False
            if abs(self.right_spin-desired)<=10.01:
                try:self.stroke_path(face,clockwise)
                except PlanningFailure:pass
                else:return
        if self.closed['r']:self.release('r')
        self.right_spin=self.approach('r',face,(desired,));self.right_face=face

    def release(self,s):
        try:return super().release(s)
        except PlanningFailure:
            if self.closed[s]:raise
        p,R=self.wrist(s);pc,_=self.cube_pose();n=(p-pc)/np.linalg.norm(p-pc);choices=[]
        for axis in np.eye(3):
            for degrees in (-12.,12.,-25.,25.):
                rot=Rotation.from_rotvec(axis*np.radians(degrees)).as_matrix()@R
                for distance in (.025,.04):
                    goal,e,er=self.c.arm_ik(s,p+n*distance,rot,self.d.qpos[self.c.armq[s]],attempts=8)
                    if e>.0025 or er>.025:continue
                    try:path,_=self.joint_path(s,goal,carried=False,max_nodes=350)
                    except PlanningFailure:continue
                    choices.append((np.sum(np.max(np.abs(np.diff(path,axis=0)),axis=1)),path))
            if choices:break
        if choices:
            self.execute(min(choices,key=lambda x:x[0])[1],[s],free=True);return
        self.park_free_arm(s)

    def approach(self,s,face,spins):
        if s=='l':
            if tuple(spins)==(-90.,90.,0.,180.):
                spins=getattr(self,'support_spins',None) or spins
            return super().approach(s,face,spins)
        choices=[]
        for spin in spins:
            p,R=self.grasp_goal(s,face,spin);pc,_=self.cube_pose();direction=(p-pc)/np.linalg.norm(p-pc)
            q,e,er=self.c.arm_ik(s,p,R,self.d.qpos[self.c.armq[s]],attempts=16)
            if e>.0025 or er>.025:continue
            closed=self.d.qpos.copy();closed[self.c.armq[s]]=q;closed[self.c.handq[s]]=self.closed_hand[s];self.c.couple(closed)
            try:self.plan(lambda t:{s:(p,R)},[s],base=closed,samples=2)
            except PlanningFailure:continue
            k=self.c.fk(closed);sites=[self.m.site(s+'_'+f+'_grip').id for f in ('thumb','index')];points=k.site_xpos[sites].copy();normal=points[0]-points[1];normal/=np.linalg.norm(normal)
            for extra in (.008,.012,.005):
                opened,error=self.c.fit_points(s,points+np.array([1.,-1.])[:,None]*normal*(extra/2),closed,arm=False,max_nfev=100)
                if error>.0015:continue
                openhand=opened[self.c.handq[s]].copy();start=self.d.qpos.copy();start[self.c.handq[s]]=openhand;self.c.couple(start)
                options=[(dist,np.array([0.,0.,angle])) for angle in (0.,15.,-15.,30.,-30.) for dist in (.035,.055,.025)]
                for distance,angles in options:
                    G=Rotation.from_euler('xyz',angles,degrees=True).as_matrix();far=pc+G@(p-pc)+direction*distance;farR=G@R
                    goal,e,er=self.c.arm_ik(s,far,farR,start[self.c.armq[s]],attempts=12)
                    if e>.0025 or er>.025:continue
                    farbase=start.copy();farbase[self.c.armq[s]]=goal
                    try:
                        rv=Rotation.from_matrix(R@farR.T).as_rotvec()
                        lower=self.plan(lambda t:{s:(far+(p-far)*t,Rotation.from_rotvec(rv*t).as_matrix()@farR)},[s],base=farbase)
                        path,_=self.joint_path(s,goal,carried=False,max_nodes=700,base=start)
                    except PlanningFailure:continue
                    cost=np.sum(np.max(np.abs(np.diff(path,axis=0)),axis=1))
                    choices.append((cost,spin,p,R,path,openhand,lower));break
                if choices:break
            if choices:break
        if not choices:raise PlanningFailure('no target-specific open '+s+' approach for '+face)
        _,spin,p,R,path,openhand,lower=choices[0];self.stage(f'approach {s} {face} grasp {spin:g} with target opening')
        self.finger_move(s,openhand);self.execute(path,[s],free=True)
        p,R=self.grasp_goal(s,face,spin);self._contact_motion=True
        try:self.move_wrist(s,p,R,.4)
        finally:self._contact_motion=False
        opening=self.target[self.c.handq[s]].copy();closing=self.closed_hand[s]
        for i in range(140):self.target[self.c.handq[s]]=opening+(closing-opening)*smooth((i+1)/140);self.advance()
        self.closed[s]=True;self.strength[s]=0.
        for i in range(30):self.strength[s]=self.force*(i+1)/30;self.advance()
        self.weight={'l':.46,'r':.46};self.hold(.7)
        try:self.expect('regrasp',seconds=.4)
        except RuntimeError:
            old=self.strength[s];self.strength[s]=0.
            try:self.expect('passive settle after regrasp',seconds=1.0)
            finally:self.strength[s]=old
        return spin

    def check_carry_orientation(self,face,desired,error):
        if error>.12 and self.profile.get('anatomical_ik'):
            self.stage('correct carried face '+face)
            self.carry_to([s for s in ('l','r') if self.closed[s]],desired)
        else:
            super().check_carry_orientation(face,desired,error)

    def orient(self,face,allow_park=True):
        self._support_regripped=False
        try:
            result=super().orient(face,allow_park=allow_park)
        except PlanningFailure:
            if not self.profile.get('alternate_carry',False) or not self.closed['l'] or self.closed['r']:raise
        else:
            if self.profile.get('refine_carry',False):self.refine_orientation(face)
            return result
        self.stage('handover for reachable whole-cube carry '+face)
        spin=self.approach('r',self.top,(self.phase-90,self.phase,self.phase+90,0.,90.,180.,270.))
        self.right_face=self.top;self.right_spin=spin
        self.release('l')
        super().orient(face,allow_park=False)
        self.approach('l',face,(-90.,90.,0.,180.))
        self._support_regripped=True

    def refine_orientation(self,face):
        # Ground-truth object feedback is used only to command robot motors.
        # The cube trajectory in plan() remains a scratch collision reference.
        for _ in range(2):
            for _ in range(40):self.advance()
            center,root=self.cube_pose()
            desired=min((self.station@C.T for C in face_frames(face)),key=lambda R:np.linalg.norm(Rotation.from_matrix(R@root.T).as_rotvec()))
            rv=Rotation.from_matrix(desired@root.T).as_rotvec()
            if np.linalg.norm(rv)<np.radians(.75):break
            wrists={s:self.wrist(s) for s in ('l','r') if self.closed[s]}
            def goals(t):
                G=Rotation.from_rotvec(rv*t).as_matrix()
                return {s:(center+G@(p-center),G@R) for s,(p,R) in wrists.items()}
            try:path=self.plan(goals,list(wrists),object_goal=lambda t:(center,Rotation.from_rotvec(rv*t).as_matrix()@root))
            except PlanningFailure:break
            self.stage('refine whole-cube orientation '+face)
            self.execute(path,list(wrists),center_goal=lambda t:center)
            self.expect('feedback-corrected whole-cube carry')
        _,actual=self.cube_pose()
        self.ctx.events.append(dict(t=float(self.d.time),kind='carry orientation feedback',face=face,error_deg=float(np.degrees(np.linalg.norm(Rotation.from_matrix(desired@actual.T).as_rotvec())))))

    def workspace_reachable(self,center):
        for side,spins in [('r',np.linspace(self.phase,self.phase-90,7)),('l',[-90.])]:
            Q,C,h=self.grasps[side];seed=(self.workspace_seed[side] if self.profile.get('alternate_carry',False) else self.d.qpos[self.c.armq[side]]).copy()
            for i,spin in enumerate(spins):
                R=self.station@Rotation.from_euler('z',spin,degrees=True).as_matrix()@Q.T;p=center-R@C+self.station[:,2]*h
                seed,e,er=self.c.arm_ik(side,p,R,seed,attempts=8 if i==0 else 1)
                if e>.0005 or er>.005:return False
        return True

    def body_quarter(self,face,clockwise):
        center,root=self.cube_pose();axis=self.frame(face)[:,2]
        angle=(-1 if clockwise else 1)*np.pi/2
        p,R=self.wrist('l')
        def rotation(t):return Rotation.from_rotvec(-axis*angle*t).as_matrix()
        path=self.plan(lambda t:{'l':(center+rotation(t)@(p-center),rotation(t)@R)},['l'],
            object_goal=lambda t:(center,rotation(t)@root),layer=(face,angle),samples=49,tolerance=(.0005,.005))
        self.stage('physical '+face+('' if clockwise else "'")+' by support arm')
        self.execute(path,['l'],center_goal=lambda t:center)
        token=face+('' if clockwise else "'");history=self.history+' '+token
        try:self.expect('layer '+token,history=history,seconds=2.)
        except RuntimeError:
            old=self.strength['r'];self.strength['r']=.35
            try:self.expect('layer '+token,history=history,seconds=2.)
            finally:self.strength['r']=old
        self.history=history
        self.ctx.events.append(dict(t=float(self.d.time),kind='support driven quarter',move=token))

    def carry_to(self,sides,desired,goal_center=None,waypoint=False):
        for attempt in range(3):
            center,root=self.cube_pose()
            delta=np.zeros(3) if goal_center is None else goal_center-center
            wrists={side:self.wrist(side) for side in sides}
            rv=Rotation.from_matrix(desired@root.T).as_rotvec()
            if np.linalg.norm(rv)<np.radians(1.5) and np.linalg.norm(delta)<.002:
                return
            def pose(t):
                return Rotation.from_rotvec(t*rv).as_matrix()
            def goals(t):
                G=pose(t)
                return {side:(center+delta*t+G@(p-center),G@R) for side,(p,R) in wrists.items()}
            center_path=lambda t:center+delta*t
            try:
                path=self.plan(goals,list(sides),object_goal=lambda t:(center_path(t),pose(t)@root),samples=49)
            except PlanningFailure:
                if len(sides)!=1 or not getattr(self,'joint_carry_fallback',False):
                    raise
                side=sides[0]
                p,R=goals(1.)[side]
                seed=self.d.qpos[self.c.armq[side]]
                end,e,er=self.c.arm_ik(side,p,R,seed,attempts=12)
                if e>.001 or er>.01:raise
                path,center_path=self.joint_path(side,end,carried=True)
            self.execute(path,list(sides),center_goal=center_path)
            self.expect('inclined handover carry')
            self.hold(.7)
            if waypoint and Rotation.from_matrix(desired@self.cube_pose()[1].T).magnitude()<np.radians(10):
                return
        _,actual=self.cube_pose()
        error=Rotation.from_matrix(desired@actual.T).magnitude()
        if error>.12:
            raise RuntimeError(f'inclined handover orientation error {np.degrees(error):.2f} deg')

    def inclined_handover(self,face,clockwise,settings):
        # Exchange support before the first wrist reaches its extreme roll.
        self.release('r')
        center,root=self.cube_pose()
        frame=face_frames(face)[settings['frame']]
        final=self.station@frame.T
        rv=Rotation.from_matrix(final@root.T).as_rotvec()
        inclined=Rotation.from_rotvec(settings['fraction']*rv).as_matrix()@root
        self.stage('tilt cube for early handover '+face)
        goal_center=center+np.array(settings['offset']) if 'offset' in settings else None
        self.carry_to('l',inclined,goal_center,waypoint=settings.get('flexible',False))
        grasp_spin=self.phase if clockwise else self.phase-90
        # Express the desired operating grasp in the frame chosen by grasp_goal.
        _,actual=self.cube_pose()
        relative=self.frame(face).T@actual@frame
        offset=round(np.degrees(np.arctan2(relative[1,0],relative[0,0]))/90)*90
        options=[grasp_spin+offset+v for v in settings.get('pinch_offsets',[0.])]
        grasp_spin=self.approach('r',face,options)-offset
        self.release('l')
        if settings.get('paired_finish'):
            self.approach('l',face,(-90.+offset,))
            self.stage('finish two-hand carry '+face)
            self.carry_to('lr',final)
        else:
            self.stage('finish carry with operating hand '+face)
            try:self.carry_to('r',final)
            except PlanningFailure:
                self.park_free_arm('l')
                self.carry_to('r',final)
        self.top=face
        self.refine_orientation(face)
        if not self.closed['l']:
            self.approach('l',face,(-90.,90.,0.,180.))
        self.inclined_spin=True
        self.right_spin=grasp_spin
        self.right_face=face

    def reset_with_cube(self,face,clockwise):
        """Reset the operating wrist between half-turn strokes while it holds the cube."""
        center,root=self.cube_pose()
        angle=90. if clockwise else -90.
        goal=Rotation.from_rotvec(np.radians(angle)*self.frame(face)[:,2]).as_matrix()@root
        self.release('l')
        self.stage('turn cube with wrist reset '+face)
        try:self.carry_to('r',goal)
        except PlanningFailure:
            self.park_free_arm('l')
            self.carry_to('r',goal)
        self.refine_orientation(face)
        self.approach('l',face,(-90.,90.,0.,180.))
        self.right_spin+=angle

    def select_working_plane(self, face, token, desired):
        settings = self.profile.get('working_planes', {}).get(self.top + token, {})
        self.station = self.c.station
        self.next_phase = desired
        self.support_recovery = settings.get('support_recovery')
        self.support_spins = settings.get('support_spins')
        self.c.roll_sectors = settings.get('roll_sectors', {})
        self.joint_carry_fallback = settings.get('joint_carry', False)
        if 'rotvec_deg' in settings:
            self.station = Rotation.from_rotvec(np.radians(settings['rotvec_deg'])).as_matrix()
        elif settings:
            # Meet the incoming face partway and retain its normal for the stroke.
            _, root = self.cube_pose()
            frame = min(face_frames(face), key=lambda f: Rotation.from_matrix(self.station @ f.T @ root.T).magnitude())
            delta = Rotation.from_matrix(self.station @ frame.T @ root.T).as_rotvec()
            self.station = Rotation.from_rotvec(settings['fraction'] * delta).as_matrix() @ root @ frame
            self.station = self.station @ Rotation.from_euler('z', settings.get('yaw_deg', 0.), degrees=True).as_matrix()
        return settings

    def present_face(self, face, settings):
        if 'rotvec_deg' not in settings:
            return self.orient(face)
        clearance = settings.get('clearance_m', 0.)
        if clearance:
            pos, rot = self.wrist('r')
            outward = pos - self.cube_pose()[0]
            for distance in (clearance, clearance / 2):
                try:
                    self.move_wrist('r', pos + distance * outward / np.linalg.norm(outward), rot, free=True)
                except PlanningFailure:
                    continue
                break
        self.stage('carry to selected working plane ' + face)
        desired = self.station @ face_frames(face)[settings['frame']].T
        self.carry_to('l', desired, np.array(settings['center']))
        self.top = face
        self._support_regripped = False

    def solve_move(self,token):
        source=self.profile.get('contact_transfers',{}).get(self.top+token)
        if source and self.force == 2. and abs(self.m.opt.timestep - .001) < 1e-12:
            from .contact_transfer import transfer
            return transfer(self,token,ROOT/source)
        face=token[0]
        clockwise=not token.endswith("'")
        desired=self.phase if clockwise else self.phase-90
        station = self.select_working_plane(face, token, desired)
        recenter=self.profile.get('center_before',{}).get(self.top+face)
        if recenter is not None:
            center,root=self.cube_pose()
            self.stage('bring cube back into central workspace')
            self.carry_to('lr',root,np.array(recenter))
        handover=self.profile.get('inclined_handovers',{}).get(self.top+face)
        if handover and token not in handover.get('moves',[token]):
            handover=None
        if handover:
            self.inclined_handover(face,clockwise,handover)
        elif [self.top,face] in self.profile.get('operator_carries',[]):
            self.release('l')
            self.orient(face)
            self.approach('l',face,(-90.,90.,0.,180.))
            # The operator still grips the preceding layer.
            self.right_ready(face,clockwise)
        elif face!=self.top:
            if self.closed['r']:self.release('r')
            self.present_face(face,station)
            if self.closed['r']:self.release('r')
            options=list(dict.fromkeys([desired,self.phase,self.phase-90,185.,175.,95.,85.,0.,90.,180.,270.,275.,265.]))
            self.right_spin=self.approach('r',face,options);self.right_face=face
            if not self._support_regripped:self.regrip_left(face)
        for stroke in range(2 if token.endswith('2') else 1):
            if stroke and handover and handover.get('reset_with_cube'):
                self.reset_with_cube(face,clockwise)
            if (self.profile.get('body_turns',False) and self.closed['r']
                and abs(self.right_spin-desired)>.1 and abs(self.right_spin/90-round(self.right_spin/90))<.001):
                try:self.body_quarter(face,clockwise);continue
                except PlanningFailure:pass
            self.right_ready(face,clockwise);self.quarter(face,clockwise)

    def solve(self,moves=10,start=0):
        self.pressure();self.hold(.3);self.expect('initial grasp')
        for token in inverse(SCRAMBLE).split()[start:moves]:
            self.solve_move(token)
            self.ctx.completed.append(token);self.ctx.events.append(dict(t=float(self.d.time),kind='completed move',move=token,completed=len(self.ctx.completed)))
        self.stage('solved hold');self.hold(1.);self.expect('final state')
