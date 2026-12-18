import numpy as np
from a3_rubik.mission import PlanningFailure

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
    if s=='l':
        trial=.65*np.array([0.,0.,1.])+.35*direction
        trial/=np.linalg.norm(trial)
        try:
            path=self.plan(lambda t:{s:(p+trial*.018*t,R)},[s],free=True,escape=True)
        except PlanningFailure:
            pass
        else:
            self.stage('left retreat up and out 18 mm')
            self.execute(path,[s],2.,free=True)
            return
    raise PlanningFailure(f'no collision-free {s} retreat')

