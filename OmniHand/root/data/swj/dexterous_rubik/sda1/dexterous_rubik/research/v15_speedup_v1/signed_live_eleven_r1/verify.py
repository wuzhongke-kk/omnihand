"""Verify each selected policy on a regenerated live upstream skill exit."""
import json
from pathlib import Path
import sys
import types

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from stable_baselines3 import PPO

config = json.loads(Path(sys.argv[1]).read_text())
trainer = Path(config['train_source'])
sys.path.insert(0,str(trainer.parent))
module = types.ModuleType('signed_live_verification')
module.__file__ = str(trainer)
sys.modules[module.__name__] = module
env_module = module.__dict__
source = trainer.read_text().split('\nif audit_only:\n')[0]
source = source.replace("        ns['refresh'](self.m,self.d,raw['integration'])\n        self.c.command[:]=raw['command']\n        self.run.target[:]=self.d.qpos\n        self.run.target[self.c.actq]=self.c.command\n        self.base_target=self.run.target.copy()\n        mujoco.mj_forward(self.m,self.d)",
"""        live = bool((options or {}).get('live',False))
        if not live:
            ns['refresh'](self.m,self.d,raw['integration'])
            self.c.command[:]=raw['command']
            self.run.target[:]=self.d.qpos
            self.run.target[self.c.actq]=self.c.command
            mujoco.mj_forward(self.m,self.d)
        self.base_target=self.run.target.copy()""")
old = """        self.mission.history=self.meta['chest_history']
        self.mission.closed={'r':True,'l':True}
        self.mission.strength={'r':2.,'l':2.}
        self.mission.weight={'r':.46,'l':.46}"""
assert source.count(old)==1 and 'live = bool' in source
source = source.replace(old, '        if not live:\n' + '\n'.join('    '+line for line in old.splitlines()))
source = source.replace("        self.mission.right_spin=float('nan')","        if not live:self.mission.right_spin=float('nan')")
exec(compile(source,str(trainer),'exec'),env_module)
from a3_rubik.cube import facelets, move_rotation

env = env_module['test']
case = env_module['case']
key = env_module['key']
native = env_module['ns']
run, mission = env.run, env.mission
source_skill = config['upstream'][key]
references = env_module['references']
stop = env_module['stopped']
model = PPO.load(case['verification_checkpoint'],device='cpu')
fast = env_module['fixed_fast_01']
errors = (native['ExperimentStop'], native['PlanningFailure'], RuntimeError, ValueError)


def cubies():
    root = env.d.xmat[run.cube.root].reshape(3,3)
    return [{'c':c, 'R':np.rint(root.T @ env.d.xmat[b].reshape(3,3))}
            for b,c in run.cube.items]


def apply_turn(items, token):
    if token:
        n,rot = move_rotation(token)
        return [{'c':i['c'], 'R':np.rint(rot@i['R']) if n@(i['R']@i['c'])>.5 else i['R']} for i in items]
    return items


def token_of(skill, face):
    return face + ("'" if skill.endswith('-') else '') if skill.startswith('05') else None


def execute_upstream(arm):
    skill,face = arm['skill'],arm['face']
    expected = native['stickers'](mission.history)
    if skill.startswith('05'):
        mission.station=mission.frame(face)
        if skill.endswith('+'):
            mission.right_ready(face,True)
            run.stable(expected,'dual')
            path=mission.prepare_stroke(face,True)
            old=mission.stroke_path
            mission.stroke_path=lambda *args,**kwargs:path
            try:run.turn(face,native['stickers'](mission.history+' '+face))
            finally:mission.stroke_path=old
        else:
            run.turn(face+"'",native['stickers'](mission.history+' '+face+"'"))
        return
    with fast(mission,config['fast01_parameters']):
        mission.closed['r']=False
        mission.strength['l']=4.
        mission.weight['l']=.92
        run.stable(expected,'left')
        center,mat=mission.cube_pose()
        initial=Rotation.from_matrix(mat)
        goal=references[face]
        with np.load(goal['snapshot'],allow_pickle=False) as closed:
            mission.closed_hand={s:closed['qpos64'][env.c.handq[s]].copy() for s in ('l','r')}
        target=Rotation.from_matrix(goal['cube_world_rotation'])
        target_center=np.asarray(goal['cube_center_m'])
        wrist,wrist_mat=mission.wrist('l')
        relative=initial.inv().apply(wrist-center)
        relative_rot=initial.inv()*Rotation.from_matrix(wrist_mat)
        arc=(target*initial.inv()).as_rotvec()
        def pose(t):
            return center+(target_center-center)*t,Rotation.from_rotvec(arc*t)*initial
        def wrists(t):
            p,r=pose(t)
            return {'l':(p+r.apply(relative),(r*relative_rot).as_matrix())}
        def cube(t):
            p,r=pose(t)
            return p,r.as_matrix()
        path=mission.plan(wrists,['l'],object_goal=cube,samples=41)
        mission.execute(path,['l'],seconds=5.)
        run.stable(expected,'left')
        mission.station=mission.frame(face)
        mission.right_face=face
        mission.right_spin=mission.approach('r',face,(180.,90.,0.,270.))
        mission.regrip_left(face)
        run.stable(expected)
        p,r=mission.cube_pose()
        if np.linalg.norm(p-target_center)>.003 or (target*Rotation.from_matrix(r).inv()).magnitude()>np.deg2rad(3):
            raise native['ExperimentStop']('upstream flip pose out of tolerance')


def run_arm(label, scramble=None):
    row=dict(arm=label,live_upstream=True,checkpoint=case['verification_checkpoint'],
             trained_decisions=case['verification_decisions'],passed=False)
    phase='upstream_initialization'
    mount,meta=native['load_snapshot'](Path(source_skill['source']))
    native['refresh'](env.m,env.d,mount['integration'])
    env.c.command[:]=mount['command']
    run.target[:]=env.d.qpos
    run.target[env.c.actq]=env.c.command
    mission.history=meta.get('chest_history',source_skill.get('history'))
    if scramble:
        env.d.time=0.
        run.cube.initialize(env.d,scramble)
        mission.history=scramble
    mujoco.mj_forward(env.m,env.d)
    run.steps=0
    run.events.clear()
    run.stages.clear()
    run.ports.clear()
    run.qtrace=[env.d.qpos.copy()]
    run.trace_steps=[0]
    run.peak_speed=run.peak_penetration=0.
    run.active_stage='upstream'
    run.active_native=None
    run.first_command_start=-1
    mission.closed={'l':True,'r':True}
    mission.strength={'l':2.,'r':2.}
    mission.weight={'l':.46,'r':.46}
    mission.right_face='R'
    mission.right_spin=90.
    mission.closed_hand={s:run.target[env.c.handq[s]].copy() for s in ('l','r')}
    start_time=env.d.time
    start=run.cube.decode(env.d)[0]
    row.update(initial_history=mission.history,initial_facelets=start,
               checkpoint_kind=case['verification_kind'])
    bridge_started=None
    try:
        assert start==native['stickers'](mission.history)
        expect_upstream=facelets(apply_turn(cubies(),token_of(source_skill['skill'],source_skill['face'])))[0]
        phase='upstream_execute'
        execute_upstream(source_skill)
        upstream_state=run.cube.decode(env.d)[0]
        row.update(upstream_steps=run.steps,upstream_relative_pass=upstream_state==expect_upstream,
                   upstream_facelets=upstream_state,upstream_expected=expect_upstream,upstream_peak_speed=run.peak_speed)
        if upstream_state!=expect_upstream:raise RuntimeError('upstream relative move failed')
        phase='live_handoff'
        bridge_reference=env.d.qpos.copy()
        before=env.d.time
        bridge_started=before
        expect_next=facelets(apply_turn(cubies(),token_of(case['next_skill'],case['face'])))[0]
        obs,_=env.reset(options={'nominal':True,'live':True})
        assert env.d.time>=before
        if env.control_start==0:
            assert env.d.time==before and np.array_equal(env.d.qpos,bridge_reference)
        row['live_handoff_time_s']=before
        row['next_expected']=expect_next
        phase='bridge_and_next_skill'
        done=False
        info={}
        while not done and not stop():
            obs,_,done,_,info=env.step(model.predict(obs,deterministic=True)[0])
        state,align=run.cube.decode(env.d)
        row.update(bridge_pass=info.get('bridge_pass'),tail_physics=info.get('tail_physics',0),
                   native_full_skill=info.get('full_skill_pass'), next_facelets=state, next_angle_deg=align,
                   relative_pass=state==expect_next, safety_violation=info.get('unsafe'), reason=info.get('reason'),
                   tail_error=info.get('tail_error'),plan_error=info.get('plan_error'),
                   completed=done,passed=bool(done and info.get('full_skill_pass') and state==expect_next and not info.get('unsafe')))
    except errors+(AssertionError,) as exc:
        row.update(reason=str(exc),failed_at=phase)
    row.update(steps_total=round((env.d.time-start_time)/.001),
               bridge_plus_skill_steps=None if bridge_started is None else round((env.d.time-bridge_started)/.001),
               stopped=stop(),native_speed_ratio=run.peak_speed,
               peak_penetration_mm=run.peak_penetration*1000.)
    return row

results=[]
for label,scramble in [('original',None),('changed_scramble',config['changed_scramble'])]:
    if stop():break
    results.append(run_arm(label,scramble))
    env_module['write']('status.json',dict(state='running',rows=results))
env_module['write']('status.json',dict(state='stopped' if stop() else 'complete',rows=results))
