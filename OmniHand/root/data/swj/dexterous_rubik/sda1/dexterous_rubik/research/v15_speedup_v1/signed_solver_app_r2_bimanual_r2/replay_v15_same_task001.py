
"""Replay the compiled same-task v15 reference from its exact common start."""

import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from a3_rubik import chest as chest_module
from a3_rubik.control import Controller
from a3_rubik.cube import CubeState
from a3_rubik.passive import install_detents


def read(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def replay(config):
    run=Path(config['output'])
    compiled=run/'v15_compiled'
    verification=read(compiled/'compile_verification.json')
    recording=run/'physical_recording'
    result=run/'v15_compiled_replay'
    result.mkdir()
    model=mujoco.MjModel.from_binary_path(str(recording/'model.mjb'))
    data=mujoco.MjData(model)
    controller=Controller(model,data)
    install_detents(model,controller.cfg['passive_detent'],
                   guide_stiffness=controller.cfg['passive_axis_guide'])
    cube=CubeState(model)
    with np.load(recording/'shared_initial.npz',allow_pickle=False) as start:
        mujoco.mj_setState(model,data,start['integration'],mujoco.mjtState.mjSTATE_INTEGRATION)
        controller.command[:]=start['command']
        mujoco.mj_forward(model,data)
        assert np.array_equal(data.qpos,start['qpos']) and np.array_equal(data.qvel,start['qvel'])
    assert data.time==0 and model.opt.timestep==.001
    initial=cube.decode(data)[0]
    assert initial==read(run/'status.json')['initial']
    chest_module.SCRAMBLE=config['scramble']
    program=chest_module.ChestMotion(compiled/'signed_v15_reference.npz',model,data,cube,
                                     len(config['comparison_turns']))
    assert program.steps==verification['steps']
    names=list(controller.limits)
    joints=[model.joint(name) for name in names]
    qid=[j.qposadr[0] for j in joints]
    vid=[j.dofadr[0] for j in joints]
    max_velocity=np.array([controller.limits[n]['velocity'] for n in names])
    lower=np.array([controller.limits[n]['lower'] for n in names])
    upper=np.array([controller.limits[n]['upper'] for n in names])
    shoulder=np.mean([data.xanchor[model.joint(f'{s}_shoulder_pitch_joint').id] for s in ('left','right')],axis=0)
    cube_geom=np.array([(model.body(int(b)).name or '').startswith('cube:') for b in model.geom_bodyid])
    robot_geom=(model.geom_bodyid!=0)&~cube_geom
    events=[]
    completed=[]
    times=[0]
    poses=[data.qpos.copy()]
    peak_speed=0.
    peak_penetration=0.
    failure=None
    step=0
    try:
        for index in range(program.steps):
            if (run/'stop_replay_requested.json').exists():
                raise RuntimeError('stop_requested')
            program.step(index)
            step=index+1
            if step%20==0:
                mujoco.mj_forward(model,data)
            else:
                mujoco.mj_kinematics(model,data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or any(w.number for w in data.warning):
                raise RuntimeError('native numerical/resource guard')
            speed=float(np.max(np.abs(data.qvel[vid])/max_velocity))
            peak_speed=max(peak_speed,speed)
            position=data.qpos[qid]
            if speed>1. or np.any(position<lower-.01) or np.any(position>upper+.01):
                raise RuntimeError('native_joint_limit')
            xyz=data.xpos[cube.root]-shoulder
            if not (.18<=xyz[0]<=.46 and abs(xyz[1])<=.12 and -.205<=xyz[2]<=-.045):
                raise RuntimeError('workspace')
            pairs=data.contact.geom
            penetration=-float(data.contact.dist[robot_geom[pairs].all(axis=1)].min(initial=0.))
            peak_penetration=max(peak_penetration,penetration)
            if penetration>.002:
                raise RuntimeError('robot_penetration')
            if step%40==0:
                times.append(step)
                poses.append(data.qpos.copy())
            count=len(completed)
            program.observe(step,events,completed)
            if len(completed)!=count:
                print('replay move',completed[-1],step,flush=True)
                atomic_json(result/'logical_progress.json',dict(completed=completed,steps=step))
        final,angle=cube.decode(data)
        if completed!=config['comparison_turns'] or final!=config['solved_facelets'] or angle>3:
            raise RuntimeError('final move sequence or strict 54-facelet gate failed')
    except Exception as exc:
        failure={'type':type(exc).__name__,'error':str(exc),'move_index':min(len(completed)+1,len(config['comparison_turns']))}
    finally:
        if step>times[-1]:
            times.append(step)
            poses.append(data.qpos.copy())
        final,angle=cube.decode(data)
        np.savez_compressed(result/'trace.npz',steps=times,qpos=np.asarray(poses))
        atomic_json(result/'events.json',events)
        atomic_json(result/'status.json',dict(state='complete' if failure is None else 'stopped' if failure['error']=='stop_requested' else 'failed',
             failure=failure,solved=failure is None,completed=len(completed),logical_moves=completed,initial=initial,
             final_facelets=final,final_alignment_deg=angle,total_physics=step,peak_speed_ratio=peak_speed,
             peak_robot_penetration_mm=peak_penetration*1000,reference=str(compiled/'signed_v15_reference.npz')))
    if failure:
        return 2
    return 0


if __name__=='__main__':
    raise SystemExit(replay(read(Path(sys.argv[1]))))

