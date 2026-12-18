
"""Compile a verified same-task recording using the shipped v15 compiler."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import mujoco
import numpy as np

from a3_rubik.control import Controller


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def milestone_recipe(events, steps, donor_phases):
    marks={}
    for event in events:
        if 't' not in event:
            continue
        end=round(event['t']*1000)
        if not 0<end<=steps:
            continue
        label=event.get('kind','')
        if event.get('passed') is True and 'expected' in event:
            mark=marks.setdefault(end,{'step':end,'checks':[]})
            if label.startswith('layer ') and any(c.startswith('layer ') for c in mark['checks']):
                raise ValueError('Duplicate layer event at a tick')
            mark['checks'].append(label)
            if 'hand' in event:
                mark['hand']=event['hand']
        if label=='completed move':
            mark=marks.setdefault(end,{'step':end,'checks':[]})
            mark.update(completed=event['completed'],move=event['move'])
    last=marks.setdefault(steps,{'step':steps,'checks':[]})
    if 'final state' not in last['checks']:
        last['checks'].append('final state')

    donors={phase['event']:phase for phase in reversed(donor_phases)}
    layer=next(phase for phase in donor_phases if phase['event'].startswith('layer '))
    carry=donors['whole-cube carry']
    fallback=donors['initial grasp']
    phases=[]
    for end,mark in sorted(marks.items()):
        checks=mark['checks']
        label=next((c for c in checks if c.startswith('layer ')), checks[-1] if checks else 'final state')
        donor=donors.get(label)
        if donor is None:
            donor=layer if label.startswith('layer ') else carry if 'carry' in label else fallback
        phase=deepcopy(donor)
        phase.update(end=end,event=label,donor_event=donor['event'])
        if label.startswith('layer '):
            phase['feedback']['axis_face']=label.split()[1][0]
        phases.append(phase)
    return sorted(marks.values(),key=lambda m:m['step']), phases


def load_compiler(path):
    spec=importlib.util.spec_from_file_location('shipped_v15_compile_motion',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    config_path=Path(sys.argv[1])
    cfg=read(config_path)
    run=Path(cfg['output'])
    status=read(run/'status.json')
    ledger=read(run/'physical_recording.json')
    moves=cfg['comparison_turns']
    if not (status['state']=='complete' and status['solved'] and ledger['complete']):
        raise SystemExit('Complete qualified recording required for compilation')
    steps=ledger['steps']
    assert status['total_physics']==steps and ledger['logical_moves']==moves and ledger['timestep']==.001
    recording=run/'physical_recording'
    assets=Path(__file__).resolve().parent/'shipped_v15_compiler'
    compiler_path=assets/'compile_motion.py'
    donor_path=assets/'smooth-arm-handover.json'
    assert digest(compiler_path)=='44afbb5150f459eff02fab78f6b108740f53638b4c1f40244515f5e1732b2710'
    assert digest(donor_path)=='b0485df07f8328712a067db71c56dba66afc529d7c66c2dbae1e11a334bbfd4e'
    compiler=load_compiler(compiler_path)
    model_path=recording/'model.mjb'
    model=mujoco.MjModel.from_binary_path(str(model_path))
    con=Controller(model,mujoco.MjData(model))
    marks,phases=milestone_recipe(read(run/'events.json'),steps,read(donor_path)['phases'])
    assert [m['move'] for m in marks if 'move' in m]==moves
    assert [c.split()[1] for m in marks for c in m['checks'] if c.startswith('layer ')]==moves
    names=[model.joint(int(j)).name for j in con.actj]
    assert names==ledger['actuator_joints']
    meta=dict(timestep=.001,actuated_joints=names,
        arm_joints=[[model.joint(int(j)).name for j in con.armj[s]] for s in 'lr'],
        phases=[[0,'initial grasp']]+[[p['end'],p['event']] for p in phases[:-1]],milestones=marks)
    output=run/'v15_compiled'
    output.mkdir()
    freeze=dict(name='same-task-original-v15-style',source_run='recording',phases=phases)
    write(output/'calibration.json',freeze)
    files=sorted(recording.glob('[0-9]*.npz'))
    with tempfile.TemporaryDirectory(prefix='compiler_input_',dir=output) as temp:
        temporary=Path(temp)
        staged=temporary/'recording'
        staged.mkdir()
        (staged/'source').mkdir()
        (staged/'model.mjb').symlink_to(model_path)
        np.savez(staged/'source'/'metadata.npz',metadata=json.dumps(meta))
        write(staged/'motion.json',{'chest_program':'metadata.npz'})
        arrays={
            k:np.lib.format.open_memmap(temporary/(k+'.npy'),mode='w+',dtype=np.float64,shape=shape)
            for k,shape in {'qpos':(steps+1,model.nq),'qvel':(steps+1,model.nv),'ctrl':(steps,model.nu)}.items()
        }
        first=0
        last_pose=None
        for file in files:
            with np.load(file,allow_pickle=False) as chunk:
                assert int(chunk['first_step'])==first
                controls=chunk['ctrl']
                n=len(controls)
                states={k:chunk[k] for k in ('qpos','qvel')}
                assert all(len(a)==n+1 and np.isfinite(a).all() for a in states.values())
                assert np.isfinite(controls).all()
                if last_pose is not None:
                    assert all(np.array_equal(a[0],last_pose[k]) for k,a in states.items())
                else:
                    with np.load(recording/'shared_initial.npz',allow_pickle=False) as start:
                        assert all(np.array_equal(a[0],start[k]) for k,a in states.items())
                for k,a in states.items():
                    arrays[k][first:first+n+1]=a
                arrays['ctrl'][first:first+n]=controls
                last_pose={k:a[-1].copy() for k,a in states.items()}
                first+=n
        assert first==steps
        np.savez(staged/'raw.npz',**arrays)
        compiler.compile_program(staged,output/'calibration.json',output/'signed_v15_reference.npz')
    write(output/'compile_verification.json',dict(steps=steps,move_count=len(moves),milestones=len(marks),
        compiler_sha256=digest(compiler_path),phase_donor_sha256=digest(donor_path),
        reference_sha256=digest(output/'signed_v15_reference.npz'),raw_recording=str(recording),
        note='Compiler accepted a verified native-speed signed recording. Physical replay acceptance is separate.'))


if __name__=='__main__':
    main()

