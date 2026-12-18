"""Accept a move sequence, run registered continuous physics, and render on success."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone
from uuid import uuid4

HERE=Path(__file__).resolve().parent
PROJECT=Path.cwd()
RUNS=PROJECT / "runs"
TEMPLATE=HERE / "template.json"
REGISTRATIONS=PROJECT/'experiments/v15_speedup_v1'
SIM_PYTHON=sys.executable
RUN_PATTERN=r'signed_solve_\d{8}T\d{6}_[a-f0-9]{8}'
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
         MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
RENDER_ENV=dict(ENV,MUJOCO_GL='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',
    GALLIUM_DRIVER='llvmpipe',LP_NUM_THREADS='1',
    __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json')

def read(path):
    return json.loads(path.read_text())

def write(path,value):
    candidate=path.with_suffix('.tmp')
    candidate.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    candidate.replace(path)

def check_storage():
    proc=subprocess.run([sys.executable,'-B',str(PROJECT/'manifests/check_storage.py')],
        capture_output=True,text=True)
    if not json.loads(proc.stdout)['ok']:
        raise RuntimeError('Project storage check failed on the simulation host')

def run_paths(name):
    if not re.fullmatch(RUN_PATTERN,name):
        raise ValueError('Invalid run ID')
    return RUNS/name,REGISTRATIONS/(name+'_registration.json')

def status(name):
    root,_=run_paths(name)
    phase=read(root/'job.json')
    state=read(root/'status.json') if (root/'status.json').is_file() else {}
    plan=read(root/'solver_plan.json') if (root/'solver_plan.json').is_file() else {}
    results=phase|{'simulation':state,'plan':plan}
    if (root/'video_verification.json').is_file():
        results['video']=read(root/'video_verification.json')
    return results

def worker(name):
    root,reg=run_paths(name)
    original=read(root/'job.json')
    def update(phase,error=None):
        write(root/'job.json',original|{'phase':phase,'error':error})
    try:
        check_storage()
        update('simulating')
        rc=subprocess.run([SIM_PYTHON,'-B',str(HERE/'execute.py'),str(reg)],env=ENV).returncode
        if rc!=0 or not (root/'status.json').is_file():
            raise RuntimeError('Simulation ended before it produced a verified result. See job.log.')
        sim=read(root/'status.json')
        if sim['state']!='complete' or not sim['solved']:
            update(sim['state'],sim.get('failure'))
            return 0 if sim['state']=='already_solved' else 2
        check_storage()
        update('rendering')
        subprocess.run([SIM_PYTHON,'-B',str(HERE/'render.py'),str(reg)],env=RENDER_ENV,check=True)
        if not (root/'video_verification.json').is_file():
            raise RuntimeError('Video verification file is missing')
        update('complete')
        return 0
    except Exception as exc:
        update('failed',str(exc))
        print(str(exc),file=sys.stderr)
        return 2

def submit(raw,foreground=False,reference=None,cube_edge_mm=None):
    tokens=raw.replace('′',"'").replace('’',"'").upper().split()
    if not tokens or not all(re.fullmatch(r"[URFDLB](?:2|')?",t) for t in tokens):
        raise ValueError("Use space-separated cube moves, for example U F or F2 U'")
    check_storage()
    template=read(TEMPLATE)
    if reference is not None:
        ref=template['reference_runs'][reference]
        if ' '.join(tokens)!=ref['scramble']:
            raise ValueError(f"The archived start contains {ref['scramble']}; submit that scramble for a paired run")
    for file,digest in template['identity'].items():
        with Path(file).open('rb') as stream:
            checksum=hashlib.sha256()
            for block in iter(lambda: stream.read(1024*1024),b''):
                checksum.update(block)
            if checksum.hexdigest()!=digest:
                raise RuntimeError(f'Registered dependency changed: {file}')
    name='signed_solve_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_')+uuid4().hex[:8]
    root,reg=run_paths(name)
    registration=template|dict(run=name,attempt=1,output=str(root),scramble=' '.join(tokens),reference=reference,
        acceptance='Continuous fixed skills, frozen PPO/physical recovery, exact final facelets and 3-degree alignment before verified 1x video.')
    if cube_edge_mm is not None:
        if not math.isfinite(cube_edge_mm) or cube_edge_mm <= 0:
            raise ValueError('Cube edge must be a positive finite length')
        registration['cube_edge_mm'] = cube_edge_mm
    root.mkdir()
    with reg.open('x') as stream:
        json.dump(registration,stream,indent=2)
    write(root/'job.json',dict(run=name,scramble=' '.join(tokens),phase='queued'))
    if foreground:
        worker(name)
        return status(name)
    command=['systemd-run','--user','--unit=v15-'+name.replace('_','-'),
        '--property=CPUQuota=100%','--property=MemoryMax=3G',
        f'--property=StandardOutput=append:{root}/job.log','--property=StandardError=inherit',
        SIM_PYTHON,'-B',str(Path(__file__).resolve()),'worker',name]
    try:
        subprocess.run(command,check=True,capture_output=True,text=True)
    except subprocess.CalledProcessError as exc:
        write(root/'job.json',dict(run=name,scramble=' '.join(tokens),phase='failed',error=exc.stderr.strip()))
        raise RuntimeError(exc.stderr.strip()) from exc
    return status(name)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_subparsers(dest='action',required=True)
    launch=group.add_parser('submit')
    launch.add_argument('scramble',help="Quote a space-separated sequence, e.g. \"U F'\"")
    launch.add_argument('--foreground',action='store_true')
    launch.add_argument('--reference',choices=('eight','fifteen'))
    for word in ('status','worker'):
        group.add_parser(word).add_argument('run')
    args=cli.parse_args()
    try:
        if args.action=='worker':
            return worker(args.run)
        result=submit(args.scramble,args.foreground,args.reference) if args.action=='submit' else status(args.run)
        print(json.dumps(result,ensure_ascii=False))
        return 0
    except (ValueError,RuntimeError,OSError) as exc:
        print(str(exc),file=sys.stderr)
        return 2

if __name__=='__main__':
    raise SystemExit(main())
