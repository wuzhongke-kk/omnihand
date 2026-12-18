"""Run or inspect fixed OmniHand skills and PPO bridge experiments."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from uuid import uuid4

PACKAGE = Path(__file__).resolve().parent
CONFIGS = PACKAGE / "configs"
EVIDENCE = PACKAGE / "evidence"
DEFAULT_PROJECT = str(Path.cwd())
DEFAULT_RUNS = str(Path.cwd() / "runs")
DEFAULT_PYTHON = sys.executable
FROZEN_MEDIA = Path.cwd() / "media"
SOLVED = "".join(face * 9 for face in "URFDLB")

def read(path):
    return json.loads(path.read_text())

def write(path, record):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)

def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            value.update(block)
    return value.hexdigest()

def check_identity(entries):
    errors = []
    for path, expected in entries.items():
        if not Path(path).is_file():
            errors.append("missing: " + path)
        elif digest(path) != expected:
            errors.append("hash mismatch: " + path)
    if errors:
        raise RuntimeError(f"{len(errors)} dependency errors\n" + "\n".join(errors[:12]))

def storage(context):
    script = context.project / "manifests" / "check_storage.py"
    result = subprocess.run([sys.executable, "-B", str(script)], capture_output=True, text=True)
    if result.returncode or not json.loads(result.stdout)["ok"]:
        raise RuntimeError(f"Storage check failed: {script}")

def normalize(raw):
    tokens = raw.replace("′", "'").replace("’", "'").upper().split()
    if not tokens or any(not re.fullmatch(r"[URFDLB](?:2|')?", token) for token in tokens):
        raise ValueError("Use space-separated cube moves, such as U F2 R'")
    return " ".join(tokens)

def environment(gpu=None, render=False):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu or "", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    if render:
        env.update(MUJOCO_GL="egl", EGL_PLATFORM="surfaceless", LIBGL_ALWAYS_SOFTWARE="1",
                   GALLIUM_DRIVER="llvmpipe", LP_NUM_THREADS="1",
                   __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    return env

def child(context, script, *args, gpu=None, render=False):
    return subprocess.run([context.physics_python, "-B", str(script), *map(str, args)],
                          cwd=context.project, env=environment(gpu, render)).returncode

def source(name):
    return PACKAGE / "vendor" / name

def runtime_profiles():
    directory = os.environ.get("RUBIKLAB_PROFILE_DIR")
    if not directory:
        raise ValueError("Set RUBIKLAB_PROFILE_DIR to your lab's approved simulation profiles")
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Profile directory does not exist: {root}")
    return root

def solver_config():
    return read(CONFIGS / "solver_layout.json")

def plan(context, scramble):
    cfg = solver_config()
    snippet = """
import json, sys
from a3_rubik.cube import logical_cubies, facelets
from autonomous_signed_solver_r3 import plan_registered_route
cfg = json.loads(sys.stdin.read())
initial = facelets(logical_cubies(cfg['scramble']))[0]
skills = ['01+', '01-', '05+', '05-']
if initial == cfg['solved_facelets']:
    print(json.dumps(dict(initial=initial, skills=[], planned_turns=[], state='already_solved')))
    raise SystemExit()
candidates = []
for entry in cfg['first_entrances']:
    first = '05+' if entry['clockwise'] else '05-'
    try:
        result = plan_registered_route(initial, entry['face'], None, frozenset(cfg['cases']),
                                       blocked_first=tuple(k for k in skills if k != first))
    except ValueError:
        continue
    score = (result['registered_shortest'], sum(f not in ('F','U') for f in result['work_faces']),
             entry['face'] != 'F', entry['clockwise'])
    candidates.append((score, result))
if candidates:
    result = min(candidates, key=lambda item: item[0])[1]
    print(json.dumps(result | dict(state='planned')))
else:
    print(json.dumps(dict(initial=initial, state='no_route_in_registered_search')))
"""
    env = environment()
    env["PYTHONPATH"] = str(source("planner"))
    result = subprocess.run([context.physics_python, "-B", "-c", snippet],
                            input=json.dumps(cfg | {"scramble": scramble}), text=True,
                            capture_output=True, env=env)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Symbolic planner failed")
    return json.loads(result.stdout)

def load_solver(context):
    solver = source("solver_v2/solve.py")
    spec = importlib.util.spec_from_file_location("rubiklab_frozen_solver", solver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PROJECT = context.project
    module.TEMPLATE = runtime_profiles() / "solver_v2.json"
    module.RUNS = context.runs
    module.REGISTRATIONS = context.project / "experiments" / "v15_speedup_v1"
    module.SIM_PYTHON = context.physics_python
    module.ENV = environment()
    module.RENDER_ENV = environment(render=True)
    return module

def submit_solve(context, scramble, progress=None, cube_edge_mm=None):
    storage(context)
    module = load_solver(context)
    if progress is not None:
        original_worker = module.worker
        def tracked_worker(name):
            progress(run=name)
            return original_worker(name)
        module.worker = tracked_worker
    result = module.submit(scramble, foreground=True, cube_edge_mm=cube_edge_mm)
    if result["phase"] != "complete":
        return result
    run, reg = module.run_paths(result["run"])
    cfg = read(reg)
    model = read(Path(cfg["baseline"]).with_name("registration.json"))["model"]
    if "cube_edge_mm" in cfg:
        model = str(run / "model.mjb")
    destination = run / "dual_view.mp4"
    spec = run / "dual_view.json"
    write(spec, {"trace":str(run/"trace.npz"), "model":model, "output":str(destination),
                 "stop":str(run/"stop_requested.json")})
    if progress is not None:
        progress(stage="dual_render")
    if child(context, source("dual_render.py"), spec, render=True)==0:
        return result | {"dual_view_video":str(destination)}
    return result | {"dual_view_error":"Physical solve passed. The dual-view render failed."}

def solve(context):
    result = submit_solve(context, normalize(context.scramble), cube_edge_mm=context.cube_edge_mm)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["phase"] in ("complete", "already_solved") and "dual_view_error" not in result else 2

def run_name(profile):
    return "rubiklab_" + profile.replace("-", "_") + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_") + uuid4().hex[:8]

def register(context, profile, cfg):
    storage(context)
    name = run_name(profile)
    run = context.runs / name
    path = context.project / "experiments" / "v15_speedup_v1" / f"{name}_registration.json"
    current = cfg | {"run":name, "attempt":1, "output":str(run), "packaged_from":profile}
    with path.open("x") as stream:
        json.dump(current, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"registration":str(path), "output":str(run)}, ensure_ascii=False), flush=True)
    return path, run

def replay(context):
    profile = context.profile
    if profile == "v15":
        if context.recording is None:
            raise ValueError("V15 verification requires --recording pointing to the imported original recording")
        storage(context)
        recording = context.recording.resolve()
        hashes = read(recording / "checksums.json")
        expected = read(CONFIGS / "v15_recording_content.json")
        if any(hashes.get(name) != value for name, value in expected.items()):
            raise ValueError("This recording differs from the original V15 release")
        reg, run = register(context, "replay_v15", {"recording":str(recording), "identity":expected,
                            "budget":{"training_steps":0,"physics_steps":136760},
                            "acceptance":"Independent integration of all stored V15 motor commands"})
        del reg
        run.mkdir()
        for name, value in expected.items():
            if digest(recording/name) != value:
                raise RuntimeError(f"V15 recording hash mismatch: {name}")
            shutil.copy2(recording/name, run/name)
        write(run/"checksums.json",expected)
        env = environment()
        env["PYTHONPATH"] = str(source("v15/src"))
        result = subprocess.run([context.physics_python,"-B","-m","a3_rubik.cli","verify",str(run)],
                                cwd=context.project,env=env)
        return result.returncode
    cfg = read(runtime_profiles() / f"replay_{profile}.json")
    check_identity(cfg["identity"])
    runner = source("integration_018/all_occurrences.py" if profile=="018" else "integration_ppo/runner.py")
    reg, run = register(context, f"replay_{profile}", cfg)
    code = child(context, runner, "--registration", reg)
    if code == 0 and (run/"result.json").is_file():
        result = read(run/"result.json")
        print(json.dumps({k:result.get(k) for k in ("physical_s","physical_full_solve","original_event_failures","failure")},indent=2))
        if not result.get("physical_full_solve"):
            return 2
    return code

def train(context):
    filename = f"train_018_{context.edge}.json" if context.family=="018" else "train_signed.json"
    profile = runtime_profiles() / filename
    if not profile.is_file():
        raise ValueError(f"Unknown training edge: {context.edge}")
    if not re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", context.gpu):
        raise ValueError("Provide the UUID of one authorized GPU")
    cfg = read(profile)
    if context.family=="signed" and context.edge not in cfg["cases"]:
        raise ValueError(f"Unknown signed training edge: {context.edge}")
    if context.family=="signed" and cfg.get("gpu_uuid") and cfg["gpu_uuid"] != context.gpu:
        raise ValueError("This frozen trainer is registered to a specific GPU UUID")
    check_identity(cfg["identity"])
    script = source("train_018/train.py" if context.family=="018" else "train_signed/train.py")
    reg, run = register(context, f"train_{context.family}_{context.edge}",
                        cfg | {"selected_edge":context.edge,"selected_gpu":context.gpu,"gpu_uuid":context.gpu})
    if context.family=="018":
        run.mkdir()
        return child(context,script,reg,gpu=context.gpu)
    run.mkdir()
    return child(context,script,reg,context.edge,gpu=context.gpu)

def compare(context):
    if not context.rerun:
        payload = read(EVIDENCE/"bridges.json")
        print(json.dumps(payload[context.edge] if context.edge else payload, ensure_ascii=False, indent=2))
        return 0
    if not context.edge:
        raise ValueError("Select an edge for --rerun")
    pair = read(runtime_profiles()/"paired.json")
    cfg = read(Path(pair["evaluation_config"]))
    if cfg.get("identity"):
        check_identity(cfg["identity"])
    check_identity({pair["trainer"]:pair["trainer_sha256"],
                    pair["models"][context.edge]["path"]:pair["models"][context.edge]["sha256"]})
    reg, run = register(context, f"pair_{context.edge}", cfg)
    run.mkdir()
    spec = run/"comparison.json"
    write(spec,pair | {"evaluation_config":str(reg),"output":str(run)})
    code = child(context,source("bridge_media/evaluate.py"),spec,context.edge)
    if code:
        return code
    rows = read(run/context.edge/"pair.json")
    if len(rows)!=2 or any(not row["full_skill_pass"] or row["unsafe"] for row in rows):
        return 2
    return child(context,source("bridge_media/render_review.py"),spec,context.edge,render=True)

def render_run(context):
    storage(context)
    trace = context.trace.resolve()
    model = context.model.resolve()
    if not trace.is_file() or not model.is_file():
        raise ValueError("Trace and model must be existing files")
    reg, run = register(context, "render", {
        "identity":{str(trace):digest(trace),str(model):digest(model)},
        "budget":{"physics_steps":0,"training_steps":0},
        "acceptance":"Synchronized two-camera recording from stored positions"
    })
    run.mkdir()
    spec={"trace":str(trace),"model":str(model),"output":str(run/"dual_view.mp4"),
          "stop":str(run/"stop_requested.json"),"slow":context.slow}
    if context.start is not None:
        spec["start"]=context.start
    if context.end is not None:
        spec["end"]=context.end
    spec_path=run/"render.json"
    write(spec_path,spec)
    return child(context,source("dual_render.py"),spec_path,render=True)

def timing(context):
    data = read(EVIDENCE/"steps.json")
    versions = ("V15","018","PPO")
    writer = csv.writer(sys.stdout)
    writer.writerow(["step","move",*[part for version in versions for part in (version+"_step_s",version+"_cumulative_s")],"ppo_saved_vs_018_s"])
    last = [0,0,0]
    for i, name in enumerate(data["moves"]+["final settle"]):
        now = [data[version][i] for version in versions]
        elapsed = [end-start for end,start in zip(now,last)]
        writer.writerow([i+1,name,*[f"{ms/1000:.3f}" for pair in zip(elapsed,now) for ms in pair],
                         f"{(elapsed[1]-elapsed[2])/1000:.3f}"])
        last = now
    writer.writerow(["total","",*[f"{ms/1000:.3f}" for ms in last for _ in range(2)],
                     f"{(last[1]-last[2])/1000:.3f}"])
    return 0

def media(context):
    index = read(EVIDENCE/"media.json")
    root = context.media_root
    if context.key is None:
        print(json.dumps({key: str(root/name) for key,name in index.items()},ensure_ascii=False,indent=2))
        return 0
    asset = root/index[context.key]
    if not asset.is_file():
        raise ValueError(f"Missing media: {asset}")
    if context.target is None:
        print(asset)
        return 0
    storage(context)
    with context.target.open("xb") as target, asset.open("rb") as original:
        shutil.copyfileobj(original,target)
    return 0

def doctor(context):
    lock = read(CONFIGS/"sources_sha256.json")
    check_identity({str(PACKAGE/name): value for name,value in lock.items()})
    print(f"Packaged sources and evidence verified: {len(lock)} files")
    if context.profile:
        cfg = read(runtime_profiles()/{"solver":"solver_v2.json","018":"replay_018.json",
                            "ppo":"replay_ppo.json","signed":"train_signed.json"}[context.profile])
        check_identity(cfg["identity"])
        print(f"Frozen backend dependencies verified: {len(cfg['identity'])} files")
    return 0

def parser():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project", type=Path, default=Path(os.getenv("RUBIKLAB_PROJECT",DEFAULT_PROJECT)))
    cli.add_argument("--runs", type=Path, default=Path(os.getenv("RUBIKLAB_RUNS",DEFAULT_RUNS)))
    cli.add_argument("--physics-python", default=os.getenv("RUBIKLAB_PHYSICS_PYTHON",DEFAULT_PYTHON))
    group=cli.add_subparsers(dest="command",required=True)
    for name in ("plan","solve"):
        parser = group.add_parser(name)
        parser.add_argument("scramble")
        if name == "solve":
            parser.add_argument("--cube-edge-mm", type=float, help="Outer edge of the cube in millimeters")
    group.add_parser("status").add_argument("run")
    check=group.add_parser("doctor")
    check.add_argument("--profile",choices=("solver","018","ppo","signed"))
    run=group.add_parser("replay")
    run.add_argument("profile",choices=("v15","018","ppo"))
    run.add_argument("--recording",type=Path)
    training=group.add_parser("train")
    training.add_argument("family",choices=("018","signed"))
    training.add_argument("edge")
    training.add_argument("--gpu",required=True)
    pairs=group.add_parser("compare")
    pairs.add_argument("edge",nargs="?",choices=("01-01-pp","01-05-pm","05-01-mm","05-05-mm"))
    pairs.add_argument("--rerun",action="store_true")
    renderer=group.add_parser("render")
    renderer.add_argument("trace",type=Path)
    renderer.add_argument("--model",type=Path,required=True)
    renderer.add_argument("--start",type=int,help="First physical millisecond")
    renderer.add_argument("--end",type=int,help="Last physical millisecond")
    renderer.add_argument("--slow",type=int,choices=(1,5),default=1)
    web=group.add_parser("web")
    web.add_argument("--port",type=int,default=8780)
    group.add_parser("skills")
    group.add_parser("timing")
    videos=group.add_parser("media")
    videos.add_argument("key",nargs="?",choices=tuple(read(EVIDENCE/"media.json")))
    videos.add_argument("--media-root",type=Path,default=Path(os.getenv("RUBIKLAB_MEDIA",str(FROZEN_MEDIA))))
    videos.add_argument("--target",type=Path)
    return cli

def main():
    context=parser().parse_args()
    try:
        if context.command=="plan":
            result=plan(context,normalize(context.scramble))
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return 2 if result["state"]=="no_route_in_registered_search" else 0
        if context.command=="status":
            result=load_solver(context).status(context.run)
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return 0
        if context.command=="skills":
            print(json.dumps(read(EVIDENCE/"skills.json"),ensure_ascii=False,indent=2))
            return 0
        if context.command=="web":
            from .web import serve
            return serve(context)
        return {"solve":solve,"replay":replay,"train":train,"compare":compare,"render":render_run,
                "timing":timing,"media":media,"doctor":doctor}[context.command](context)
    except (ValueError,RuntimeError,OSError,KeyError) as exc:
        print(str(exc),file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
