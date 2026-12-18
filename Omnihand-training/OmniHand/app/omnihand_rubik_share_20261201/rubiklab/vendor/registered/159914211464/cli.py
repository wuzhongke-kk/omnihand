import argparse
import json
from .model import ROOT, build
from .calibrate import calibrate
from .simulation import plan, run, verify
from .render import render, video, view


def main():
    p = argparse.ArgumentParser(description="A3 T2 + OmniHand 2025 Rubik simulation migration")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--config")
    b = sub.add_parser("calibrate"); b.add_argument("--trials", type=int, default=24)
    sub.add_parser("plan")
    b = sub.add_parser("run"); b.add_argument("--mode", choices=["hold", "turn", "finger-turn", "solve"], default="hold"); b.add_argument("--seconds", type=float, help="initial hold in simulated seconds (solve: 0.3; other modes: 2)"); b.add_argument("--turn-seconds", type=float, default=4.); b.add_argument("--force", type=float, default=2.); b.add_argument("--out"); b.add_argument("--initial"); b.add_argument('--moves',type=int,default=10); b.add_argument('--motion',default='auto',help='motion JSON; auto uses config/solve.json for solve; legacy selects the original controller')
    b = sub.add_parser("verify"); b.add_argument("out")
    b = sub.add_parser("posture"); b.add_argument("out")
    b = sub.add_parser("render"); b.add_argument("--out"); b.add_argument("--frame", type=int, default=0); b.add_argument("--destination"); b.add_argument("--close", action="store_true")
    b = sub.add_parser("video"); b.add_argument("out"); b.add_argument("--destination"); b.add_argument('--speed',type=float,default=1.)
    sub.add_parser("view")
    args = vars(p.parse_args()); cmd = args.pop("cmd")
    if cmd == "build":
        path, manifest = build(args["config"])
        value = {"scene": str(path), "nq": manifest["nq"], "nu": manifest["nu"], "nbody": manifest["nbody"]}
    elif cmd == "calibrate": value = calibrate(**args)
    elif cmd == "plan": value = plan()
    elif cmd == "run":
        if args['seconds'] is None:args['seconds']=.3 if args['mode']=='solve' else 2.
        if args['motion']=='auto':
            default=ROOT/'config/solve.json'
            args['motion']=str(default) if args['mode']=='solve' and default.exists() else None
        elif args['motion']=='legacy':args['motion']=None
        path, report = run(**args); value = {"out": str(path), **report}
    elif cmd == "verify": value = verify(args["out"])
    elif cmd == "posture":
        from .posture_audit import audit
        value = audit(args["out"])
    elif cmd == "video": value = str(video(**args))
    elif cmd == "view": value = view()
    else: value = str(render(**args))
    print(json.dumps(value, ensure_ascii=False, indent=2))
    if isinstance(value, dict) and "passed" in value and not value["passed"]:
        raise SystemExit(1)


if __name__ == "__main__": main()
