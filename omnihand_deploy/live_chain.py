"""Continuous, simulation-only execution of signed OmniHand skills."""

from __future__ import annotations

import argparse
from contextlib import chdir
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .bridge import load_edge_policy
from .carry import fast_01, prepare_turn
from .reference_package import inspect_reference_package
from .sim_model import ensure_sim_model
from .sim2sim import planned_baseline
from .task_fsm import TaskFSM, TaskPhase

# Measured in the bundled MuJoCo fixture. Keep the support pinch closed
# while restoring the operating wrist for a second forward R stroke.
R_REPEAT_SPIN_DEG = 175.


def signed_edge(previous, current):
    signs = {"+": "p", "-": "m"}
    if any(token not in {"01+", "01-", "05+", "05-"} for token in (previous, current)):
        raise ValueError("expected 01+, 01-, 05+ or 05-")
    return f"{previous[:2]}-{current[:2]}-{signs[previous[2]]}{signs[current[2]]}"


def schedule(skills, fsm, allow_pending=False):
    if len(skills) < 2:
        raise ValueError("at least two signed skills required")
    edges = []
    for first, second in zip(skills, skills[1:]):
        key = signed_edge(first, second)
        case = fsm.select_edge(key)
        if (case["edge"], case["previous_sign"], case["next_sign"]) != (
                first[:2] + "_to_" + second[:2], first[2], second[2]):
            raise ValueError(f"edge configuration mismatch: {key}")
        if case["verification_kind"] == "stopped_latest_needs_validation" and not allow_pending:
            raise ValueError(f"{key} is pending validation. Use --allow-pending only for simulation tests")
        edges.append(key)
    return edges


def write_json(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


class Chain:
    def __init__(self, native, run, fsm, profile):
        self.native, self.run, self.fsm = native, run, fsm
        self.profile = profile
        self.mission = run.mission
        self.models = {}
        self.rows = []
        self.history = self.mission.history
        self.initial = self.digest()
        self.decisions = 0

    def stopped(self):
        return (self.run.out / "stop_requested.json").exists()

    def digest(self):
        run, m = self.run, self.mission
        sha = hashlib.sha256(self.native["integration_state"](run.m, run.d).tobytes())
        for x in (run.c.command, run.target, m.station, m.closed_hand["l"], m.closed_hand["r"]):
            sha.update(x.tobytes())
        sha.update(repr((m.history, m.top, m.right_face, m.right_spin,
                         m.closed, m.weight, m.strength)).encode())
        return sha.hexdigest()

    def report(self, state, reason=None):
        run = self.run
        grid, angle = run.cube.decode(run.d, tolerance_deg=3.)
        data = dict(state=state, reason=reason, profile=self.profile, initial_history=self.history,
                    history=self.mission.history, physics=run.steps, time_s=float(run.d.time),
                    physics_cap=self.native["cfg"]["budget"]["physics_cap"],
                    actual_facelets=grid, alignment_deg=float(angle),
                    solved=grid == self.native["cfg"]["plan"]["goal_facelets"],
                    peak_speed_ratio=run.peak_speed, peak_penetration_mm=run.peak_penetration * 1000.,
                    ppo_decisions=self.decisions, stages=self.rows, motion_published=False)
        write_json(run.out / "chain.json", data)
        return data

    def stage(self, label, mode, fn):
        run = self.run
        previous = self.rows[-1]["after"] if self.rows else self.initial
        row = dict(label=label, mode=mode, first=run.steps, before=self.digest(), passed=False)
        self.rows.append(row)
        if row["before"] != previous:
            raise RuntimeError("controller or physics changed between stages")
        if self.stopped():
            raise RuntimeError("stop_requested")
        self.report("running")
        run.stage(label, lambda: fn(row))
        grid, angle = run.cube.decode(run.d, tolerance_deg=3.)
        if grid != self.mission.expected() or not np.isfinite(angle) or angle > 3.:
            raise RuntimeError("strict facelet verification failed")
        if run.steps <= row["first"] or abs(run.d.time - run.steps * .001) > 1.e-7:
            raise RuntimeError("simulation clock discontinuity")
        row.update(last=run.steps, after=self.digest(), passed=True, alignment_deg=float(angle),
                   face=self.mission.right_face, history=self.mission.history)
        self.report("running")
        print(f"{label} {mode} passed at {run.steps}", flush=True)

    def turn(self, token, expected):
        self.stage("turn_" + token, "native_turn", lambda row: self.run.turn(token, expected))

    def transition(self, key):
        from .live_bridge import bind_bridge
        fsm, run, m = self.fsm, self.run, self.mission
        case = fsm.select_edge(key)
        fsm.reset()
        zero = case["verification_kind"] == "zero_residual"
        mode = "zero_residual" if zero else ("bimanual_ppo" if case["bimanual"] else "ppo")
        model = self.models.get(key)
        if model is None:
            model = load_edge_policy(fsm, key)
            self.models[key] = model

        def execute(row):
            row.update(checkpoint=case["verification_checkpoint"], sha256=case["sha256"],
                       verification_kind=case["verification_kind"], decisions=0,
                       input_dim=model.spec.observation_dim, output_dim=model.spec.action_dim,
                       start_face=m.right_face, bridge_pass=False, full_skill_pass=False)
            fsm.transition(TaskPhase.RULE_PREFIX)
            if not fsm.flip:
                token = m.right_face + ("'" if case["next_sign"] == "-" else "")
                if case["edge"] == "05_to_05" and token.endswith("'"):
                    run.same(token)
                elif key == "05-05-pp" and m.right_face == "R":
                    with fast_01(m):
                        m.release("r")
                        m.right_spin = m.approach("r", m.right_face, (R_REPEAT_SPIN_DEG,))
                    row["regrasp_spin_deg"] = m.right_spin
                    run.stable(m.expected())
                else:
                    prepare_turn(run, token)
                    if case["edge"] == "05_to_05":
                        with fast_01(m):
                            m.regrip_left(m.right_face)
                    run.stable(m.expected())
                row["turn"] = token
            fsm.transition(TaskPhase.PPO_BRIDGE)
            env = bind_bridge(self.native, run, case, fsm.skills["stride"], self.stopped, fsm)
            obs = env.obs()
            row.update(control_start=run.steps, horizon=env.horizon, peak_residual=0.)
            while True:
                if self.stopped():
                    raise RuntimeError("stop_requested")
                if obs.shape != (model.spec.observation_dim,) or not np.isfinite(obs).all():
                    raise RuntimeError("invalid live observation")
                action = np.zeros(9, dtype=np.float32) if zero else model.predict(obs)
                if not zero:
                    self.decisions += 1
                row["decisions"] += 1
                row["peak_residual"] = max(row["peak_residual"], float(np.max(np.abs(action))))
                before = run.steps
                obs, _, done, truncated, info = env.step(action)
                if info["unsafe"] or truncated:
                    raise RuntimeError(info["tail_error"] or "unsafe bridge or invalid cube grid")
                if done:
                    break
                if run.steps <= before or env.run.steps >= env.horizon:
                    raise RuntimeError("bridge timeout or stalled physics")
            row.update(reason=info["reason"], stable_ms=int(info["stable_ms"]),
                       entry_step=env.run.start + info["time_ms"], plan_checks=env.plan_checks,
                       plan_error=info["plan_error"], tail_error=info["tail_error"])
            if not info["bridge_pass"] or env.entry is None:
                raise RuntimeError(info["reason"] or "bridge failed")
            row["bridge_pass"] = fsm.bridge_pass
            if not row["bridge_pass"]:
                raise RuntimeError(info["tail_error"] or "deployment gate failed")
            if not info["full_skill_pass"]:
                raise RuntimeError(info["tail_error"] or "tail failed")
            fsm.transition(TaskPhase.VERIFY)
            pads, contact = run.contacts()
            grid, angle = run.cube.decode(run.d, tolerance_deg=3.)
            expected = env.expected if fsm.flip else self.native["stickers"](
                env.meta["chest_history"] + " " + row["turn"])
            row["full_skill_pass"] = fsm.record_full_skill(
                cube_valid=grid == expected, layer_aligned=angle <= 3., planning_pass=env.last_plan is not None,
                contact_valid=np.isfinite(pads).all(), right_contact=contact, pads=pads,
                tail_pass=info["full_skill_pass"])
            if not row["full_skill_pass"]:
                raise RuntimeError("invalid exit grid, layer alignment or dual grip")
            run.port(case["edge"][-2:] + "_exit", m.right_face, expected)
            fsm.transition(TaskPhase.NEXT_SKILL)

        self.stage(key, mode, execute)

    def finish_registered(self):
        run, plan = self.run, self.native["cfg"]["plan"]
        for i, token in enumerate(plan["expanded"][2:], 2):
            face = token[0]
            if plan["expanded"][i-1][0] == face:
                self.stage("same_" + face, "native_regrasp", lambda row: run.same(token))
            else:
                self.stage("release_" + face, "native_release", lambda row: run.to_flip(face))
                self.stage("carry_" + face, "native_carry", lambda row: run.flip(face, True))
                def prepare(row):
                    # Restore the support pinch after switching away from a
                    # temporary grasp. The operating hand supports the cube.
                    temporary_spin = self.mission.right_spin
                    prepare_turn(run, token)
                    if temporary_spin != 180.:
                        with fast_01(self.mission):
                            self.mission.regrip_left(face)
                    row["temporary_spin"] = temporary_spin
                    run.to_turn(token)
                self.stage("prepare_" + face, "native_regrasp", prepare)
            self.turn(token, plan["steps_facelets"][i])
        final = plan["final_work_face"]
        self.stage("release_" + final, "native_release", lambda row: run.to_flip(final))
        self.stage("carry_" + final, "native_carry", lambda row: run.flip(final, True))


def execute(native, output, profile, skills, allow_pending):
    import torch
    torch.set_num_threads(1)
    fsm = TaskFSM()
    edges = schedule(skills, fsm, allow_pending)
    cfg = native["cfg"]
    cfg["output"] = str(output)
    plan = cfg["plan"]
    if skills[0] == "01+":
        # The registered U dual grasp is the only initial 01 port in this bundle.
        # Initialize the requested puzzle exactly once at t=0, before mj_step.
        cfg["entry"] = "snapshot/01-05-pm/source_01_01_exit.npz"
        plan["scramble"] = "B"
        plan["start_facelets"] = native["stickers"](plan["scramble"])
    elif skills[0] == "01-":
        raise ValueError("no registered 01- start, reach it through a 05-01 edge")
    elif profile == "mixed":
        plan["scramble"] = "R2"
        plan["start_facelets"] = native["stickers"]("R2")
    run = planned_baseline(native)()
    run.live_transfer = True
    m = run.mission
    if skills[0] == "01+":
        m.station = np.eye(3)
        m.station = m.frame("U")
        m.top = m.right_face = "U"
    run.speed_ratio = float(np.max(np.abs(run.d.qvel[run.vi]) / run.vmax))
    chain = Chain(native, run, fsm, profile)
    try:
        if skills[0].startswith("05"):
            token = m.top + ("'" if skills[0] == "05-" else "")
            if skills[0] == "05+":
                chain.stage("prepare_first", "native_regrasp", lambda row: run.to_turn(token))
            chain.turn(token, native["stickers"](m.history + " " + token))
        for key in edges:
            chain.transition(key)
        if profile == "registered":
            if m.expected() != plan["steps_facelets"][1]:
                raise RuntimeError("live prefix did not produce the registered R2")
            chain.finish_registered()
        if profile != "custom" and run.cube.decode(run.d)[0] != plan["goal_facelets"]:
            raise RuntimeError("final cube not solved")
        if chain.stopped():
            raise RuntimeError("stop_requested")
        fsm.transition(TaskPhase.COMPLETE)
        state, reason = "passed", None
    except (RuntimeError, ValueError, OSError) as exc:
        fsm.fault()
        state, reason = "failed", str(exc)
    data = chain.report(state, reason)
    run.publish(state, reason)
    write_json(run.out / "events.json", run.events)
    if run.trace_steps[-1] != run.steps:
        run.trace_steps.append(run.steps)
        run.qtrace.append(run.d.qpos.copy())
    np.savez_compressed(run.out / "trace.npz", qpos=run.qtrace, steps=run.trace_steps)
    print(json.dumps({k: data[k] for k in ("state", "reason", "profile", "physics",
                                            "ppo_decisions", "solved", "motion_published")}))
    return state == "passed"


def main():
    if not sys.flags.utf8_mode:
        raise SystemExit(subprocess.call([sys.executable, "-X", "utf8", "-m",
                                          "omnihand_deploy.live_chain", *sys.argv[1:]]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new simulation results directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--profile", choices=("two-policies", "mixed", "registered"), default="two-policies")
    group.add_argument("--skills", nargs="+", help="custom signed skills, e.g. 05- 01-")
    parser.add_argument("--allow-pending", action="store_true",
                        help="include stopped latest checkpoints for simulation validation only")
    args = parser.parse_args()
    output = args.output.resolve()
    profile = "custom" if args.skills else args.profile
    skills = args.skills or (["01+", "01+", "05-"] if profile == "two-policies"
                             else ["05-", "01+", "05-"])
    if output.exists():
        parser.error("output already exists")
    try:
        schedule(skills, TaskFSM(), args.allow_pending)
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    if skills[0] == "01-":
        parser.error("no registered 01- start, reach it through a 05-01 edge")
    ensure_sim_model()
    report = inspect_reference_package()
    if not report.executable:
        parser.error("bundled reference assets not available")
    paths = report.paths
    source, marker, _ = paths.baseline.read_text("utf-8").partition("\nrun=Baseline()")
    if not marker:
        raise RuntimeError("baseline entry changed")
    with chdir(paths.root):
        native = {"__file__": str(paths.baseline), "__name__": "native_baseline"}
        exec(compile(source, str(paths.baseline), "exec"), native)
        if not execute(native, output, profile, skills, args.allow_pending):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
