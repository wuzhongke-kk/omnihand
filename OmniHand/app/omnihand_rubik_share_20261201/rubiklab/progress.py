"""Read verified skill boundaries without changing the physical solver."""
import json
import re
from datetime import datetime, timezone

RUN_ID = re.compile(r"signed_solve_\d{8}T\d{6}_[a-f0-9]{8}")

def load_record(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

def describe(root, state):
    run = state.get("run")
    folder = root / run if isinstance(run, str) and RUN_ID.fullmatch(run) else None
    job = load_record(folder / "job.json") if folder else {}
    sim = load_record(folder / "status.json") if folder else {}
    plan = load_record(folder / "solver_plan.json") if folder else {}
    branches = load_record(folder / "branch_trials.json") if folder else {}
    if folder and branches:
        branches["trial_index"] = len(branches.get("candidates") or []) + bool(branches.get("candidate_running"))
        current_branch = branches.get("candidate_running")
        if branches.get("status") == "exploring" and current_branch in ("original", "alternate", "pregrasp"):
            branch_file = folder / "branches" / current_branch / "status.json"
            branch = load_record(branch_file)
            base_steps = branches.get("checkpoint_steps")
            seen_steps = branch.get("total_physics")
            branches["trial_progress"] = dict(
                completed=branch.get("completed"),
                total=len(branch.get("planned_skills") or []) or None,
                steps=seen_steps,
                since_checkpoint_steps=(seen_steps-base_steps if isinstance(seen_steps,int)
                                        and isinstance(base_steps,int) else None),
                replans=len(branch.get("replans") or []),
                failure=branch.get("failure"))
    skills = sim.get("planned_skills") or plan.get("skills") or []
    rows = sim.get("rows") or []
    passed = sum(bool(row.get("passed")) for row in rows if isinstance(row, dict))
    done = sim.get("completed", passed)
    total = len(skills)
    phase = state.get("stage") or job.get("phase") or "preparing"
    if not state.get("running"):
        result = state.get("result") or {}
        end = result.get("phase") or job.get("phase")
        if state.get("error") or result.get("error"):
            phase = end if end and end not in ("queued", "simulating", "rendering") else "failed"
        else:
            phase = end or ("idle" if not run else "unknown")
    elif phase == "simulating" and not skills:
        phase = "planning"
    if phase == "simulating" and branches.get("status") == "exploring":
        phase = "exploring"
    elif phase == "simulating" and branches.get("status") == "verified_replay":
        phase = "verified_replay"
    planned_turns = iter(plan.get("planned_turns") or [])
    operations = []
    for i, skill in enumerate(skills):
        op = next(planned_turns, None) if skill.startswith("05") else None
        if i < len(rows) and rows[i].get("operation"):
            op = rows[i]["operation"]
        operations.append(op)
    current = done if phase in ("simulating", "verified_replay") and done < total else None
    # A replan can replace pending moves; don't present stale face names.
    if sim.get("replans") and current is not None:
        operations[current:] = [None] * (total - current)
    updated = None
    if folder:
        for name in ("job.json", "solver_plan.json", "status.json"):
            try:
                updated = max(updated or 0, (folder / name).stat().st_mtime)
            except OSError:
                pass
    elapsed = None
    if folder:
        try:
            started = datetime.strptime(run.split("_")[2], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc).timestamp()
            elapsed = max(0, round(((datetime.now(timezone.utc).timestamp() if state.get("running") else updated) or started) - started))
        except (IndexError, ValueError):
            pass
    return dict(phase=phase, completed=done, total=total, skills=skills, operations=operations,
                current=current, elapsed_s=elapsed, steps=sim.get("total_physics"),
                failure=state.get("error") or job.get("error") or sim.get("failure"),
                updated_at=updated, branches=branches, replans=len(sim.get("replans") or []))
