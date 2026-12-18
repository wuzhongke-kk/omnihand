
"""Read verified comparison traces and emit timing rows without changing run data."""

import argparse
import csv
import json
from pathlib import Path
import sys


def read(run, file):
    return json.loads((run / file).read_text())


def report(v2, original):
    new = read(v2, "status.json")
    old = read(original, "status.json")
    new_plan = read(v2, "solver_plan.json")
    old_plan = read(original, "solver_plan.json")
    if new["initial"] != old["initial"] or new["entry_snapshot"] != old["entry_snapshot"]:
        raise ValueError("The two runs used different initial grids or grasps")
    if new_plan["scramble"] != old_plan["scramble"]:
        raise ValueError("The scramble differs between runs")
    turns = new_plan["planned_turns"]
    if old_plan["planned_turns"] != turns:
        raise ValueError("Logical turn order differs between runs")

    steps = []
    turn_times = {}
    last_end = 0
    turn = 0
    for row in new["rows"]:
        if not row["passed"]:
            break
        end = row["global_steps"]
        start = row.get("start_global_steps", last_end)
        if start != last_end or end < start:
            raise ValueError("A V2 skill has a non-contiguous clock boundary")
        finish_turn = row.get("operation")
        if finish_turn:
            if turns[turn] != finish_turn:
                raise ValueError("V2 physical turn order differs from its plan")
            turn += 1
            turn_times[turn] = end
        steps.append(dict(step=row["index"], skill=row["skill"], edge=row.get("edge"),
                          checkpoint=row.get("checkpoint"), move=finish_turn,
                          start_ms=start, end_ms=end, duration_ms=end-start,
                          preparation_ms=row.get("adapter_end_step",start)-start,
                          bridge_ms=row.get("bridge_ms"), fixed_skill_ms=row.get("tail_ms"),
                          original_speed_turn_ms=row.get("fixed_turn_native_ms"),
                          regrasp_trigger=row.get("regrasp_trigger")))
        last_end = end

    completed = [e for e in read(original,"events.json") if e.get("kind")=="completed move"]
    if [e["move"] for e in completed] != turns[:len(completed)]:
        raise ValueError("Original-rule physical turn order differs from its plan")
    matches = []
    previous_v2 = previous_original = 0
    for index, move in enumerate(turns, 1):
        v = turn_times.get(index)
        o = round(completed[index-1]["t"]*1000) if index <= len(completed) else None
        matches.append(dict(move_index=index, move=move,
                            v2_end_ms=v, original_end_ms=o,
                            v2_move_ms=None if v is None else v-previous_v2,
                            original_move_ms=None if o is None else o-previous_original))
        if v is not None:
            previous_v2 = v
        if o is not None:
            previous_original = o
    return dict(v2_steps=steps, logical_moves=matches,
                v2_summary={k:new[k] for k in ("state","completed","failure","solved","total_physics")},
                original_summary={k:old[k] for k in ("state","completed","failure","solved","total_physics")})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v2",type=Path)
    parser.add_argument("original",type=Path)
    parser.add_argument("--csv",choices=("v2_steps","logical_moves"))
    args=parser.parse_args()
    out=report(args.v2,args.original)
    if args.csv:
        rows=out[args.csv]
        if rows:
            writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        json.dump(out,sys.stdout,indent=2)
        print()


if __name__=="__main__":
    main()

