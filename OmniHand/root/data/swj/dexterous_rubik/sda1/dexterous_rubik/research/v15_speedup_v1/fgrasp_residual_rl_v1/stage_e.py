"""Stage E: freeze the 0/+1.0 closing-rate rule and screen it on the monitor group.

The rule uses one pre-latch observable: how many physics steps late the closing
ramp starts relative to the unperturbed 018 baseline. The rate is latched at the
first step with 0 < close < 1; the gate-pass step is exactly one step earlier,
so the rule is evaluated there and the action is fixed before the span is used.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import CODE, RUNS, read_json, sha256, write_json
from stage_d import ENTRIES, LOGS, PROGRAMS, REGISTRATIONS, STAGE, VARIANTS, specs

STAGE_E = RUNS / 'stage_e'
RULE_PATH = STAGE_E / 'speed_rule_v1.json'
BASELINE_GATE_STEP = 2758
THRESHOLD_STEPS = 100
FAST_ACTION = 1.0
SLOW_ACTION = 0.0


def rule_doc() -> dict:
    return dict(
        name='speed_rule_v1', experiment='v15_fgrasp_residual_rl', attempt='stage_e_monitor_gate',
        created_at='2026-11-20',
        authorization='用户 2026-11-20 批准阶段 E 监测组规则对比；RL 训练、留出评估、整程复验未放行。',
        scope='018 同母轨迹内；监测组筛查门',
        feature=dict(
            name='delta_gate_steps',
            definition=('物理步号（相对本次运行起点）减去无扰动基线 2758。取"预抓门通过、'
                        '闭指坡尚未启动"的那一步，即锁存步的前一步；离线核对 latch_step-2759。'),
            baseline_gate_step=BASELINE_GATE_STEP,
            offline_crosscheck='delta = latch_step - 2759',
            latency_note=('该步控制器已置 close_gate_at 且 close==0，可当场计算；'
                          '当前 adapter 只收到合并后的 active 布尔，在线部署需把该标志透传给 adapter（仅观测，不改控制）。'),
        ),
        action_map=dict(threshold_steps=THRESHOLD_STEPS,
                        when_delta_at_least=FAST_ACTION, when_below=SLOW_ACTION),
        action_layout='[dim1, 0.0]；第二维停用（SPLIT_ENABLED=False）',
        frozen_inputs={str(p): sha256(p) for p in (
            CODE / 'residual.py', CODE / 'frozen_local_runner.py', CODE / 'stage_d.py', CODE / 'stage_e.py')},
        frozen_configs={},
        notes=('阈值 100 落在未覆盖区间 (0,140)：现有数据只支持 delta==0 与 delta>0 的二分。'
               '本批若无落在 (0,140) 的样本，报告只声明二分规则有效。'),
    )


def freeze(force: bool = False) -> dict:
    STAGE_E.mkdir(parents=True, exist_ok=True)
    if RULE_PATH.exists() and not force:
        return read_json(RULE_PATH)
    doc = rule_doc()
    configs = {}
    for action in (SLOW_ACTION, FAST_ACTION):
        path = STAGE_E / f'config_{action:+.1f}.json'
        write_json(path, dict(action=[action, 0.], enabled=True, interval=56,
                              start_tick=102270, phase_end_tick=103290))
        configs[path.name] = sha256(path)
    doc['frozen_configs'] = configs
    write_json(RULE_PATH, doc)
    return doc


def close_events(stage_root: Path, entry_id: str, variant: str) -> dict:
    path = stage_root / entry_id / variant / 'close_trace.npz'
    if not path.exists():
        return {}
    trace = np.load(path)['close']
    started = np.flatnonzero(trace[:, 2] > 0.)
    if not started.size:
        return {}
    latch = int(trace[started[0], 0])
    return dict(latch_step=latch, gate_step=latch - 1, delta=latch - 1 - BASELINE_GATE_STEP)


def pre_latch_equal(stage_root: Path, entry_id: str, a: str, b: str) -> dict:
    pa = stage_root / entry_id / a / 'state.npz'
    pb = stage_root / entry_id / b / 'state.npz'
    if not (pa.exists() and pb.exists()):
        return dict(ok=None, reason='state missing')
    ea, eb = close_events(stage_root, entry_id, a), close_events(stage_root, entry_id, b)
    if not ea or not eb:
        return dict(ok=None, reason='no closing ramp')
    n = min(ea['latch_step'], eb['latch_step'])
    with np.load(pa) as sa, np.load(pb) as sb:
        qa, qb = sa['qpos'][:n], sb['qpos'][:n]
        va, vb = sa['qvel'][:n], sb['qvel'][:n]
    return dict(ok=bool(np.array_equal(qa, qb) and np.array_equal(va, vb)),
                steps_compared=int(n), qpos_equal=bool(np.array_equal(qa, qb)),
                qvel_equal=bool(np.array_equal(va, vb)),
                delta_a=ea['delta'], delta_b=eb['delta'],
                delta_equal=ea['delta'] == eb['delta'])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if args.freeze:
        doc = freeze(force=args.force)
        print(json.dumps({'rule': str(RULE_PATH), 'sha256': sha256(RULE_PATH),
                          'action_map': doc['action_map']}, ensure_ascii=False))
    if args.verify:
        rows = []
        for spec in specs():
            eid = spec['entry_id']
            pair = ('zero', 'fast1') if (STAGE / 'rules' / eid / 'zero').exists() else ('rule', 'fast1')
            if not (STAGE / 'rules' / eid / 'fast1').exists():
                continue
            check = pre_latch_equal(STAGE / 'rules', eid, *pair)
            check.update(entry_id=eid, pair='/'.join(pair))
            rows.append(check)
        write_json(STAGE_E / 'pre_latch_equivalence.json', rows)
        print(json.dumps(dict(pairs=len(rows), ok=sum(r.get('ok') is True for r in rows),
                              bad=[r['entry_id'] for r in rows if r.get('ok') is not True])))


if __name__ == '__main__':
    main()
