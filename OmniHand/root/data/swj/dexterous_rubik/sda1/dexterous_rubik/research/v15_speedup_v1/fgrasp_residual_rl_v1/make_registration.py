"""Generate registered runs for the F-window capture and restore validation."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from common import (BASELINE_REGISTRATION, BASELINE_RESULT, BASELINE_TRACE, CODE,
                    EXPERIMENTS, FROZEN_ENTRY, LOCAL_LIMIT_S, LOCAL_LIMIT_STEPS,
                    RUNS, read_json, sha256, write_json)

PRIOR = dict(physics_steps=2752082, wall_seconds=32635.94466269601, output_bytes=11624425)
ACCEPTANCE = dict(original_safety_limits_unchanged=True,
                  continuous_time0_no_state_restore=False,
                  original_per_interval_milestone_checks_retained=True,
                  final_54_facelets_and_10_tokens=False,
                  local_window_limit_s=LOCAL_LIMIT_S,
                  local_window_limit_steps=LOCAL_LIMIT_STEPS,
                  zero_residual_equivalence_required=True)
STORAGE_NOTE = ("用户 2026-11-19 指示：本轮运行产物写在 sda1 对应位置，"
                "避免 sda4 5 GiB 保护线；历史 018 证据仍按原 sda4 路径只读引用。")


def base(overrides: dict, *, identity_extra: dict | None = None) -> dict:
    cfg = copy.deepcopy(read_json(BASELINE_REGISTRATION))
    cfg.pop('terminal', None)
    cfg['experiment'] = 'v15_fgrasp_residual_rl'
    cfg['prior'] = dict(PRIOR)
    cfg['dynamic_launch_allowed'] = True
    cfg['acceptance'] = dict(ACCEPTANCE)
    cfg['cumulative_engineering_cap'] = dict(physics_steps=1000000, wall_seconds=72000,
                                             output_bytes=4294967296, training_steps=0,
                                             gpu_bytes=0)
    cfg['storage_partition_override'] = STORAGE_NOTE
    cfg['baseline_terminal'] = dict(run='baseline_all_occurrences018',
                                    result=str(BASELINE_RESULT),
                                    result_sha256=sha256(BASELINE_RESULT),
                                    trace=str(BASELINE_TRACE),
                                    trace_sha256=sha256(BASELINE_TRACE),
                                    physical_s=98.273, physics_steps=98273)
    cfg['frozen_entry'] = dict(path=str(FROZEN_ENTRY), sha256=sha256(FROZEN_ENTRY))
    cfg['frozen_runner'] = dict(path=str(CODE / 'frozen_local_runner.py'),
                                sha256=sha256(CODE / 'frozen_local_runner.py'),
                                note='逐行复制 all_occurrences.py，仅增加 snapshot 钩子；行为等价由连续对照复验。')
    cfg['snapshot_contract'] = dict(
        format='npz(integration=mjSTATE_INTEGRATION, command, tip_forces, chest/cartesian/support frames, local accumulators)',
        capture_rule='精确步号边界，先于该步控制；不允许在控制计划激活时抓取',
        restore_rule='mj_setState+mj_forward+mj_setState 刷新派生接触，不拼接位姿/速度/接触')
    identity = dict(cfg['identity'])
    identity[str(FROZEN_ENTRY)] = sha256(FROZEN_ENTRY)
    identity.update(identity_extra or {})
    cfg['identity'] = identity
    cfg.update(overrides)
    return cfg


def capture() -> dict:
    return base(dict(
        run='fgrasp_rl_capture018_f55', attempt='fgrasp_rl_capture018_f55',
        status='registered', authorization='用户 2026-11-19 批准开始阶段A；先做恢复与零扰动复验，训练前再报告算力。',
        output=str(RUNS / 'capture018_f55'),
        end_tick=136760,
        diagnostic_metrics_only=False,
        compact_delivery_trace=True,
        compact_diagnostic_keyframes=False,
        diagnostic_pose_stride_steps=40,
        sub100_timezero_chain=True,
        verified_prefix=read_json(BASELINE_REGISTRATION).get('verified_prefix'),
        budget=dict(new_physics_steps=140000, new_wall_seconds=1800.0,
                    output_max_bytes=67108864, free_floor_bytes=2147483648,
                    cpu_threads=1, host_memory_bytes=3221225472, gpu_bytes=0,
                    training_steps=0),
        purpose='连续复跑 018 到 70,726 步并在边界抓取无损快照；到边界即停。'))


def local_restore(index: int = 0) -> dict:
    seed = read_json(RUNS / 'entry_summary.json')['seed']
    name = f'fgrasp_rl_local_restore{index:03d}'
    return base(dict(
        run=name, attempt=name,
        status='registered', authorization='用户 2026-11-19 批准开始阶段A；零扰动局部复验。',
        output=str(RUNS / f'local_restore{index:03d}'),
        end_tick=106055,
        diagnostic_seed=seed,
        U2_same_grip_quarters=False,
        L2_same_grip_quarters=False,
        diagnostic_metrics_only=False,
        compact_delivery_trace=True,
        compact_diagnostic_keyframes=False,
        diagnostic_pose_stride_steps=40,
        sub100_timezero_chain=False,
        verified_prefix=None,
        budget=dict(new_physics_steps=20000, new_wall_seconds=600.0,
                    output_max_bytes=33554432, free_floor_bytes=2147483648,
                    cpu_threads=1, host_memory_bytes=3221225472, gpu_bytes=0,
                    training_steps=0),
        purpose='从边界 55 无损快照恢复，零残差固定规则跑 56–58 局部窗口。'))


def local_seed_only() -> dict:
    seed = read_json(RUNS / 'entry_summary.json')['seed']
    return base(dict(
        run='fgrasp_rl_local_seedonly000', attempt='fgrasp_rl_local_seedonly000',
        status='registered', authorization='用户 2026-11-19 批准开始阶段A；仅用于量化缺失内部状态的偏差。',
        output=str(RUNS / 'local_seedonly000'),
        end_tick=106055,
        diagnostic_seed=seed,
        U2_same_grip_quarters=False,
        L2_same_grip_quarters=False,
        diagnostic_metrics_only=False,
        compact_delivery_trace=True,
        compact_diagnostic_keyframes=False,
        diagnostic_pose_stride_steps=40,
        sub100_timezero_chain=False,
        verified_prefix=None,
        budget=dict(new_physics_steps=20000, new_wall_seconds=600.0,
                    output_max_bytes=33554432, free_floor_bytes=2147483648,
                    cpu_threads=1, host_memory_bytes=3221225472, gpu_bytes=0,
                    training_steps=0),
        purpose='只用冻结入口的 qpos/qvel/ctrl 种子恢复，作为“缺失内部状态”对照。'))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', choices=['capture', 'restore', 'seedonly', 'all'], default='all')
    ap.add_argument('--start-index', type=int, default=0)
    args = ap.parse_args()
    targets = {'capture': [('fgrasp_rl_capture018_f55', capture)],
               'restore': [(f'fgrasp_rl_local_restore{index:03d}', lambda index=index: local_restore(index))
                           for index in range(args.start_index, args.start_index + 3)],
               'seedonly': [('fgrasp_rl_local_seedonly000', local_seed_only)]}
    chosen = list(targets) if args.which == 'all' else [args.which]
    for key in chosen:
        for name, factory in targets[key]:
            cfg = factory()
            write_json(EXPERIMENTS / f'{name}_registration.json', cfg)
            print('wrote', EXPERIMENTS / f'{name}_registration.json')


if __name__ == '__main__':
    main()
