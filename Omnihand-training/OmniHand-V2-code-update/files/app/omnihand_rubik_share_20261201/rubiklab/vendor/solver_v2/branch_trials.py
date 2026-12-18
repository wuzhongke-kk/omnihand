"""Isolated MuJoCo branch evaluation at a verified skill boundary (Linux)."""
import hashlib
import json
import os
import sys
import time

import numpy as np


def fingerprint(state):
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode())
        h.update(np.asarray(state[key]).tobytes())
    return h.hexdigest()


def inspect_trials(directory, candidates, snapshot, save_progress, stopped):
    started = time.monotonic()
    fingerprint_start = fingerprint(snapshot())
    retained = []
    directory.mkdir()
    np.savez_compressed(directory / 'checkpoint.npz', **snapshot())

    def report(status, current=None, **extra):
        result = dict(status=status, checkpoint_sha256=fingerprint_start,
                      checkpoint_steps=round(float(snapshot()['integration'][0])*1000),
                      candidates=retained, candidate_running=current, candidate_total=len(candidates),
                      exploration_wall_s=round(time.monotonic()-started, 3), **extra)
        save_progress('branch_trials.json', result)
        return result

    for candidate in candidates:
        if stopped():
            raise RuntimeError('stop_requested')
        name = candidate['name']
        target_dir = directory / name
        target_dir.mkdir()
        report('exploring', name)
        sys.stdout.flush()
        sys.stderr.flush()
        start = time.monotonic()
        child = os.fork()
        if child == 0:
            return dict(candidate, directory=target_dir, fingerprint=fingerprint_start), None
        _, status = os.waitpid(child, 0)
        trial_path = target_dir / 'status.json'
        trial = json.loads(trial_path.read_text()) if trial_path.is_file() else {}
        retained.append(dict(name=name, skills=candidate.get('skills'),
                             solved=bool(status == 0 and trial.get('state')=='complete' and trial.get('solved')),
                             physics_steps=trial.get('total_physics'), failure=trial.get('failure'),
                             replans=len(trial.get('replans', [])),
                             worker_exit=os.waitstatus_to_exitcode(status),
                             wall_s=round(time.monotonic()-start, 3)))
        if fingerprint(snapshot()) != fingerprint_start:
            raise RuntimeError('branch trial changed the live checkpoint')
        if stopped():
            raise RuntimeError('stop_requested')
    passed = sorted((r for r in retained if r['solved']), key=lambda r:r['physics_steps'])
    if not passed:
        report('all_failed')
        raise RuntimeError('No isolated branch passed final verification')
    winner = next(c for c in candidates if c['name']==passed[0]['name'])
    return winner, report('verified_replay', selected=winner['name'],
                          predicted_total_steps=passed[0]['physics_steps'])


def dormant_checkpoint():
    """Keep a copy of the live solver in memory; run no physics until notified."""
    reader, writer = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        pid = os.fork()
    except BaseException:
        os.close(reader)
        os.close(writer)
        raise
    if pid == 0:
        os.close(writer)
        try:
            activate = os.read(reader, 1) == b'R'
        finally:
            os.close(reader)
        if not activate:
            os._exit(0)
        return None
    os.close(reader)
    return pid, writer


def release_checkpoint(holder, recover=False):
    pid, writer = holder
    try:
        if recover:
            os.write(writer, b'R')
    finally:
        os.close(writer)
    _, result = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(result)
