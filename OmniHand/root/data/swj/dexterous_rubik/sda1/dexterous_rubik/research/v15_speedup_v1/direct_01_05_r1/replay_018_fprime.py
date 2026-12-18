"""Advance from the exact 01 output using only 018's recorded motor controls."""
import hashlib
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / 'registration_replay_fprime.json').read_text())
for path, expected_sha in cfg['identity'].items():
    with open(path, 'rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected_sha:
            raise RuntimeError(f'Changed input: {path}')
sys.path.insert(0, cfg['backend'] + '/src')
from a3_rubik.control import Controller
from a3_rubik.cube import CubeState, facelets, logical_cubies
from a3_rubik.passive import install_detents
from snapshot_io import load_snapshot, refresh

out = Path(cfg['output'])
out.mkdir(exist_ok=False)
m = mujoco.MjModel.from_binary_path(cfg['model'])
d = mujoco.MjData(m)
c = Controller(m, d)
cube = CubeState(m)
install_detents(m, c.cfg['passive_detent'], guide_stiffness=c.cfg['passive_axis_guide'])
with np.load(cfg['initial']) as initial:
    for side in ('l', 'r'):
        for label, point in zip(('thumb','index'), initial[f'{side}_contact_sites']):
            m.site_pos[m.site(f'{side}_{label}_grip').id] = point
source, meta = load_snapshot(Path(cfg['source']))
refresh(m, d, source['integration'])
start, layer_start = cube.decode(d, tolerance_deg=3.)
if start != facelets(logical_cubies(meta['chest_history']))[0]:
    raise RuntimeError('Incorrect facelets at start')
expected = facelets(logical_cubies(meta['chest_history'] + " F'"))[0]
limits = list(c.limits)
dofs = [m.joint(name).dofadr[0] for name in limits]
vmax = np.asarray([c.limits[name]['velocity'] for name in limits])
peak = 0.
reason = None
steps = 0
t0 = time.monotonic()
with np.load(HERE/'measured_fprime_segment.npz') as seg:
    assert len(seg['control']) == cfg['physical_steps_cap']
    for commands in seg['control']:
        if (out/'stop_requested.json').exists() or time.monotonic()-t0 > 90:
            reason = 'stop_requested_or_wall'
            break
        d.ctrl[:] = commands
        mujoco.mj_step(m, d)
        steps += 1
        peak = max(peak, float(np.max(np.abs(d.qvel[dofs])/vmax)))
        if peak > 1.05:
            reason = 'native_speed'
            break
    final, layer = cube.decode(d, tolerance_deg=3.)
    position_max_difference = float(np.max(np.abs(d.qpos-seg['qpos'])))
    velocity_max_difference = float(np.max(np.abs(d.qvel-seg['qvel'])))
record = dict(passed=reason is None and final==expected and steps==cfg['physical_steps_cap'],
              reason=reason or ('final_facelets' if final!=expected else None),
              source_step=meta['step'], physical_steps=steps, expected=expected, actual=final,
              native_speed_peak=peak, ending_layer_error_deg=layer,
              original_boundary_qpos_max_difference=position_max_difference,
              original_boundary_qvel_max_difference=velocity_max_difference,
              wall_seconds=time.monotonic()-t0, training_steps=0)
(out/'result.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record))
