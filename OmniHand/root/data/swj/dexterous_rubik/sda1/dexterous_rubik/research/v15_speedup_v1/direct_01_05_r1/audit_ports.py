"""Read frozen integration snapshots and check both proposed downstream geometries."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path('/data/sda1/dexterous_rubik')
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OLD = BASE / 'direct_01_entry_r7_cont100k001'
BACKEND = BASE / 'baseline_diagnostic_continue'
sys.path[:0] = [str(BACKEND / 'src'), str(OLD)]
from a3_rubik.control import Controller
from a3_rubik.cube import CubeState, facelets, logical_cubies
from a3_rubik.mission import PlanningFailure, SolveMission
from a3_rubik.passive import install_detents
from snapshot_io import load_snapshot, refresh


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


MODEL = ROOT / 'runs/v15_speedup_v1/p0_baseline/rollouts/diagnostic_001/model.mjb'
INITIAL = BACKEND / 'assets/calibration/middle-layer-brace.npz'
CASES = {
    '01_to_05_F': (OLD / 'skill01_exit_F_snapshot.npz', 'F', False),
    '01_to_05_U': (OLD / 'skill01_exit_U_snapshot.npz', 'U', True),
    '05_to_01_Fprime': (HERE / 'six_face_standard_ports_capture001/018_turn_08_snapshot.npz', 'U', None),
    '05_to_01_U': (HERE / 'six_face_standard_ports_capture001/018_turn_15_snapshot.npz', 'F', None),
    'reference_05_Uprime': (next(HERE.glob('six_face_r1_P08_Uprime_export_001_isolated/*/turn_entry_snapshot.npz')), 'U', False),
    'reference_05_D': (next(HERE.glob('six_face_r1_P08_D_contract001_isolated/*/turn_entry_snapshot.npz')), 'D', True),
}
OUT = ROOT / 'runs/v15_speedup_v1/direct_01_05_admission001'
KNOWN = json.loads((OLD / 'registration.json').read_text())
MANIFEST = json.loads((OUT / 'registration.json').read_text())
for name, expected in MANIFEST['identity'].items():
    if sha(Path(name)) != expected:
        raise RuntimeError(f'Frozen input changed: {name}')


def inspect(path, face, clockwise):
    model = mujoco.MjModel.from_binary_path(str(MODEL))
    data = mujoco.MjData(model)
    ctrl = Controller(model, data)
    cube = CubeState(model)
    install_detents(model, ctrl.cfg['passive_detent'], guide_stiffness=ctrl.cfg['passive_axis_guide'])
    with np.load(INITIAL) as initial:
        for side in ('l', 'r'):
            for finger, point in zip(('thumb','index'),initial[f'{side}_contact_sites']):
                model.site_pos[model.site(f'{side}_{finger}_grip').id] = point
    arrays, meta = load_snapshot(path)
    refresh(model, data, arrays['integration'])
    expected = facelets(logical_cubies(meta['chest_history']))[0]
    stickers, layer = cube.decode(data, tolerance_deg=3.)
    if stickers != expected:
        raise RuntimeError(f'Facelets mismatch: {path}')
    center = data.xpos[cube.root].copy()
    orientation = data.xmat[cube.root].reshape(3,3).copy()
    wrists = [model.body(f'{side}_wrist').id for side in ('l','r')]
    contacts = np.zeros(4)
    force = np.zeros(6)
    names = [model.body(int(body)).name or '' for body in model.geom_bodyid]
    for i, contact in enumerate(data.contact):
        pa, pb = [names[g] for g in contact.geom]
        if pa.startswith('cube:') == pb.startswith('cube:'):
            continue
        robot = pb if pa.startswith('cube:') else pa
        for j, pref in enumerate(('L_thumb_', 'L_index_', 'R_thumb_', 'R_index_')):
            if robot.startswith(pref):
                mujoco.mj_contactForce(model, data, i, force)
                contacts[j] += max(0., force[0])
    mission = SolveMission(SimpleNamespace(m=model, d=data, control=ctrl, cube=cube, target=data.qpos.copy()), None)
    reason = None
    count = None
    if clockwise is not None:
        try:
            count = len(mission.stroke_path(face, clockwise))
        except PlanningFailure as exc:
            reason = str(exc)
    return dict(file=str(path), completed=meta['completed'], step=meta['step'],
                next_face=face, clockwise=clockwise, layer_error_deg=layer,
                loads_n=contacts.tolist(), cube_xyz_m=center.tolist(),
                cube_xyzw=Rotation.from_matrix(orientation).as_quat().tolist(),
                wrist_cube_xyz_m=((data.xpos[wrists]-center)@orientation).tolist(),
                arc_samples=count, arc_failure=reason,
                carry_geometric_test='requires right release first' if clockwise is None else None)


result = {label: inspect(*case) for label,case in CASES.items()}
temp = OUT / 'ports.partial.json'
temp.write_text(json.dumps(result, indent=2))
temp.replace(OUT / 'ports.json')
for name, row in result.items():
    print(name, row['step'], np.round(row['loads_n'], 2), row['arc_samples'], row['arc_failure'])
