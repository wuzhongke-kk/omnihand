"""Render recorded dynamics or the explicitly labelled initial geometry."""
import json
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from .model import ROOT


def _default_grasp(model, data):
    path = ROOT / 'config/solve.json'
    profile = json.loads(path.read_text()) if path.exists() else {}
    path = ROOT / profile.get('initial_grasp', 'build/initial.npz')
    with np.load(path, allow_pickle=False) as grasp:
        data.qpos[:] = grasp['qpos']
        for side in ('l', 'r'):
            key = side + '_contact_sites'
            if key in grasp:
                for finger, point in zip(('thumb', 'index'), grasp[key]):
                    model.site_pos[model.site(f'{side}_{finger}_grip').id] = point
    return 'chest_program' in profile


def render(out=None, frame=0, destination=None, close=False):
    mujoco.set_mjcb_passive(None)
    m = (mujoco.MjModel.from_binary_path(str(Path(out)/'model.mjb')) if out else
         mujoco.MjModel.from_xml_path(str(ROOT / "build/scene.xml")))
    d = mujoco.MjData(m)
    chest = False
    if out:
        raw = np.load(Path(out) / "raw.npz")
        states=raw['qpos'];frame=frame if frame>=0 else len(states)+frame
        d.qpos[:] = states[frame]
        label = f"A3 + OmniHand | recorded dynamics | t={frame * m.opt.timestep:.3f}s"
    else:
        chest = _default_grasp(m, d)
        label = "A3 + OmniHand | initial geometry (not a solved rollout)"
    mujoco.mj_forward(m, d)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = d.xpos[m.body('cube:middle').id] if close else [.15, 0, 1.15]
    camera.distance = .60 if close else 2.7
    camera.azimuth, camera.elevation = 225, -30 if close else -15
    if chest and not close:
        camera.lookat[:] = [.13, 0., 1.47]
        camera.distance = 1.38
        camera.azimuth, camera.elevation = 166., -6.
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    option.sitegroup[:] = 0
    with mujoco.Renderer(m, height=720, width=1280) as renderer:
        renderer.update_scene(d, camera=camera, scene_option=option)
        im = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, 1280, 30), fill=(20, 26, 32))
    draw.text((12, 8), label, fill="white")
    destination = Path(destination or ROOT / "build" / ("close.png" if close else "preview.png"))
    im.save(destination)
    return destination


def video(out, destination=None, fps=25, speed=1.):
    import imageio.v2 as imageio
    out = Path(out)
    with np.load(out / "raw.npz") as raw:
        states = raw["qpos"]
    mujoco.set_mjcb_passive(None)
    m = mujoco.MjModel.from_binary_path(str(out / "model.mjb"))
    d = mujoco.MjData(m)
    report = json.loads((out / "report.json").read_text())
    event_path=out/'events.json'
    completed=[e for e in json.loads(event_path.read_text()) if e['kind']=='completed move'] if event_path.exists() else []
    center = np.array(report["initial_center"])
    cameras = []
    for close in (False, True):
        camera = mujoco.MjvCamera()
        camera.lookat[:] = center if close else [.15, 0, 1.15]
        camera.distance = .48 if close else 2.5
        camera.azimuth, camera.elevation = (270, -30) if close else (210, -16)
        cameras.append(camera)
    motion_path = out / 'motion.json'
    if motion_path.is_file() and json.loads(motion_path.read_text()).get('anatomical_ik'):
        # Keep both elbows and both wrists visible together during handovers.
        cameras[0].lookat[:] = [.14, 0., 1.38]
        cameras[0].distance = 1.55
        cameras[0].azimuth, cameras[0].elevation = 158, -10
    chest = 'chest_workspace' in report
    if chest:
        # Render-only model copy. A large floor reflection and 4096-pixel
        # shadow maps obscure small finger details in two simultaneous views.
        m.vis.quality.shadowsize = 768
        m.vis.quality.offsamples = 2
        root = m.body('cube:middle').id
        roll_indices = [m.joint(f'{side}_wrist_roll_joint').qposadr[0] for side in ('left', 'right')]
        anchors = [[m.joint(f'{side}_{part}_joint').id for part in ('elbow', 'wrist_pitch')]
                   for side in ('left', 'right')]
        palms = [m.body(side + '_palm').id for side in 'LR']
        knuckles = [[m.body(f'{side}_{digit}_abad').id for digit in ('index', 'middle', 'ring', 'pinky')]
                    for side in 'LR']
        for camera, azimuth in zip(cameras, (166., 100.)):
            camera.lookat[:] = [.13, 0., 1.47]
            camera.distance = 1.38
            camera.azimuth, camera.elevation = azimuth, -6.
    option = mujoco.MjvOption();option.geomgroup[3] = 0;option.sitegroup[:] = 0
    destination = Path(destination or out / "preview.mp4")
    if speed<=0:raise ValueError('video speed must be positive')
    stride = max(1,round(speed / (fps * m.opt.timestep)))
    frames = list(range(0, len(states), stride))
    # The last verified move can land between regular video frames.
    if frames[-1] != len(states) - 1:
        frames.append(len(states) - 1)
    with mujoco.Renderer(m, height=480, width=640) as renderer, imageio.get_writer(str(destination), fps=fps, codec="libx264", quality=8, macro_block_size=16) as writer:
        for frame in frames:
            d.qpos[:] = states[frame];mujoco.mj_forward(m, d)
            if not chest:
                cameras[1].lookat[:]=d.xpos[m.body('cube:middle').id]
            views = []
            for camera in cameras:
                renderer.update_scene(d, camera=camera, scene_option=option)
                if chest:
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                views.append(renderer.render().copy())
            im = Image.fromarray(np.concatenate(views, axis=1))
            draw = ImageDraw.Draw(im)
            draw.rectangle((0, 0, 1280, 30), fill=(20, 26, 32))
            label = f"A3 + OmniHand | recorded dynamics | t={frame * m.opt.timestep:.2f}s | playback={speed:g}x | final_solved={report['physical_solved']}"
            draw.text((10, 8), label, fill="white")
            if chest:
                draw.rectangle((0, 0, 1280, 30), fill=(20, 26, 32))
                draw.text((10, 8), f'Front view  |  t = {frame*m.opt.timestep:.2f} s  |  {speed:g}x', fill='white')
                draw.text((650, 8), f'Side view  |  cube height = {d.xpos[root, 2]:.3f} m', fill='white')
            moves=[e['move'] for e in completed if e['t']<=frame*m.opt.timestep+1e-8]
            draw.rectangle((0,450,1280,480),fill=(20,26,32))
            draw.text((10,460),f"Verified moves {len(moves)}/10: {' '.join(moves)}",fill='white')
            if chest:
                left, right = np.degrees(d.qpos[roll_indices])
                elbow, wrist = d.xanchor[anchors].transpose(1, 0, 2)
                forearm, palm = wrist - elbow, d.xpos[knuckles].mean(axis=1) - d.xpos[palms]
                bend = np.degrees(np.arctan2(np.linalg.norm(np.cross(forearm, palm), axis=1),
                                             (forearm * palm).sum(axis=1)))
                draw.text((650, 460), f'Bend (deg)   L {bend[0]:.0f}  R {bend[1]:.0f}       '
                                      f'Axial roll (deg)   L {left:+.0f}  R {right:+.0f}', fill='white')
            writer.append_data(np.asarray(im))
    return destination


def view():
    import mujoco.viewer
    m = mujoco.MjModel.from_xml_path(str(ROOT / "build/scene.xml"))
    d = mujoco.MjData(m)
    _default_grasp(m, d)
    d.ctrl[:] = d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]]
    mujoco.mj_forward(m, d)
    mujoco.viewer.launch(model=m, data=d)
