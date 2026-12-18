"""Rebuild from the supplied CAD; do not edit or use another A3 revision."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import xacro

ROOT = Path(__file__).resolve().parents[2]
ARM_SUFFIXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def config(path=None):
    settings = json.loads(Path(path or ROOT / "config/robot.json").read_text())
    for key in ("a3_model", "a3_urdf", "omnihand_assets"):
        settings[key] = str(ROOT / settings[key])
    return settings


def text(x):
    return " ".join(f"{v:.12g}" for v in np.asarray(x).ravel())


def sub(p, tag, **attrs):
    return ET.SubElement(p, tag, {k: str(v) for k, v in attrs.items()})


def pose(node):
    if node is None:
        return np.zeros(3), np.array([1., 0, 0, 0])
    xyz = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
    rpy = np.fromstring(node.get("rpy", "0 0 0"), sep=" ")
    return xyz, np.roll(Rotation.from_euler("xyz", rpy).as_quat(), 1)


def hand_urdf(assets, side, build):
    dest = build / "hand_xacro"
    shutil.copytree(assets / "urdf/xacro", dest, dirs_exist_ok=True)
    for p in dest.glob("*.xacro"):
        p.write_text(p.read_text().replace("$(find omnihand_description)/urdf/xacro", str(dest)))
    doc = xacro.process_file(str(dest / f"omnihand_{side}.xacro"))
    root = ET.fromstring(doc.toxml())
    ET.ElementTree(root).write(build / f"omnihand_{side}.urdf")
    return root


def attach_hand(scene, cfg, side, build, limits):
    prefix = "L" if side == "left" else "R"
    assets = Path(cfg["omnihand_assets"])
    root = hand_urdf(assets, side, build)
    links = {x.get("name"): x for x in root.findall("link")}
    children = {}
    for j in root.findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j)
    materials = {m.get("name"): m.find("color").get("rgba") for m in root.findall("material") if m.find("color") is not None}
    asset, actuator, equality = (scene.find(t) for t in ("asset", "actuator", "equality"))
    flange = scene.find(f".//body[@name='{side}_wrist_yaw_Link']")
    # The original palm must be removed, including its mass contribution.
    for g in list(flange.findall("geom")):
        if g.get("mesh") == f"{side}_hand_palm_Link":
            flange.remove(g)
    # A3's MJCF fuses its stock palm into the wrist inertia. Restore the bare
    # wrist from the same T2 URDF before adding OmniHand, avoiding double mass.
    bare = ET.parse(cfg["a3_urdf"]).find(f"link[@name='{side}_wrist_yaw_Link']/inertial")
    p, q = pose(bare.find("origin"))
    assert np.allclose(q, [1, 0, 0, 0])
    a = bare.find("inertia").attrib
    inertial = flange.find("inertial")
    inertial.attrib.clear()
    inertial.attrib.update(pos=text(p), mass=bare.find("mass").get("value"), fullinertia=text([float(a[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]))
    wrapper = sub(flange, "body", name=f"{side[0]}_wrist", pos=text(cfg["mounts"][side]["pos"]), quat=text(cfg["mounts"][side]["quat"]))

    def visit(name, parent, joint=None):
        link = links[name]
        p, q = pose(joint.find("origin") if joint is not None else None)
        b = sub(parent, "body", name=name, pos=text(p), quat=text(q))
        inertia = link.find("inertial")
        if inertia is not None:
            p, q = pose(inertia.find("origin"))
            R = Rotation.from_quat(np.roll(q, -1)).as_matrix()
            a = {k: float(v) for k, v in inertia.find("inertia").attrib.items()}
            I = R @ np.array([[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]], [a["ixz"], a["iyz"], a["izz"]]]) @ R.T
            sub(b, "inertial", pos=text(p), mass=inertia.find("mass").get("value"), fullinertia=text([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))
        if joint is not None and joint.get("type") == "revolute":
            n = joint.get("name")
            lim = joint.find("limit")
            low, high = float(lim.get("lower")), float(lim.get("upper"))
            sub(b, "joint", name=n, type="hinge", axis=joint.find("axis").get("xyz"), range=text([low, high]), damping=".015", armature=".00002")
            limits[n] = dict(lower=low, upper=high, effort=float(lim.get("effort")), velocity=float(lim.get("velocity")))
            mimic = joint.find("mimic")
            if mimic is not None:
                multiplier, offset = float(mimic.get("multiplier", "1")), float(mimic.get("offset", "0"))
                attrs = dict(name=n + "_mimic", joint1=n, joint2=mimic.get("joint"), polycoef=text([offset, multiplier, 0, 0, 0]), solref=text(cfg.get("mimic_solref", [.002, 1])))
                if "mimic_solimp" in cfg:
                    attrs["solimp"] = text(cfg["mimic_solimp"])
                sub(equality, "joint", **attrs)
                limits[n]["mimic"] = dict(joint=mimic.get("joint"), multiplier=multiplier, offset=offset)
            else:
                sub(actuator, "position", name=n + "_drive", joint=n, kp=cfg["hand_kp"], kv=cfg["hand_kv"], forcerange=text([-limits[n]["effort"], limits[n]["effort"]]), ctrlrange=text([low, high]))
        for kind in ("visual", "collision"):
            for i, geometry in enumerate(link.findall(kind)):
                p, q = pose(geometry.find("origin"))
                shape = list(geometry.find("geometry"))[0]
                attrs = dict(name=f"{kind}_{name}_{i}", pos=text(p), quat=text(q), mass="0", group="1" if kind == "visual" else "3", contype="0" if kind == "visual" else "2", conaffinity="0" if kind == "visual" else "7")
                if shape.tag == "mesh":
                    filename = Path(shape.get("filename")).name
                    if asset.find(f"mesh[@name='omni_{filename}']") is None:
                        shutil.copy2(assets / "meshes" / filename, build / "meshes" / ("omni_" + filename))
                        sub(asset, "mesh", name="omni_" + filename, file="omni_" + filename)
                    attrs.update(type="mesh", mesh="omni_" + filename)
                elif shape.tag == "box":
                    attrs.update(type="box", size=text(np.fromstring(shape.get("size"), sep=" ") / 2))
                elif shape.tag == "cylinder":
                    attrs.update(type="cylinder", size=text([float(shape.get("radius")), float(shape.get("length")) / 2]))
                elif shape.tag == "sphere":
                    attrs.update(type="sphere", size=shape.get("radius"))
                else:
                    raise ValueError(shape.tag)
                mat = geometry.find("material")
                attrs["rgba"] = materials.get(mat.get("name") if mat is not None else "", ".3 .4 .5 1") if kind == "visual" else ".3 .5 .7 .25"
                if kind == "collision":
                    attrs.update(friction=text(cfg["finger_friction"]), priority="2", condim="6", solref=".004 1", solimp=".95 .999 .001")
                sub(b, "geom", **attrs)
        for finger in FINGERS:
            if name == f"{prefix}_{finger}_dip":
                # Points lie on the provided cylinder pad, not an added contact sphere.
                pad = [.011, -.0134 if side == "left" else .0134, -.0026] if finger == "thumb" else [.007, 0, .025]
                sub(b, "site", name=f"{side[0]}_{finger}_grip", pos=text(pad), size=".0015", group="4")
        for j in children.get(name, []):
            visit(j.find("child").get("link"), b, j)

    visit(prefix + "_palm", wrapper)
    # Ignore CAD overlaps within each assembled hand only; hands still collide
    # with the other hand, arms, torso and cube through the masks above.
    bodies = [x.get("name") for x in wrapper.iter("body")]
    contact = scene.find("contact")
    for i, a in enumerate(bodies):
        for b in bodies[i + 1:]:
            sub(contact, "exclude", body1=a, body2=b)


def build(config_path=None):
    cfg = config(config_path)
    build = ROOT / "build"
    (build / "meshes").mkdir(parents=True, exist_ok=True)
    a3 = Path(cfg["a3_model"])
    scene = ET.parse(a3).getroot()
    scene.set("model", "A3 T2 + OmniHand 2025 — Dex Rubik")
    scene.find("compiler").attrib.update(meshdir="meshes", autolimits="true")
    scene.find("option").attrib.update(timestep=str(cfg["timestep"]), integrator="implicitfast", solver="Newton", iterations="60", gravity="0 0 -9.81", cone="elliptic", impratio="100", noslip_iterations="5")
    if cfg.get("exact_constraint_diagonal", False):
        flag = scene.find("option/flag")
        if flag is None:
            flag = sub(scene.find("option"), "flag")
        flag.set("diagexact", "enable")
    for tag in ("sensor", "actuator", "contact", "equality", "keyframe"):
        node = scene.find(tag)
        if node is not None:
            scene.remove(node)
    actuator = sub(scene, "actuator")
    sub(scene, "contact")
    sub(scene, "equality")
    for mesh in scene.findall("asset/mesh"):
        src = (a3.parent / mesh.get("file")).resolve()
        shutil.copy2(src, build / "meshes" / ("a3_" + src.name))
        mesh.set("file", "a3_" + src.name)
    urdf = ET.parse(cfg["a3_urdf"]).getroot()
    limits = {j.get("name"): {k: float(v) for k, v in j.find("limit").attrib.items()} for j in urdf.findall("joint") if j.find("limit") is not None}
    active = {f"{s}_{suffix}_joint" for s in ("left", "right") for suffix in ARM_SUFFIXES}
    for b in scene.findall(".//body"):
        for j in list(b.findall("joint")):
            n = j.get("name")
            if n not in active:
                b.remove(j)
            else:
                i = ARM_SUFFIXES.index(n.removeprefix("left_").removeprefix("right_").removesuffix("_joint"))
                j.set("range", text([limits[n]["lower"], limits[n]["upper"]]))
                effort = limits[n]["effort"]
                sub(actuator, "position", name=n + "_drive", joint=n, kp=cfg["arm_kp"][i], kv=cfg["arm_kv"][i], forcerange=text([-effort, effort]), ctrlrange=j.get("range"))
        for g in b.findall("geom"):
            if g.get("class") == "collision":
                g.attrib.update(contype="1", conaffinity="7", group="3")
    limits = {n: v for n, v in limits.items() if n in active}
    for side in ("left", "right"):
        attach_hand(scene, cfg, side, build, limits)
        # These two CAD housings are part of the same wrist mechanism and
        # intersect at their designed bearing; the intermediate pitch body
        # has no collision geom, so MuJoCo's direct-parent filter misses them.
        sub(scene.find("contact"), "exclude", body1=f"{side}_wrist_roll_Link", body2=f"{side}_wrist_yaw_Link")
    # Import the exact passive articulated cube from the published code.
    import importlib.util
    spec = importlib.util.spec_from_file_location("upstream_cube_builder", ROOT / "upstream/source/build_scene.py")
    module = importlib.util.module_from_spec(spec)
    import sys, types
    shim = types.ModuleType("robot_model")
    shim.ROOT, shim.BUILD, shim.sub, shim.robot_xml = ROOT, build, sub, lambda: scene
    old = sys.modules.get("robot_model")
    sys.modules["robot_model"] = shim
    from . import cube
    old_cube = sys.modules.get("cube")
    sys.modules["cube"] = cube
    try:
        spec.loader.exec_module(module)
        cubexml = module.cube_xml()
    finally:
        for name, prev in (("robot_model", old), ("cube", old_cube)):
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
    for d in cubexml.find("default"):
        scene.find("default").append(copy.deepcopy(d))
    for a in cubexml.find("asset"):
        if a.tag == "mesh":
            shutil.copy2(Path(a.get("file")), build / "meshes/roundcube.msh")
            a.set("file", "roundcube.msh")
        scene.find("asset").append(copy.deepcopy(a))
    core = copy.deepcopy(cubexml.find("worldbody/body"))
    core.set("pos", text(cfg["cube_center"]))
    for g in core.iter("geom"):
        if g.get("contype") != "0":
            g.attrib.update(contype="4", conaffinity="7")
    scene.find("worldbody").append(core)
    visual = scene.find("visual")
    global_visual = visual.find("global")
    if global_visual is None:
        global_visual = sub(visual, "global")
    global_visual.attrib.update(offwidth="1280", offheight="720")
    sub(scene.find("worldbody"), "light", pos="1 -1 3", dir="-.3 .3 -1", diffuse=".8 .8 .8")
    ET.indent(scene)
    path = build / "scene.xml"
    ET.ElementTree(scene).write(path, encoding="utf-8")
    m = mujoco.MjModel.from_xml_path(str(path))
    source_paths = [a3, Path(cfg["a3_urdf"])] + sorted(Path(cfg["omnihand_assets"]).rglob("*.xacro"))
    source_paths += sorted((a3.parent.parent / "meshes").glob("*.STL"))
    source_paths += sorted((Path(cfg["omnihand_assets"]) / "meshes").glob("*.STL"))
    source_paths += sorted((ROOT / "assets/vendor/robogym").glob("*"))
    manifest = dict(robot="A3_ULTRA_T2D0 + OmniHand T2_1 (2025)", nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody, fixed_base=True, controller_dof=34, passive_hand_dof=12, limits=limits, configuration=cfg, sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})
    (build / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    assert m.nu == 34, f"expected 14 arm + 20 active finger actuators; got {m.nu}"
    assert m.neq == 12
    assert not any((m.joint(int(j)).name or "").startswith("cube:") for j in m.actuator_trnid[:, 0])
    saved = ROOT / "assets/calibration"
    if (saved / "metadata.json").exists():
        metadata = json.loads((saved / "metadata.json").read_text())
        if metadata["scene_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest():
            shutil.copy2(saved / metadata.get('initial_file','hold_initial.npz'), build / "initial.npz")
            (build / "initial_scene.sha256").write_text(metadata["scene_sha256"] + "\n")
    return path, manifest
