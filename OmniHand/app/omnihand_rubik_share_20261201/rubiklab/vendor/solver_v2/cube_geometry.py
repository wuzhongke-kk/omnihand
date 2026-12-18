"""Resize the articulated cube in a compiled OmniHand MuJoCo model."""
import mujoco
import numpy as np


def resize_cube(model, edge_mm):
    if not np.isfinite(edge_mm) or edge_mm <= 0:
        raise ValueError("Cube edge must be a positive finite length")

    root = model.body("cube:middle").id
    is_cube = np.array([model.body(i).name.startswith("cube:") for i in range(model.nbody)])
    children = is_cube.copy()
    children[root] = False
    geoms = is_cube[model.geom_bodyid]
    joints = is_cube[model.jnt_bodyid] & (
        (model.jnt_type == mujoco.mjtJoint.mjJNT_BALL)
        | (model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    )
    mesh = model.mesh("cube:rounded_cube").id
    vertices = slice(model.mesh_vertadr[mesh], model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh])
    if not np.all(geoms[model.geom_dataid == mesh]):
        raise ValueError("Cube mesh is shared by a non-cube geom")

    # Measure the settled cube in its own coordinate system using sticker faces.
    stickers = np.flatnonzero([model.geom(i).name.startswith("sticker_cube:")
                               for i in range(model.ngeom)])
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    world_to_cube = data.xmat[root].reshape(3, 3).T
    centers = (data.geom_xpos[stickers] - data.xpos[root]) @ world_to_cube.T
    orientations = world_to_cube @ data.geom_xmat[stickers].reshape(-1, 3, 3)
    half_extents = (np.abs(orientations) @ model.geom_size[stickers, :, None])[..., 0]
    edges = (centers + half_extents).max(axis=0) - (centers - half_extents).min(axis=0)
    if not np.allclose(edges, edges[0], atol=1e-8, rtol=0):
        raise ValueError(f"Original cube edge lengths differ: {edges}")
    scale = edge_mm / (1000 * edges[0])

    model.body_pos[children] *= scale
    model.body_ipos[is_cube] *= scale
    # Retain the measured/registered mass, adjusting inertia for the new radii.
    model.body_inertia[is_cube] *= scale**2
    model.jnt_pos[joints] *= scale
    model.site_pos[is_cube[model.site_bodyid]] *= scale
    model.site_size[is_cube[model.site_bodyid]] *= scale
    model.geom_pos[geoms] *= scale
    model.geom_size[geoms] *= scale
    model.geom_aabb[geoms] *= scale
    model.geom_rbound[geoms] *= scale

    model.mesh_vert[vertices] *= scale
    model.mesh_pos[mesh] *= scale
    model.mesh_scale[mesh] *= scale
    mesh_bvh = slice(model.mesh_bvhadr[mesh], model.mesh_bvhadr[mesh] + model.mesh_bvhnum[mesh])
    if model.mesh_bvhnum[mesh]:
        model.bvh_aabb[mesh_bvh] *= scale
    for body in np.flatnonzero(is_cube & (model.body_bvhnum > 0)):
        start = model.body_bvhadr[body]
        model.bvh_aabb[start:start + model.body_bvhnum[body]] *= scale

    mujoco.mj_setConst(model, data)
    return 1000 * edges[0]


def fit_entry_grip(controller, data, cube_root, closed_hand, target, edge_change_mm):
    """Update the initial two-finger pinch for the resized cube at time zero."""
    model = controller.m
    cube_rotation = data.xmat[cube_root].reshape(3, 3).copy()
    for side in ('l', 'r'):
        sites = [model.site(f'{side}_{finger}_grip').id for finger in ('thumb', 'index')]
        points = data.site_xpos[sites].copy()
        span = cube_rotation.T @ (points[1] - points[0])
        axis = int(np.argmax(np.abs(span)))
        advance = cube_rotation[:, axis] * np.sign(span[axis]) * edge_change_mm / 2000
        fitted, error = controller.fit_points(side, points + [advance, -advance],
                                               data.qpos, arm=False)
        if error > .00025:
            raise ValueError(f"{side} initial grip fit error is {error * 1000:.2f} mm")
        hand = controller.handq[side]
        delta = fitted[hand] - data.qpos[hand]
        lo, hi = controller.qbounds(hand)
        target[hand] = np.clip(target[hand] + delta, lo, hi)
        # Regrasp uses a position target without the snapshot's contact preload.
        # Bring its nominal pad opening back inside the collision surface.
        clearance = np.sign(edge_change_mm) * min(abs(edge_change_mm) / 4000, .0006)
        preload = cube_rotation[:, axis] * np.sign(span[axis]) * clearance
        regrasp, error = controller.fit_points(
            side, points + [advance + preload, -advance - preload], data.qpos, arm=False,
        )
        if error > .00025:
            raise ValueError(f"{side} regrasp fit error is {error * 1000:.2f} mm")
        closed_hand[side] = np.clip(closed_hand[side] + regrasp[hand] - data.qpos[hand], lo, hi)
        data.qpos[hand] = fitted[hand]
        controller.command[np.isin(controller.actq, hand)] = target[hand]
    controller.couple(data.qpos)
    controller.couple(target)
    data.qacc_warmstart[:] = 0
    mujoco.mj_forward(model, data)
