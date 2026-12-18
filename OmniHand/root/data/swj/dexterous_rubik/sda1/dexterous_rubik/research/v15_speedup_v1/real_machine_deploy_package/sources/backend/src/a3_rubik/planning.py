"""Read-only scene planning. Returned poses are never simulation outputs."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .cube import CubeState, FACES, NORMALS


def layer_reference(model, initial_qpos, face, angle):
    """Kinematic sweep reference for collision checking, on a new scratch state.

    This function returns a new array. Dynamics controllers must not copy it to
    their execution MjData: only the robot motor targets may be executed.
    """
    k=mujoco.MjData(model);k.qpos[:]=initial_qpos
    mujoco.mj_kinematics(model,k)
    cube=CubeState(model);root=k.xmat[cube.root].reshape(3,3)
    n=NORMALS[FACES.index(face)]
    turn=Rotation.from_rotvec(n*angle).as_matrix();q=initial_qpos.copy();active=set()
    for body,c in cube.items:
        relative=root.T@k.xmat[body].reshape(3,3)
        if np.dot(relative@c,n)<.5:continue
        active.add(body)
        parent=model.body_parentid[body];joint=model.body_jntadr[parent];adr=model.jnt_qposadr[joint]
        if model.jnt_type[joint]==mujoco.mjtJoint.mjJNT_BALL:
            q[adr:adr+4]=np.roll(Rotation.from_matrix(turn@relative).as_quat(),1)
        else:
            q[adr]+=angle*np.dot(n,model.jnt_axis[joint])
    return q,active
