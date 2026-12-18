"""Actuator-space hold during the free arm's receive motion."""
import mujoco
import numpy as np


def step_with_support_hold(controller, target, actuators, command, weight):
    # Match the frozen Controller.step calculation, then blend in the phase-entry
    # support commands before clipping and taking the single physics step.
    c = controller
    dt = c.m.opt.timestep
    desired = np.clip(target[c.actq],c.bounds[:,0],c.bounds[:,1])
    c.command += np.clip(desired-c.command,-c.rate*dt,c.rate*dt)
    offset = np.zeros(c.m.nu)
    for name, force in c.tip_forces.items():
        jac = np.zeros((3,c.m.nv))
        mujoco.mj_jacSite(c.m,c.d,jac,None,c.m.site(name).id)
        tau = jac.T @ force
        offset += tau[c.actv]
        for _,v,a,slope,_ in c.mimics:
            offset[a] += slope*tau[v]
    for a,v in enumerate(c.actv):
        if v in c.armv:
            offset[a] += c.d.qfrc_bias[v]
    control = c.command + offset/c.m.actuator_gainprm[:,0]
    control[actuators] += weight*(command-control[actuators])
    c.d.ctrl[:] = np.clip(control,c.m.actuator_ctrlrange[:,0],c.m.actuator_ctrlrange[:,1])
    c.d.qfrc_applied.fill(0.)
    c.d.xfrc_applied.fill(0.)
    mujoco.mj_step(c.m,c.d)
