"""Two-dimensional residual action interface for the F grasp window.

Dimension 1: closure-rate scale in [-1, 1]; the runner stretches the closing
ramp span before the finger targets are generated, so the action changes the
closing *progress increment*, not the motor command increment.
Dimension 2: right thumb/index target load split in [-1, 1].

The adapter is active only while the receive state machine reports that the
pre-grasp gate has passed and the closing ramp is running (0 < progress < 1)
for the current physics step. A tick that sits inside the window while the
chest clock is held for settling does not open the gate any more.

A zero action leaves every ctrl value unchanged; zero residual is bit-identical
to the frozen rule.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


CLOSURE_RATE_BOUND = 0.20
LOAD_SPLIT_BOUND = 0.05
SPLIT_ENABLED = False   # first RL version: closure rate only
MAX_CHANGE_PER_STEP = 0.0002  # rad per 1 ms control step
MAX_TOTAL_OFFSET = 0.008      # rad
PREDICTED_SPEED_MARGIN = 0.80
FINGER_PREFIXES = ('R_thumb_', 'R_index_')
INTERVAL = 56
START_TICK = 102270
PHASE_END_TICK = 103290


class ResidualAdapter:
    def __init__(self, model, action=(0.0, 0.0), enabled=True, interval=INTERVAL,
                 start_tick=START_TICK, phase_end_tick=PHASE_END_TICK, limits=None):
        self.model = model
        self.action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.action.shape != (2,):
            raise ValueError('residual action must be two-dimensional')
        self.enabled = bool(enabled)
        self.interval = int(interval)
        self.start_tick = int(start_tick)
        self.phase_end_tick = int(phase_end_tick)
        names = [model.joint(int(model.actuator_trnid[motor, 0])).name for motor in range(model.nu)]
        self.thumb = np.array([m for m, name in enumerate(names) if name.startswith('R_thumb_')], dtype=int)
        self.index = np.array([m for m, name in enumerate(names) if name.startswith('R_index_')], dtype=int)
        if not len(self.thumb) or not len(self.index):
            raise ValueError('right thumb/index motors are missing')
        self.fingers = np.r_[self.thumb, self.index]
        self.speed = None
        self.dof = None
        if limits is not None:
            safety_names = [name for name in limits if name.startswith(FINGER_PREFIXES)]
            self.dof = np.array([model.jnt_dofadr[model.joint(name).id] for name in safety_names], dtype=int)
            self.speed = np.array([limits[name]['velocity'] for name in safety_names], dtype=float)
            self.safety_names = safety_names
        self.scratch = None
        self.interval_now = None
        self.phi_now = None
        self.prev = None
        self.offset = np.zeros(model.nu)
        self.steps_applied = 0
        self.attempted_steps = 0
        self.skipped_for_speed = 0
        self.clamped_steps = 0
        self.predicted_speed_peak_ratio = 0.0
        self.offset_absmax = 0.0
        self.offset_final = np.zeros(model.nu)
        self.saturated_steps = 0
        self.ctrl_delta_absmax = 0.0
        self.finger_qvel_absmax = 0.0
        self.finger_qpos_start = None
        self.finger_qpos_end = None
        self.step_index = 0
        self.close_active = False
        self.close_progress = None
        self.close_state_step = -1
        self.gate_steps = 0
        self.gate_open_tick = None
        self.gate_open_progress = None
        self.first_applied_tick = None
        self.first_applied_progress = None
        self.no_close_state_steps = 0
        self.latched_action = None
        self.latch_tick = None
        self.latch_progress = None
        self.switch_at = None
        self.switch_action = None
        self.switched = False
        self.rate_scale_used = None

    def set_phase(self, interval, phi):
        self.interval_now = int(interval)
        self.phi_now = float(phi)

    def set_close_state(self, active, progress):
        self.close_active = bool(active)
        self.close_progress = None if progress is None else float(progress)
        # Called before mj_step; the adapter increments step_index at entry.
        self.close_state_step = self.step_index + 1
        if self.close_active and self.latched_action is None:
            # First RL version: the rate is chosen once when closing starts and
            # held until the closing ramp finishes, so a mid-close policy update
            # cannot jump or reverse the progress.
            self.latched_action = np.array(self.action, copy=True)
            self.latch_tick = float(self.phi_now)
            self.latch_progress = None if self.close_progress is None else float(self.close_progress)
        if (self.switch_at is not None and not self.switched and self.close_active
                and self.close_progress is not None and self.close_progress >= self.switch_at):
            self.action = np.clip(np.asarray(self.switch_action, dtype=np.float64), -1., 1.)
            self.switched = True

    def close_span(self, close_s: float) -> float:
        """Closing ramp span; identity for a zero first dimension."""
        chosen = self.latched_action if self.latched_action is not None else self.action
        scale = 1. + CLOSURE_RATE_BOUND * float(chosen[0])
        self.rate_scale_used = scale
        return close_s if scale == 1. else close_s / scale

    def allowed(self) -> bool:
        if not (self.enabled and self.interval_now == self.interval
                and self.start_tick <= self.phi_now < self.phase_end_tick):
            return False
        if self.close_state_step != self.step_index:
            self.no_close_state_steps += 1
            return False
        if not self.close_active or self.close_progress is None:
            return False
        return bool(0. < self.close_progress < 1.)

    def zero(self) -> bool:
        return bool(np.all(self.action == 0.))

    def step(self, model, data) -> None:
        self.step_index += 1
        if not self.allowed():
            self.prev = data.ctrl.copy()
            return
        self.gate_steps += 1
        if self.gate_open_tick is None:
            self.gate_open_tick = float(self.phi_now)
            self.gate_open_progress = float(self.close_progress)
        if not SPLIT_ENABLED or abs(float(self.action[1])) == 0.:
            self.prev = data.ctrl.copy()
            return
        self.attempted_steps += 1
        command = data.ctrl.copy()
        previous = self.prev if self.prev is not None and self.prev.shape == command.shape else command
        split = LOAD_SPLIT_BOUND * float(self.action[1])
        desired = previous.copy()
        desired[self.fingers] = command[self.fingers]
        desired[self.thumb] += split
        desired[self.index] -= split
        current = previous + self.offset
        step_delta = np.clip(desired - current, -MAX_CHANGE_PER_STEP, MAX_CHANGE_PER_STEP)
        step_delta[:] = np.where(np.isin(np.arange(model.nu), self.fingers), step_delta, 0.)
        accepted = None
        for _ in range(4):
            candidate_offset = np.clip(self.offset + step_delta, -MAX_TOTAL_OFFSET, MAX_TOTAL_OFFSET)
            candidate = command.copy()
            candidate[self.fingers] = np.clip(previous[self.fingers] + candidate_offset[self.fingers],
                                              model.actuator_ctrlrange[self.fingers, 0],
                                              model.actuator_ctrlrange[self.fingers, 1])
            ratio = self.predicted_speed_ratio(model, data, candidate)
            self.predicted_speed_peak_ratio = max(self.predicted_speed_peak_ratio, ratio)
            if ratio <= PREDICTED_SPEED_MARGIN:
                accepted = candidate_offset
                break
            step_delta *= 0.5
            self.clamped_steps += 1
        if accepted is None:
            self.prev = data.ctrl.copy()
            self.skipped_for_speed += 1
            return
        self.offset = accepted
        command[self.fingers] = np.clip(previous[self.fingers] + self.offset[self.fingers],
                                        model.actuator_ctrlrange[self.fingers, 0],
                                        model.actuator_ctrlrange[self.fingers, 1])
        data.ctrl[:] = command
        self.prev = data.ctrl.copy()
        self.steps_applied += 1
        if self.first_applied_tick is None:
            self.first_applied_tick = float(self.phi_now)
            self.first_applied_progress = float(self.close_progress)
        if self.finger_qpos_start is None:
            self.finger_qpos_start = data.qpos[self.dof].copy()
        self.finger_qpos_end = data.qpos[self.dof].copy()
        self.finger_qvel_absmax = max(self.finger_qvel_absmax, float(np.max(np.abs(data.qvel[self.dof]))))
        self.ctrl_delta_absmax = max(self.ctrl_delta_absmax,
                                     float(np.max(np.abs(command[self.fingers] - previous[self.fingers]))))
        finger_offset = np.abs(self.offset[self.fingers])
        self.offset_absmax = max(self.offset_absmax, float(np.max(finger_offset)))
        self.offset_final = self.offset.copy()
        if np.any(finger_offset >= MAX_TOTAL_OFFSET - 1e-12):
            self.saturated_steps += 1

    def predicted_speed_ratio(self, model, data, candidate: np.ndarray) -> float:
        if self.speed is None:
            return 0.0
        if self.scratch is None:
            import mujoco
            self.scratch = mujoco.MjData(model)
        import mujoco
        mujoco.mj_copyData(self.scratch, model, data)
        self.scratch.ctrl[:] = candidate
        mujoco.mj_forward(model, self.scratch)
        predicted = data.qvel[self.dof] + model.opt.timestep * self.scratch.qacc[self.dof]
        return float(np.max(np.abs(predicted) / self.speed))

    def summary(self) -> dict:
        return dict(requested_action=self.action.tolist(),
                    gate_steps=int(self.gate_steps),
                    gate_open_tick=None if self.gate_open_tick is None else float(self.gate_open_tick),
                    gate_open_progress=self.gate_open_progress,
                    first_applied_tick=None if self.first_applied_tick is None else float(self.first_applied_tick),
                    first_applied_progress=self.first_applied_progress,
                    no_close_state_steps=int(self.no_close_state_steps),
                    closure_rate_scale=float(self.rate_scale_used or
                                             (1. + CLOSURE_RATE_BOUND * float(self.action[0]))),
                    latched_action=None if self.latched_action is None else self.latched_action.tolist(),
                    latch_tick=self.latch_tick,
                    latch_progress=self.latch_progress,
                    split_enabled=bool(SPLIT_ENABLED),
                    applied_steps=int(self.steps_applied),
                    attempted_steps=int(self.attempted_steps),
                    skipped_for_speed=int(self.skipped_for_speed),
                    reduced_for_speed=int(self.clamped_steps),
                    predicted_speed_peak_ratio=float(self.predicted_speed_peak_ratio),
                    offset_absmax=float(self.offset_absmax),
                    offset_final=self.offset_final.tolist(),
                    saturated_steps=int(self.saturated_steps),
                    ctrl_delta_absmax=float(self.ctrl_delta_absmax),
                    finger_qvel_absmax=float(self.finger_qvel_absmax),
                    finger_qpos_delta=([] if self.finger_qpos_start is None else
                                       (self.finger_qpos_end - self.finger_qpos_start).tolist()))

    def observe(self, model, data, *, phase_steps=0, stable_s=0.0) -> np.ndarray:
        """Registered observation layout; used by the later RL collector."""
        return np.r_[data.qpos.copy(), data.qvel.copy(),
                     np.zeros(4), np.zeros(2), [float(phase_steps), float(stable_s)],
                     self.action]


def load_adapter(model, path: Path, controller=None) -> ResidualAdapter:
    spec = json.loads(Path(path).read_text())
    adapter = ResidualAdapter(model, action=spec.get('action', (0.0, 0.0)),
                              enabled=spec.get('enabled', True),
                              interval=spec.get('interval', INTERVAL),
                              start_tick=spec.get('start_tick', START_TICK),
                              phase_end_tick=spec.get('phase_end_tick', PHASE_END_TICK),
                              limits=None if controller is None else controller.limits)
    if spec.get('switch_at_progress') is not None:
        adapter.switch_at = float(spec['switch_at_progress'])
        adapter.switch_action = spec.get('switch_action', (0.0, 0.0))
    return adapter


def install(model, adapter):
    """Route every physics step through the adapter without changing zero action."""
    import mujoco
    original = mujoco.mj_step

    def hooked(m, d):
        adapter.step(m, d)
        return original(m, d)

    mujoco.mj_step = hooked
    adapter._uninstall = lambda: setattr(mujoco, 'mj_step', original)
    return adapter
