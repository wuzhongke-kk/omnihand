"""Skill-edge selection and a conservative task state machine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import json
from pathlib import Path
from typing import Any

import numpy as np

from .observation import ObservationInputs


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reason: str


class TaskPhase(StrEnum):
    INITIALIZE = "INITIALIZE"
    RULE_PREFIX = "RULE_PREFIX"
    PPO_BRIDGE = "PPO_BRIDGE"
    ENTRY_CHECK = "ENTRY_CHECK"
    RULE_TAIL = "RULE_TAIL"
    VERIFY = "VERIFY"
    NEXT_SKILL = "NEXT_SKILL"
    COMPLETE = "COMPLETE"
    FAULT = "FAULT"


@dataclass
class GateConfig:
    stable_ticks: int = 100
    left_pad_min_force: float = 0.5
    right_pad_min_force: float = 0.5
    max_cube_position_error_mm: float = 3.0
    max_cube_rotation_error_deg: float = 3.0
    max_speed_ratio: float = 0.05
    min_retreat_mm: float = 20.0
    max_wrist_error_rad: float = 0.12


def entry_contact(*, flip, pads, contact_valid, right_contact, retreat_mm, wrist_error_rad, cfg):
    """Apply the training criteria to raw pad forces in N, before observation scaling."""
    if (not isinstance(contact_valid, (bool, np.bool_)) or not contact_valid
            or right_contact not in (True, False)):
        return GateResult(False, "invalid tactile sample")
    forces = np.asarray(pads, dtype=float)
    if forces.shape != (4,) or not np.isfinite(forces).all() or np.any(forces < 0):
        return GateResult(False, "invalid pad forces")
    if min(forces[:2]) < cfg.left_pad_min_force:
        return GateResult(False, "left support lost")
    if flip:
        if right_contact or not np.isfinite(retreat_mm) or retreat_mm < cfg.min_retreat_mm:
            return GateResult(False, "right hand must release and retreat")
    else:
        if min(forces[2:]) < cfg.right_pad_min_force:
            return GateResult(False, "right pinch lost")
        if not np.isfinite(wrist_error_rad) or not 0 <= wrist_error_rad <= cfg.max_wrist_error_rad:
            return GateResult(False, "right arm outside goal tolerance")
    return GateResult(True, "entry contact passed")


class EntryWindow:
    """One sample per completed 10 ms control block, independent of the PPO stride."""

    def __init__(self, flip: bool, cfg: GateConfig):
        self.flip = flip
        self.cfg = cfg
        self.stable_ticks = 0
        self.last_step = None
        self.last_plan = None
        self.last_plan_step = -200
        self.faulted = False

    def update(self, *, step, grid_matches, position_mm, rotation_deg, speed_ratio,
               plan, **contact) -> GateResult:
        self.last_plan = None
        if grid_matches is not None and not isinstance(grid_matches, (bool, np.bool_)):
            grid_matches = None
        if grid_matches is not None and not grid_matches:
            self.faulted = True
        if self.faulted:
            self.stable_ticks = 0
            return GateResult(False, "unintended_grid_change")
        if self.last_step is not None and step != self.last_step + 10:
            self.stable_ticks = 0
            if step <= self.last_step:
                return GateResult(False, "stale feedback")
        self.last_step = step
        cfg = self.cfg
        gate = entry_contact(flip=self.flip, cfg=cfg, **contact)
        if not gate.passed:
            self.stable_ticks = 0
            return gate
        if not (grid_matches and 0 <= position_mm <= cfg.max_cube_position_error_mm
                and 0 <= rotation_deg <= cfg.max_cube_rotation_error_deg
                and 0 <= speed_ratio <= cfg.max_speed_ratio):
            self.stable_ticks = 0
            return GateResult(False, "grid, pose or speed outside tolerance")
        self.stable_ticks += 10
        if self.stable_ticks < cfg.stable_ticks:
            return GateResult(False, "waiting for continuous stability")
        if step - self.last_plan_step < 200:
            return GateResult(False, "waiting for planning retry")
        if plan is None:
            return GateResult(False, "missing planner")
        self.last_plan_step = step
        # A planner reports recoverable planning failures by returning None.
        candidate = plan()
        if candidate is None:
            return GateResult(False, "planning failed")
        path = np.asarray(candidate, dtype=float)
        if path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or not np.isfinite(path).all():
            return GateResult(False, "invalid single-arm plan")
        self.last_plan = candidate
        return GateResult(True, "entry_passed")


class TaskFSM:
    def __init__(self, skills_path: str | Path | None = None, checkpoint_root: str | Path | None = None):
        default = Path(__file__).parent / "assets/solver_edges.json"
        self.skills_path = Path(skills_path or default).expanduser().resolve()
        self.skills = json.loads(self.skills_path.read_text(encoding="utf-8"))
        self.cases = self.skills.get("cases", self.skills.get("bridges"))
        if not isinstance(self.cases, dict) or not self.cases:
            raise ValueError(f"No skill cases in {self.skills_path}")
        self.checkpoint_root = Path(checkpoint_root or self.skills_path.parent).expanduser().resolve()
        self.edge: str | None = None
        self.flip = False
        self.reset()

    def reset(self) -> None:
        self.phase = TaskPhase.INITIALIZE
        self.bridge_pass = False
        self.full_skill_pass = False
        self.last_gate: GateResult | None = None
        self.window = EntryWindow(self.flip, GateConfig())

    def select_edge(self, edge: str) -> dict[str, Any]:
        if edge not in self.cases:
            raise KeyError(f"unknown OmniHand policy edge: {edge}")
        entry = self.cases[edge]
        if edge != self.edge:
            self.edge = edge
            self.flip = (entry["edge"].endswith("_01") if "edge" in entry
                         else edge.endswith("_01") or edge.split("-")[1:2] == ["01"])
            self.reset()
        return dict(entry)

    def checkpoint_path(self, edge: str) -> Path:
        entry = self.select_edge(edge)
        root = self.checkpoint_root
        if "verification_checkpoint" in entry:
            relative = Path(entry["verification_checkpoint"])
            if root.name == "policies" and relative.parts[:1] == ("policies",):
                relative = relative.relative_to("policies")
        else:
            relative = Path(edge) / entry["checkpoint"]
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("checkpoint outside configured root")
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def transition(self, phase: TaskPhase) -> None:
        if phase is TaskPhase.PPO_BRIDGE and self.edge is None:
            raise RuntimeError("select a policy edge before PPO_BRIDGE")
        if phase is TaskPhase.RULE_TAIL and not self.bridge_pass:
            raise RuntimeError("tail requires a passed bridge")
        if phase in (TaskPhase.NEXT_SKILL, TaskPhase.COMPLETE) and not self.full_skill_pass:
            raise RuntimeError("skill has not passed")
        if phase is TaskPhase.FAULT:
            self.fault()
            return
        if self.phase in (TaskPhase.COMPLETE, TaskPhase.FAULT):
            raise RuntimeError(f"cannot transition from terminal phase {self.phase}")
        self.phase = phase

    def fault(self) -> None:
        self.phase = TaskPhase.FAULT
        self.bridge_pass = self.full_skill_pass = False
        self.window.last_plan = None

    def update_entry(self, inputs: ObservationInputs, *, grid_matches: bool | None, plan) -> bool:
        """Feed synchronized 10 ms samples. Unknown grid resets stability, mismatch faults."""
        if self.edge is None or self.phase in (TaskPhase.FAULT, TaskPhase.COMPLETE):
            raise RuntimeError("select or reset a live skill before checking entry")
        q, goal = np.asarray(inputs.q), np.asarray(inputs.goal_arm)
        if goal.shape != (7,) or q.shape != (7,):
            raise ValueError("expected 7 right-arm joints and goals")
        self.bridge_pass = self.full_skill_pass = False
        self.last_gate = self.window.update(
            step=inputs.steps, grid_matches=grid_matches, plan=plan,
            position_mm=inputs.cube_position_error_mm, rotation_deg=inputs.cube_rotation_error_deg,
            speed_ratio=inputs.speed_ratio, wrist_error_rad=float(np.linalg.norm(q - goal)),
            retreat_mm=inputs.retreat_mm, pads=inputs.pads, contact_valid=inputs.contact_valid,
            right_contact=inputs.right_contact,
        )
        if self.window.faulted:
            self.fault()
        self.bridge_pass = self.last_gate.passed
        return self.bridge_pass

    def contact_gate(self, *, contact_valid, right_contact, pads=None,
                     retreat_mm=np.nan, wrist_error_rad=np.nan) -> GateResult:
        if self.edge is None:
            return GateResult(False, "no active edge")
        return entry_contact(flip=self.flip, cfg=self.window.cfg, pads=pads,
                             contact_valid=contact_valid, right_contact=right_contact,
                             retreat_mm=retreat_mm, wrist_error_rad=wrist_error_rad)

    def record_bridge(self, *, healthy, ready, stable, planning_pass=False, **contact) -> bool:
        """For a controller which already verified health, timing and native planning."""
        self.last_gate = self.contact_gate(**contact)
        self.full_skill_pass = False
        self.bridge_pass = bool(self.phase not in (TaskPhase.FAULT, TaskPhase.COMPLETE)
                                and healthy and ready and stable and planning_pass and self.last_gate.passed)
        return self.bridge_pass

    def record_full_skill(
        self, *, cube_valid: bool, layer_aligned: bool, planning_pass: bool,
        contact_valid: bool, right_contact: float, pads=None, tail_pass: bool = False,
    ) -> bool:
        """After the native tail both skills require a stable dual grasp."""
        self.last_gate = entry_contact(
            flip=False, pads=pads, contact_valid=contact_valid, right_contact=right_contact,
            retreat_mm=0.0, wrist_error_rad=0.0, cfg=self.window.cfg,
        )
        self.full_skill_pass = bool(
            self.bridge_pass and cube_valid and layer_aligned and planning_pass
            and tail_pass and self.last_gate.passed
        )
        return self.full_skill_pass
