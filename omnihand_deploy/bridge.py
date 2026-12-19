"""Portable PPO bridge called by the base controller once per decision."""

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
import hashlib
from pathlib import Path

import numpy as np

from .action_adapter import A3Layout, ActionAdapter, LeftWrist, StrengthReference, map_34_to_a3
from .action_processor import ResidualActionProcessor
from .observation import ObservationBuilder, ObservationInputs
from .policy import PPOPolicy, PolicySpec
from .task_fsm import TaskFSM
from .tactile import TactileSample


ASSETS = Path(__file__).resolve().parent / "assets"


def load_cases() -> dict:
    return TaskFSM().cases


def load_edge_policy(fsm: TaskFSM, edge: str, device: str = "cpu") -> PPOPolicy:
    case = fsm.select_edge(edge)
    checkpoint = fsm.checkpoint_path(edge)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != case["sha256"]:
        raise ValueError(f"checkpoint hash mismatch for {edge}")
    spec = PolicySpec(73, 15) if case.get("bimanual") else PolicySpec()
    return PPOPolicy.load(checkpoint, device=device, spec=spec)


@dataclass(frozen=True)
class BridgeProposal:
    observation: np.ndarray
    raw_action: np.ndarray
    filtered_action: np.ndarray
    target: np.ndarray
    strength: StrengthReference
    contact_valid: bool

    def as_dict(self) -> dict:
        return {
            "observation": self.observation.tolist(),
            "raw_action": self.raw_action.tolist(),
            "filtered_action": self.filtered_action.tolist(),
            "target": self.target.tolist(),
            "strength": asdict(self.strength),
            "contact_valid": self.contact_valid,
            "motion_published": False,
        }


class PPOBridge:
    """Own the observation and residual history for one active skill edge."""

    def __init__(
        self,
        edge: str,
        *,
        device: str = "cpu",
        hand_to_sdk: Callable[[np.ndarray], np.ndarray] | None = None,
        allow_pending: bool = False,
        enable_bimanual: bool = False,
    ) -> None:
        self.fsm = TaskFSM()
        cases = self.fsm.cases
        if edge not in cases:
            raise ValueError(f"unknown edge {edge!r}; choose from {', '.join(cases)}")
        case = self.fsm.select_edge(edge)
        if case.get("verification_kind") == "stopped_latest_needs_validation" and not allow_pending:
            raise ValueError(f"{edge} is pending validation. For offline testing set allow_pending=True")
        self.bimanual = bool(case.get("bimanual"))
        if self.bimanual and not enable_bimanual:
            raise ValueError("73D bimanual control requires live_chain or the measured A3 wrist Jacobian")
        self.policy = load_edge_policy(self.fsm, edge, device)
        self.zero_residual = case.get("verification_kind") == "zero_residual"
        self.branch = (
            "rule_reference" if case.get("rule_reference") else
            "flip" if self.fsm.flip else "ordinary"
        )
        self.observation_builder = ObservationBuilder()
        self.processor = ResidualActionProcessor(
            alpha=case["action_filter_alpha"], amplitude=case["action_amplitude"]
        )
        self.adapter = ActionAdapter()
        self.hand_to_sdk = hand_to_sdk
        self._held_waist: np.ndarray | None = None
        self._raw = None
        self._left = np.zeros(6, dtype=np.float32)
        self._left_delta = np.zeros(7)

    def reset(self) -> None:
        """Reset the residual history while keeping the session's waist pose."""
        self.processor.reset()
        self.fsm.reset()
        self._raw = None
        self._left.fill(0.)
        self._left_delta.fill(0.)

    def map_reference(self, reference_target, *, waist, actuator_names=None) -> np.ndarray:
        """Convert a rule or PPO reference to A3 positions without updating history."""
        base = np.asarray(reference_target, dtype=np.float64)
        if base.shape not in {(34,), (37,)} or not np.isfinite(base).all():
            raise ValueError("reference_target must contain 34 or 37 finite joint targets")
        held = self._held_waist if self._held_waist is not None else waist
        if base.size == 34:
            if held is None:
                raise ValueError("the first 34D reference requires measured waist [roll, pitch, yaw]")
            if actuator_names is None and self.hand_to_sdk is not None:
                raise ValueError("34D references require explicit actuator_names with hand_to_sdk")
            names = A3Layout.NAMES[:34] if actuator_names is None else tuple(actuator_names)
            model_hands = sum(name in A3Layout.HAND_ALIASES for name in names)
            if model_hands not in (0, 20):
                raise ValueError("mixed SDK and model hand channels")
            base = map_34_to_a3(
                base, held, names=names, hand_to_sdk=self.hand_to_sdk if model_hands else None,
            )
        else:
            if actuator_names is not None:
                raise ValueError("37D references must already follow A3 order")
            base = base.copy()
            if held is not None:
                held = np.asarray(held, dtype=np.float64)
                if held.shape != (3,) or not np.isfinite(held).all():
                    raise ValueError("waist must contain finite roll, pitch and yaw")
                base[34:] = held
        return base

    def propose(
        self,
        inputs: ObservationInputs,
        reference_target: np.ndarray,
        *,
        tactile_sample: TactileSample | None = None,
        waist: Sequence[float] | None = None,
        actuator_names: Sequence[str] | None = None,
        left_wrist: LeftWrist | None = None,
        decide: bool = True,
    ) -> BridgeProposal:
        """Accept 34 active joints or a full A3 pose. Lock the first valid waist."""
        base = self.map_reference(reference_target, waist=waist, actuator_names=actuator_names)
        if tactile_sample is not None:
            inputs = replace(
                inputs,
                pads=tactile_sample.pads,
                right_contact=tactile_sample.right_contact,
                contact_valid=tactile_sample.contact_valid,
            )
        observation = self.observation_builder.build(
            replace(inputs, previous_action=self.processor.previous)
        )
        if self.bimanual:
            if left_wrist is None:
                raise ValueError("missing left wrist kinematics")
            for x in (left_wrist.q, left_wrist.lower, left_wrist.upper):
                if np.shape(x) != (7,) or not np.isfinite(x).all():
                    raise ValueError("left arm requires seven finite joints and limits")
            observation = np.r_[observation, left_wrist.q, self._left].astype(np.float32)
        if decide:
            raw = np.zeros(9, dtype=np.float32) if self.zero_residual else self.policy.predict(observation)
            if self.bimanual:
                left = .55 * self._left + .45 * raw[9:]
                self._left_delta = left_wrist.residual(left)
                self._left = left
            self.processor.update(raw[:9])
            self._raw = raw.copy()
        if self._raw is None:
            raise ValueError("a held action requires a previous decision")
        raw = self._raw.copy()
        action = self.processor.previous.copy()
        strength = self.adapter.phase_strengths(action, phase=self.branch, steps=inputs.steps)
        if self.branch == "flip":
            strength = replace(strength, left=self.adapter.ordinary_strengths(action).left)
        target = self.adapter.to_target(
            base, action, phase=self.branch, allow_unmapped_strength=True
        )
        if self.bimanual:
            # Match the training bridge: the very first control tick has no left correction.
            if inputs.steps > 0:
                target[:7] = np.clip(target[:7] + self._left_delta, left_wrist.lower, left_wrist.upper)
            action = np.r_[action, self._left]
        if self._held_waist is None:
            self._held_waist = target[34:].copy()
        return BridgeProposal(
            observation, raw, action, target, strength, self.observation_builder.last_contact_valid
        )
