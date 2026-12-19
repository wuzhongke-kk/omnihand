"""Boundary for the original OmniHand rule controller.

The released asset package does not contain ``baseline.py`` or ``phase_target``.
This module therefore requires a caller-supplied reference target and refuses to
invent grasp/flip/turn trajectories.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import numpy as np

from .action_adapter import ActionAdapter


class RuleControllerUnavailable(RuntimeError):
    pass


class RuleController:
    BRANCHES = frozenset(("ordinary", "rule_reference", "flip"))

    def __init__(
        self,
        reference_provider: Callable[[object, object, str], np.ndarray] | None = None,
        *,
        branch_providers: Mapping[str, Callable[[object, object, str], np.ndarray]] | None = None,
    ) -> None:
        self.reference_provider = reference_provider
        self.branch_providers = dict(branch_providers or {})
        unknown = set(self.branch_providers) - self.BRANCHES
        if unknown:
            raise ValueError(f"unknown rule branches: {sorted(unknown)}")

    def reference_target(
        self,
        robot_state: object,
        cube_state: object,
        phase: str,
        *,
        branch: str = "ordinary",
        fallback: np.ndarray | None = None,
    ) -> np.ndarray:
        if branch not in self.BRANCHES:
            raise ValueError(f"unknown rule branch {branch!r}")
        provider = self.branch_providers.get(branch, self.reference_provider)
        if provider is not None:
            target = provider(robot_state, cube_state, phase)
        elif fallback is not None:
            target = fallback
        else:
            raise RuleControllerUnavailable(
                "original OmniHand baseline.py/phase_target is absent; a physical rule target cannot be generated"
            )
        target = np.asarray(target, dtype=np.float32)
        if target.shape != (37,) or not np.isfinite(target).all():
            raise ValueError("rule controller reference target must be finite 37D")
        return target.copy()

    def phase_target(
        self,
        robot_state: object,
        cube_state: object,
        phase: str,
        *,
        branch: str,
        residual: np.ndarray | None = None,
        fallback: np.ndarray | None = None,
        adapter: ActionAdapter | None = None,
        allow_unmapped_strength: bool = False,
    ) -> np.ndarray:
        """Rebase a phase target and optionally apply the ordinary bridge.

        ``rule_reference`` and ``flip`` deliberately require their original
        providers.  This prevents the ordinary 0.035/0.45 formulas from being
        silently applied to a special controller branch.
        """
        base = self.reference_target(robot_state, cube_state, phase, branch=branch, fallback=fallback)
        if residual is None:
            return base
        if adapter is None:
            adapter = ActionAdapter()
        return adapter.to_target(
            base,
            residual,
            phase=branch,
            allow_unmapped_strength=allow_unmapped_strength,
        )

    @staticmethod
    def sim2sim_phase_target(*, mapper: object, mission: object, run: object, flip: bool, case: dict) -> object:
        """Construct the supplied Sim2Sim ``PhaseTarget`` without executing it."""
        from .real_machine_deploy_reference import PhaseTarget

        return PhaseTarget(mapper, mission, run, flip, case)
