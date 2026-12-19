"""Stable-Baselines3 PPO loading for the packaged OmniHand policies."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import zipfile

import numpy as np


class PolicyError(ValueError):
    """Raised when a PPO policy does not match the OmniHand contract."""


@dataclass(frozen=True)
class PolicySpec:
    observation_dim: int = 60
    action_dim: int = 9


class PPOPolicy:
    """A small inference-only wrapper around an SB3 PPO checkpoint.

    The SB3 import is lazy so the rest of the offline validation modules can be
    imported on machines that do not have the training package installed.
    """

    def __init__(self, model: Any, *, spec: PolicySpec = PolicySpec(), checkpoint: str | None = None, metadata: dict[str, Any] | None = None) -> None:
        self.model = model
        self.spec = spec
        self.checkpoint = checkpoint
        self.metadata = dict(metadata or {})
        self._validate_spaces()

    @classmethod
    def load(
        cls,
        checkpoint: str | Path,
        *,
        device: str = "cpu",
        spec: PolicySpec = PolicySpec(),
        allow_version_mismatch: bool = False,
    ) -> "PPOPolicy":
        try:
            import stable_baselines3
            from stable_baselines3 import PPO
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "OmniHand PPO requires stable-baselines3; install it in the runtime environment"
            ) from exc
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        metadata = cls.inspect_checkpoint(path, spec=spec)
        runtime_version = str(getattr(stable_baselines3, "__version__", "unknown"))
        checkpoint_version = str(metadata.get("stable_baselines3_version", "unknown"))
        if checkpoint_version != "unknown" and runtime_version != checkpoint_version and not allow_version_mismatch:
            raise PolicyError(
                f"Stable-Baselines3 version mismatch: checkpoint={checkpoint_version}, runtime={runtime_version}"
            )
        model = PPO.load(str(path), device=device)
        metadata["runtime_stable_baselines3_version"] = runtime_version
        return cls(model, spec=spec, checkpoint=str(path), metadata=metadata)

    @classmethod
    def inspect_checkpoint(cls, checkpoint: str | Path, *, spec: PolicySpec = PolicySpec()) -> dict[str, Any]:
        """Read the SB3 archive contract without importing SB3 or executing it."""
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            with zipfile.ZipFile(path) as archive:
                members = set(archive.namelist())
                if "data" not in members or "policy.pth" not in members:
                    raise PolicyError("checkpoint is not a complete Stable-Baselines3 archive")
                data = json.loads(archive.read("data"))
                obs_shape = tuple(data.get("observation_space", {}).get("_shape", ()))
                action_shape = tuple(data.get("action_space", {}).get("_shape", ()))
                if obs_shape != (spec.observation_dim,) or action_shape != (spec.action_dim,):
                    raise PolicyError(
                        f"checkpoint contract is {obs_shape}->{action_shape}; expected "
                        f"{spec.observation_dim}->{spec.action_dim}"
                    )
                version = archive.read("_stable_baselines3_version").decode("utf-8").strip()
        except zipfile.BadZipFile as exc:
            raise PolicyError(f"invalid PPO checkpoint archive: {path}") from exc
        return {
            "path": str(path),
            "stable_baselines3_version": version,
            "observation_shape": list(obs_shape),
            "action_shape": list(action_shape),
            "policy_kwargs": data.get("policy_kwargs", {}),
            "gamma": data.get("gamma"),
            "n_steps": data.get("n_steps"),
        }

    @staticmethod
    def bridge_config(checkpoint: str | Path, solver_config: str | Path | None = None) -> dict[str, Any]:
        """Read the edge-specific filter settings beside the released asset."""
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        assets = Path(__file__).resolve().parent / "assets"
        if solver_config is not None:
            config_path = Path(solver_config).expanduser().resolve()
        elif checkpoint_path.is_relative_to(assets / "policies"):
            config_path = assets / "solver_edges.json"
        else:
            config_path = (checkpoint_path.parents[1] / ".." / "求解配置" / "solver_v2.json").resolve()
        if not config_path.is_file():
            return {"edge": checkpoint_path.parent.name, "source": None, "action_filter_alpha": None, "action_amplitude": None}
        try:
            import json
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PolicyError(f"invalid solver configuration: {config_path}") from exc
        edge = checkpoint_path.parent.name
        entry = config.get("cases", {}).get(edge, {})
        return {
            "edge": edge,
            "source": str(config_path),
            "action_filter_alpha": entry.get("action_filter_alpha"),
            "action_amplitude": entry.get("action_amplitude"),
            "rule_reference": bool(entry.get("rule_reference", False)),
            "stride": config.get("stride"),
            "next_skill": entry.get("next_skill"),
        }

    def _validate_spaces(self) -> None:
        obs_shape = getattr(getattr(self.model, "observation_space", None), "shape", None)
        action_shape = getattr(getattr(self.model, "action_space", None), "shape", None)
        if tuple(obs_shape or ()) != (self.spec.observation_dim,):
            raise PolicyError(f"checkpoint observation shape {obs_shape!r} != {(self.spec.observation_dim,)}")
        if tuple(action_shape or ()) != (self.spec.action_dim,):
            raise PolicyError(f"checkpoint action shape {action_shape!r} != {(self.spec.action_dim,)}")

    def predict(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (self.spec.observation_dim,):
            raise PolicyError(f"observation must have shape {(self.spec.observation_dim,)}, got {obs.shape}")
        if not np.isfinite(obs).all():
            raise PolicyError("observation contains non-finite values")
        action, _ = self.model.predict(obs, deterministic=True)
        result = np.asarray(action, dtype=np.float32).reshape(-1)
        if result.shape != (self.spec.action_dim,):
            raise PolicyError(f"policy action must have shape {(self.spec.action_dim,)}, got {result.shape}")
        if not np.isfinite(result).all():
            raise PolicyError("policy action contains non-finite values")
        low = getattr(getattr(self.model, "action_space", None), "low", None)
        high = getattr(getattr(self.model, "action_space", None), "high", None)
        if low is not None and high is not None:
            result = np.clip(result, np.asarray(low), np.asarray(high))
        return result.astype(np.float32, copy=False)
