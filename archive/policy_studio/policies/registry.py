"""PolicyBackend Registry & Factory with dynamic candidate loading."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from policy_studio.policies.base import PolicyBackend
from policy_studio.policies.s0_distilled.best import S0DistilledPolicy
from policy_studio.policies.s0_handcraft import S0HandcraftPolicy
from policy_studio.policies.s0_hybrid_residual import S0HybridResidualPolicy
from policy_studio.policies.s1_act import S1ACTPolicy

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def load_policy_from_file(py_path: str | Path, class_name: str | None = None) -> PolicyBackend:
    """Dynamically load a PolicyBackend class from a standalone .py file (for distill candidates)."""
    path = Path(py_path).resolve()
    spec = importlib.util.spec_from_file_location(f"candidate_{path.stem}", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if class_name and hasattr(module, class_name):
        return getattr(module, class_name)()

    for attr_name in dir(module):
        obj = getattr(module, attr_name)
        if isinstance(obj, type) and hasattr(obj, "infer") and hasattr(obj, "reset") and obj is not PolicyBackend:
            return obj()

    raise ValueError(f"No PolicyBackend class found in {path}")


class PolicyRegistry:
    """Manages available backends and allows safe hot-swapping by name."""

    def __init__(self, runtime_cfg: dict[str, Any] | None = None):
        self.cfg = runtime_cfg or {}
        self._instances: dict[str, PolicyBackend] = {}
        self._register_defaults()

    def _resolve_path(self, raw: str | None) -> Path | None:
        if not raw:
            return None
        p = Path(raw)
        return p if p.is_absolute() else (REPO_ROOT / p)

    def _register_defaults(self) -> None:
        self._instances["s0_handcraft"] = S0HandcraftPolicy()
        self._instances["s0_distilled"] = S0DistilledPolicy()
        self._instances["s0_hybrid_residual"] = S0HybridResidualPolicy(
            weights_path=self._resolve_path(self.cfg.get("s0_hybrid_weights"))
        )
        self._instances["s1_act"] = S1ACTPolicy(
            checkpoint_path=self._resolve_path(self.cfg.get("act_checkpoint_path"))
        )

    def reload_distilled(self) -> None:
        """Reload `s0_distilled/best.py` from disk without restarting the server."""
        best_path = REPO_ROOT / "policy_studio" / "policies" / "s0_distilled" / "best.py"
        self._instances["s0_distilled"] = load_policy_from_file(best_path, "S0DistilledPolicy")

    def list_backends(self) -> list[dict[str, Any]]:
        result = []
        for name, backend in self._instances.items():
            available = getattr(backend, "is_available", True)
            status = getattr(backend, "status_message", "ready")
            result.append({"name": name, "available": bool(available), "status": status})
        return result

    def get(self, name: str) -> PolicyBackend:
        if name not in self._instances:
            raise KeyError(f"Unknown PolicyBackend '{name}'. Available: {list(self._instances.keys())}")
        return self._instances[name]

    def names(self) -> list[str]:
        return list(self._instances.keys())
