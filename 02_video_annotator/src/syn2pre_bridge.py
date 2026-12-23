"""Bridge to the live native Syn²Pre kernel (Core 3 LF3) in this workspace.

Guarantees:
- Imports directly from workspace root ``synpre`` (no external neural libraries).
- Provides utilities to map NaN coordinates to ``None`` (native marginalization).
- Tracks live kernel ticks and audit counters to verify 100% Syn²Pre execution.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# Workspace root: .../Syn2Pre_Core3_LF3 (auto-discovered via synpre/core.py)
_HERE = Path(__file__).resolve()
WORKSPACE_ROOT = next(
    (p for p in _HERE.parents if (p / "synpre" / "core.py").is_file()),
    _HERE.parents[3],
)
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from synpre.core import Core, Instruction  # noqa: E402
from synpre.os import BipolarOS  # noqa: E402
from synpre.primitives import adapt as core_adapt  # noqa: E402


def to_boundary(vec: Sequence[float | None] | np.ndarray) -> list[float | None]:
    """Convert a vector (possibly containing NaN) into a Syn²Pre boundary list."""
    if isinstance(vec, np.ndarray):
        if not np.isnan(vec).any():
            return vec.astype(float).tolist()
        return [None if np.isnan(v) else float(v) for v in vec]
    out: list[float | None] = []
    for v in vec:
        if v is None:
            out.append(None)
        else:
            fv = float(v)
            out.append(None if np.isnan(fv) else fv)
    return out


def adaptive_temperature(base_t0: float, boundary_obs: Sequence[float | None]) -> float:
    """Scale temperature proportionally to the fraction of observed coordinates.

    Prevents Boltzmann over-smoothing when some sensory coordinates (e.g. motion
    features during single-frame detection) are unobserved (``None``).
    """
    d = max(len(boundary_obs), 1)
    n_obs = sum(v is not None for v in boundary_obs)
    frac = max(n_obs / d, 1.0 / d)
    return max(float(base_t0) * frac, 1e-4)


def audit_snapshot(os_inst: BipolarOS) -> dict:
    """Return a JSON-serializable snapshot of live Syn²Pre kernel execution stats."""
    return {
        "ticks": int(os_inst.core.ticks),
        "audit": {k: int(v) for k, v in os_inst.core.audit.items()},
        "instructions": {
            name: {
                "witnesses": int(len(instr.symbols)),
                "minus_dim": int(instr.minus.shape[1]),
                "plus_dim": int(instr.plus.shape[1]),
                "lf3_active": bool(instr.dyad_state is not None),
            }
            for name, instr in os_inst.instructions.items()
        },
    }


def verify_no_neural_libraries(loaded_modules: Iterable[str] | None = None) -> list[str]:
    """Return list of forbidden neural/deep-learning modules if any are loaded."""
    forbidden = (
        "torch",
        "tensorflow",
        "keras",
        "jax",
        "onnxruntime",
        "ultralytics",
        "timm",
        "transformers",
        "sklearn",
    )
    mods = sys.modules.keys() if loaded_modules is None else loaded_modules
    found: list[str] = []
    for m in mods:
        root = m.split(".", 1)[0]
        if root in forbidden and root not in found:
            found.append(root)
    return found


__all__ = [
    "WORKSPACE_ROOT",
    "Core",
    "Instruction",
    "BipolarOS",
    "core_adapt",
    "to_boundary",
    "adaptive_temperature",
    "audit_snapshot",
    "verify_no_neural_libraries",
]
