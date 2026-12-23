"""Run All 6 Scientific Diagnostic Experiments on Syn²Pre's Structural Limits on Images.

Executes sequentially (100% pure ``synpre`` + NumPy/PIL/Matplotlib, zero neural libs):
  1. ``exp01_dimensionality``    : Curse of dimensionality & distance concentration
  2. ``exp02_invariance``        : Translation, rotation, scale, background & color fragility
  3. ``exp03_ablation_shortcuts``: Raw pixels vs appearance vs Geometry-ONLY shortcut test
  4. ``exp04_pr_geometry``       : Full PR curves, ECE calibration & witness-space overlap
  5. ``exp05_error_anatomy``     : TIDE-style error breakdown & moving vs stationary blindness
  6. ``exp06_scaling_pareto``    : O(W·D) latency blow-up, 75% SDD plateau & Pareto vs Ridge/HOG
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Avoid MKL/OpenBLAS thread deadlock on Windows linear-algebra solves
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from diagnostics.data_loader import verify_no_neural_libraries  # noqa: E402
from diagnostics.exp01_dimensionality import run_experiment as run_exp01  # noqa: E402
from diagnostics.exp02_invariance import run_experiment as run_exp02  # noqa: E402
from diagnostics.exp03_ablation_shortcuts import run_experiment as run_exp03  # noqa: E402
from diagnostics.exp04_pr_geometry import run_experiment as run_exp04  # noqa: E402
from diagnostics.exp05_error_anatomy import run_experiment as run_exp05  # noqa: E402
from diagnostics.exp06_scaling_pareto import run_experiment as run_exp06  # noqa: E402
from diagnostics.exp07_spectral_spaces import run_experiment as run_exp07  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    summary = {}
    for name, fn in [
        ("exp01_dimensionality", run_exp01),
        ("exp02_invariance", run_exp02),
        ("exp03_ablation_shortcuts", run_exp03),
        ("exp04_pr_geometry", run_exp04),
        ("exp05_error_anatomy", run_exp05),
        ("exp06_scaling_pareto", run_exp06),
        ("exp07_spectral_spaces", run_exp07),
    ]:
        print(f"\n==================== RUNNING {name} ====================", flush=True)
        summary[name] = fn()

    summary["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    summary["forbidden_neural_modules"] = verify_no_neural_libraries()
    assert summary["forbidden_neural_modules"] == [], "Forbidden neural libs loaded!"

    out_p = ROOT_DIR / "results" / "summary_all.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE] Completed all 6 diagnostic experiments in {summary['total_elapsed_sec']:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
