"""Educazione parallela (12 core) del Video Annotator `Syn2PreSDDModel` (`sharp_diff`) su 24 video TRAIN."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_NUM_THREADS", "1")

PROJ_DIR = Path(__file__).resolve().parent
SDD_ROOT = PROJ_DIR.parents[1] / "SDD"
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from educate_conv_refiner_24vid import TRAIN_24  # noqa: E402
from src.parallel_educate import (  # noqa: E402
    ParallelEducateConfig,
    educate_model_from_extracted,
    extract_features_parallel_1fps,
)
from src.sdd_format import discover_sdd_videos  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    meta = json.loads((PROJ_DIR.parent / "01_trajectory_reasoning" / "results" / "sdd_processed_meta.json").read_text())
    forbidden_vids = set(meta["video_assignments"]["val"]) | set(meta["video_assignments"]["test"])
    overlap = set(TRAIN_24) & forbidden_vids
    assert not overlap, f"DATA LEAKAGE detected: {overlap}"

    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    train_entries = [entries_map[k] for k in TRAIN_24]
    print(f"[Annotator-24] Extracting sharp_diff features from {len(train_entries)} TRAIN videos (12 workers)...", flush=True)

    cfg = ParallelEducateConfig(
        input_domain="sharp_diff",
        sample_fps=1.0,
        max_frames_per_video=20,
        work_max_dim=720,
        jitter_per_positive=0,
        negatives_per_frame=6,
        max_positives_per_frame=24,
        n_workers=10,
        kernel_mode="compat",
        visual_t0=1.2,
        kinematic_t0=1.0,
        n_learned_filters=8,
        max_visual_witnesses=1200,
        max_gate_witnesses=900,
        max_kinematic_witnesses=1200,
        seed=42,
    )
    bundle = extract_features_parallel_1fps(train_entries, cfg=cfg)
    model, summary = educate_model_from_extracted(
        bundle,
        max_visual_witnesses=cfg.max_visual_witnesses,
        max_gate_witnesses=cfg.max_gate_witnesses,
        max_kinematic_witnesses=cfg.max_kinematic_witnesses,
        kernel_mode=cfg.kernel_mode,
        visual_t0=cfg.visual_t0,
        kinematic_t0=cfg.kinematic_t0,
        seed=cfg.seed,
    )
    out_p = PROJ_DIR / "checkpoints" / "sdd_real_sharp_strict_24vid.json"
    model.save(out_p)
    sum_p = out_p.with_suffix(".summary.json")
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    forbidden = verify_no_neural_libraries()
    assert forbidden == [], f"Forbidden neural libs detected: {forbidden}"
    print(
        f"[OK] Saved {out_p} ({out_p.stat().st_size / 1024:.1f} KB) | "
        f"elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
