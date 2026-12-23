"""Educate and persist the pure-Syn²Pre ConvBBoxRefiner checkpoint on SDD TRAIN scenes."""
from __future__ import annotations

import sys
import time
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent
DIAG_DIR = PROJ_DIR.parent / "03_vision_limits_diagnostics"
SDD_ROOT = PROJ_DIR.parents[1] / "SDD"

for p in (PROJ_DIR, DIAG_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from diagnostics.data_loader import TRAIN_SCENES  # noqa: E402
from src.conv_bbox_refiner import ConvBBoxRefiner  # noqa: E402
from src.sdd_format import discover_sdd_videos  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    train_entries = [entries_map[k] for k in TRAIN_SCENES if k in entries_map]
    print(f"[Educate ConvBBoxRefiner] TRAIN scenes: {[e.key for e in train_entries]}", flush=True)

    refiner = ConvBBoxRefiner()
    info = refiner.fit_from_sdd_entries(train_entries, frames_per_video=8, max_per_frame=10, seed=42)
    out_p = PROJ_DIR / "checkpoints" / "conv_bbox_refiner_sdd.json"
    refiner.save(out_p)

    forbidden = verify_no_neural_libraries()
    assert forbidden == [], f"Forbidden neural libs detected: {forbidden}"
    print(
        f"[OK] Saved {out_p} ({out_p.stat().st_size / 1024:.1f} KB) "
        f"| boxes={info['n_train_boxes']}, side_witnesses={info['n_side_witnesses']}, "
        f"ticks={info['ticks_after_fit']:,} | {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
