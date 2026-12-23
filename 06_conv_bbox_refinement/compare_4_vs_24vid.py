"""Apples-to-apples benchmark: 4-video vs 24-video ConvBBoxRefiner on TEST UNSEEN (n=179)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
PROJ = _HERE.parents[1]
ANN_DIR = PROJ / "02_video_annotator"
DIAG_DIR = PROJ / "03_vision_limits_diagnostics"
EXP05_DIR = PROJ / "05_bbox_accuracy_experiments"
SDD_ROOT = PROJ.parent / "SDD"

for p in (ANN_DIR, DIAG_DIR, EXP05_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from diagnostics.data_loader import TEST_SCENES  # noqa: E402
from src.conv_bbox_refiner import ConvBBoxRefiner  # noqa: E402
from src.sdd_format import discover_sdd_videos  # noqa: E402
import run_bbox_experiments as e05  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    em = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    te = e05._collect_perturbed_proposals(em, TEST_SCENES, frames_per_video=6, max_per_frame=10, seed=123)
    gt = [r["gt_box"] for r in te]
    raw = [r["prop_box"] for r in te]
    sh_idx = np.flatnonzero(np.asarray([r["is_shadow"] for r in te], dtype=bool))
    ss_idx = np.flatnonzero(~np.asarray([r["is_shadow"] for r in te], dtype=bool))

    r4 = ConvBBoxRefiner.load(ANN_DIR / "checkpoints" / "conv_bbox_refiner_sdd.json")
    r24 = ConvBBoxRefiner.load(ANN_DIR / "checkpoints" / "conv_bbox_refiner_sdd_24vid.json")

    rows = {"raw": e05._eval_boxes_metrics(raw, gt, "raw")}
    print(f"=== BBOX REFINEMENT: 4-VID vs 24-VID (TEST UNSEEN n={len(te)}) ===", flush=True)
    print(f"  RAW                           | ALL IoU={rows['raw']['mean_iou']:.4f} (>=.5:{rows['raw']['iou_ge_50']*100:5.1f}%, >=.7:{rows['raw']['iou_ge_70']*100:4.1f}%, err={rows['raw']['mean_center_err_px']:5.2f}px)", flush=True)

    for tag, ref in (("4VID", r4), ("24VID", r24)):
        for mode in ("conv_side", "shadow_gated", "shadow_gated_consensus"):
            pb = [ref.refine_box(r["frame"], r["prop_box"], mode=mode) for r in te]
            m_all = e05._eval_boxes_metrics(pb, gt, f"{tag}_{mode}")
            m_sh = e05._eval_boxes_metrics([pb[i] for i in sh_idx], [gt[i] for i in sh_idx], "sh")
            m_ss = e05._eval_boxes_metrics([pb[i] for i in ss_idx], [gt[i] for i in ss_idx], "ss")
            rows[f"{tag}_{mode}"] = {"all": m_all, "shadow": m_sh, "shift_scale": m_ss}
            print(
                f"  {tag:5s} {mode:22s} | ALL IoU={m_all['mean_iou']:.4f} (>=.5:{m_all['iou_ge_50']*100:5.1f}%, >=.7:{m_all['iou_ge_70']*100:4.1f}%, err={m_all['mean_center_err_px']:5.2f}px) "
                f"| SH={m_sh['mean_iou']:.4f} (>={m_sh['iou_ge_50']*100:4.1f}%) | SS={m_ss['mean_iou']:.4f}",
                flush=True,
            )

    out_p = _HERE.parent / "results" / "compare_4_vs_24vid_bbox.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"elapsed_sec": round(time.perf_counter() - t0, 2), "results": rows}, indent=2), encoding="utf-8")
    print(f"[DONE in {time.perf_counter()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
