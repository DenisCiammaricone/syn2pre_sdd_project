"""Validation of Updated High-Precision Preset (Strict v2: P1 Gate + Directional Shadow-Tail Trimming).

Compares on unseen TrajNet SDD test videos (``little/video0``, ``nexus/video5``, ``quad/video2``):
  - ``S1_p1_notrim_d12``    : P1_gate_nophy_045 + alpha=0.25, WITHOUT shadow-tail trimming (Δ=12)
  - ``S2_strict_v2_d12``    : NEW default ``AnnotationConfig.strict_preset()`` (+ shadow-tail trimming, Δ=12)
  - ``S3_strict_v2_d06``    : NEW ``strict_preset(sharp_lag=6)`` (fast/dynamic sunlit scenes)
  - ``S4_strict_v2_sup_d06``: ``strict_preset(sharp_suppress_shadows=True, sharp_lag=6)``

Saves GUI-discoverable ``experiment_results.json``, annotated HD MP4s, SDD ``annotations.txt``,
and FP-anatomy breakdown comparing near-miss shadow conversion into true positives.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.evaluation import evaluate_files  # noqa: E402
from src.pipeline import AnnotationConfig, annotate_video  # noqa: E402
from src.sdd_format import bbox_iou_matrix, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402


def _fp_anatomy(gt_path: Path, pred_path: Path) -> dict:
    gt_rows = read_annotations(gt_path, keep_lost=False)
    pred_rows = read_annotations(pred_path, keep_lost=False)
    if not pred_rows:
        return {"total": 0, "tp": 0, "near": 0, "halo": 0, "pure": 0, "real_hit_pct": 0.0}
    f_min, f_max = min(r.frame for r in pred_rows), max(r.frame for r in pred_rows)
    gt_by_f = group_by_frame([r for r in gt_rows if f_min <= r.frame <= f_max])
    pred_by_f = group_by_frame(pred_rows)
    tp = near = halo = pure = 0
    for f, prows in pred_by_f.items():
        grows = gt_by_f.get(f, [])
        pboxes = np.array([r.box for r in prows], dtype=np.float64)
        gboxes = np.array([r.box for r in grows], dtype=np.float64) if grows else np.zeros((0, 4))
        iou_m = bbox_iou_matrix(pboxes, gboxes) if len(grows) else np.zeros((len(prows), 0))
        for i, pr in enumerate(prows):
            max_iou = float(np.max(iou_m[i])) if iou_m.shape[1] else 0.0
            min_dist = float(min(np.hypot(pr.cx - gr.cx, pr.cy - gr.cy) for gr in grows)) if grows else 1e9
            if max_iou >= 0.30:
                tp += 1
            elif max_iou >= 0.10:
                near += 1
            elif max_iou > 0.0 or min_dist <= 45.0:
                halo += 1
            else:
                pure += 1
    tot = len(pred_rows)
    return {
        "total": tot,
        "tp": tp,
        "near": near,
        "halo": halo,
        "pure": pure,
        "real_hit_pct": round((tp + near + halo) / max(tot, 1) * 100.0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Validate updated strict_preset (P1 + directional shadow-tail trimming).")
    p.add_argument("--sdd-root", type=str, default=str(PROJ_DIR.parents[1] / "SDD"))
    p.add_argument("--model", type=str, default=str(PROJ_DIR / "checkpoints" / "sdd_real_sharp_strict.json"))
    p.add_argument("--video", type=str, required=True, help="SDD test video key (e.g. little/video0, nexus/video5, quad/video2).")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--frame-stride", type=int, default=5)
    p.add_argument("--max-frames", type=int, default=50)
    p.add_argument("--output-dir", type=str, required=True)
    args = p.parse_args()

    entries = {e.key: e for e in discover_sdd_videos(args.sdd_root)}
    entry = entries[args.video]
    model = Syn2PreSDDModel.load(args.model)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    common = dict(
        frame_stride=args.frame_stride,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        draw_gt_overlay=True,
    )
    stages = [
        ("S1_p1_notrim_d12", AnnotationConfig.strict_preset(**common, trim_shadow_tails=False, sharp_lag=12, render_video=False)),
        ("S2_strict_v2_d12", AnnotationConfig.strict_preset(**common, trim_shadow_tails=True, sharp_lag=12, render_video=True)),
        ("S3_strict_v2_d06", AnnotationConfig.strict_preset(**common, trim_shadow_tails=True, sharp_lag=6, render_video=True)),
        (
            "S4_strict_v2_sup_d06",
            AnnotationConfig.strict_preset(
                **common,
                sharp_suppress_shadows=True,
                trim_shadow_tails=True,
                sharp_lag=6,
                render_video=(args.video == "little/video0"),
            ),
        ),
    ]
    if args.video == "quad/video2":
        # On slow quad/video2, Δ=6 misses slow walkers; test Δ=12 and Δ=20 instead
        stages = [
            ("S1_p1_notrim_d12", AnnotationConfig.strict_preset(**common, trim_shadow_tails=False, sharp_lag=12, render_video=False)),
            ("S2_strict_v2_d12", AnnotationConfig.strict_preset(**common, trim_shadow_tails=True, sharp_lag=12, render_video=False)),
            ("S3_strict_v2_d20", AnnotationConfig.strict_preset(**common, trim_shadow_tails=True, sharp_lag=20, render_video=False)),
        ]

    modes: dict[str, dict] = {}
    lines = [
        f"# Strict v2 Validation (P1 Gate + Directional Shadow-Tail Trimming) — `{args.video}`\n",
        "| Stage | Precision | FP Boxes | Recall (IoU≥0.3) | CtrHit | F1 | IoU | Cls Acc | MOTA | Tracks | Real-Obj% | Pure-BG |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for sname, cfg in stages:
        print(f"[Strict v2 {args.video}] Running {sname} ...")
        sdir = out_root / f"mode_{sname}"
        run_info = annotate_video(
            model,
            entry.video_path,
            sdir,
            config=cfg,
            gt_annotations_path=entry.annotations_path,
            video_output_name=f"annotated_{sname}.mp4",
        )
        fr = tuple(run_info["frame_range"]) if run_info["frame_range"] else None
        ev = evaluate_files(entry.annotations_path, run_info["annotations_path"], iou_thresh=0.30, frame_range=fr)
        anat = _fp_anatomy(entry.annotations_path, Path(run_info["annotations_path"]))
        modes[sname] = {"run": run_info, "evaluation": ev, "fp_anatomy": anat}
        ov = ev["overall"]
        lines.append(
            f"| `{sname}` | **{ov['precision']*100:.1f}%** | {ov['fp']:,} | {ov['recall']*100:.1f}% | "
            f"{ov.get('center_hit_recall', 0.0)*100:.1f}% | **{ov['f1']*100:.1f}%** | {ov['mean_iou']:.3f} | "
            f"{ov['class_accuracy_on_matched']*100:.1f}% | {ov['mota']*100:+.1f}% | {run_info['tracks_total']} | "
            f"{anat['real_hit_pct']:.1f}% | {anat['pure']:,} |"
        )

    payload = {
        "dataset": str(args.sdd_root),
        "test_video": args.video,
        "model": str(args.model),
        "modes": modes,
    }
    (out_root / "experiment_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_p = out_root / "experiment_summary.md"
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"[Strict v2] Saved -> {md_p}")
    assert verify_no_neural_libraries() == []


if __name__ == "__main__":
    main()
