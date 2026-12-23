"""CLI to convert a raw SDD video into SDD ``annotations.txt`` + Annotated Video using 100% Syn²Pre.

Examples:
  python progetti/sdd_video_annotator/annotate_video.py --video path/to/video.mov --model checkpoints/sdd_syn2pre.json --output-dir results/run_hybrid --mode hybrid
  python progetti/sdd_video_annotator/annotate_video.py --video path/to/video.mov --model checkpoints/sdd_syn2pre.json --output-dir results/run_motion --mode motion
  python progetti/sdd_video_annotator/annotate_video.py --video path/to/video.mov --model checkpoints/sdd_syn2pre.json --output-dir results/run_static --mode single_frame --frame-stride 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.evaluation import evaluate_files  # noqa: E402
from src.pipeline import AnnotationConfig, annotate_video  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Annotate a drone video into SDD annotations.txt + video using pure Syn²Pre.")
    p.add_argument("--video", type=str, required=True, help="Path to input video (.mov/.mp4/.gif/.npz or folder of PNG/JPG frames).")
    p.add_argument("--model", type=str, required=True, help="Path to educated Syn²Pre JSON checkpoint.")
    p.add_argument("--output-dir", type=str, required=True, help="Directory for annotations.txt, annotated video, and metrics JSON.")
    p.add_argument("--mode", choices=("motion", "single_frame", "hybrid", "sharp_diff"), default="hybrid", help="Detection regime.")
    p.add_argument("--frame-stride", type=int, default=1, help="Process every k-th frame (intermediate frames interpolated as generated=1).")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=None, help="Maximum number of processed frames (None = all).")
    p.add_argument("--sharp-lag", type=int, default=None, help="Temporal lag Delta for sharp_diff mode (default: auto ~0.40s; try 6 for dynamic/fast scenes).")
    p.add_argument("--strict", action="store_true", help="Enable High-Precision anti-FP preset (P1 binary Syn²Pre gate + OOD energy + flicker mask + directional shadow-tail trimming + anti-ghost tracking).")
    p.add_argument("--trim-shadows", dest="trim_shadows", action="store_true", default=None, help="Enable directional cast-shadow tail trimming on sharp_diff proposals.")
    p.add_argument("--no-trim-shadows", dest="trim_shadows", action="store_false", help="Disable directional cast-shadow tail trimming.")
    p.add_argument("--conv-refiner", type=str, default=None, help="Optional path to ConvBBoxRefiner JSON checkpoint for pure-Syn²Pre convolutional bbox refinement.")
    p.add_argument("--conv-refine-mode", choices=("shadow_gated_consensus", "shadow_gated", "consensus", "conv_side"), default="shadow_gated_consensus", help="Convolutional bbox refinement mode.")
    p.add_argument("--alpha", type=float, default=None, help="Optional abrupt-motion filter coefficient alpha in [0, 1].")
    p.add_argument("--motion-thresh", type=float, default=0.50, help="Syn²Pre P(object) threshold for motion proposals.")
    p.add_argument("--static-thresh", type=float, default=0.64, help="Syn²Pre P(object) threshold for single-frame proposals.")
    p.add_argument("--static-max-proposals", type=int, default=85, help="Max candidate windows per static scan.")
    p.add_argument("--static-scan-interval", type=int, default=8, help="In hybrid mode, run full static scan every N processed steps.")
    p.add_argument("--dense-grid", action="store_true", help="Use dense sliding-window grid in single_frame mode.")
    p.add_argument("--no-stabilize", action="store_true", help="Disable FFT camera jitter stabilization.")
    p.add_argument("--no-render", action="store_true", help="Skip rendering annotated video (produce annotations.txt only).")
    p.add_argument("--gt-annotations", type=str, default=None, help="Optional GT annotations.txt for live overlay & evaluation.")
    p.add_argument("--draw-gt", action="store_true", help="Draw thin white GT boxes on annotated video when --gt-annotations is given.")
    p.add_argument("--iou-thresh", type=float, default=0.30, help="IoU threshold for evaluation when --gt-annotations is provided.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model = Syn2PreSDDModel.load(args.model)
    if args.strict:
        strict_kw = dict(
            frame_stride=args.frame_stride,
            start_frame=args.start_frame,
            max_frames=args.max_frames,
            sharp_lag=args.sharp_lag,
            abruptness_alpha=0.25 if args.alpha is None else args.alpha,
            stabilize_camera=not args.no_stabilize,
            render_video=not args.no_render,
            draw_gt_overlay=args.draw_gt,
            conv_bbox_refiner_path=args.conv_refiner,
            conv_refine_mode=args.conv_refine_mode,
        )
        if args.trim_shadows is not None:
            strict_kw["trim_shadow_tails"] = args.trim_shadows
        cfg = AnnotationConfig.strict_preset(**strict_kw)
    else:
        cfg = AnnotationConfig(
            mode=args.mode,
            frame_stride=args.frame_stride,
            start_frame=args.start_frame,
            max_frames=args.max_frames,
            sharp_lag=args.sharp_lag,
            trim_shadow_tails=bool(args.trim_shadows) if args.trim_shadows is not None else False,
            abruptness_alpha=0.0 if args.alpha is None else args.alpha,
            motion_obj_thresh=args.motion_thresh,
            static_obj_thresh=args.static_thresh,
            static_max_proposals=args.static_max_proposals,
            static_scan_interval=args.static_scan_interval,
            static_dense_grid=args.dense_grid,
            stabilize_camera=not args.no_stabilize,
            render_video=not args.no_render,
            draw_gt_overlay=args.draw_gt,
            conv_bbox_refiner_path=args.conv_refiner,
            conv_refine_mode=args.conv_refine_mode,
        )

    run_info = annotate_video(
        model,
        args.video,
        args.output_dir,
        config=cfg,
        gt_annotations_path=args.gt_annotations,
    )

    report = {"run": run_info}
    if args.gt_annotations and Path(args.gt_annotations).is_file():
        fr = tuple(run_info["frame_range"]) if run_info["frame_range"] else None
        ev = evaluate_files(
            args.gt_annotations,
            run_info["annotations_path"],
            iou_thresh=args.iou_thresh,
            frame_range=fr,
        )
        report["evaluation"] = ev

    report_path = Path(args.output_dir) / "run_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[Syn2Pre Annotate] Mode            : {run_info['mode']} (kernel={run_info['kernel_mode']})")
    print(f"[Syn2Pre Annotate] annotations.txt : {run_info['annotations_path']} ({run_info['annotation_rows']} rows)")
    print(f"[Syn2Pre Annotate] Annotated video : {run_info['annotated_video_path']} (backend={run_info['video_writer_backend']})")
    print(
        f"[Syn2Pre Annotate] Tracks          : total={run_info['tracks_total']} "
        f"(moving={run_info['tracks_moving']}, stationary={run_info['tracks_stationary']})"
    )
    print(
        f"[Syn2Pre Annotate] Runtime         : {run_info['elapsed_sec']:.2f}s "
        f"({run_info['ms_per_processed_frame']:.1f} ms/frame) | Syn2Pre ticks={run_info['syn2pre_ticks_run']:,}"
    )
    if "evaluation" in report:
        ev = report["evaluation"]
        print(
            f"[Syn2Pre Eval] Overall F1={ev['overall']['f1']*100:.1f}% "
            f"(P={ev['overall']['precision']*100:.1f}%, R={ev['overall']['recall']*100:.1f}%, IoU={ev['overall']['mean_iou']:.3f}, "
            f"ClsAcc={ev['overall']['class_accuracy_on_matched']*100:.1f}%, MOTA={ev['overall']['mota']*100:.1f}%)"
        )
        print(
            f"[Syn2Pre Eval] Moving Rec={ev['moving']['recall']*100:.1f}% ({ev['moving']['tracks_detected']}/{ev['moving']['gt_tracks']} tracks) | "
            f"Stationary Rec={ev['stationary']['recall']*100:.1f}% ({ev['stationary']['tracks_detected']}/{ev['stationary']['gt_tracks']} tracks)"
        )


if __name__ == "__main__":
    main()
