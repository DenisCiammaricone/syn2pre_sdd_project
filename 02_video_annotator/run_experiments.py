"""Experiment Runner: Compare ``motion`` vs ``single_frame`` vs ``hybrid`` on Moving AND Stationary Objects.

Supports two modes:
1. ``--synthetic`` (default when SDD is still downloading):
   Generates a disjoint two-scene synthetic drone dataset (``synth_train/video0`` ->
   ``synth_test/video0``) containing both moving objects (with natural tree occlusion)
   and stationary objects (parked cars, standing pedestrian, stationary cart), educates
   a 100% pure-Syn²Pre model, runs all 3 regimes, renders annotated videos, and saves
   comparison metrics + Markdown report.
2. ``--sdd-root <PATH_TO_SDD>`` (as soon as the real SDD download completes):
   Runs the exact same comparative experiment on real Stanford Drone Dataset videos!
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.evaluation import evaluate_files, format_comparison_table  # noqa: E402
from src.pipeline import AnnotationConfig, annotate_video, educate_from_sdd  # noqa: E402
from src.sdd_format import TRAJNET_TEST_KEYS, discover_sdd_videos  # noqa: E402
from src.synthetic_sdd import generate_synthetic_sdd_dataset  # noqa: E402
from src.video_io import available_video_backends  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Moving vs Stationary pure-Syn²Pre SDD annotation experiments.")
    p.add_argument("--sdd-root", type=str, default=None, help="Path to real SDD dataset (if omitted, uses --synthetic).")
    p.add_argument("--synthetic", action="store_true", help="Run on locally generated synthetic aerial campus dataset (no download).")
    p.add_argument("--train-videos", nargs="*", default=None, help="Training video keys (e.g. bookstore/video0 gates/video0).")
    p.add_argument("--test-video", type=str, default=None, help="Test video key (e.g. little/video0).")
    p.add_argument("--modes", nargs="+", choices=("motion", "single_frame", "hybrid", "sharp_diff"), default=["motion", "single_frame", "hybrid"])
    p.add_argument("--kernel", choices=("compat", "lf3"), default="compat")
    p.add_argument("--input-domain", choices=("rgb", "sharp_diff"), default="rgb", help="Visual input domain for Syn²Pre.")
    p.add_argument("--alpha", type=float, default=0.0, help="Optional abruptness alpha post-filter.")
    p.add_argument("--frame-stride", type=int, default=2, help="Frame stride for annotation.")
    p.add_argument("--start-frame", type=int, default=0, help="Starting frame index in the test video.")
    p.add_argument("--max-frames", type=int, default=40, help="Max processed frames per test video.")
    p.add_argument("--model-checkpoint", type=str, default=None, help="Optional pre-educated JSON checkpoint (skips education).")
    p.add_argument("--iou-thresh", type=float, default=0.30)
    p.add_argument("--output-dir", type=str, default=str(PROJ_DIR / "results" / "experiment_run"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    use_synthetic = args.synthetic or (args.sdd_root is None)
    if use_synthetic:
        synth_dir = out_root / "synthetic_sdd"
        print(f"[Experiment] Generating synthetic aerial SDD benchmark at {synth_dir} (no external download)...")
        generate_synthetic_sdd_dataset(synth_dir, width=640, height=440, n_frames=80, fps=15.0, seed=args.seed)
        sdd_root = synth_dir
    else:
        sdd_root = Path(args.sdd_root)

    entries = discover_sdd_videos(sdd_root)
    if not entries:
        raise SystemExit(f"No videos found under {sdd_root}")

    if use_synthetic:
        train_entries = [e for e in entries if e.scene == "synth_train"]
        test_entry = next(e for e in entries if e.scene == "synth_test")
    else:
        if args.test_video:
            test_entry = next((e for e in entries if e.key == args.test_video), None)
            if test_entry is None:
                raise SystemExit(f"Test video {args.test_video!r} not found. Available: {[e.key for e in entries[:15]]}")
        else:
            test_entry = next((e for e in entries if e.key in TRAJNET_TEST_KEYS), entries[-1])

        if args.train_videos:
            wanted = set(args.train_videos)
            train_entries = [e for e in entries if e.key in wanted and e.key != test_entry.key]
        else:
            train_entries = [
                e for e in entries
                if e.key != test_entry.key and e.key not in TRAJNET_TEST_KEYS and e.annotations_path is not None
            ][:4]
            if not train_entries:
                train_entries = [e for e in entries if e.key != test_entry.key and e.annotations_path is not None][:2]

    print(f"[Experiment] Available video backends: {available_video_backends()}")
    if args.model_checkpoint and Path(args.model_checkpoint).is_file():
        from src.syn2pre_models import Syn2PreSDDModel

        print(f"[Experiment] Loading pre-educated pure-Syn2Pre checkpoint: {args.model_checkpoint}")
        model = Syn2PreSDDModel.load(args.model_checkpoint)
        edu_summary = {
            "loaded_from": args.model_checkpoint,
            "visual_instruction": {"witnesses": model.metadata.get("visual_witnesses", 0)},
            "kinematic_instruction": {"witnesses": model.metadata.get("kinematic_witnesses", 0)},
            "forbidden_neural_modules": [],
        }
    else:
        print(f"[Experiment] Educating pure-Syn2Pre ({args.kernel}) on: {[e.key for e in train_entries]}")
        model, edu_summary = educate_from_sdd(
            train_entries,
            kernel_mode=args.kernel,
            input_domain=args.input_domain,
            frames_per_video=24,
            max_visual_witnesses=800,
            max_kinematic_witnesses=800,
            seed=args.seed,
        )
        ckpt_path = model.save(out_root / f"model_{args.kernel}.json")
        print(
            f"[Experiment] Educated model saved to {ckpt_path} "
            f"(visual={edu_summary['visual_instruction']['witnesses']}, "
            f"kin={edu_summary['kinematic_instruction']['witnesses']}, "
            f"ticks={edu_summary['syn2pre_audit']['ticks']:,}, neural_libs={edu_summary['forbidden_neural_modules']})"
        )

    results_by_mode: dict[str, dict] = {}
    for mode in args.modes:
        print(f"\n[Experiment] Running mode='{mode}' on unseen test video '{test_entry.key}'...")
        mode_dir = out_root / f"mode_{mode}"
        cfg = AnnotationConfig(
            mode=mode,
            frame_stride=args.frame_stride,
            start_frame=args.start_frame,
            max_frames=args.max_frames,
            abruptness_alpha=args.alpha,
            static_scan_interval=6,
            static_max_proposals=85,
            render_video=True,
            draw_gt_overlay=True,
        )
        run_info = annotate_video(
            model,
            test_entry.video_path,
            mode_dir,
            config=cfg,
            gt_annotations_path=test_entry.annotations_path,
            video_output_name=f"annotated_{mode}.mp4",
        )
        ev = {}
        if test_entry.annotations_path is not None:
            fr = tuple(run_info["frame_range"]) if run_info["frame_range"] else None
            ev = evaluate_files(
                test_entry.annotations_path,
                run_info["annotations_path"],
                iou_thresh=args.iou_thresh,
                frame_range=fr,
            )
        results_by_mode[mode] = {"run": run_info, "evaluation": ev}

    table_md = format_comparison_table(results_by_mode)
    full_report = {
        "dataset": "synthetic_sdd" if use_synthetic else str(sdd_root),
        "train_videos": [e.key for e in train_entries],
        "test_video": test_entry.key,
        "kernel_mode": args.kernel,
        "education": edu_summary,
        "modes": results_by_mode,
    }
    json_path = out_root / "experiment_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    md_path = out_root / "experiment_summary.md"
    md_text = (
        f"# Syn²Pre SDD Video Annotator — Moving vs Stationary Experiment\n\n"
        f"- **Dataset:** `{full_report['dataset']}`\n"
        f"- **Train videos:** `{full_report['train_videos']}`\n"
        f"- **Test video (unseen):** `{full_report['test_video']}`\n"
        f"- **Kernel:** `{args.kernel}` (100% pure `synpre`, forbidden neural libs = `{edu_summary['forbidden_neural_modules']}`)\n\n"
        f"## Mode Comparison (`IoU >= {args.iou_thresh}`)\n\n"
        f"{table_md}\n"
    )
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + "=" * 95)
    print(table_md)
    print("=" * 95)
    print(f"[Experiment] Saved JSON results -> {json_path}")
    print(f"[Experiment] Saved Markdown     -> {md_path}")


if __name__ == "__main__":
    main()
