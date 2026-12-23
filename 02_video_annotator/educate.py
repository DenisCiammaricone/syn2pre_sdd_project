"""CLI to educate a 100% pure-Syn²Pre SDD visual + kinematic model.

Examples (once SDD download finishes):
  python progetti/sdd_video_annotator/educate.py --sdd-root <PATH_TO_SDD> --output checkpoints/sdd_syn2pre.json
  python progetti/sdd_video_annotator/educate.py --sdd-root <PATH_TO_SDD> --videos bookstore/video0 deathCircle/video0 --kernel compat
  python progetti/sdd_video_annotator/educate.py --sdd-root <PATH_TO_SDD> --exclude-trajnet-test --kernel lf3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.pipeline import educate_from_sdd  # noqa: E402
from src.sdd_format import TRAJNET_TEST_KEYS, discover_sdd_videos  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Educate a 100% pure-Syn²Pre visual + kinematic SDD annotator model.")
    p.add_argument("--sdd-root", type=str, required=True, help="Root directory of Stanford Drone Dataset (or synthetic SDD).")
    p.add_argument("--output", type=str, default=str(PROJ_DIR / "checkpoints" / "sdd_syn2pre.json"), help="Output JSON checkpoint path.")
    p.add_argument("--videos", nargs="*", default=None, help="Optional list of scene/video keys (e.g. bookstore/video0 gates/video0).")
    p.add_argument("--exclude-trajnet-test", action="store_true", help="Exclude the 17 standard TrajNet test videos (zero leakage).")
    p.add_argument("--max-videos", type=int, default=8, help="Maximum number of training videos to sample from.")
    p.add_argument("--frames-per-video", type=int, default=24, help="Annotated frames sampled per training video.")
    p.add_argument("--kernel", choices=("compat", "lf3"), default="compat", help="Syn²Pre kernel mode: CoreISA compat or LF3 plasticity.")
    p.add_argument("--input-domain", choices=("rgb", "sharp_diff"), default="rgb", help="Visual domain: raw RGB or 3-frame Sharp Inter-Frame Change tensor.")
    p.add_argument("--visual-t0", type=float, default=1.2, help="Base Boltzmann temperature T0 for visual_detector (compat mode).")
    p.add_argument("--kinematic-t0", type=float, default=1.0, help="Base temperature T0 for kinematic_tracker.")
    p.add_argument("--max-visual-witnesses", type=int, default=1200, help="Maximum witnesses in visual_detector.")
    p.add_argument("--max-kinematic-witnesses", type=int, default=1200, help="Maximum witnesses in kinematic_tracker.")
    p.add_argument("--no-box-refine", action="store_true", help="Disable Syn²Pre bounding-box offset refinement.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    entries = discover_sdd_videos(args.sdd_root)
    entries = [e for e in entries if e.annotations_path is not None]
    if args.videos:
        wanted = set(args.videos)
        entries = [e for e in entries if e.key in wanted]
    elif args.exclude_trajnet_test:
        entries = [e for e in entries if e.key not in TRAJNET_TEST_KEYS]

    if not entries:
        raise SystemExit(f"No annotated SDD videos matched under {args.sdd_root}")

    if args.max_videos and len(entries) > args.max_videos:
        # Spread evenly across scenes
        step = max(1, len(entries) // args.max_videos)
        entries = entries[::step][: args.max_videos]

    print(f"[Syn2Pre Educate] Using {len(entries)} videos (domain={args.input_domain}): {[e.key for e in entries]}")
    model, summary = educate_from_sdd(
        entries,
        kernel_mode=args.kernel,
        input_domain=args.input_domain,
        visual_t0=args.visual_t0,
        kinematic_t0=args.kinematic_t0,
        max_visual_witnesses=args.max_visual_witnesses,
        max_kinematic_witnesses=args.max_kinematic_witnesses,
        frames_per_video=args.frames_per_video,
        enable_box_refinement=not args.no_box_refine,
        seed=args.seed,
    )
    out_path = model.save(args.output)
    summary_path = out_path.with_suffix(".summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[Syn2Pre Educate] Saved checkpoint -> {out_path}")
    print(f"[Syn2Pre Educate] Saved summary    -> {summary_path}")
    print(f"[Syn2Pre Educate] Visual witnesses : {summary['visual_instruction']['witnesses']} ({summary['visual_instruction']['class_counts']})")
    print(f"[Syn2Pre Educate] Kinematic witn.  : {summary['kinematic_instruction']['witnesses']}")
    print(f"[Syn2Pre Educate] Live Core ticks  : {summary['syn2pre_audit']['ticks']:,}")
    print(f"[Syn2Pre Educate] Neural libs used : {summary['forbidden_neural_modules']} (must be [])")


if __name__ == "__main__":
    main()
