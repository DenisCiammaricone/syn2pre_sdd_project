"""CLI for Parallel Chunk-Based Pure-Syn²Pre Video Annotation -> SDD annotations.txt.

Examples:
  # Scan little/video0 using 64x64 chunks across 8 parallel processes
  python progetti/sdd_video_annotator/annotate_chunked.py ^
      --video progetti/SDD/videos/little/video0/video.mov ^
      --model progetti/sdd_video_annotator/checkpoints/sdd_real_sharp_strict.json ^
      --output-dir progetti/sdd_video_annotator/results/chunk_64_little ^
      --chunk-sizes 64 --workers 8 --frame-stride 5 --max-frames 40 ^
      --gt-annotations progetti/SDD/annotations/little/video0/annotations.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.chunk_scanner import ChunkScanConfig, annotate_video_chunked  # noqa: E402
from src.color_preprocess import PERTURBATION_MODES, PREPROCESS_METHODS  # noqa: E402
from src.evaluation import evaluate_files  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Parallel Chunk-Based Pure-Syn²Pre SDD Video Annotator.")
    p.add_argument("--video", type=str, required=True, help="Path to raw video (.mov/.mp4/.gif/.npz/frames).")
    p.add_argument("--model", type=str, required=True, help="Path to educated Syn²Pre JSON checkpoint.")
    p.add_argument("--output-dir", type=str, required=True, help="Output directory for annotations.txt and video.")
    p.add_argument(
        "--chunk-sizes",
        type=int,
        nargs="+",
        default=[64],
        help="One or more chunk sizes in pixels (e.g. 32, 64, 96, 128, 256, or 64 128).",
    )
    p.add_argument("--overlap", type=float, default=0.25, help="Overlap fraction between adjacent chunks (default: 0.25).")
    p.add_argument(
        "--scan-mode",
        type=str,
        default="chunk_sharp",
        choices=("chunk_sharp", "chunk_static", "chunk_hybrid"),
    )
    p.add_argument("--preprocess", type=str, default=None, choices=PREPROCESS_METHODS, help="Override image preprocessor.")
    p.add_argument("--perturb", type=str, default="none", choices=PERTURBATION_MODES, help="Test unseen-color perturbation.")
    p.add_argument("--workers", type=int, default=8, help="Number of parallel workers (1 = sequential).")
    p.add_argument("--backend", type=str, default="process", choices=("process", "thread", "sequential"))
    p.add_argument("--frame-stride", type=int, default=5)
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--sharp-lag", type=int, default=None)
    p.add_argument("--min-sharp-thresh", type=float, default=15.0)
    p.add_argument("--obj-thresh", type=float, default=0.48)
    p.add_argument("--no-stitch", action="store_true", help="Disable smart cross-chunk border stitching.")
    p.add_argument("--render-video", action="store_true", help="Render annotated HD MP4 video.")
    p.add_argument("--draw-gt", action="store_true", help="Overlay GT boxes in rendered video.")
    p.add_argument("--draw-grid", action="store_true", help="Overlay chunk grid in rendered video.")
    p.add_argument("--gt-annotations", type=str, default=None, help="Optional GT annotations.txt for evaluation.")
    args = p.parse_args()

    model = Syn2PreSDDModel.load(args.model)
    prep = args.preprocess if args.preprocess is not None else model.metadata.get("preprocess_method", "raw_rgb")

    cfg = ChunkScanConfig(
        chunk_sizes=tuple(args.chunk_sizes),
        overlap_frac=args.overlap,
        scan_mode=args.scan_mode,
        preprocess_method=prep,
        test_color_perturbation=args.perturb,
        n_workers=args.workers,
        parallel_backend=args.backend,
        frame_stride=args.frame_stride,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        sharp_lag=args.sharp_lag,
        min_sharp_thresh=args.min_sharp_thresh,
        obj_thresh=args.obj_thresh,
        enable_stitching=not args.no_stitch,
        render_video=args.render_video,
        draw_gt_overlay=args.draw_gt,
        draw_chunk_grid=args.draw_grid,
    )

    run_info = annotate_video_chunked(
        model,
        args.video,
        args.output_dir,
        config=cfg,
        gt_annotations_path=args.gt_annotations,
    )
    out = {"run": run_info}
    if args.gt_annotations and Path(args.gt_annotations).is_file():
        fr = tuple(run_info["frame_range"]) if run_info["frame_range"] else None
        out["evaluation"] = evaluate_files(args.gt_annotations, run_info["annotations_path"], iou_thresh=0.30, frame_range=fr)

    out_json = Path(args.output_dir) / "run_summary.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    assert verify_no_neural_libraries() == [], "Forbidden neural libraries loaded!"


if __name__ == "__main__":
    main()
