"""Progressive High-Precision / Anti-False-Positive Ablation Suite (100% Pure Syn²Pre).

Evaluates 5 controlled incremental configurations on real unseen Stanford Drone Dataset videos:
  E1_sharp_base   : Pure 3-frame sharp_diff baseline (standard tracking)
  E2_antighost    : + Strict Anti-Ghost Tracking (max_occ=2, min_hits=4, max_occ_frac=0.25)
  E3_physics      : + Persistent Flicker Mask + Chromatic Shadow Suppression + Optical Flow Coherence + Shadow Dedup
  E4_strict_gate  : + Dedicated Binary Syn²Pre Objectness Gate + Native OOD res["energy"] Rejection
  E5_strict_alpha : + Abruptness Filter (alpha=0.35)

Saves SDD annotations.txt, HD annotated MP4s, JSON results, and Markdown summary
(all auto-discovered by ``annotator_gui.py``).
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
from src.sdd_format import discover_sdd_videos  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402


def build_ablation_configs(
    *,
    frame_stride: int = 5,
    start_frame: int = 0,
    max_frames: int = 50,
    render_best_only: bool = False,
) -> list[tuple[str, AnnotationConfig]]:
    common = dict(
        mode="sharp_diff",
        frame_stride=frame_stride,
        start_frame=start_frame,
        max_frames=max_frames,
        draw_gt_overlay=True,
    )
    return [
        (
            "E1_sharp_base",
            AnnotationConfig(
                **common,
                sharp_suppress_shadows=False,
                use_flicker_mask=False,
                min_flow_coherence=0.0,
                min_chroma_contrast=0.0,
                use_binary_gate=False,
                max_occlusion_steps=12,
                min_hits=2,
                strict_confirm=False,
                max_occ_frac=1.0,
                dedup_shadow_clones=False,
                abruptness_alpha=0.0,
                render_video=not render_best_only,
            ),
        ),
        (
            "E2_antighost",
            AnnotationConfig(
                **common,
                sharp_suppress_shadows=False,
                use_flicker_mask=False,
                min_flow_coherence=0.0,
                min_chroma_contrast=0.0,
                use_binary_gate=False,
                max_occlusion_steps=2,
                min_hits=4,
                match_max_dist_px=48.0,
                strict_confirm=True,
                max_occ_frac=0.25,
                dedup_shadow_clones=False,
                abruptness_alpha=0.0,
                render_video=not render_best_only,
            ),
        ),
        (
            "E3_physics",
            AnnotationConfig(
                **common,
                sharp_suppress_shadows=True,
                use_flicker_mask=True,
                min_flow_coherence=0.45,
                min_chroma_contrast=0.12,
                max_flicker_duty=0.40,
                use_binary_gate=False,
                max_occlusion_steps=2,
                min_hits=4,
                match_max_dist_px=48.0,
                strict_confirm=True,
                max_occ_frac=0.25,
                dedup_shadow_clones=True,
                abruptness_alpha=0.0,
                render_video=not render_best_only,
            ),
        ),
        (
            "E4_strict_gate",
            AnnotationConfig(
                **common,
                sharp_suppress_shadows=True,
                use_flicker_mask=True,
                min_flow_coherence=0.45,
                min_chroma_contrast=0.12,
                max_flicker_duty=0.40,
                use_binary_gate=True,
                gate_thresh=0.55,
                ood_energy_mult=1.45,
                max_occlusion_steps=2,
                min_hits=4,
                match_max_dist_px=48.0,
                strict_confirm=True,
                max_occ_frac=0.25,
                dedup_shadow_clones=True,
                abruptness_alpha=0.0,
                render_video=True,
            ),
        ),
        (
            "E5_strict_alpha",
            AnnotationConfig(
                **common,
                sharp_suppress_shadows=True,
                use_flicker_mask=True,
                min_flow_coherence=0.45,
                min_chroma_contrast=0.12,
                max_flicker_duty=0.40,
                use_binary_gate=True,
                gate_thresh=0.55,
                ood_energy_mult=1.45,
                max_occlusion_steps=2,
                min_hits=4,
                match_max_dist_px=48.0,
                strict_confirm=True,
                max_occ_frac=0.25,
                dedup_shadow_clones=True,
                abruptness_alpha=0.35,
                render_video=True,
            ),
        ),
    ]


def format_ablation_table(results: dict[str, dict]) -> str:
    header = (
        "| Stage | Precision | FP Boxes | Recall (IoU≥0.3) | CtrHit | F1 | IoU | Cls Acc | MOTA | Tracks | ms/frame |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for stage, b in results.items():
        ov = b["evaluation"]["overall"]
        run = b["run"]
        lines.append(
            f"| `{stage}` | **{ov['precision']*100:.1f}%** | {ov['fp']:,} | {ov['recall']*100:.1f}% | "
            f"{ov.get('center_hit_recall', 0.0)*100:.1f}% | **{ov['f1']*100:.1f}%** | "
            f"{ov['mean_iou']:.3f} | {ov['class_accuracy_on_matched']*100:.1f}% | "
            f"{ov['mota']*100:+.1f}% | {run['tracks_total']} | {run['ms_per_processed_frame']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Run progressive high-precision anti-FP ablation on real SDD.")
    p.add_argument("--sdd-root", type=str, default=str(PROJ_DIR.parents[1] / "SDD"))
    p.add_argument("--model", type=str, required=True, help="Educated sharp_diff Syn²Pre checkpoint JSON.")
    p.add_argument("--test-video", type=str, required=True, help="SDD video key (e.g. little/video0, nexus/video5).")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--frame-stride", type=int, default=5)
    p.add_argument("--max-frames", type=int, default=50)
    p.add_argument("--iou-thresh", type=float, default=0.30)
    p.add_argument("--output-dir", type=str, required=True)
    args = p.parse_args()

    entries = {e.key: e for e in discover_sdd_videos(args.sdd_root)}
    if args.test_video not in entries:
        raise SystemExit(f"Video {args.test_video!r} not found under {args.sdd_root}")
    entry = entries[args.test_video]

    model = Syn2PreSDDModel.load(args.model)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    configs = build_ablation_configs(
        frame_stride=args.frame_stride,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        render_best_only=True,
    )

    results: dict[str, dict] = {}
    for stage_name, cfg in configs:
        print(f"[Ablation {args.test_video}] Running {stage_name} ...")
        stage_dir = out_root / f"mode_{stage_name}"
        run_info = annotate_video(
            model,
            entry.video_path,
            stage_dir,
            config=cfg,
            gt_annotations_path=entry.annotations_path,
            video_output_name=f"annotated_{stage_name}.mp4",
        )
        ev = {}
        if entry.annotations_path is not None:
            fr = tuple(run_info["frame_range"]) if run_info["frame_range"] else None
            ev = evaluate_files(
                entry.annotations_path,
                run_info["annotations_path"],
                iou_thresh=args.iou_thresh,
                frame_range=fr,
            )
        results[stage_name] = {"run": run_info, "evaluation": ev}

    table = format_ablation_table(results)
    payload = {
        "dataset": str(args.sdd_root),
        "test_video": args.test_video,
        "model": str(args.model),
        "modes": results,
    }
    json_path = out_root / "experiment_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    md_path = out_root / "experiment_summary.md"
    md_path.write_text(
        f"# High-Precision Anti-FP Ablation — `{args.test_video}` (100% Pure Syn²Pre)\n\n"
        f"- **Model:** `{args.model}` (`has_objectness_gate={model.has_objectness_gate()}`)\n\n"
        f"{table}\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 105)
    print(f"ABLATION RESULTS: {args.test_video}")
    print(table)
    print("=" * 105)
    print(f"[Ablation] Saved -> {md_path}")


if __name__ == "__main__":
    main()
