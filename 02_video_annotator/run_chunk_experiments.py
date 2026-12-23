"""Comprehensive Chunk-Size, Parallelism & Smart Reconstruction Benchmark on SDD.

Evaluates 100% pure-Syn²Pre chunked object recognition across:
  1. Chunk sizes: ``32x32``, ``64x64``, ``96x96``, ``128x128``, ``256x256``,
     and multi-scale ``64+128`` vs whole-frame ``sharp_diff`` baseline!
  2. Stitching ablation on ``32x32`` and ``64x64`` (Smart Border-Stitch + Global
     Syn²Pre Re-Verify ON vs OFF).
  3. Parallel (``process`` x N workers & ``thread`` x N workers) vs Sequential
     (1 worker) wall-clock speedup and Syn²Pre tick accounting!

Saves GUI-discoverable ``experiment_results.json``, ``experiment_summary.md``,
SDD 10-column ``annotations.txt``, and annotated MP4s for visual inspection.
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
from src.evaluation import evaluate_files  # noqa: E402
from src.pipeline import AnnotationConfig, annotate_video  # noqa: E402
from src.sdd_format import discover_sdd_videos  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Chunk-size, parallelism & smart stitching benchmark on SDD.")
    p.add_argument("--sdd-root", type=str, default=str(PROJ_DIR.parents[1] / "SDD"))
    p.add_argument("--model", type=str, default=str(PROJ_DIR / "checkpoints" / "sdd_real_sharp_strict.json"))
    p.add_argument("--video", type=str, default="little/video0", help="Unseen SDD video key.")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--frame-stride", type=int, default=5)
    p.add_argument("--max-frames", type=int, default=35)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output-dir", type=str, default=str(PROJ_DIR / "results" / "chunk_benchmark_little_video0"))
    p.add_argument("--skip-parallel-ablation", action="store_true")
    p.add_argument("--render-best", action="store_true")
    args = p.parse_args()

    entries = {e.key: e for e in discover_sdd_videos(args.sdd_root)}
    entry = entries[args.video]
    model = Syn2PreSDDModel.load(args.model)
    prep = model.metadata.get("preprocess_method", "raw_rgb")
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1) Whole-frame baseline for direct comparison
    modes: dict[str, dict] = {}
    print(f"[Chunk Bench {args.video}] Running whole-frame baseline (sharp_diff)...")
    wf_cfg = AnnotationConfig.strict_preset(
        frame_stride=args.frame_stride,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        render_video=False,
    )
    wf_run = annotate_video(
        model,
        entry.video_path,
        out_root / "mode_whole_frame_strict",
        config=wf_cfg,
        gt_annotations_path=entry.annotations_path,
    )
    fr_wf = tuple(wf_run["frame_range"]) if wf_run["frame_range"] else None
    wf_ev = evaluate_files(entry.annotations_path, wf_run["annotations_path"], iou_thresh=0.30, frame_range=fr_wf)
    modes["whole_frame_strict"] = {"run": wf_run, "evaluation": wf_ev}

    # 2) Chunk size sweep + stitching ablation
    common_chunk = dict(
        scan_mode="chunk_sharp",
        preprocess_method=prep,
        overlap_frac=0.25,
        frame_stride=args.frame_stride,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        n_workers=args.workers,
        parallel_backend="process",
        min_sharp_thresh=15.0,
        obj_thresh=0.46,
        stitched_obj_thresh=0.42,
        min_hits=3,
        max_occlusion_steps=3,
        strict_confirm=False,
        abruptness_alpha=0.20,
        render_video=False,
    )

    configs: list[tuple[str, ChunkScanConfig]] = [
        ("chunk_32_nostitch", ChunkScanConfig(chunk_sizes=(32,), enable_stitching=False, **common_chunk)),
        ("chunk_32_stitched", ChunkScanConfig(chunk_sizes=(32,), enable_stitching=True, **common_chunk)),
        ("chunk_64_nostitch", ChunkScanConfig(chunk_sizes=(64,), enable_stitching=False, **common_chunk)),
        ("chunk_64_stitched", ChunkScanConfig(chunk_sizes=(64,), enable_stitching=True, **common_chunk)),
        ("chunk_96_stitched", ChunkScanConfig(chunk_sizes=(96,), enable_stitching=True, **common_chunk)),
        ("chunk_128_stitched", ChunkScanConfig(chunk_sizes=(128,), enable_stitching=True, **common_chunk)),
        ("chunk_256_stitched", ChunkScanConfig(chunk_sizes=(256,), enable_stitching=True, **common_chunk)),
        ("chunk_64_128_multi", ChunkScanConfig(chunk_sizes=(64, 128), enable_stitching=True, **common_chunk)),
    ]

    for cname, cfg in configs:
        print(f"[Chunk Bench {args.video}] Running {cname} (sizes={cfg.chunk_sizes}, workers={cfg.n_workers})...")
        run_info = annotate_video_chunked(
            model,
            entry.video_path,
            out_root / f"mode_{cname}",
            config=cfg,
            gt_annotations_path=entry.annotations_path,
            video_output_name=f"annotated_{cname}.mp4",
        )
        fr = tuple(run_info["frame_range"]) if run_info["frame_range"] else None
        ev = evaluate_files(entry.annotations_path, run_info["annotations_path"], iou_thresh=0.30, frame_range=fr)
        modes[cname] = {"run": run_info, "evaluation": ev}

    # 3) Parallel vs Sequential Speedup Benchmark on 64x64 chunks
    parallel_bench: dict[str, dict] = {}
    if not args.skip_parallel_ablation:
        p_frames = min(args.max_frames, 20)
        for label, backend, nw in [
            ("sequential_1w", "sequential", 1),
            (f"thread_{args.workers}w", "thread", args.workers),
            (f"process_{args.workers}w", "process", args.workers),
        ]:
            print(f"[Parallel Bench {args.video}] Running 64x64 with {label}...")
            pcfg = ChunkScanConfig(
                chunk_sizes=(64,),
                enable_stitching=True,
                **{**common_chunk, "max_frames": p_frames, "parallel_backend": backend, "n_workers": nw},
            )
            prun = annotate_video_chunked(
                model,
                entry.video_path,
                out_root / f"parallel_{label}",
                config=pcfg,
                gt_annotations_path=entry.annotations_path,
            )
            fr = tuple(prun["frame_range"]) if prun["frame_range"] else None
            pev = evaluate_files(entry.annotations_path, prun["annotations_path"], iou_thresh=0.30, frame_range=fr)
            parallel_bench[label] = {"run": prun, "evaluation": pev}

    # Optional: render annotated HD MP4 for the best chunk configuration by F1
    best_chunk_name = max(
        [k for k in modes if k.startswith("chunk_")],
        key=lambda k: modes[k]["evaluation"]["overall"]["f1"],
    )
    if args.render_best:
        best_cfg_map = {n: c for n, c in configs}
        bcfg = best_cfg_map[best_chunk_name]
        bcfg.render_video = True
        bcfg.draw_gt_overlay = True
        bcfg.draw_chunk_grid = True
        print(f"[Chunk Bench {args.video}] Rendering HD annotated video for winner `{best_chunk_name}`...")
        modes[best_chunk_name]["run"] = annotate_video_chunked(
            model,
            entry.video_path,
            out_root / f"mode_{best_chunk_name}",
            config=bcfg,
            gt_annotations_path=entry.annotations_path,
            video_output_name=f"annotated_{best_chunk_name}.mp4",
        )

    # Build clean Markdown summary
    lines = [
        f"# Pure-Syn²Pre Chunk-Based Object Recognition Benchmark — `{args.video}`\n",
        f"- **Model:** `{args.model}` (`input_domain={model.input_domain}`, `preprocess={prep}`)",
        f"- **Frames:** `start={args.start_frame}`, `stride={args.frame_stride}`, `max_frames={args.max_frames}`",
        f"- **Best Chunk Config:** `{best_chunk_name}`\n",
        "## 1. Chunk Size & Smart Stitching Comparison (`IoU >= 0.30`)\n",
        "| Config | Chunks/Frame | Active/Fr | Stitched | Precision | Recall | CtrHit | F1 | IoU | Cls Acc | MOTA | Tracks | ms/frame | Syn2Pre Ticks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, bundle in modes.items():
        r = bundle["run"]
        ov = bundle["evaluation"]["overall"]
        ch_tot = r.get("total_chunks_per_frame", 1)
        ch_act = r.get("avg_active_chunks_per_frame", 1.0)
        st_g = r.get("total_stitched_groups", 0)
        lines.append(
            f"| `{name}` | {ch_tot:,} | {ch_act:.1f} | {st_g:,} | "
            f"**{ov['precision']*100:.1f}%** | {ov['recall']*100:.1f}% | {ov.get('center_hit_recall', 0.0)*100:.1f}% | "
            f"**{ov['f1']*100:.1f}%** | {ov['mean_iou']:.3f} | {ov['class_accuracy_on_matched']*100:.1f}% | "
            f"{ov['mota']*100:+.1f}% | {r['tracks_total']} | {r['ms_per_processed_frame']:.1f} | {r['syn2pre_ticks_run']:,} |"
        )

    if parallel_bench:
        seq_ms = parallel_bench["sequential_1w"]["run"]["ms_per_processed_frame"]
        lines.extend(
            [
                "\n## 2. Parallel vs Sequential Chunk Scanning (`64x64` chunks)\n",
                "| Backend | Workers | Pool Startup (s) | Scan ms/frame | Speedup vs Seq | F1 | Precision | Recall | Syn2Pre Ticks |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, bundle in parallel_bench.items():
            r = bundle["run"]
            ov = bundle["evaluation"]["overall"]
            spd = seq_ms / max(r["ms_per_processed_frame"], 1e-3)
            lines.append(
                f"| `{r['parallel_backend']}` | {r['n_workers']} | {r['pool_startup_sec']:.2f} | "
                f"**{r['ms_per_processed_frame']:.1f}** | **{spd:.2f}x** | {ov['f1']*100:.1f}% | "
                f"{ov['precision']*100:.1f}% | {ov['recall']*100:.1f}% | {r['syn2pre_ticks_run']:,} |"
            )

    payload = {
        "dataset": str(args.sdd_root),
        "test_video": args.video,
        "model": str(args.model),
        "best_chunk_config": best_chunk_name,
        "modes": modes,
        "parallel_benchmark": parallel_bench,
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }
    (out_root / "experiment_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path = out_root / "experiment_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"[Chunk Bench] Saved -> {md_path}")
    assert verify_no_neural_libraries() == []


if __name__ == "__main__":
    main()
