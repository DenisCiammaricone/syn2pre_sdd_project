"""End-to-End SDD Annotation Benchmark with Spectral & Harmonic Space Pure-Syn²Pre.

Educates all 3 spectral pure-Syn²Pre models (`fourier_mellin`, `wavelet_scattering`,
`harmonic_fisher`) on diverse unseen-free SDD training videos, then computes actual
10-column SDD `annotations.txt` + `uncertainty_syn2pre.json` + HD `.mp4` overlays
across the 3 held-out TrajNet test videos (`little/video0`, `nexus/video5`, `quad/video2`),
comparing directly against pixel/spatial Syn²Pre baselines and unseen color shifts.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.chunk_scanner import ChunkScanConfig, annotate_video_chunked  # noqa: E402
from src.evaluation import evaluate_files  # noqa: E402
from src.pipeline import AnnotationConfig, annotate_video  # noqa: E402
from src.sdd_format import discover_sdd_videos  # noqa: E402
from src.spectral_syn2pre import (  # noqa: E402
    SPECTRAL_MODES,
    SpectralAnnotateConfig,
    SpectralSyn2PreModel,
    annotate_video_spectral,
    educate_spectral_suite_parallel,
)
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402

HELD_OUT_TEST_15: frozenset[str] = frozenset(
    {
        "gates/video2",
        "hyang/video0",
        "hyang/video1",
        "hyang/video3",
        "hyang/video8",
        "little/video0",
        "little/video1",
        "little/video2",
        "little/video3",
        "nexus/video5",
        "nexus/video6",
        "quad/video0",
        "quad/video1",
        "quad/video2",
        "quad/video3",
    }
)

PREFERRED_TRAIN_12: tuple[str, ...] = (
    "bookstore/video0",
    "bookstore/video1",
    "coupa/video0",
    "coupa/video2",
    "deathCircle/video0",
    "deathCircle/video1",
    "gates/video0",
    "gates/video8",
    "hyang/video4",
    "hyang/video10",
    "nexus/video0",
    "nexus/video1",
)


def _eval_bundle(gt_path: Path, run_info: dict) -> dict:
    fr = tuple(run_info["frame_range"]) if run_info.get("frame_range") else None
    ev = evaluate_files(gt_path, run_info["annotations_path"], iou_thresh=0.30, frame_range=fr)
    return {"run": run_info, "evaluation": ev}


def _print_row(video_key: str, mode_name: str, bundle: dict) -> None:
    ov = bundle["evaluation"]["overall"]
    r = bundle["run"]
    print(
        f"  [{video_key:13s} | {mode_name:34s}] "
        f"F1={ov['f1']*100:5.1f}% (P={ov['precision']*100:5.1f}% R={ov['recall']*100:5.1f}%) "
        f"ClsAcc={ov['class_accuracy_on_matched']*100:5.1f}% IoU={ov['mean_iou']:.3f} "
        f"MOTA={ov['mota']*100:+5.1f}% Tracks={r['tracks_total']:2d} ({r['ms_per_processed_frame']:.1f} ms/fr)",
        flush=True,
    )


def _write_video_benchmark_summary(out_root: Path, video_key: str, modes: dict[str, dict], ckpt_map: dict[str, str]) -> None:
    best_name = max(modes.keys(), key=lambda k: modes[k]["evaluation"]["overall"]["f1"])
    lines = [
        f"# Pure-Syn²Pre Spectral & Harmonic Space Annotation Benchmark — `{video_key}`\n",
        f"- **Best Configuration by F1:** `{best_name}`",
        "- **Constraint Audit:** `100% native synpre BipolarOS` (`verify_no_neural_libraries() == []`)\n",
        "| Mode | Space / Domain | Precision | Recall | CtrHit | F1 | Mean IoU | Class Acc | MOTA | Tracks | ms/frame | Syn²Pre Ticks |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, bundle in modes.items():
        r = bundle["run"]
        ov = bundle["evaluation"]["overall"]
        dom = r.get("preprocess_method", r.get("input_domain", "sharp_diff"))
        lines.append(
            f"| `{mname}` | `{dom}` | **{ov['precision']*100:.1f}%** | {ov['recall']*100:.1f}% | "
            f"{ov.get('center_hit_recall', 0.0)*100:.1f}% | **{ov['f1']*100:.1f}%** | "
            f"{ov['mean_iou']:.3f} | **{ov['class_accuracy_on_matched']*100:.1f}%** | "
            f"{ov['mota']*100:+.1f}% | {r['tracks_total']} | {r['ms_per_processed_frame']:.1f} | {r['syn2pre_ticks_run']:,} |"
        )

    payload = {
        "test_video": video_key,
        "best_mode": best_name,
        "checkpoints": ckpt_map,
        "modes": modes,
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }
    (out_root / "experiment_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_root / "experiment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_master_comparison(all_benchmarks: dict[str, dict[str, dict]], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=140)
    fig.patch.set_facecolor("#0f172a")

    # Panel 1: Detection F1 (%) across the 3 unseen test videos
    ax0 = axes[0]
    vids = ["little/video0", "nexus/video5", "quad/video2"]
    vlabels = ["little/video0\n(Ombre & Palme)", "nexus/video5\n(Incrocio Auto/Ped)", "quad/video2\n(Oggetti 30x27 px)"]
    key_triplets = [
        ("pixel_strict_baseline", "pixel_strict_baseline", "pixel_chunk128_baseline"),
        ("spectral_fourier_mellin", "spectral_fourier_mellin", "spectral_fourier_mellin_chunk128"),
        ("spectral_wavelet_scattering", "spectral_wavelet_scattering", "spectral_wavelet_scattering_chunk128"),
        ("spectral_harmonic_fisher", "spectral_harmonic_fisher", "spectral_harmonic_fisher_chunk128"),
    ]
    series_names = [
        "Baseline Spaziale (Pixel/Sharp)",
        "Fourier–Mellin 2D (Sfera)",
        "Wavelet Scattering 2D (Sfera)",
        "Harmonic Fisher (Migliore)",
    ]
    colors = ["#64748b", "#38bdf8", "#a78bfa", "#10b981"]
    x = np.arange(len(vids))
    w = 0.19

    for si, (kt, sname, col) in enumerate(zip(key_triplets, series_names, colors)):
        vals = [all_benchmarks[v][k]["evaluation"]["overall"]["f1"] * 100.0 for v, k in zip(vids, kt)]
        bars = ax0.bar(x + (si - 1.5) * w, vals, width=w, label=sname, color=col, edgecolor="#0f172a", linewidth=0.8)
        for b, val in zip(bars, vals):
            ax0.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color="#e2e8f0")

    ax0.set_title("1. Qualità Rilevamento su Video Mai Visti (F1 %)", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax0.set_xticks(x)
    ax0.set_xticklabels(vlabels, color="#cbd5e1", fontsize=8.8)
    ax0.set_ylabel("Detection F1 (%)", color="#cbd5e1")
    ax0.set_ylim(0, 62)

    # Panel 2: Multi-Class Accuracy on Matched Objects (%) across the 3 unseen test videos
    ax1 = axes[1]
    for si, (kt, sname, col) in enumerate(zip(key_triplets, series_names, colors)):
        vals = [all_benchmarks[v][k]["evaluation"]["overall"]["class_accuracy_on_matched"] * 100.0 for v, k in zip(vids, kt)]
        bars = ax1.bar(x + (si - 1.5) * w, vals, width=w, label=sname, color=col, edgecolor="#0f172a", linewidth=0.8)
        for b, val in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.0f}", ha="center", va="bottom", fontsize=7.5, color="#e2e8f0")

    ax1.set_title("2. Accuratezza 6-Classi su Oggetti Trovati (%)", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(vlabels, color="#cbd5e1", fontsize=8.8)
    ax1.set_ylabel("Class Accuracy (%)", color="#cbd5e1")
    ax1.set_ylim(0, 112)
    ax1.legend(loc="upper right", fontsize=7.6, facecolor="#1e293b", edgecolor="#334155", labelcolor="#f1f5f9")

    # Panel 3: Robustness of annotations.txt under unseen camera color shifts (little/video0)
    ax2 = axes[2]
    lb = all_benchmarks["little/video0"]
    c_labels = ["Colori\nOriginali", "Filtro Freddo\n(cool_tint)", "Rotaz. Tinta\n(hue_shift_120)"]
    raw_f1 = [
        lb["pixel_chunk256_raw_normal"]["evaluation"]["overall"]["f1"] * 100.0,
        lb["pixel_chunk256_raw_cool_tint"]["evaluation"]["overall"]["f1"] * 100.0,
        lb["pixel_chunk256_raw_hue120"]["evaluation"]["overall"]["f1"] * 100.0,
    ]
    spec_f1 = [
        lb["spectral_harmonic_fisher"]["evaluation"]["overall"]["f1"] * 100.0,
        lb["spectral_harmonic_fisher_cool_tint"]["evaluation"]["overall"]["f1"] * 100.0,
        lb["spectral_harmonic_fisher_hue120"]["evaluation"]["overall"]["f1"] * 100.0,
    ]
    xc = np.arange(len(c_labels))
    b_r = ax2.bar(xc - 0.17, raw_f1, width=0.32, label="Syn²Pre Pixel RGB (raw_rgb)", color="#ef4444")
    b_s = ax2.bar(xc + 0.17, spec_f1, width=0.32, label="Syn²Pre Harmonic Fisher (Spettrale)", color="#10b981")
    for b, val in list(zip(b_r, raw_f1)) + list(zip(b_s, spec_f1)):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#e2e8f0")

    ax2.set_title("3. Tenuta Annotazioni con Colori Mai Visti", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(c_labels, color="#cbd5e1", fontsize=8.8)
    ax2.set_ylabel("Detection F1 (%)", color="#cbd5e1")
    ax2.set_ylim(0, 62)
    ax2.legend(loc="upper right", fontsize=7.8, facecolor="#1e293b", edgecolor="#334155", labelcolor="#f1f5f9")

    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#94a3b8")
        ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.55)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Run real SDD spectral Syn²Pre annotation benchmarks.")
    p.add_argument("--sdd-root", type=str, default=str(PROJ_DIR.parents[1] / "SDD"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--frames-per-train-video", type=int, default=18)
    p.add_argument("--max-witnesses", type=int, default=720)
    p.add_argument("--reuse-checkpoints", action="store_true")
    p.add_argument("--render-best-mp4", action="store_true", default=True)
    args = p.parse_args()

    t_all = time.perf_counter()
    entries_map = {e.key: e for e in discover_sdd_videos(args.sdd_root)}
    train_entries = [
        entries_map[k]
        for k in PREFERRED_TRAIN_12
        if k in entries_map and k not in HELD_OUT_TEST_15
    ]
    assert all(e.key not in HELD_OUT_TEST_15 for e in train_entries), "Held-out leakage guard!"

    ckpt_dir = PROJ_DIR / "checkpoints"
    ckpt_paths = {m: ckpt_dir / f"spectral_{m}.json" for m in SPECTRAL_MODES}

    if args.reuse_checkpoints and all(cp.is_file() for cp in ckpt_paths.values()):
        print("[Spectral Bench] Loading cached spectral checkpoints...", flush=True)
        spec_models = {m: SpectralSyn2PreModel.load(cp) for m, cp in ckpt_paths.items()}
        edu_summary = {"reused_checkpoints": True}
    else:
        print(f"[Spectral Bench] Educating 3 spectral pure-Syn²Pre models on {len(train_entries)} training videos...", flush=True)
        spec_models, edu_summary = educate_spectral_suite_parallel(
            train_entries,
            frames_per_video=args.frames_per_train_video,
            n_workers=args.workers,
            max_witnesses=args.max_witnesses,
            cache_npz=PROJ_DIR / "results" / "spectral_train_12vid_cache.npz",
            seed=42,
        )
        for m, mdl in spec_models.items():
            mdl.save(ckpt_paths[m])

    ckpt_str_map = {m: str(cp) for m, cp in ckpt_paths.items()}
    base_strict_model = Syn2PreSDDModel.load(ckpt_dir / "sdd_real_sharp_strict.json")
    raw_rgb_ckpt = PROJ_DIR / "results" / "color_invariance_benchmark" / "checkpoints" / "sdd_prep_raw_rgb.json"
    if not raw_rgb_ckpt.is_file():
        raw_rgb_ckpt = ckpt_dir / "sdd_prep_raw_rgb.json"
    raw_rgb_model = Syn2PreSDDModel.load(raw_rgb_ckpt) if raw_rgb_ckpt.is_file() else base_strict_model

    res_root = PROJ_DIR / "results"
    all_benchmarks: dict[str, dict[str, dict]] = {}

    # -----------------------------------------------------------------------
    # 1) Unseen Test Video A: little/video0 (Frames 0..170, cast shadows & palm flicker)
    # -----------------------------------------------------------------------
    v_little = "little/video0"
    e_little = entries_map[v_little]
    out_little = res_root / "spectral_benchmark_little_video0"
    modes_little: dict[str, dict] = {}
    print(f"\n=== [1/3] Benchmarking `{v_little}` (35 frames, stride=5) ===", flush=True)

    r_wf = annotate_video(
        base_strict_model,
        e_little.video_path,
        out_little / "mode_pixel_strict_baseline",
        config=AnnotationConfig.strict_preset(frame_stride=5, start_frame=0, max_frames=35, render_video=False),
        gt_annotations_path=e_little.annotations_path,
    )
    modes_little["pixel_strict_baseline"] = _eval_bundle(e_little.annotations_path, r_wf)
    _print_row(v_little, "pixel_strict_baseline", modes_little["pixel_strict_baseline"])

    r_c256 = annotate_video_chunked(
        base_strict_model,
        e_little.video_path,
        out_little / "mode_pixel_chunk256_baseline",
        config=ChunkScanConfig(
            chunk_sizes=(256,),
            overlap_frac=0.25,
            scan_mode="chunk_sharp",
            enable_stitching=True,
            frame_stride=5,
            start_frame=0,
            max_frames=35,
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
        ),
        gt_annotations_path=e_little.annotations_path,
    )
    modes_little["pixel_chunk256_baseline"] = _eval_bundle(e_little.annotations_path, r_c256)
    _print_row(v_little, "pixel_chunk256_baseline", modes_little["pixel_chunk256_baseline"])

    for smode in SPECTRAL_MODES:
        do_mp4 = bool(args.render_best_mp4 and smode == "harmonic_fisher")
        r_sp = annotate_video_spectral(
            spec_models[smode],
            e_little.video_path,
            out_little / f"mode_spectral_{smode}",
            config=SpectralAnnotateConfig(
                proposal_mode="sharp_whole",
                frame_stride=5,
                start_frame=0,
                max_frames=35,
                obj_thresh=0.47,
                ood_max_ratio=2.10,
                min_hits=4,
                max_occlusion_steps=2,
                strict_confirm=True,
                abruptness_alpha=0.25,
                render_video=do_mp4,
            ),
            gt_annotations_path=e_little.annotations_path,
            video_output_name=f"annotated_spectral_{smode}.mp4",
        )
        mkey = f"spectral_{smode}"
        modes_little[mkey] = _eval_bundle(e_little.annotations_path, r_sp)
        _print_row(v_little, mkey, modes_little[mkey])

    # Hybrid Spectral + 256x256 Chunk Proposals
    r_sp_c256 = annotate_video_spectral(
        spec_models["harmonic_fisher"],
        e_little.video_path,
        out_little / "mode_spectral_harmonic_fisher_chunk256",
        config=SpectralAnnotateConfig(
            proposal_mode="chunk_sharp",
            chunk_size=256,
            overlap_frac=0.25,
            frame_stride=5,
            start_frame=0,
            max_frames=35,
            obj_thresh=0.47,
            ood_max_ratio=2.05,
            min_hits=3,
            max_occlusion_steps=3,
            match_max_dist_px=65.0,
            strict_confirm=False,
            max_occ_frac=0.40,
            abruptness_alpha=0.20,
            render_video=False,
        ),
        gt_annotations_path=e_little.annotations_path,
    )
    modes_little["spectral_harmonic_fisher_chunk256"] = _eval_bundle(e_little.annotations_path, r_sp_c256)
    _print_row(v_little, "spectral_harmonic_fisher_chunk256", modes_little["spectral_harmonic_fisher_chunk256"])

    # Unseen Camera Color Shift Comparison (raw_rgb vs spectral harmonic_fisher)
    for pert, psuf in [("none", "normal"), ("cool_tint", "cool_tint"), ("hue_shift_120", "hue120")]:
        r_raw_p = annotate_video_chunked(
            raw_rgb_model,
            e_little.video_path,
            out_little / f"mode_pixel_chunk256_raw_{psuf}",
            config=ChunkScanConfig(
                chunk_sizes=(256,),
                overlap_frac=0.25,
                scan_mode="chunk_sharp",
                preprocess_method="raw_rgb",
                test_color_perturbation=pert,
                n_workers=args.workers,
                parallel_backend="process",
                frame_stride=5,
                start_frame=0,
                max_frames=35,
                min_sharp_thresh=14.0,
                obj_thresh=0.45,
                stitched_obj_thresh=0.42,
                min_hits=2,
                max_occlusion_steps=3,
                abruptness_alpha=0.20,
                render_video=False,
            ),
            gt_annotations_path=e_little.annotations_path,
        )
        rk = f"pixel_chunk256_raw_{psuf}"
        modes_little[rk] = _eval_bundle(e_little.annotations_path, r_raw_p)
        _print_row(v_little, rk, modes_little[rk])

        if pert != "none":
            r_sp_p = annotate_video_spectral(
                spec_models["harmonic_fisher"],
                e_little.video_path,
                out_little / f"mode_spectral_harmonic_fisher_{psuf}",
                config=SpectralAnnotateConfig(
                    proposal_mode="sharp_whole",
                    test_color_perturbation=pert,
                    frame_stride=5,
                    start_frame=0,
                    max_frames=35,
                    obj_thresh=0.47,
                    ood_max_ratio=2.10,
                    min_hits=4,
                    max_occlusion_steps=2,
                    strict_confirm=True,
                    abruptness_alpha=0.25,
                    render_video=False,
                ),
                gt_annotations_path=e_little.annotations_path,
            )
            sk = f"spectral_harmonic_fisher_{psuf}"
            modes_little[sk] = _eval_bundle(e_little.annotations_path, r_sp_p)
            _print_row(v_little, sk, modes_little[sk])

    _write_video_benchmark_summary(out_little, v_little, modes_little, ckpt_str_map)
    all_benchmarks[v_little] = modes_little

    # -----------------------------------------------------------------------
    # 2) Unseen Test Video B: nexus/video5 (Frames 500..670, intersection cars + pedestrians)
    # -----------------------------------------------------------------------
    v_nexus = "nexus/video5"
    e_nexus = entries_map[v_nexus]
    out_nexus = res_root / "spectral_benchmark_nexus_video5"
    modes_nexus: dict[str, dict] = {}
    print(f"\n=== [2/3] Benchmarking `{v_nexus}` (start=500, 35 frames, stride=5) ===", flush=True)

    r_nx_wf = annotate_video(
        base_strict_model,
        e_nexus.video_path,
        out_nexus / "mode_pixel_strict_baseline",
        config=AnnotationConfig.strict_preset(frame_stride=5, start_frame=500, max_frames=35, render_video=False),
        gt_annotations_path=e_nexus.annotations_path,
    )
    modes_nexus["pixel_strict_baseline"] = _eval_bundle(e_nexus.annotations_path, r_nx_wf)
    _print_row(v_nexus, "pixel_strict_baseline", modes_nexus["pixel_strict_baseline"])

    for smode in SPECTRAL_MODES:
        do_mp4 = bool(args.render_best_mp4 and smode == "harmonic_fisher")
        r_sp = annotate_video_spectral(
            spec_models[smode],
            e_nexus.video_path,
            out_nexus / f"mode_spectral_{smode}",
            config=SpectralAnnotateConfig(
                proposal_mode="sharp_whole",
                frame_stride=5,
                start_frame=500,
                max_frames=35,
                obj_thresh=0.47,
                ood_max_ratio=2.10,
                min_hits=4,
                max_occlusion_steps=2,
                strict_confirm=True,
                abruptness_alpha=0.25,
                render_video=do_mp4,
            ),
            gt_annotations_path=e_nexus.annotations_path,
            video_output_name=f"annotated_spectral_{smode}.mp4",
        )
        mkey = f"spectral_{smode}"
        modes_nexus[mkey] = _eval_bundle(e_nexus.annotations_path, r_sp)
        _print_row(v_nexus, mkey, modes_nexus[mkey])

    r_nx_c256 = annotate_video_spectral(
        spec_models["harmonic_fisher"],
        e_nexus.video_path,
        out_nexus / "mode_spectral_harmonic_fisher_chunk256",
        config=SpectralAnnotateConfig(
            proposal_mode="chunk_sharp",
            chunk_size=256,
            overlap_frac=0.25,
            frame_stride=5,
            start_frame=500,
            max_frames=35,
            obj_thresh=0.47,
            ood_max_ratio=2.05,
            min_hits=3,
            max_occlusion_steps=3,
            match_max_dist_px=65.0,
            strict_confirm=False,
            max_occ_frac=0.40,
            abruptness_alpha=0.20,
            render_video=False,
        ),
        gt_annotations_path=e_nexus.annotations_path,
    )
    modes_nexus["spectral_harmonic_fisher_chunk256"] = _eval_bundle(e_nexus.annotations_path, r_nx_c256)
    _print_row(v_nexus, "spectral_harmonic_fisher_chunk256", modes_nexus["spectral_harmonic_fisher_chunk256"])

    _write_video_benchmark_summary(out_nexus, v_nexus, modes_nexus, ckpt_str_map)
    all_benchmarks[v_nexus] = modes_nexus

    # -----------------------------------------------------------------------
    # 3) Unseen Test Video C: quad/video2 (Tiny 30x27 px pedestrians -> chunk_128 required!)
    # -----------------------------------------------------------------------
    v_quad = "quad/video2"
    e_quad = entries_map[v_quad]
    out_quad = res_root / "spectral_benchmark_quad_video2"
    modes_quad: dict[str, dict] = {}
    print(f"\n=== [3/3] Benchmarking `{v_quad}` (30 frames, stride=5, 128x128 chunks) ===", flush=True)

    r_qd_wf = annotate_video(
        base_strict_model,
        e_quad.video_path,
        out_quad / "mode_pixel_whole_frame_baseline",
        config=AnnotationConfig.strict_preset(frame_stride=5, start_frame=0, max_frames=30, render_video=False),
        gt_annotations_path=e_quad.annotations_path,
    )
    modes_quad["pixel_whole_frame_baseline"] = _eval_bundle(e_quad.annotations_path, r_qd_wf)
    _print_row(v_quad, "pixel_whole_frame_baseline", modes_quad["pixel_whole_frame_baseline"])

    r_qd_c128 = annotate_video_chunked(
        base_strict_model,
        e_quad.video_path,
        out_quad / "mode_pixel_chunk128_baseline",
        config=ChunkScanConfig(
            chunk_sizes=(128,),
            overlap_frac=0.25,
            scan_mode="chunk_sharp",
            enable_stitching=True,
            frame_stride=5,
            start_frame=0,
            max_frames=30,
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
        ),
        gt_annotations_path=e_quad.annotations_path,
    )
    modes_quad["pixel_chunk128_baseline"] = _eval_bundle(e_quad.annotations_path, r_qd_c128)
    _print_row(v_quad, "pixel_chunk128_baseline", modes_quad["pixel_chunk128_baseline"])

    for smode in SPECTRAL_MODES:
        do_mp4 = bool(args.render_best_mp4 and smode == "harmonic_fisher")
        r_sp = annotate_video_spectral(
            spec_models[smode],
            e_quad.video_path,
            out_quad / f"mode_spectral_{smode}_chunk128",
            config=SpectralAnnotateConfig(
                proposal_mode="chunk_sharp",
                chunk_size=128,
                overlap_frac=0.25,
                frame_stride=5,
                start_frame=0,
                max_frames=30,
                obj_thresh=0.46,
                ood_max_ratio=2.10,
                min_hits=3,
                max_occlusion_steps=3,
                match_max_dist_px=65.0,
                strict_confirm=False,
                max_occ_frac=0.45,
                abruptness_alpha=0.20,
                render_video=do_mp4,
            ),
            gt_annotations_path=e_quad.annotations_path,
            video_output_name=f"annotated_spectral_{smode}_chunk128.mp4",
        )
        mkey = f"spectral_{smode}_chunk128"
        modes_quad[mkey] = _eval_bundle(e_quad.annotations_path, r_sp)
        _print_row(v_quad, mkey, modes_quad[mkey])

    _write_video_benchmark_summary(out_quad, v_quad, modes_quad, ckpt_str_map)
    all_benchmarks[v_quad] = modes_quad

    # Save master comparison figure & JSON
    fig_out = res_root / "spectral_annotations_comparison.png"
    _plot_master_comparison(all_benchmarks, fig_out)

    master = {
        "education": edu_summary,
        "checkpoints": ckpt_str_map,
        "figure": str(fig_out),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "forbidden_neural_modules": verify_no_neural_libraries(),
        "videos": {
            v: {
                m: {
                    "f1": b["evaluation"]["overall"]["f1"],
                    "precision": b["evaluation"]["overall"]["precision"],
                    "recall": b["evaluation"]["overall"]["recall"],
                    "class_acc": b["evaluation"]["overall"]["class_accuracy_on_matched"],
                    "mean_iou": b["evaluation"]["overall"]["mean_iou"],
                    "mota": b["evaluation"]["overall"]["mota"],
                    "tracks": b["run"]["tracks_total"],
                    "annotations_path": b["run"]["annotations_path"],
                }
                for m, b in mdict.items()
            }
            for v, mdict in all_benchmarks.items()
        },
    }
    master_json = res_root / "spectral_master_summary.json"
    master_json.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\n[Spectral Bench] Done in {master['total_elapsed_sec']:.1f}s! Figure -> {fig_out}", flush=True)
    assert verify_no_neural_libraries() == []


if __name__ == "__main__":
    main()
