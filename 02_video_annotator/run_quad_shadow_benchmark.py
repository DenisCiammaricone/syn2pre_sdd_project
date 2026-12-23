"""Educate and Benchmark `quad_sphere_shadow` (Quad-Sphere + Dedicated Shadow-Tail Regressor)
inside `02_video_annotator` on real unseen SDD test videos (`little/video0`, `nexus/video5`, `quad/video2`).

Strictly separates training scenes from test scenes and compares directly against the
existing `spectral_master_summary.json` results (100% pure Syn²Pre, zero neural libraries).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.evaluation import evaluate_annotations  # noqa: E402
from src.sdd_format import discover_sdd_videos, read_annotations  # noqa: E402
from src.spectral_syn2pre import (  # noqa: E402
    SpectralAnnotateConfig,
    annotate_video_spectral,
    educate_spectral_suite_parallel,
)
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402

SDD_ROOT = PROJ_DIR.parents[1] / "SDD"
TRAIN_KEYS = (
    "bookstore/video0",
    "coupa/video2",
    "deathCircle/video0",
    "gates/video8",
)
TEST_KEYS = (
    "little/video0",
    "nexus/video5",
    "quad/video2",
)


def main() -> None:
    t0 = time.perf_counter()
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    train_entries = [entries_map[k] for k in TRAIN_KEYS if k in entries_map]
    print(f"[Quad+Shadow] Educating on {len(train_entries)} TRAIN scenes: {[e.key for e in train_entries]}", flush=True)

    models, edu_summary = educate_spectral_suite_parallel(
        train_entries,
        frames_per_video=12,
        n_workers=4,
        max_witnesses=720,
        cache_npz=PROJ_DIR / "checkpoints" / "quad_sphere_shadow_edu_cache.npz",
        seed=42,
    )
    mq = models["quad_sphere_shadow"]
    ckpt_p = mq.save(PROJ_DIR / "checkpoints" / "spectral_quad_sphere_shadow.json")
    print(f"[Quad+Shadow] Saved checkpoint -> {ckpt_p}", flush=True)

    # Load previous baseline summary for side-by-side comparison
    prev_summary_p = PROJ_DIR / "results" / "spectral_master_summary.json"
    prev_videos = json.loads(prev_summary_p.read_text(encoding="utf-8")).get("videos", {}) if prev_summary_p.is_file() else {}

    out_results = {
        "model": "quad_sphere_shadow",
        "checkpoint": str(ckpt_p),
        "education": edu_summary["models"]["quad_sphere_shadow"],
        "train_videos": [e.key for e in train_entries],
        "videos": {},
    }

    for vkey in TEST_KEYS:
        if vkey not in entries_map:
            continue
        entry = entries_map[vkey]
        out_dir = PROJ_DIR / "results" / f"quad_shadow_{vkey.replace('/', '_')}"
        cfg = SpectralAnnotateConfig(
            proposal_mode="sharp_whole",
            frame_stride=5,
            start_frame=0,
            max_frames=35,
            obj_thresh=0.45,
            ood_max_ratio=2.30,
            nms_iou=0.38,
            min_hits=4,
            max_occlusion_steps=2,
            match_max_dist_px=48.0,
            strict_confirm=True,
            max_occ_frac=0.25,
            abruptness_alpha=0.25,
            render_video=False,
        )
        run_info = annotate_video_spectral(
            mq, entry.video_path, out_dir, config=cfg, gt_annotations_path=entry.annotations_path
        )
        ev = evaluate_annotations(
            read_annotations(run_info["annotations_path"], keep_lost=False),
            read_annotations(entry.annotations_path, keep_lost=False),
            frame_range=tuple(run_info["frame_range"]) if run_info["frame_range"] else None,
        )
        ov = ev["overall"]
        prev_hf = prev_videos.get(vkey, {}).get("spectral_harmonic_fisher", {})
        cls_a = float(ov.get("class_acc", ov.get("class_accuracy", 0.0)))
        print(
            f"\n[{vkey}] quad_sphere_shadow | F1={ov.get('f1', 0)*100:5.1f}% (prev HF={prev_hf.get('f1', 0)*100:5.1f}%) "
            f"| Prec={ov.get('precision', 0)*100:5.1f}% | Rec={ov.get('recall', 0)*100:5.1f}% "
            f"| IoU={ov.get('mean_iou', 0):.4f} (prev HF={prev_hf.get('mean_iou', 0):.4f}) "
            f"| ClsAcc={cls_a*100:5.1f}% | {run_info['ms_per_processed_frame']:.0f} ms/frame",
            flush=True,
        )
        out_results["videos"][vkey] = {
            "quad_sphere_shadow": ov,
            "previous_harmonic_fisher": prev_hf,
            "run_stats": {
                "ms_per_processed_frame": run_info["ms_per_processed_frame"],
                "tracks_total": run_info["tracks_total"],
                "syn2pre_ticks_run": run_info["syn2pre_ticks_run"],
                "annotations_path": run_info["annotations_path"],
            },
        }

    out_results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_results["forbidden_neural_modules"] = verify_no_neural_libraries()
    assert out_results["forbidden_neural_modules"] == []

    res_p = PROJ_DIR / "results" / "quad_sphere_shadow_benchmark.json"
    res_p.write_text(json.dumps(out_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE in {out_results['elapsed_sec']}s] Benchmark -> {res_p}", flush=True)


if __name__ == "__main__":
    main()
