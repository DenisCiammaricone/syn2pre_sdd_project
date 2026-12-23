"""Follow-Up Experiments for Pure-Syn²Pre High-Precision SDD Annotation.

Supports running independently or all together via ``--exp {all,exp2,exp3,exp5,fp_diag}``:
  - ``exp2``    : Precision-Recall Pareto Sweep on Binary Syn²Pre Gate + Native OOD Energy
                  + Physics Calibration (``little/video0``, ``nexus/video5``, ``quad/video2``)
  - ``exp3``    : Temporal Lag Delta Sensitivity (``sharp_lag in {6, 12, 20}``)
                  on slow pedestrians (``quad/video2``) and mixed traffic (``little/video0``)
  - ``exp5``    : CoreISA ``compat`` vs Core 3 ``lf3`` Residual-Gated Plasticity on ``sharp_diff``
                  (educates ``checkpoints/sdd_real_sharp_lf3.json`` on identical 5 TrajNet-disjoint videos)
  - ``fp_diag`` : Deep False-Positive Anatomy Diagnostic (splits every FP box into:
                  near-miss on real GT object vs shadow/edge halo vs empty background / unannotated).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.evaluation import evaluate_files  # noqa: E402
from src.pipeline import AnnotationConfig, annotate_video, educate_from_sdd  # noqa: E402
from src.sdd_format import (  # noqa: E402
    TRAJNET_TEST_KEYS,
    bbox_iou_matrix,
    discover_sdd_videos,
    group_by_frame,
    read_annotations,
)
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402

TRAIN_VIDEOS_5 = [
    "bookstore/video0",
    "coupa/video2",
    "deathCircle/video0",
    "gates/video8",
    "hyang/video10",
]


def _fmt_row(name: str, res: dict) -> str:
    ov = res["evaluation"]["overall"]
    run = res["run"]
    return (
        f"| `{name}` | **{ov['precision']*100:.1f}%** | {ov['fp']:,} | "
        f"{ov['recall']*100:.1f}% | {ov.get('center_hit_recall', 0.0)*100:.1f}% | "
        f"**{ov['f1']*100:.1f}%** | {ov['mean_iou']:.3f} | "
        f"{ov['class_accuracy_on_matched']*100:.1f}% | {ov['mota']*100:+.1f}% | "
        f"{run['tracks_total']} | {run['ms_per_processed_frame']:.1f} |"
    )


TABLE_HEADER = (
    "| Config | Precision | FP Boxes | Recall (IoU≥0.3) | CtrHit | F1 | IoU | Cls Acc | MOTA | Tracks | ms/frame |\n"
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)


def _run_one(
    model: Syn2PreSDDModel,
    entry,
    out_dir: Path,
    cfg: AnnotationConfig,
    iou_thresh: float = 0.30,
) -> dict:
    run_info = annotate_video(
        model,
        entry.video_path,
        out_dir,
        config=cfg,
        gt_annotations_path=entry.annotations_path,
    )
    fr = tuple(run_info["frame_range"]) if run_info["frame_range"] else None
    ev = evaluate_files(
        entry.annotations_path,
        run_info["annotations_path"],
        iou_thresh=iou_thresh,
        frame_range=fr,
    )
    return {"run": run_info, "evaluation": ev}


def run_exp2_pareto(sdd_root: Path, model_path: Path, out_root: Path) -> dict:
    """Experiment 2: Precision-Recall Sweep on Binary Syn²Pre Gate + OOD Energy + Physics."""
    entries = {e.key: e for e in discover_sdd_videos(sdd_root)}
    model = Syn2PreSDDModel.load(model_path)
    exp_dir = out_root / "exp2_pareto"
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Operating points testing both pure-gate (without harsh chroma cut) and full physics+gate sweep
    def build_points(start_frame: int) -> list[tuple[str, AnnotationConfig]]:
        base = dict(
            mode="sharp_diff",
            frame_stride=5,
            start_frame=start_frame,
            max_frames=50,
            max_occlusion_steps=2,
            min_hits=4,
            match_max_dist_px=48.0,
            strict_confirm=True,
            max_occ_frac=0.25,
            render_video=False,
        )
        return [
            (
                "P1_gate_nophy_045",
                AnnotationConfig(
                    **base,
                    sharp_suppress_shadows=False,
                    use_flicker_mask=True,
                    min_flow_coherence=0.0,
                    min_chroma_contrast=0.0,
                    max_flicker_duty=0.45,
                    dedup_shadow_clones=True,
                    use_binary_gate=True,
                    gate_thresh=0.45,
                    ood_energy_mult=1.80,
                ),
            ),
            (
                "P2_gate_nophy_060",
                AnnotationConfig(
                    **base,
                    sharp_suppress_shadows=False,
                    use_flicker_mask=True,
                    min_flow_coherence=0.0,
                    min_chroma_contrast=0.0,
                    max_flicker_duty=0.45,
                    dedup_shadow_clones=True,
                    use_binary_gate=True,
                    gate_thresh=0.60,
                    ood_energy_mult=1.40,
                ),
            ),
            (
                "P3_balanced_045",
                AnnotationConfig(
                    **base,
                    sharp_suppress_shadows=True,
                    use_flicker_mask=True,
                    min_flow_coherence=0.35,
                    min_chroma_contrast=0.06,
                    max_flicker_duty=0.40,
                    dedup_shadow_clones=True,
                    use_binary_gate=True,
                    gate_thresh=0.45,
                    ood_energy_mult=1.70,
                ),
            ),
            (
                "P4_strict_065",
                AnnotationConfig(
                    **base,
                    sharp_suppress_shadows=True,
                    use_flicker_mask=True,
                    min_flow_coherence=0.48,
                    min_chroma_contrast=0.12,
                    max_flicker_duty=0.38,
                    dedup_shadow_clones=True,
                    use_binary_gate=True,
                    gate_thresh=0.65,
                    ood_energy_mult=1.20,
                ),
            ),
            (
                "P5_ultra_075_a35",
                AnnotationConfig(
                    **base,
                    sharp_suppress_shadows=True,
                    use_flicker_mask=True,
                    min_flow_coherence=0.52,
                    min_chroma_contrast=0.14,
                    max_flicker_duty=0.35,
                    dedup_shadow_clones=True,
                    use_binary_gate=True,
                    gate_thresh=0.75,
                    ood_energy_mult=1.00,
                    abruptness_alpha=0.35,
                ),
            ),
        ]

    videos = [("little/video0", 0), ("nexus/video5", 500), ("quad/video2", 0)]
    all_res: dict[str, dict] = {}
    md_sections = ["# Experiment 2 — Binary Syn²Pre Gate & OOD Energy Pareto Sweep\n"]

    for vkey, sframe in videos:
        entry = entries[vkey]
        pts = build_points(sframe)
        # On quad/video2 test the softer no-chroma/balanced points (since harsh chroma rejected gray peds)
        if vkey == "quad/video2":
            pts = pts[:3]
        vres: dict[str, dict] = {}
        rows_md = [f"## `{vkey}` (start_frame={sframe})\n", TABLE_HEADER]
        for pname, cfg in pts:
            print(f"[Exp2 Pareto] {vkey} :: {pname} ...")
            r = _run_one(model, entry, exp_dir / vkey.replace("/", "_") / pname, cfg)
            vres[pname] = r
            rows_md.append(_fmt_row(pname, r))
        all_res[vkey] = vres
        md_sections.append("\n".join(rows_md) + "\n")

    out_json = exp_dir / "exp2_results.json"
    out_md = exp_dir / "exp2_summary.md"
    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md_sections), encoding="utf-8")
    print(f"[Exp2] Saved -> {out_md}")
    return all_res


def run_exp3_lag(sdd_root: Path, model_path: Path, out_root: Path) -> dict:
    """Experiment 3: Temporal Lag Delta Sensitivity (Delta in {6, 12, 20})."""
    entries = {e.key: e for e in discover_sdd_videos(sdd_root)}
    model = Syn2PreSDDModel.load(model_path)
    exp_dir = out_root / "exp3_lag_delta"
    exp_dir.mkdir(parents=True, exist_ok=True)

    tests = [
        (
            "quad/video2",
            0,
            dict(
                sharp_suppress_shadows=False,
                use_flicker_mask=True,
                min_flow_coherence=0.0,
                min_chroma_contrast=0.0,
                max_flicker_duty=0.45,
                dedup_shadow_clones=True,
                use_binary_gate=False,
            ),
        ),
        (
            "little/video0",
            0,
            dict(
                sharp_suppress_shadows=True,
                use_flicker_mask=True,
                min_flow_coherence=0.35,
                min_chroma_contrast=0.06,
                max_flicker_duty=0.40,
                dedup_shadow_clones=True,
                use_binary_gate=True,
                gate_thresh=0.45,
                ood_energy_mult=1.70,
            ),
        ),
    ]

    all_res: dict[str, dict] = {}
    md_sections = ["# Experiment 3 — Temporal Lag Δ Sensitivity (`sharp_lag ∈ {6, 12, 20}`)\n"]

    for vkey, sframe, extra in tests:
        entry = entries[vkey]
        vres: dict[str, dict] = {}
        rows_md = [f"## `{vkey}` (start_frame={sframe})\n", TABLE_HEADER]
        for lag in (6, 12, 20):
            cname = f"delta_{lag:02d}f"
            cfg = AnnotationConfig(
                mode="sharp_diff",
                frame_stride=5,
                start_frame=sframe,
                max_frames=50,
                sharp_lag=lag,
                max_occlusion_steps=2,
                min_hits=4,
                match_max_dist_px=48.0,
                strict_confirm=True,
                max_occ_frac=0.25,
                render_video=False,
                **extra,
            )
            print(f"[Exp3 Lag] {vkey} :: {cname} ...")
            r = _run_one(model, entry, exp_dir / vkey.replace("/", "_") / cname, cfg)
            vres[cname] = r
            rows_md.append(_fmt_row(cname, r))
        all_res[vkey] = vres
        md_sections.append("\n".join(rows_md) + "\n")

    out_json = exp_dir / "exp3_results.json"
    out_md = exp_dir / "exp3_summary.md"
    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md_sections), encoding="utf-8")
    print(f"[Exp3] Saved -> {out_md}")
    return all_res


def run_exp5_lf3(sdd_root: Path, compat_model_path: Path, out_root: Path) -> dict:
    """Experiment 5: CoreISA compat vs Core 3 LF3 Plasticity on sharp_diff."""
    entries = {e.key: e for e in discover_sdd_videos(sdd_root)}
    exp_dir = out_root / "exp5_compat_vs_lf3"
    exp_dir.mkdir(parents=True, exist_ok=True)

    lf3_ckpt = PROJ_DIR / "checkpoints" / "sdd_real_sharp_lf3.json"
    train_entries = [entries[k] for k in TRAIN_VIDEOS_5 if k in entries]
    assert all(e.key not in TRAJNET_TEST_KEYS for e in train_entries)

    t0 = time.perf_counter()
    print(f"[Exp5 LF3] Educating Core 3 LF3 sharp_diff model on {len(train_entries)} TrajNet-disjoint videos ...")
    model_lf3, lf3_summary = educate_from_sdd(
        train_entries,
        kernel_mode="lf3",
        input_domain="sharp_diff",
        frames_per_video=12,
        max_visual_witnesses=240,
        max_kinematic_witnesses=450,
        seed=42,
    )
    lf3_ckpt_saved = model_lf3.save(lf3_ckpt)
    (lf3_ckpt_saved.with_suffix(".summary.json")).write_text(json.dumps(lf3_summary, indent=2), encoding="utf-8")
    lf3_edu_s = time.perf_counter() - t0
    print(
        f"[Exp5 LF3] Educated in {lf3_edu_s:.1f}s -> {lf3_ckpt_saved} "
        f"(vis={lf3_summary['visual_instruction']['witnesses']}, "
        f"gate={lf3_summary.get('objectness_gate')}, "
        f"ticks={lf3_summary['syn2pre_audit']['ticks']:,}, "
        f"neural={lf3_summary['forbidden_neural_modules']})"
    )

    # Reload from disk to verify persistence of LF3 dyad_state + gate!
    model_lf3_loaded = Syn2PreSDDModel.load(lf3_ckpt_saved)
    model_compat = Syn2PreSDDModel.load(compat_model_path)

    all_res: dict[str, dict] = {
        "lf3_education": {
            "seconds": round(lf3_edu_s, 2),
            "checkpoint": str(lf3_ckpt_saved),
            "summary": lf3_summary,
        },
        "comparisons": {},
    }
    md_sections = [
        "# Experiment 5 — CoreISA `compat` vs Core 3 `lf3` Residual-Gated Plasticity (`sharp_diff`)\n",
        f"- **LF3 Checkpoint:** `{lf3_ckpt_saved}` (educated in {lf3_edu_s:.1f}s, "
        f"vis witnesses={lf3_summary['visual_instruction']['witnesses']}, "
        f"gate={lf3_summary.get('objectness_gate')}, neural libs=`{lf3_summary['forbidden_neural_modules']}`)\n",
    ]

    for vkey, sframe in (("little/video0", 0), ("nexus/video5", 500)):
        entry = entries[vkey]
        vres: dict[str, dict] = {}
        rows_md = [f"## `{vkey}` (start_frame={sframe})\n", TABLE_HEADER]
        for kname, mdl in (("compat", model_compat), ("lf3", model_lf3_loaded)):
            for preset_name, extra in (
                (
                    "antighost",
                    dict(
                        sharp_suppress_shadows=False,
                        use_flicker_mask=False,
                        min_flow_coherence=0.0,
                        min_chroma_contrast=0.0,
                        dedup_shadow_clones=False,
                        use_binary_gate=False,
                    ),
                ),
                (
                    "strict_gate",
                    dict(
                        sharp_suppress_shadows=True,
                        use_flicker_mask=True,
                        min_flow_coherence=0.45,
                        min_chroma_contrast=0.12,
                        max_flicker_duty=0.40,
                        dedup_shadow_clones=True,
                        use_binary_gate=True,
                        gate_thresh=0.55,
                        ood_energy_mult=1.45,
                    ),
                ),
            ):
                label = f"{kname}_{preset_name}"
                cfg = AnnotationConfig(
                    mode="sharp_diff",
                    frame_stride=5,
                    start_frame=sframe,
                    max_frames=50,
                    max_occlusion_steps=2,
                    min_hits=4,
                    match_max_dist_px=48.0,
                    strict_confirm=True,
                    max_occ_frac=0.25,
                    render_video=False,
                    **extra,
                )
                print(f"[Exp5] {vkey} :: {label} ...")
                r = _run_one(mdl, entry, exp_dir / vkey.replace("/", "_") / label, cfg)
                vres[label] = r
                rows_md.append(_fmt_row(label, r))
        all_res["comparisons"][vkey] = vres
        md_sections.append("\n".join(rows_md) + "\n")

    out_json = exp_dir / "exp5_results.json"
    out_md = exp_dir / "exp5_summary.md"
    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md_sections), encoding="utf-8")
    print(f"[Exp5] Saved -> {out_md}")
    return all_res


def run_fp_anatomy(sdd_root: Path, out_root: Path) -> dict:
    """Analyze the exact anatomy of remaining FP boxes in E4/E5 ablation outputs."""
    entries = {e.key: e for e in discover_sdd_videos(sdd_root)}
    diag_dir = out_root / "fp_anatomy"
    diag_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("little/video0", PROJ_DIR / "results" / "ablation_strict_little_video0" / "mode_E5_strict_alpha" / "annotations.txt"),
        ("nexus/video5", PROJ_DIR / "results" / "ablation_strict_nexus_video5" / "mode_E4_strict_gate" / "annotations.txt"),
        ("nexus/video5_E2", PROJ_DIR / "results" / "ablation_strict_nexus_video5" / "mode_E2_antighost" / "annotations.txt"),
    ]

    summary: dict[str, dict] = {}
    md_lines = [
        "# False-Positive Anatomy Diagnostic (Real Object Near-Miss vs True Nothing)\n",
        "| Run | Total Pred | TP (IoU≥0.3) | FP Near-Miss (0.1≤IoU<0.3) | FP Halo / Center≤45px | FP Pure Background / Unannotated | Track Count |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for tag, pred_path in targets:
        if not pred_path.is_file():
            continue
        vkey = tag.split("_")[0]
        gt_path = entries[vkey].annotations_path
        gt_rows = read_annotations(gt_path, keep_lost=False)
        pred_rows = read_annotations(pred_path, keep_lost=False)
        if not pred_rows:
            continue
        f_min = min(r.frame for r in pred_rows)
        f_max = max(r.frame for r in pred_rows)
        gt_by_f = group_by_frame([r for r in gt_rows if f_min <= r.frame <= f_max])
        pred_by_f = group_by_frame(pred_rows)

        tp = fp_near = fp_halo = fp_pure = 0
        track_stats: dict[int, dict] = {}

        for f, prows in pred_by_f.items():
            grows = gt_by_f.get(f, [])
            pboxes = np.array([r.box for r in prows], dtype=np.float64)
            gboxes = np.array([r.box for r in grows], dtype=np.float64) if grows else np.zeros((0, 4))
            iou_m = bbox_iou_matrix(pboxes, gboxes) if len(grows) else np.zeros((len(prows), 0))
            for i, pr in enumerate(prows):
                ts = track_stats.setdefault(
                    pr.track_id,
                    {"label": pr.label, "n": 0, "tp": 0, "near": 0, "halo": 0, "pure": 0, "cx": [], "cy": []},
                )
                ts["n"] += 1
                ts["cx"].append(pr.cx)
                ts["cy"].append(pr.cy)
                max_iou = float(np.max(iou_m[i])) if iou_m.shape[1] else 0.0
                min_dist = (
                    float(min(np.hypot(pr.cx - gr.cx, pr.cy - gr.cy) for gr in grows))
                    if grows
                    else 1e9
                )
                if max_iou >= 0.30:
                    tp += 1
                    ts["tp"] += 1
                elif max_iou >= 0.10:
                    fp_near += 1
                    ts["near"] += 1
                elif max_iou > 0.0 or min_dist <= 45.0:
                    fp_halo += 1
                    ts["halo"] += 1
                else:
                    fp_pure += 1
                    ts["pure"] += 1

        total = len(pred_rows)
        pure_tracks = sorted(
            [
                {
                    "track_id": tid,
                    "label": d["label"],
                    "frames": d["n"],
                    "tp": d["tp"],
                    "near": d["near"],
                    "halo": d["halo"],
                    "pure": d["pure"],
                    "mean_xy": [round(float(np.mean(d["cx"])), 1), round(float(np.mean(d["cy"])), 1)],
                    "disp_px": round(float(np.hypot(d["cx"][-1] - d["cx"][0], d["cy"][-1] - d["cy"][0])), 1),
                }
                for tid, d in track_stats.items()
            ],
            key=lambda x: x["pure"],
            reverse=True,
        )
        summary[tag] = {
            "total_pred": total,
            "tp": tp,
            "fp_near_miss": fp_near,
            "fp_halo": fp_halo,
            "fp_pure_bg_or_unannotated": fp_pure,
            "real_object_hit_rate": round((tp + fp_near + fp_halo) / max(total, 1), 4),
            "top_pure_tracks": pure_tracks[:8],
        }
        md_lines.append(
            f"| `{tag}` | {total:,} | {tp:,} ({tp/total*100:.1f}%) | "
            f"{fp_near:,} ({fp_near/total*100:.1f}%) | {fp_halo:,} ({fp_halo/total*100:.1f}%) | "
            f"{fp_pure:,} ({fp_pure/total*100:.1f}%) | {len(track_stats)} |"
        )

    out_json = diag_dir / "fp_anatomy.json"
    out_md = diag_dir / "fp_anatomy.md"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    print(f"[FP Anatomy] Saved -> {out_md}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Run Syn²Pre anti-FP follow-up experiments.")
    p.add_argument("--sdd-root", type=str, default=str(PROJ_DIR.parents[1] / "SDD"))
    p.add_argument("--model", type=str, default=str(PROJ_DIR / "checkpoints" / "sdd_real_sharp_strict.json"))
    p.add_argument("--output-dir", type=str, default=str(PROJ_DIR / "results" / "followup_experiments"))
    p.add_argument("--exp", choices=("all", "exp2", "exp3", "exp5", "fp_diag"), default="all")
    args = p.parse_args()

    sdd_root = Path(args.sdd_root)
    model_path = Path(args.model)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.exp in ("all", "fp_diag"):
        run_fp_anatomy(sdd_root, out_root)
    if args.exp in ("all", "exp2"):
        run_exp2_pareto(sdd_root, model_path, out_root)
    if args.exp in ("all", "exp3"):
        run_exp3_lag(sdd_root, model_path, out_root)
    if args.exp in ("all", "exp5"):
        run_exp5_lf3(sdd_root, model_path, out_root)

    assert verify_no_neural_libraries() == [], f"Unexpected neural libs: {verify_no_neural_libraries()}"


if __name__ == "__main__":
    main()
