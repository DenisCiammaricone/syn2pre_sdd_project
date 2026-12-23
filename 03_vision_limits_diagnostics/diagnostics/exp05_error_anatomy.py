"""Experiment 5: TIDE-Style Error Anatomy on Real Unseen SDD Videos.

Decomposes every predicted box and every ground-truth object across our real SDD
test runs into intuitive, actionable failure modes:
  - Prediction Breakdown:
      1. Exact True Positive (IoU >= 0.30 & correct SDD class)
      2. Class Confusion (IoU >= 0.30, wrong class e.g. Pedestrian <-> Biker)
      3. Localization / Shadow Halo Error (0.05 <= IoU < 0.30 or center <= 45 px)
      4. Pure Background False Positive (trees, shadows, roofs, pavement clutter)
  - Ground-Truth Recall Breakdown:
      1. Moving Objects Detected vs Missed
      2. Stationary Objects Detected vs Missed (exposes blindness on static scenes!)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .data_loader import ANNOTATOR_DIR, ROOT_DIR, SDD_ROOT
from src.sdd_format import (
    bbox_iou_matrix,
    build_track_motion_map,
    group_by_frame,
    read_annotations,
)


def _analyze_run(gt_path: Path, pred_path: Path, iou_thresh: float = 0.30) -> dict:
    gt_all = read_annotations(gt_path, keep_lost=False)
    pred_all = read_annotations(pred_path, keep_lost=False)
    gt_motion = build_track_motion_map(gt_all)

    if pred_all:
        f_min = min(r.frame for r in pred_all)
        f_max = max(r.frame for r in pred_all)
    else:
        f_min, f_max = 0, 150
    gt_sub = [r for r in gt_all if f_min <= r.frame <= f_max]
    gt_by_f = group_by_frame(gt_sub, include_lost=False)
    pred_by_f = group_by_frame(pred_all, include_lost=False)
    frames = sorted(set(gt_by_f.keys()) | set(pred_by_f.keys()))

    tp_exact = tp_wrong_cls = fp_loc = fp_bg = 0
    mov_tot = mov_hit = stat_tot = stat_hit = 0

    for f in frames:
        grows = gt_by_f.get(f, [])
        prows = pred_by_f.get(f, [])
        gboxes = np.array([g.box for g in grows], dtype=np.float64) if grows else np.zeros((0, 4))
        pboxes = np.array([p.box for p in prows], dtype=np.float64) if prows else np.zeros((0, 4))
        iou_m = bbox_iou_matrix(gboxes, pboxes) if (len(grows) and len(prows)) else np.zeros((len(grows), len(prows)))

        # Greedy 1-to-1 match for IoU >= iou_thresh
        used_g, used_p = set(), set()
        if iou_m.size:
            gi_s, pj_s = np.nonzero(iou_m >= iou_thresh)
            pairs = sorted(((float(iou_m[i, j]), int(i), int(j)) for i, j in zip(gi_s, pj_s)), reverse=True)
            for _, i, j in pairs:
                if i in used_g or j in used_p:
                    continue
                used_g.add(i)
                used_p.add(j)
                if grows[i].label == prows[j].label:
                    tp_exact += 1
                else:
                    tp_wrong_cls += 1

        # Classify unmatched predictions: Localization/Shadow vs Pure Background FP
        for j, pr in enumerate(prows):
            if j in used_p:
                continue
            max_iou = float(iou_m[:, j].max()) if iou_m.shape[0] else 0.0
            min_dist = float(min(np.hypot(pr.cx - gr.cx, pr.cy - gr.cy) for gr in grows)) if grows else 1e9
            if max_iou >= 0.05 or min_dist <= 45.0:
                fp_loc += 1
            else:
                fp_bg += 1

        # Moving vs Stationary GT recall
        for i, gr in enumerate(grows):
            reg = gt_motion.get(gr.track_id, "moving")
            if reg == "moving":
                mov_tot += 1
                if i in used_g:
                    mov_hit += 1
            else:
                stat_tot += 1
                if i in used_g:
                    stat_hit += 1

    tot_pred = max(tp_exact + tp_wrong_cls + fp_loc + fp_bg, 1)
    return {
        "n_pred": tp_exact + tp_wrong_cls + fp_loc + fp_bg,
        "tp_exact": tp_exact,
        "tp_wrong_cls": tp_wrong_cls,
        "fp_loc_shadow": fp_loc,
        "fp_pure_bg": fp_bg,
        "pct_tp_exact": round(tp_exact / tot_pred * 100.0, 1),
        "pct_wrong_cls": round(tp_wrong_cls / tot_pred * 100.0, 1),
        "pct_fp_loc": round(fp_loc / tot_pred * 100.0, 1),
        "pct_fp_bg": round(fp_bg / tot_pred * 100.0, 1),
        "gt_moving": mov_tot,
        "gt_moving_hit": mov_hit,
        "moving_recall_pct": round(mov_hit / max(mov_tot, 1) * 100.0, 1),
        "gt_stationary": stat_tot,
        "gt_stationary_hit": stat_hit,
        "stationary_recall_pct": round(stat_hit / max(stat_tot, 1) * 100.0, 1),
    }


def _plot_exp05(rows: list[dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r["label"] for r in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=150)

    # Panel A: Stacked Prediction Breakdown (%)
    ax = axes[0]
    p1 = np.array([r["pct_tp_exact"] for r in rows])
    p2 = np.array([r["pct_wrong_cls"] for r in rows])
    p3 = np.array([r["pct_fp_loc"] for r in rows])
    p4 = np.array([r["pct_fp_bg"] for r in rows])
    ax.bar(x, p1, color="#2ecc71", label="Corretto (Box + Classe)")
    ax.bar(x, p2, bottom=p1, color="#f39c12", label="Errore di Classe (Box OK)")
    ax.bar(x, p3, bottom=p1 + p2, color="#9b59b6", label="Errore Localizz. / Ombra")
    ax.bar(x, p4, bottom=p1 + p2 + p3, color="#e74c3c", label="Falso Positivo su Sfondo")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Composizione delle Predizioni (%)"); ax.set_ylim(0, 105)
    ax.set_title("A. Anatomia delle Predizioni (Dove Sbaglia Syn²Pre)")
    ax.legend(fontsize=8, loc="upper right"); ax.grid(axis="y", alpha=0.25)

    # Panel B: Moving vs Stationary Recall (%)
    ax2 = axes[1]
    w = 0.35
    ax2.bar(x - w / 2, [r["moving_recall_pct"] for r in rows], w, color="#3498db", label="Oggetti in Movimento trovati (%)")
    ax2.bar(x + w / 2, [r["stationary_recall_pct"] for r in rows], w, color="#e67e22", label="Oggetti Fermi trovati (%)")
    for i, r in enumerate(rows):
        ax2.text(i - w / 2, r["moving_recall_pct"] + 1.5, f"{r['moving_recall_pct']:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
        ax2.text(i + w / 2, r["stationary_recall_pct"] + 1.5, f"{r['stationary_recall_pct']:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Recall su Ground Truth Reale (%)"); ax2.set_ylim(0, 100)
    ax2.set_title("B. Cecità sugli Oggetti Fermi vs Oggetti in Movimento")
    ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_experiment() -> dict:
    t0 = time.perf_counter()
    res_dir = ANNOTATOR_DIR / "results"
    candidates = [
        (
            "little/video0\n(Single-Frame)",
            SDD_ROOT / "annotations/little/video0/annotations.txt",
            res_dir / "real_sdd_little_video0/mode_single_frame/annotations.txt",
        ),
        (
            "little/video0\n(Whole Strict)",
            SDD_ROOT / "annotations/little/video0/annotations.txt",
            res_dir / "chunk_benchmark_little_video0/mode_whole_frame_strict/annotations.txt",
        ),
        (
            "little/video0\n(Chunk 256)",
            SDD_ROOT / "annotations/little/video0/annotations.txt",
            res_dir / "chunk_benchmark_little_video0/mode_chunk_256_stitched/annotations.txt",
        ),
        (
            "nexus/video5\n(Strict v2)",
            SDD_ROOT / "annotations/nexus/video5/annotations.txt",
            res_dir / "strict_v2_nexus_video5/mode_S1_p1_notrim_d12/annotations.txt",
        ),
        (
            "quad/video2\n(Chunk 128)",
            SDD_ROOT / "annotations/quad/video2/annotations.txt",
            res_dir / "chunk_benchmark_quad_video2/mode_chunk_128_stitched/annotations.txt",
        ),
        (
            "little/video0\n(75% 1FPS M4)",
            SDD_ROOT / "annotations/little/video0/annotations.txt",
            res_dir / "data_scaling_1fps/eval_M4_1fps_45vid_W2000_little_video0/annotations.txt",
        ),
    ]

    rows = []
    for lbl, gt_p, pred_p in candidates:
        if not (gt_p.is_file() and pred_p.is_file()):
            continue
        st = _analyze_run(gt_p, pred_p)
        st["label"] = lbl
        st["name"] = lbl.replace("\n", " ")
        rows.append(st)
        print(
            f"[Exp05 TIDE] {st['name']:28s} | TP_ok={st['pct_tp_exact']:4.1f}% ClsErr={st['pct_wrong_cls']:4.1f}% "
            f"LocErr={st['pct_fp_loc']:4.1f}% BgFP={st['pct_fp_bg']:4.1f}% | MovRec={st['moving_recall_pct']:4.1f}% StatRec={st['stationary_recall_pct']:4.1f}%",
            flush=True,
        )

    fig_p = ROOT_DIR / "figures" / "fig05_error_anatomy_tide.png"
    _plot_exp05(rows, fig_p)
    out = {
        "experiment": "05_error_anatomy_tide",
        "runs": rows,
        "figure": str(fig_p),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    res_p = ROOT_DIR / "results" / "exp05_error_anatomy.json"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_experiment()
