"""Rigorous Detection & Multi-Object Tracking Evaluator for SDD ``annotations.txt``.

Explicitly breaks down performance across:
- Overall (all visible GT objects)
- Moving objects only (``motion_regime == 'moving'``)
- Stationary objects only (``motion_regime == 'stationary'``)
- Occluded GT frames (``occluded == 1``)
- Each of the 6 SDD object classes
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

from .sdd_format import (
    CLASS_NAMES,
    AnnotationRow,
    bbox_iou_matrix,
    build_track_motion_map,
    group_by_frame,
    read_annotations,
)


def _match_boxes_greedy(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    iou_thresh: float,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Optimal-greedy one-to-one matching by descending IoU >= iou_thresh."""
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return [], list(range(len(gt_boxes))), list(range(len(pred_boxes)))
    iou_mat = bbox_iou_matrix(gt_boxes, pred_boxes)
    pairs: list[tuple[float, int, int]] = []
    rows_i, cols_j = np.nonzero(iou_mat >= iou_thresh)
    for i, j in zip(rows_i.tolist(), cols_j.tolist()):
        pairs.append((float(iou_mat[i, j]), i, j))
    pairs.sort(key=lambda t: t[0], reverse=True)

    used_g: set[int] = set()
    used_p: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou_v, i, j in pairs:
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        matches.append((i, j, iou_v))

    unmatched_g = [i for i in range(len(gt_boxes)) if i not in used_g]
    unmatched_p = [j for j in range(len(pred_boxes)) if j not in used_p]
    return matches, unmatched_g, unmatched_p


def evaluate_annotations(
    gt_rows: Sequence[AnnotationRow],
    pred_rows: Sequence[AnnotationRow],
    *,
    iou_thresh: float = 0.30,
    frame_range: tuple[int, int] | None = None,
    include_occluded_gt: bool = True,
) -> dict:
    """Compare predicted SDD ``annotations.txt`` rows against ground truth.

    Computes overall, moving-only, stationary-only, occluded-only, and per-class
    metrics, plus MOTA / MOTP / ID-switches.
    """
    gt_vis = [r for r in gt_rows if r.lost == 0 and (include_occluded_gt or r.occluded == 0)]
    pred_vis = [r for r in pred_rows if r.lost == 0]

    # Classify track motion regime on the full GT / pred tracks BEFORE restricting frame range
    gt_motion_map = build_track_motion_map(gt_vis)
    pred_motion_map = build_track_motion_map(pred_vis)

    if frame_range is not None:
        f_min, f_max = int(frame_range[0]), int(frame_range[1])
        gt_vis = [r for r in gt_vis if f_min <= r.frame <= f_max]
        pred_vis = [r for r in pred_vis if f_min <= r.frame <= f_max]
    elif pred_vis:
        f_min = min(r.frame for r in pred_vis)
        f_max = max(r.frame for r in pred_vis)
        gt_vis = [r for r in gt_vis if f_min <= r.frame <= f_max]

    gt_by_f = group_by_frame(gt_vis, include_lost=False)
    pred_by_f = group_by_frame(pred_vis, include_lost=False)
    all_frames = sorted(set(gt_by_f.keys()) | set(pred_by_f.keys()))

    # Accumulators
    tp = 0
    fp = 0
    fn = 0
    cls_correct = 0
    ious: list[float] = []
    id_switches = 0
    last_pred_for_gt: dict[int, int] = {}

    # Motion-regime accumulators
    regime_stats = {
        "moving": {"gt": 0, "tp": 0, "fp": 0, "cls_ok": 0, "ious": [], "idsw": 0},
        "stationary": {"gt": 0, "tp": 0, "fp": 0, "cls_ok": 0, "ious": [], "idsw": 0},
    }
    occ_stats = {"gt": 0, "tp": 0, "ious": []}
    class_stats = {
        c: {"gt": 0, "tp_loc": 0, "tp_cls": 0, "pred": 0, "ious": []}
        for c in CLASS_NAMES
    }

    gt_tracks_seen: set[int] = set()
    gt_tracks_hit: set[int] = set()
    gt_moving_tracks: set[int] = set()
    gt_moving_hit: set[int] = set()
    gt_static_tracks: set[int] = set()
    gt_static_hit: set[int] = set()
    ctr_hits_all = 0
    ctr_hits_mov = 0
    ctr_hits_stat = 0

    for fidx in all_frames:
        g_list = gt_by_f.get(fidx, [])
        p_list = pred_by_f.get(fidx, [])

        for g in g_list:
            gt_tracks_seen.add(g.track_id)
            reg = gt_motion_map.get(g.track_id, "moving")
            regime_stats[reg]["gt"] += 1
            if reg == "moving":
                gt_moving_tracks.add(g.track_id)
            else:
                gt_static_tracks.add(g.track_id)
            if g.occluded == 1:
                occ_stats["gt"] += 1
            if g.label in class_stats:
                class_stats[g.label]["gt"] += 1

        for p in p_list:
            if p.label in class_stats:
                class_stats[p.label]["pred"] += 1

        g_boxes = np.array([g.box for g in g_list], dtype=np.float64) if g_list else np.zeros((0, 4))
        p_boxes = np.array([p.box for p in p_list], dtype=np.float64) if p_list else np.zeros((0, 4))

        # Center-inside-GT localization metric (robust to loose SDD padding around small objects)
        if g_list and p_list:
            p_ctrs = np.array([[p.cx, p.cy] for p in p_list], dtype=np.float64)
            for g in g_list:
                in_box = (
                    (p_ctrs[:, 0] >= g.xmin) & (p_ctrs[:, 0] <= g.xmax)
                    & (p_ctrs[:, 1] >= g.ymin) & (p_ctrs[:, 1] <= g.ymax)
                )
                if bool(in_box.any()):
                    ctr_hits_all += 1
                    if gt_motion_map.get(g.track_id, "moving") == "moving":
                        ctr_hits_mov += 1
                    else:
                        ctr_hits_stat += 1

        matches, un_g, un_p = _match_boxes_greedy(g_boxes, p_boxes, iou_thresh)
        tp += len(matches)
        fn += len(un_g)
        fp += len(un_p)

        # Attribute false positives to predicted track motion regime
        for pj in un_p:
            p = p_list[pj]
            preg = pred_motion_map.get(p.track_id, "moving")
            regime_stats[preg]["fp"] += 1

        for gi, pj, iou_v in matches:
            g = g_list[gi]
            p = p_list[pj]
            ious.append(iou_v)
            gt_tracks_hit.add(g.track_id)
            is_cls_ok = g.label == p.label
            if is_cls_ok:
                cls_correct += 1

            reg = gt_motion_map.get(g.track_id, "moving")
            regime_stats[reg]["tp"] += 1
            regime_stats[reg]["ious"].append(iou_v)
            if is_cls_ok:
                regime_stats[reg]["cls_ok"] += 1
            if reg == "moving":
                gt_moving_hit.add(g.track_id)
            else:
                gt_static_hit.add(g.track_id)

            if g.occluded == 1:
                occ_stats["tp"] += 1
                occ_stats["ious"].append(iou_v)

            if g.label in class_stats:
                class_stats[g.label]["tp_loc"] += 1
                class_stats[g.label]["ious"].append(iou_v)
                if is_cls_ok:
                    class_stats[g.label]["tp_cls"] += 1

            prev_pid = last_pred_for_gt.get(g.track_id)
            if prev_pid is not None and prev_pid != p.track_id:
                id_switches += 1
                regime_stats[reg]["idsw"] += 1
            last_pred_for_gt[g.track_id] = p.track_id

    n_gt_total = tp + fn
    prec = tp / max(tp + fp, 1)
    rec = tp / max(n_gt_total, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    cls_acc = cls_correct / max(tp, 1)
    mean_iou = float(np.mean(ious)) if ious else 0.0
    mota = 1.0 - (fn + fp + id_switches) / max(n_gt_total, 1)

    def _summarize_regime(name: str, trk_total: set[int], trk_hit: set[int]) -> dict:
        st = regime_stats[name]
        r_tp = st["tp"]
        r_gt = st["gt"]
        r_fp = st["fp"]
        r_prec = r_tp / max(r_tp + r_fp, 1) if (r_tp + r_fp) > 0 else 0.0
        r_rec = r_tp / max(r_gt, 1) if r_gt > 0 else 0.0
        r_f1 = 2.0 * r_prec * r_rec / max(r_prec + r_rec, 1e-12)
        return {
            "gt_boxes": r_gt,
            "tp": r_tp,
            "fp": r_fp,
            "fn": r_gt - r_tp,
            "precision": round(r_prec, 4),
            "recall": round(r_rec, 4),
            "f1": round(r_f1, 4),
            "mean_iou": round(float(np.mean(st["ious"])) if st["ious"] else 0.0, 4),
            "class_accuracy": round(st["cls_ok"] / max(r_tp, 1), 4),
            "id_switches": int(st["idsw"]),
            "gt_tracks": len(trk_total),
            "tracks_detected": len(trk_hit),
            "track_recall": round(len(trk_hit) / max(len(trk_total), 1), 4),
        }

    per_class = {}
    for c, cs in class_stats.items():
        if cs["gt"] == 0 and cs["pred"] == 0:
            continue
        c_rec = cs["tp_loc"] / max(cs["gt"], 1)
        c_cls_rec = cs["tp_cls"] / max(cs["gt"], 1)
        c_cls_prec = cs["tp_cls"] / max(cs["pred"], 1)
        per_class[c] = {
            "gt_boxes": cs["gt"],
            "pred_boxes": cs["pred"],
            "loc_recall": round(c_rec, 4),
            "cls_precision": round(c_cls_prec, 4),
            "cls_recall": round(c_cls_rec, 4),
            "mean_iou": round(float(np.mean(cs["ious"])) if cs["ious"] else 0.0, 4),
        }

    return {
        "iou_threshold": float(iou_thresh),
        "frames_evaluated": len(all_frames),
        "overall": {
            "gt_boxes": n_gt_total,
            "pred_boxes": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "center_hit_recall": round(ctr_hits_all / max(n_gt_total, 1), 4),
            "f1": round(f1, 4),
            "mean_iou": round(mean_iou, 4),
            "class_accuracy_on_matched": round(cls_acc, 4),
            "mota": round(mota, 4),
            "id_switches": int(id_switches),
            "gt_tracks": len(gt_tracks_seen),
            "tracks_detected": len(gt_tracks_hit),
            "pred_tracks": len(pred_motion_map),
        },
        "moving": {
            **_summarize_regime("moving", gt_moving_tracks, gt_moving_hit),
            "center_hit_recall": round(ctr_hits_mov / max(regime_stats["moving"]["gt"], 1), 4),
        },
        "stationary": {
            **_summarize_regime("stationary", gt_static_tracks, gt_static_hit),
            "center_hit_recall": round(ctr_hits_stat / max(regime_stats["stationary"]["gt"], 1), 4),
        },
        "occluded": {
            "gt_occluded_boxes": occ_stats["gt"],
            "tp_occluded": occ_stats["tp"],
            "occlusion_recall": round(occ_stats["tp"] / max(occ_stats["gt"], 1), 4) if occ_stats["gt"] > 0 else None,
            "mean_iou": round(float(np.mean(occ_stats["ious"])) if occ_stats["ious"] else 0.0, 4),
        },
        "per_class": per_class,
    }


def evaluate_files(
    gt_path: str | Path,
    pred_path: str | Path,
    *,
    iou_thresh: float = 0.30,
    frame_range: tuple[int, int] | None = None,
) -> dict:
    gt_rows = read_annotations(gt_path, keep_lost=False)
    pred_rows = read_annotations(pred_path, keep_lost=False)
    return evaluate_annotations(gt_rows, pred_rows, iou_thresh=iou_thresh, frame_range=frame_range)


def format_comparison_table(results_by_mode: dict[str, dict]) -> str:
    """Format a clean Markdown comparison table across modes (Moving vs Stationary)."""
    header = (
        "| Mode | Overall F1 | Prec | Rec | CtrHit | IoU | Cls Acc | MOTA | "
        "Moving Rec | Stationary Rec | Occ Rec | ms/frame | Syn2Pre Ticks |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for mode, bundle in results_by_mode.items():
        ev = bundle["evaluation"]
        run = bundle["run"]
        ov = ev["overall"]
        mv = ev["moving"]
        st = ev["stationary"]
        oc = ev["occluded"]
        occ_str = f"{oc['occlusion_recall']*100:.1f}%" if oc["occlusion_recall"] is not None else "n/a"
        ctr_str = f"{ov.get('center_hit_recall', 0.0)*100:.1f}%"
        lines.append(
            f"| `{mode}` | **{ov['f1']*100:.1f}%** | {ov['precision']*100:.1f}% | {ov['recall']*100:.1f}% | "
            f"{ctr_str} | {ov['mean_iou']:.3f} | {ov['class_accuracy_on_matched']*100:.1f}% | {ov['mota']*100:.1f}% | "
            f"{mv['recall']*100:.1f}% | **{st['recall']*100:.1f}%** | {occ_str} | "
            f"{run['ms_per_processed_frame']:.1f} | {run['syn2pre_ticks_run']:,} |"
        )
    return "\n".join(lines)
