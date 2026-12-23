"""Unified Apples-to-Apples Evaluator for Experiment 09:
Option 1 (Hybrid YOLO + Tracker + Syn²Pre) vs Option 2 (100% Pure Syn²Pre).

Evaluates on the EXACT same 3 unseen SDD clips (480 frames each, stride=3 -> 160 frames/vid):
  - ``opt1_yolo_zeroshot``
  - ``opt1_yolo_finetuned``
  - ``opt2_sharp_only``
  - ``opt2_b6_no_hn``
  - ``opt2_pure_syn2pre``

Computes:
  1. Detection & Multi-Object Tracking at IoU>=0.30 and IoU>=0.50
     (Overall, Moving, Stationary, Occluded, MOTA, IDSW, Class Acc, FPS, per-video breakdown)
     strictly on the exact evaluated frame indices (f_start, f_start+3, ...).
  2. Paired End-to-End Trajectory Reasoning via ``01_trajectory_reasoning``'s exact Syn²Pre
     kinematic engine (N=16,019 Train witnesses, d-=116, d+=11, mode='exact', zero leakage):
       - Visual Class Acc vs Kinematics-Corrected Class Acc
       - Maneuver Acc, ADE@1, FDE@1, Top-20 minADE/minFDE, Div-20
       - Occ50 robustness (t=2..5 masked as None)
       - Oracle GT -> Syn²Pre upper bound on the EXACT same windows
       - Exact ``hard=True`` contradiction rate (strict physical check)
  3. High-resolution comparison figures in ``figures/``.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from common import (
    ANNOTATOR_DIR,
    CLASS_NAMES,
    EXP_DIR,
    FRAME_STEP,
    SDD_ROOT,
    TEST_CLIPS,
    TRAJ_DIR,
    WORKSPACE_ROOT,
)

for _p in (WORKSPACE_ROOT, ANNOTATOR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.evaluation import evaluate_annotations  # noqa: E402
from src.sdd_format import AnnotationRow, read_annotations  # noqa: E402

# Import 01_trajectory_reasoning modules cleanly
TRAJ_SRC = TRAJ_DIR / "src"
if str(TRAJ_SRC) not in sys.path:
    sys.path.insert(0, str(TRAJ_SRC))

from sdd_features import (  # noqa: E402
    CLASS_NAMES as TRAJ_CLASS_NAMES,
    N_CLASSES,
    OBS_LEN,
    SEQ_LEN,
    Core,
    FeatureScaler,
    build_synpre_instruction,
    compute_macro_f1,
    query_to_boundary,
)

_cmp_spec = importlib.util.spec_from_file_location("cmp_gt_auto", TRAJ_SRC / "compare_gt_vs_annotator.py")
assert _cmp_spec and _cmp_spec.loader
_cmp_mod = importlib.util.module_from_spec(_cmp_spec)
_cmp_spec.loader.exec_module(_cmp_mod)
_run_synpre_prefix = _cmp_mod._run_synpre_forecast_query
_aggregate_metrics = _cmp_mod._aggregate_metrics
classify_maneuver = _cmp_mod.classify_maneuver

MODEL_ORDER: tuple[tuple[str, str, str], ...] = (
    ("opt1_yolo_zeroshot", "Opt1: YOLO11n\nZero-Shot\n(COCO)", "#64748b"),
    ("opt1_yolo_finetuned", "Opt1: YOLO11n\nFine-Tuned\n(SDD-4)", "#2563eb"),
    ("opt2_sharp_only", "Opt2-Abl:\nSharpChange\n+ShadowGate", "#f59e0b"),
    ("opt2_b6_no_hn", "Opt2-Abl:\n+B6 Plain\n(no HN/temp)", "#dc2626"),
    ("opt2_pure_syn2pre", "Opt2: Full\nPure Syn²Pre\n(HN+Temp)", "#16a34a"),
)


def _aggregate_det_metrics(per_video_res: dict[str, dict]) -> dict:
    """Exact micro-aggregation across all 3 unseen test clips."""
    tp = sum(r["overall"]["tp"] for r in per_video_res.values())
    fp = sum(r["overall"]["fp"] for r in per_video_res.values())
    fn = sum(r["overall"]["fn"] for r in per_video_res.values())
    gt = sum(r["overall"]["gt_boxes"] for r in per_video_res.values())
    idsw = sum(r["overall"]["id_switches"] for r in per_video_res.values())
    cls_ok = sum(r["overall"]["class_accuracy_on_matched"] * r["overall"]["tp"] for r in per_video_res.values())
    iou_sum = sum(r["overall"]["mean_iou"] * r["overall"]["tp"] for r in per_video_res.values())

    prec = tp / max(tp + fp, 1)
    rec = tp / max(gt, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    mota = 1.0 - (fn + fp + idsw) / max(gt, 1)
    mean_iou = iou_sum / max(tp, 1)
    cls_acc = cls_ok / max(tp, 1)

    def _agg_reg(key: str) -> dict:
        r_gt = sum(r[key]["gt_boxes"] for r in per_video_res.values())
        r_tp = sum(r[key]["tp"] for r in per_video_res.values())
        r_fp = sum(r[key]["fp"] for r in per_video_res.values())
        r_p = r_tp / max(r_tp + r_fp, 1)
        r_r = r_tp / max(r_gt, 1)
        r_f1 = 2 * r_p * r_r / max(r_p + r_r, 1e-12)
        r_cls = sum(r[key]["class_accuracy"] * r[key]["tp"] for r in per_video_res.values()) / max(r_tp, 1)
        return {
            "gt_boxes": r_gt,
            "tp": r_tp,
            "fp": r_fp,
            "precision": round(r_p, 4),
            "recall": round(r_r, 4),
            "f1": round(r_f1, 4),
            "class_accuracy": round(r_cls, 4),
        }

    occ_gt = sum(r["occluded"]["gt_occluded_boxes"] for r in per_video_res.values())
    occ_tp = sum(r["occluded"]["tp_occluded"] for r in per_video_res.values())
    return {
        "gt_boxes": gt,
        "pred_boxes": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_iou": round(mean_iou, 4),
        "class_accuracy_on_matched": round(cls_acc, 4),
        "mota": round(mota, 4),
        "id_switches": int(idsw),
        "moving": _agg_reg("moving"),
        "stationary": _agg_reg("stationary"),
        "occluded_recall": round(occ_tp / max(occ_gt, 1), 4) if occ_gt > 0 else 0.0,
        "occluded_gt": occ_gt,
    }


def _evaluate_det_and_tracking(tag: str) -> dict:
    ann_root = EXP_DIR / "annotations" / tag
    summary_path = ann_root / "run_summary.json"
    run_sum = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    out = {"iou30": {}, "iou50": {}, "speed": {
        "avg_det_ms_per_frame": run_sum.get("avg_det_ms_per_frame", 0.0),
        "avg_trk_ms_per_frame": run_sum.get("avg_trk_ms_per_frame", 0.0),
        "avg_total_ms_per_frame": run_sum.get("avg_total_ms_per_frame", 0.0),
        "avg_fps": run_sum.get("avg_fps", 0.0),
        "forbidden_neural_modules": run_sum.get("forbidden_neural_modules", None),
    }}

    for iou_tag, iou_th in (("iou30", 0.30), ("iou50", 0.50)):
        per_v: dict[str, dict] = {}
        for vkey, f_start, f_end in TEST_CLIPS:
            gt_path = SDD_ROOT / "annotations" / vkey / "annotations.txt"
            pred_path = ann_root / vkey / "annotations.txt"
            valid_frames = set(range(f_start, f_end, FRAME_STEP))

            gt_rows = [r for r in read_annotations(gt_path, keep_lost=False) if r.frame in valid_frames]
            pred_rows = [r for r in read_annotations(pred_path, keep_lost=False) if r.frame in valid_frames]
            per_v[vkey] = evaluate_annotations(
                gt_rows, pred_rows, iou_thresh=iou_th, frame_range=(f_start, f_end - 1)
            )
        out[iou_tag] = {
            "micro": _aggregate_det_metrics(per_v),
            "per_video": per_v,
        }
    return out


def _read_tracks_map(ann_path: Path, f_start: int, f_end: int) -> tuple[dict[int, dict[int, tuple]], dict[int, str]]:
    tracks: dict[int, dict[int, tuple]] = defaultdict(dict)
    labels: dict[int, str] = {}
    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 10 or int(p[6]) != 0:
                continue
            fr = int(p[5])
            if fr < f_start or fr >= f_end:
                continue
            lbl = " ".join(p[9:]).strip('"')
            if lbl not in TRAJ_CLASS_NAMES:
                continue
            tid = int(p[0])
            x1, y1, x2, y2 = float(p[1]), float(p[2]), float(p[3]), float(p[4])
            tracks[tid][fr] = (
                0.5 * (x1 + x2), 0.5 * (y1 + y2),
                max(1.0, x2 - x1), max(1.0, y2 - y1),
                int(p[7]), x1, y1, x2, y2,
            )
            labels[tid] = lbl
    return tracks, labels


def _evaluate_trajectory_end2end() -> dict:
    """Pair real 20-step GT trajectory windows (2.5 Hz, dt=12 raw frames) inside the 480-frame clips
    strictly on observed prefix t=0..7, then run the exact ``01_trajectory_reasoning`` Syn²Pre model."""
    print("\n=== Loading Syn²Pre 01_trajectory_reasoning (N=16,019 Train witnesses, exact mode) ===", flush=True)
    proc_path = TRAJ_DIR / "results" / "sdd_processed.npz"
    data = np.load(proc_path, allow_pickle=False)
    tr_xy = data["train_xy"].astype(np.float64)
    tr_wh = data["train_wh"].astype(np.float64)
    tr_cls = data["train_cls"].astype(int)
    tr_man = data["train_man"].astype(int)

    scaler = FeatureScaler.fit(tr_xy, tr_wh, align_rot=True, use_bbox=True, bbox_weight=0.35)
    Z_tr, _ = scaler.transform_dataset_complete(tr_xy, tr_wh)
    I = build_synpre_instruction(Z_tr, tr_cls, tr_man, name="sdd_unified_opt_cmp")
    core = Core()
    print(f"  Installed Syn²Pre Instruction: d-={Z_tr.shape[1]}, d+={I.plus.shape[1]}, N={len(Z_tr)}", flush=True)

    STRIDE_25HZ = 12  # 0.4 s at 30 FPS (divisible by FRAME_STEP=3!)
    WIN_STEP = 4      # sliding windows every 48 frames for good coverage inside 480-frame clips

    # Pre-extract all real 20-step GT windows inside each test clip
    gt_windows: list[dict] = []
    for vkey, f_start, f_end in TEST_CLIPS:
        gt_tracks, gt_labels = _read_tracks_map(SDD_ROOT / "annotations" / vkey / "annotations.txt", f_start, f_end)
        for tid, fmap in gt_tracks.items():
            # Build grid of 2.5 Hz frames aligned to f_start
            grid_fs = list(range(f_start, f_end, STRIDE_25HZ))
            for s_i in range(0, len(grid_fs) - SEQ_LEN + 1, WIN_STEP):
                win_fs = grid_fs[s_i : s_i + SEQ_LEN]
                if not all(fr in fmap for fr in win_fs):
                    continue
                xy = np.array([[fmap[fr][0], fmap[fr][1]] for fr in win_fs], dtype=np.float64)
                wh = np.array([[fmap[fr][2], fmap[fr][3]] for fr in win_fs], dtype=np.float64)
                disp = float(np.linalg.norm(xy[-1] - xy[0]))
                # Keep all moving windows (and a small view of stationary via disp threshold)
                is_moving = disp >= 10.0
                gt_windows.append({
                    "video_key": vkey,
                    "track_id": tid,
                    "frames": win_fs,
                    "xy": xy,
                    "wh": wh,
                    "cls": TRAJ_CLASS_NAMES.index(gt_labels[tid]),
                    "man": int(classify_maneuver(xy)[0]),
                    "is_moving": is_moving,
                })

    n_mov = sum(1 for w in gt_windows if w["is_moving"])
    print(f"  Real GT 20-step windows in test clips: {len(gt_windows)} total ({n_mov} moving, {len(gt_windows)-n_mov} stationary)", flush=True)

    # Run Oracle-GT on ALL GT windows once (shared upper bound)
    oracle_all, oracle_mov = [], []
    gt_cls_all, gt_man_all, gt_cls_mov, gt_man_mov = [], [], [], []
    for gw in gt_windows:
        obs_full = np.zeros(SEQ_LEN, dtype=bool)
        obs_full[:OBS_LEN] = True
        r_gt = _run_synpre_prefix(core, I, scaler, Z_tr, gw["xy"], gw["wh"], obs_full, gw["xy"])
        if r_gt is None:
            continue
        oracle_all.append(r_gt)
        gt_cls_all.append(gw["cls"])
        gt_man_all.append(gw["man"])
        if gw["is_moving"]:
            oracle_mov.append(r_gt)
            gt_cls_mov.append(gw["cls"])
            gt_man_mov.append(gw["man"])
        gw["_oracle"] = r_gt

    # Now evaluate every model's predicted tracks matched STRICTLY on observed prefix t=0..7
    traj_results: dict[str, dict] = {
        "oracle_gt_all_windows": {
            "all": _aggregate_metrics(oracle_all, gt_cls_all, gt_man_all),
            "moving": _aggregate_metrics(oracle_mov, gt_cls_mov, gt_man_mov),
        },
        "models": {},
    }

    for tag, label, _ in MODEL_ORDER:
        ann_root = EXP_DIR / "annotations" / tag
        pred_tracks_by_v = {
            vkey: _read_tracks_map(ann_root / vkey / "annotations.txt", f_start, f_end)
            for vkey, f_start, f_end in TEST_CLIPS
        }

        auto_recs, oracle_paired, g_cls, g_man, vis_cls = [], [], [], [], []
        auto_occ50, oracle_occ50, g_cls_occ, g_man_occ = [], [], [], []
        obs_errs = []
        n_hard_contradict = 0
        n_hard_checked = 0
        n_matched_all = 0
        n_matched_mov = 0

        for gw in gt_windows:
            vk = gw["video_key"]
            ptracks, plabels = pred_tracks_by_v[vk]
            obs_fs = gw["frames"][:OBS_LEN]
            best_tid, best_hits, best_err = None, 0, 1e9
            for ptid, pfmap in ptracks.items():
                hits, errs = 0, []
                for t_i, fr in enumerate(obs_fs):
                    if fr in pfmap:
                        d = float(np.hypot(pfmap[fr][0] - gw["xy"][t_i, 0], pfmap[fr][1] - gw["xy"][t_i, 1]))
                        if d <= 90.0:
                            hits += 1
                            errs.append(d)
                if hits >= 4:
                    me = float(np.mean(errs))
                    if (hits > best_hits) or (hits == best_hits and me < best_err):
                        best_tid, best_hits, best_err = ptid, hits, me
            if best_tid is None:
                continue

            pfmap = ptracks[best_tid]
            xy_in = np.zeros((SEQ_LEN, 2), dtype=np.float64)
            wh_in = np.zeros((SEQ_LEN, 2), dtype=np.float64)
            obs_in = np.zeros(SEQ_LEN, dtype=bool)
            for t_i, fr in enumerate(obs_fs):
                if fr in pfmap:
                    xy_in[t_i] = (pfmap[fr][0], pfmap[fr][1])
                    wh_in[t_i] = (pfmap[fr][2], pfmap[fr][3])
                    obs_in[t_i] = True

            r_auto = _run_synpre_prefix(core, I, scaler, Z_tr, xy_in, wh_in, obs_in, gw["xy"])
            if r_auto is None or "_oracle" not in gw:
                continue

            n_matched_all += 1
            if gw["is_moving"]:
                n_matched_mov += 1
            obs_errs.append(best_err)
            auto_recs.append(r_auto)
            oracle_paired.append(gw["_oracle"])
            g_cls.append(gw["cls"])
            g_man.append(gw["man"])
            vis_cls.append(TRAJ_CLASS_NAMES.index(plabels[best_tid]))

            # Occ50 robustness: mask t=2..5 as None
            obs_occ = obs_in.copy()
            obs_occ[2:6] = False
            if obs_occ[:OBS_LEN].sum() >= 3:
                r_occ = _run_synpre_prefix(core, I, scaler, Z_tr, xy_in, wh_in, obs_occ, gw["xy"])
                if r_occ is not None:
                    auto_occ50.append(r_occ)
                    r_gt_occ = _run_synpre_prefix(core, I, scaler, Z_tr, gw["xy"], gw["wh"], obs_occ | False, gw["xy"])
                    if r_gt_occ is not None:
                        oracle_occ50.append(r_gt_occ)
                        g_cls_occ.append(gw["cls"])
                        g_man_occ.append(gw["man"])

            # Hard contradiction check on first ~60 matched windows
            if n_hard_checked < 60:
                valid_obs = np.flatnonzero(obs_in[:OBS_LEN])
                shift = int(valid_obs[0])
                xy_q = np.zeros((SEQ_LEN, 2)); wh_q = np.zeros((SEQ_LEN, 2)); obs_q = np.zeros(SEQ_LEN, dtype=bool)
                n_k = OBS_LEN - shift
                xy_q[:n_k] = xy_in[shift:OBS_LEN]; wh_q[:n_k] = wh_in[shift:OBS_LEN]; obs_q[:n_k] = obs_in[shift:OBS_LEN]
                z, fm, _ = scaler.encode_query(xy_q, wh_q, obs_q)
                if fm.sum() >= 4:
                    q = query_to_boundary(z, fm)
                    res_h = core.execute(I, minus=q, plus=None, temperature=1.0, mode="exact", hard=True, tolerance=1.0)
                    n_hard_checked += 1
                    if res_h.get("status") == "contradiction":
                        n_hard_contradict += 1

        vis_cls_acc = round(float(np.mean(np.array(vis_cls) == np.array(g_cls))) * 100.0, 2) if g_cls else 0.0
        vis_cls_f1 = round(compute_macro_f1(np.array(g_cls), np.array(vis_cls), N_CLASSES) * 100.0, 2) if g_cls else 0.0

        traj_results["models"][tag] = {
            "label": label,
            "matched_windows_all": n_matched_all,
            "matched_windows_moving": n_matched_mov,
            "total_gt_windows": len(gt_windows),
            "window_recall_pct": round(100.0 * n_matched_all / max(len(gt_windows), 1), 1),
            "moving_window_recall_pct": round(100.0 * n_matched_mov / max(n_mov, 1), 1),
            "mean_obs_center_err_px": round(float(np.mean(obs_errs)), 2) if obs_errs else 0.0,
            "visual_cls_acc": vis_cls_acc,
            "visual_cls_f1": vis_cls_f1,
            "end2end_auto": _aggregate_metrics(auto_recs, g_cls, g_man),
            "paired_oracle_gt": _aggregate_metrics(oracle_paired, g_cls, g_man),
            "occ50_auto": _aggregate_metrics(auto_occ50, g_cls_occ, g_man_occ),
            "occ50_oracle": _aggregate_metrics(oracle_occ50, g_cls_occ, g_man_occ),
            "hard_contradictions": n_hard_contradict,
            "hard_checked": n_hard_checked,
        }
        m = traj_results["models"][tag]
        e2e = m["end2end_auto"]
        print(
            f"  [{tag:20s}] matched={n_matched_all:3d}/{len(gt_windows)} ({m['window_recall_pct']:4.1f}%) | "
            f"obsErr={m['mean_obs_center_err_px']:5.1f}px | VisCls={vis_cls_acc:5.1f}% -> KinCls={e2e.get('cls_acc',0):5.1f}% | "
            f"ADE@1={e2e.get('ade1_mean',0):6.1f}px | Top20={e2e.get('top20_ade',0):5.1f}px",
            flush=True,
        )

    return traj_results


def _make_figures(det_all: dict, traj_res: dict) -> list[str]:
    fig_dir = EXP_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    tags = [t for t, _, _ in MODEL_ORDER]
    labels = [l.replace(": ", "\n") for _, l, _ in MODEL_ORDER]
    colors = [c for _, _, c in MODEL_ORDER]
    x = np.arange(len(tags))

    # Figure 1: Detection & Tracking Comparison (IoU>=0.30, Moving vs Stationary, MOTA & Speed)
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.8), dpi=145)

    ax = axes[0]
    f1_30 = [det_all[t]["iou30"]["micro"]["f1"] * 100 for t in tags]
    p_30 = [det_all[t]["iou30"]["micro"]["precision"] * 100 for t in tags]
    r_30 = [det_all[t]["iou30"]["micro"]["recall"] * 100 for t in tags]
    w = 0.26
    ax.bar(x - w, p_30, w, label="Precision", color="#3b82f6")
    ax.bar(x, r_30, w, label="Recall", color="#10b981")
    ax.bar(x + w, f1_30, w, label="F1 (All)", color="#1e293b")
    for i, v in enumerate(f1_30):
        ax.text(i + w, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0, 105); ax.set_ylabel("Percentuale (%)")
    ax.set_title("A. Detection Globale (IoU ≥ 0.30, 3 video unseen)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    mov_r = [det_all[t]["iou30"]["micro"]["moving"]["recall"] * 100 for t in tags]
    stat_r = [det_all[t]["iou30"]["micro"]["stationary"]["recall"] * 100 for t in tags]
    cls_a = [det_all[t]["iou30"]["micro"]["class_accuracy_on_matched"] * 100 for t in tags]
    ax.bar(x - w, mov_r, w, label="Recall Mobili", color="#0ea5e9")
    ax.bar(x, stat_r, w, label="Recall Fermi", color="#8b5cf6")
    ax.bar(x + w, cls_a, w, label="Class Acc (match)", color="#f59e0b")
    for i in range(len(tags)):
        ax.text(i - w, mov_r[i] + 1.2, f"{mov_r[i]:.0f}", ha="center", fontsize=7.5)
        ax.text(i, stat_r[i] + 1.2, f"{stat_r[i]:.0f}", ha="center", fontsize=7.5)
        ax.text(i + w, cls_a[i] + 1.2, f"{cls_a[i]:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0, 110); ax.set_ylabel("Percentuale (%)")
    ax.set_title("B. Oggetti Mobili vs Fermi & Classificazione")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    mota = [det_all[t]["iou30"]["micro"]["mota"] * 100 for t in tags]
    fps = [det_all[t]["speed"]["avg_fps"] for t in tags]
    bars = ax.bar(x, mota, color=colors, width=0.58)
    ax.axhline(0, color="#334155", lw=1.0)
    for b, m_v, f_v in zip(bars, mota, fps):
        y_pos = m_v + 2.0 if m_v >= 0 else m_v - 5.5
        ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{m_v:.1f}%\n({f_v:.1f} FPS)", ha="center", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(min(-30, min(mota) - 18), max(80, max(mota) + 18))
    ax.set_ylabel("MOTA (%)")
    ax.set_title("C. Qualità Tracking (MOTA) & Velocità Reale")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    p1 = fig_dir / "fig01_detection_tracking_comparison.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # Figure 2: End-to-End Trajectory Reasoning Comparison
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.6), dpi=145)
    tm = traj_res["models"]

    ax = axes[0]
    w_rec = [tm[t]["window_recall_pct"] for t in tags]
    vis_c = [tm[t]["visual_cls_acc"] for t in tags]
    kin_c = [tm[t]["end2end_auto"].get("cls_acc", 0.0) for t in tags]
    ax.bar(x - w, w_rec, w, label="Finestre GT agganciate (%)", color="#94a3b8")
    ax.bar(x, vis_c, w, label="Class Acc Visuale", color="#f97316")
    ax.bar(x + w, kin_c, w, label="Class Acc + Syn²Pre Kin.", color="#0f766e")
    for i in range(len(tags)):
        ax.text(i, vis_c[i] + 1.0, f"{vis_c[i]:.0f}", ha="center", fontsize=7.5)
        ax.text(i + w, kin_c[i] + 1.0, f"{kin_c[i]:.0f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0, 112); ax.set_ylabel("Percentuale (%)")
    ax.set_title("A. Copertura Finestre & Salvataggio Cinematico Classe")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ade1 = [tm[t]["end2end_auto"].get("ade1_mean", 0.0) for t in tags]
    top20 = [tm[t]["end2end_auto"].get("top20_ade", 0.0) for t in tags]
    ora_ade1 = traj_res["oracle_gt_all_windows"]["all"].get("ade1_mean", 0.0)
    ora_top20 = traj_res["oracle_gt_all_windows"]["all"].get("top20_ade", 0.0)
    ax.bar(x - 0.18, ade1, 0.34, label="ADE@1 Mean (px)", color="#ef4444")
    ax.bar(x + 0.18, top20, 0.34, label="Top-20 minADE (px)", color="#2563eb")
    ax.axhline(ora_ade1, color="#991b1b", ls="--", lw=1.2, label=f"Oracolo GT ADE@1 ({ora_ade1:.1f} px)")
    ax.axhline(ora_top20, color="#1e3a8a", ls=":", lw=1.2, label=f"Oracolo GT Top-20 ({ora_top20:.1f} px)")
    for i in range(len(tags)):
        if ade1[i] > 0:
            ax.text(i - 0.18, ade1[i] + 1.5, f"{ade1[i]:.1f}", ha="center", fontsize=7.5, fontweight="bold")
        if top20[i] > 0:
            ax.text(i + 0.18, top20[i] + 1.5, f"{top20[i]:.1f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Errore in pixel (più basso = meglio)")
    ax.set_title("B. Forecasting 8→12 End-to-End vs Oracolo GT")
    ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    obs_e = [tm[t]["mean_obs_center_err_px"] for t in tags]
    occ_ade = [tm[t]["occ50_auto"].get("top20_ade", 0.0) for t in tags]
    ax.bar(x - 0.18, obs_e, 0.34, label="Errore centro input t=0..7 (px)", color="#6366f1")
    ax.bar(x + 0.18, occ_ade, 0.34, label="Top-20 minADE con Occ50 (px)", color="#14b8a6")
    for i in range(len(tags)):
        if obs_e[i] > 0:
            ax.text(i - 0.18, obs_e[i] + 1.0, f"{obs_e[i]:.1f}", ha="center", fontsize=7.5)
        if occ_ade[i] > 0:
            ax.text(i + 0.18, occ_ade[i] + 1.0, f"{occ_ade[i]:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Errore in pixel (più basso = meglio)")
    ax.set_title("C. Qualità Tracce Input & Robustezza Occlusione 50%")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    p2 = fig_dir / "fig02_trajectory_end2end_comparison.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # Figure 3: Qualitative side-by-side frame comparison (f_start + 12 raw frames so temporal filter is active!)
    show_tags = [
        ("GT", "Ground Truth (SDD)", "#22c55e"),
        ("opt1_yolo_zeroshot", "Opt1: YOLO11n Zero-Shot", "#94a3b8"),
        ("opt1_yolo_finetuned", "Opt1: YOLO11n Fine-Tuned", "#38bdf8"),
        ("opt2_b6_no_hn", "Opt2-Abl: +B6 Plain (no HN)", "#f87171"),
        ("opt2_pure_syn2pre", "Opt2: Full Pure Syn²Pre", "#4ade80"),
    ]
    fig, axes = plt.subplots(len(TEST_CLIPS), len(show_tags), figsize=(21.5, 4.3 * len(TEST_CLIPS)), dpi=135)
    for ri, (vkey, f_start, f_end) in enumerate(TEST_CLIPS):
        vis_frame = f_start + 24  # 2 static scans in, so 2-of-3 temporal persistence is active!
        cap = cv2.VideoCapture(str(SDD_ROOT / "videos" / vkey / "video.mov"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, vis_frame)
        ok, bgr = cap.read()
        cap.release()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else np.zeros((480, 640, 3), dtype=np.uint8)

        gt_rows = [r for r in read_annotations(SDD_ROOT / "annotations" / vkey / "annotations.txt", keep_lost=False) if r.frame == vis_frame]
        for ci, (tk, ttitle, tcol) in enumerate(show_tags):
            ax = axes[ri, ci]
            ax.imshow(rgb)
            if tk == "GT":
                rows_draw = gt_rows
            else:
                pred_p = EXP_DIR / "annotations" / tk / vkey / "annotations.txt"
                rows_draw = [r for r in read_annotations(pred_p, keep_lost=False) if r.frame == vis_frame]
            for r in rows_draw:
                ax.add_patch(patches.Rectangle(
                    (r.xmin, r.ymin), r.xmax - r.xmin, r.ymax - r.ymin,
                    linewidth=1.7, edgecolor=tcol, facecolor="none",
                ))
            if ri == 0:
                ax.set_title(f"{ttitle}\n({len(rows_draw)} box)", fontsize=9.5, fontweight="bold")
            else:
                ax.set_title(f"{len(rows_draw)} box", fontsize=8.8)
            if ci == 0:
                ax.set_ylabel(f"{vkey}\n(f={vis_frame})", fontsize=9.5, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout()
    p3 = fig_dir / "fig03_qualitative_frames.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))
    return saved


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment 09: Unified Detection, Tracking & End-to-End Trajectory Comparison ===", flush=True)
    det_all: dict[str, dict] = {}
    for tag, label, _ in MODEL_ORDER:
        print(f"\n--- Evaluating Detection & Tracking: {label} ({tag}) ---", flush=True)
        det_all[tag] = _evaluate_det_and_tracking(tag)
        m30 = det_all[tag]["iou30"]["micro"]
        m50 = det_all[tag]["iou50"]["micro"]
        sp = det_all[tag]["speed"]
        print(
            f"  IoU>=0.30 | F1={m30['f1']*100:5.1f}% (P={m30['precision']*100:5.1f}% R={m30['recall']*100:5.1f}%) | "
            f"MovR={m30['moving']['recall']*100:5.1f}% StatR={m30['stationary']['recall']*100:5.1f}% | "
            f"Cls={m30['class_accuracy_on_matched']*100:5.1f}% | MOTA={m30['mota']*100:6.1f}% | "
            f"IoU>=0.50 F1={m50['f1']*100:5.1f}% | {sp['avg_total_ms_per_frame']:6.1f} ms/fr ({sp['avg_fps']:5.1f} FPS)",
            flush=True,
        )
        for vkey, _, _ in TEST_CLIPS:
            pv = det_all[tag]["iou30"]["per_video"][vkey]["overall"]
            print(f"    {vkey:14s}: P={pv['precision']*100:5.1f}% R={pv['recall']*100:5.1f}% F1={pv['f1']*100:5.1f}% FP={pv['fp']:4d} TP={pv['tp']:4d}", flush=True)

    traj_res = _evaluate_trajectory_end2end()
    figs = _make_figures(det_all, traj_res)

    payload = {
        "experiment": "09_option1_vs_option2_pipeline",
        "test_clips": [{"video_key": v, "f_start": s, "f_end": e, "step": FRAME_STEP} for v, s, e in TEST_CLIPS],
        "detection_tracking": det_all,
        "trajectory_end2end": traj_res,
        "figures": figs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = EXP_DIR / "results" / "comparison_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[COMPARISON COMPLETE in {payload['elapsed_sec']}s] -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
