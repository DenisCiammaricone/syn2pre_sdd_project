"""Direct Scientific Comparison: progetti/esame on Human GT vs sdd_video_annotator Annotations.

Runs the EXACT SAME unified Syn²Pre kinematic model from ``progetti/esame``
(``rot_bbox_bal``, d-=116, d+=11, N=16,019 Train witnesses, live ``Core.execute(mode='exact')``)
under two rigorously controlled test regimes on unseen TrajNet test videos:

  1. Benchmark A (Paired Oracle GT vs Auto Annotator against TRUE Human Ground Truth):
     For every 20-step (8.0 s) real SDD GT trajectory window matched strictly during its
     observed history ``t=0..7`` to an automatic track from ``sdd_video_annotator``:
       - Feeds Human GT ``t=0..7`` -> Syn²Pre (Oracle Input)
       - Feeds ``sdd_video_annotator`` ``t=0..7`` -> Syn²Pre (End-to-End Raw-Video Input)
       - Evaluates BOTH against the EXACT SAME true Human GT future (``t=8..19``),
         true GT object class, and true GT kinematic maneuver!
     Also compares ``sdd_video_annotator``'s raw visual class vs ``esame``'s kinematic
     class re-prediction (measuring kinematic error-correction!), and tests 50% mid-history
     occlusion robustness on both inputs.

  2. Benchmark B (Full Auto-Window Self-Consistency):
     Evaluates ALL non-overlapping 20-step windows in ``results/sdd_processed_auto.npz``
     across ``complete``, ``early_40`` (8->12), ``center_25``, ``center_50``, and ``end_50``.

Outputs:
  - ``results/comparison_gt_vs_annotator.json``
  - ``results/comparison_gt_vs_annotator.md``
  - ``figures/fig_gt_vs_annotator_comparison.png``
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sdd_features import (  # noqa: E402
    CLASS_NAMES,
    MANEUVER_NAMES,
    N_CLASSES,
    N_MANEUVERS,
    OBS_LEN,
    PRED_LEN,
    SEQ_LEN,
    TIME_MASKS,
    Core,
    FeatureScaler,
    build_synpre_instruction,
    compute_ade_fde,
    compute_macro_f1,
    query_to_boundary,
)
import importlib.util  # noqa: E402

# Load classify_maneuver from 02_preprocess_sdd.py
_spec = importlib.util.spec_from_file_location("preproc_mod", SRC_DIR / "02_preprocess_sdd.py")
assert _spec and _spec.loader
_preproc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_preproc)
classify_maneuver = _preproc.classify_maneuver

SDD_ROOT = Path(os.environ.get("SDD_ROOT", str(BASE_DIR.parents[1] / "SDD")))
AUTO_ANN_ROOT = BASE_DIR / "auto_annotations"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
FRAME_STRIDE = 12
T0_DEFAULT = 1.0


def _read_tracks(ann_path: Path) -> tuple[dict[int, dict[int, tuple]], dict[int, str], int, int]:
    """Read visible (lost==0) rows into ``tracks[tid][frame] = (cx, cy, w, h, occ, xmin, ymin, xmax, ymax)``."""
    tracks: dict[int, dict[int, tuple]] = defaultdict(dict)
    labels: dict[int, str] = {}
    f_min, f_max = 10**9, -1
    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 10:
                continue
            if int(p[6]) != 0:
                continue
            lbl = " ".join(p[9:]).strip('"')
            if lbl not in CLASS_NAMES:
                continue
            tid = int(p[0])
            x1, y1, x2, y2 = float(p[1]), float(p[2]), float(p[3]), float(p[4])
            fr = int(p[5])
            occ = int(p[7])
            tracks[tid][fr] = (0.5 * (x1 + x2), 0.5 * (y1 + y2), max(x2 - x1, 1.0), max(y2 - y1, 1.0), occ, x1, y1, x2, y2)
            labels[tid] = lbl
            if fr < f_min:
                f_min = fr
            if fr > f_max:
                f_max = fr
    return tracks, labels, f_min, f_max


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-12)


def _select_diverse_20(Z_tr: np.ndarray, weights: np.ndarray, pos_slice_fut: slice, pool_k: int = 200) -> np.ndarray:
    k_p = min(pool_k, len(weights))
    pool_ids = np.argpartition(-weights, k_p - 1)[:k_p]
    pool_w = weights[pool_ids]
    order = np.argsort(-pool_w)
    pool_ids = pool_ids[order]
    pool_w = pool_w[order]
    F = Z_tr[pool_ids, pos_slice_fut]
    selected = [0]
    min_d2 = np.full(k_p, np.inf, dtype=np.float64)
    for _ in range(min(19, k_p - 1)):
        last_f = F[selected[-1]]
        d2 = ((F - last_f) ** 2).sum(axis=1)
        min_d2 = np.minimum(min_d2, d2)
        score = min_d2 * np.sqrt(np.maximum(pool_w, 1e-12))
        score[selected] = -1.0
        selected.append(int(np.argmax(score)))
    return pool_ids[selected]


def _run_synpre_forecast_query(
    core: Core,
    I,
    scaler: FeatureScaler,
    Z_tr: np.ndarray,
    xy_in: np.ndarray,
    wh_in: np.ndarray,
    obs_in: np.ndarray,
    gt_xy_full: np.ndarray,
) -> dict | None:
    """Execute live Syn²Pre Core.execute() on an 8-step observed prefix (handling shifted starts)
    and evaluate against true future ``gt_xy_full[8..19]``."""
    valid_obs = np.flatnonzero(obs_in[:OBS_LEN])
    if len(valid_obs) < 3:
        return None

    # If earliest observed step is > 0, shift so earliest observed step is at t=0
    shift = int(valid_obs[0])
    xy_q = np.zeros((SEQ_LEN, 2), dtype=np.float64)
    wh_q = np.zeros((SEQ_LEN, 2), dtype=np.float64)
    obs_q = np.zeros(SEQ_LEN, dtype=bool)
    n_keep = OBS_LEN - shift
    xy_q[:n_keep] = xy_in[shift:OBS_LEN]
    wh_q[:n_keep] = wh_in[shift:OBS_LEN]
    obs_q[:n_keep] = obs_in[shift:OBS_LEN]

    last_obs_orig = int(valid_obs[-1])
    anchor_shifted = last_obs_orig - shift
    true_anchor_xy = xy_in[last_obs_orig]  # observed position at last observed step (strictly causal!)

    z, fm, info = scaler.encode_query(xy_q, wh_q, obs_q)
    if fm.sum() < 4:
        return None

    T_eff = max(T0_DEFAULT * float(fm.mean()), 1e-4)
    q = query_to_boundary(z, fm)
    res = core.execute(I, minus=q, plus=None, temperature=T_eff, mode="exact", hard=False)

    plus_out = np.asarray(res["plus"], dtype=np.float64)
    cls_probs = plus_out[:N_CLASSES]
    man_probs = plus_out[N_CLASSES:]
    pred_cls = int(np.argmax(cls_probs))
    pred_man = int(np.argmax(man_probs))

    # Map original future indices t = 8..19 into shifted coordinates t_s = (t - shift)
    # Note: if shift > 0, t_s for t=8..19 is (8-shift)..(19-shift) <= 19, all inside SEQ_LEN=20!
    fut_orig_idx = np.arange(OBS_LEN, SEQ_LEN)
    fut_shift_idx = fut_orig_idx - shift
    valid_fut = (fut_shift_idx >= 0) & (fut_shift_idx < SEQ_LEN)
    fut_orig_idx = fut_orig_idx[valid_fut]
    fut_shift_idx = fut_shift_idx[valid_fut]
    gt_fut = gt_xy_full[fut_orig_idx]

    mean_z = np.asarray(res["minus"], dtype=np.float64)
    map_z = np.asarray(res["map_minus"], dtype=np.float64)
    rec_mean = scaler.decode_positions_to_pixels(mean_z, info, anchor_shift_t=anchor_shifted, true_xy_anchor=true_anchor_xy)
    rec_map = scaler.decode_positions_to_pixels(map_z, info, anchor_shift_t=anchor_shifted, true_xy_anchor=true_anchor_xy)

    pred_fut_mean = rec_mean[fut_shift_idx]
    pred_fut_map = rec_map[fut_shift_idx]
    d_mean = np.linalg.norm(pred_fut_mean - gt_fut, axis=1)
    d_map = np.linalg.norm(pred_fut_map - gt_fut, axis=1)

    # Best-of-20 multimodal (Top-20 and Diverse-20 from exact posterior weights w_i)
    w = np.asarray(res["weights"], dtype=np.float64)
    k20 = min(20, len(w))
    top20 = np.argpartition(-w, k20 - 1)[:k20]
    top20 = top20[np.argsort(-w[top20])]
    pos_slice_fut = slice(2 * (OBS_LEN - 1), 2 * (SEQ_LEN - 1))
    div20 = _select_diverse_20(Z_tr, w, pos_slice_fut)

    def _best_k(ids: np.ndarray) -> tuple[float, float]:
        best_ade, best_fde = 1e9, 1e9
        for wi in ids:
            rc = scaler.decode_positions_to_pixels(Z_tr[wi], info, anchor_shift_t=anchor_shifted, true_xy_anchor=true_anchor_xy)
            dd = np.linalg.norm(rc[fut_shift_idx] - gt_fut, axis=1)
            a, f = float(dd.mean()), float(dd[-1])
            if a < best_ade:
                best_ade = a
            if f < best_fde:
                best_fde = f
        return best_ade, best_fde

    top20_ade, top20_fde = _best_k(top20)
    div20_ade, div20_fde = _best_k(div20)

    return {
        "pred_cls": pred_cls,
        "pred_man": pred_man,
        "ade_mean": float(d_mean.mean()),
        "fde_mean": float(d_mean[-1]),
        "ade_map": float(d_map.mean()),
        "fde_map": float(d_map[-1]),
        "top20_ade": top20_ade,
        "top20_fde": top20_fde,
        "div20_ade": div20_ade,
        "div20_fde": div20_fde,
        "pred_fut_xy": pred_fut_mean,
        "n_obs_used": int(len(valid_obs)),
    }


def _aggregate_metrics(records: list[dict], gt_cls: list[int], gt_man: list[int]) -> dict:
    if not records:
        return {"n": 0}
    yc = np.array(gt_cls, dtype=int)
    ym = np.array(gt_man, dtype=int)
    pc = np.array([r["pred_cls"] for r in records], dtype=int)
    pm = np.array([r["pred_man"] for r in records], dtype=int)
    return {
        "n": len(records),
        "cls_acc": round(float((pc == yc).mean()) * 100.0, 2),
        "cls_f1": round(compute_macro_f1(yc, pc, N_CLASSES) * 100.0, 2),
        "man_acc": round(float((pm == ym).mean()) * 100.0, 2),
        "man_f1": round(compute_macro_f1(ym, pm, N_MANEUVERS) * 100.0, 2),
        "ade1_mean": round(float(np.mean([r["ade_mean"] for r in records])), 2),
        "fde1_mean": round(float(np.mean([r["fde_mean"] for r in records])), 2),
        "ade1_map": round(float(np.mean([r["ade_map"] for r in records])), 2),
        "fde1_map": round(float(np.mean([r["fde_map"] for r in records])), 2),
        "top20_ade": round(float(np.mean([r["top20_ade"] for r in records])), 2),
        "top20_fde": round(float(np.mean([r["top20_fde"] for r in records])), 2),
        "div20_ade": round(float(np.mean([r["div20_ade"] for r in records])), 2),
        "div20_fde": round(float(np.mean([r["div20_fde"] for r in records])), 2),
        "mean_obs_steps": round(float(np.mean([r["n_obs_used"] for r in records])), 2),
    }


def run_comparison() -> dict:
    t_all = time.perf_counter()
    base_npz = RESULTS_DIR / "sdd_processed.npz"
    d = np.load(base_npz, allow_pickle=True)
    tr_xy, tr_wh, tr_cls, tr_man = d["train_xy"], d["train_wh"], d["train_cls"], d["train_man"]

    print(f"[Compare] Fitting exact esame FeatureScaler & Syn²Pre Instruction (N={len(tr_xy):,} Train witnesses)...")
    scaler = FeatureScaler.fit(tr_xy, tr_wh, align_rot=True, use_bbox=True, bbox_weight=0.35)
    Z_tr, _ = scaler.transform_dataset_complete(tr_xy, tr_wh)
    I = build_synpre_instruction(Z_tr, tr_cls, tr_man, name="sdd_unified_rot_bbox_bal")
    core = Core()

    auto_files = sorted(AUTO_ANN_ROOT.glob("*/*/annotations.txt"))
    if not auto_files:
        raise SystemExit(f"No auto_annotations found under {AUTO_ANN_ROOT}")

    # =========================================================================
    # Benchmark A: Paired Oracle GT vs sdd_video_annotator against TRUE GT
    # =========================================================================
    oracle_recs, auto_recs = [], []
    oracle_occ_recs, auto_occ_recs = [], []
    gt_cls_all, gt_man_all, vis_cls_all = [], [], []
    obs_errs, obs_ious = [], []
    per_video: dict[str, dict] = {}
    qual_examples: list[dict] = []
    total_gt_windows_in_span = 0
    total_gt_moving_in_span = 0

    for auto_file in auto_files:
        vid = auto_file.parent.name
        scene = auto_file.parent.parent.name
        vkey = f"{scene}/{vid}"
        gt_file = SDD_ROOT / "annotations" / scene / vid / "annotations.txt"
        if not gt_file.is_file():
            continue

        auto_tracks, auto_labels, af_min, af_max = _read_tracks(auto_file)
        gt_tracks, gt_labels, _, _ = _read_tracks(gt_file)

        # Build frame -> list of (auto_tid, tuple) for fast observed-window matching
        auto_by_f: dict[int, list[tuple[int, tuple]]] = defaultdict(list)
        for atid, fmap in auto_tracks.items():
            for fr, rec in fmap.items():
                auto_by_f[fr].append((atid, rec))

        v_oracle, v_auto, v_gt_c, v_gt_m, v_vis_c, v_obs_err, v_obs_iou = [], [], [], [], [], [], []
        v_gt_in_span = 0
        v_gt_mov_in_span = 0

        for gtid, gfmap in gt_tracks.items():
            frames = sorted(gfmap.keys())
            if len(frames) < SEQ_LEN:
                continue
            # Split into contiguous 30fps runs
            runs = []
            cur = [frames[0]]
            for fr in frames[1:]:
                if fr == cur[-1] + 1:
                    cur.append(fr)
                else:
                    runs.append(cur)
                    cur = [fr]
            runs.append(cur)

            g_cls_idx = CLASS_NAMES.index(gt_labels[gtid])
            for run in runs:
                sub_f = run[::FRAME_STRIDE]
                n_win = len(sub_f) // SEQ_LEN
                for wi in range(n_win):
                    win_f = sub_f[wi * SEQ_LEN : (wi + 1) * SEQ_LEN]
                    if win_f[-1] - win_f[0] != (SEQ_LEN - 1) * FRAME_STRIDE:
                        continue
                    # Observed prefix win_f[0..7] must overlap annotated clip span
                    if win_f[OBS_LEN - 1] < af_min or win_f[0] > af_max:
                        continue

                    gt_xy = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                    gt_wh = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                    gt_boxes = []
                    for t, fr in enumerate(win_f):
                        cx, cy, bw, bh, oc, x1, y1, x2, y2 = gfmap[fr]
                        gt_xy[t] = (cx, cy)
                        gt_wh[t] = (bw, bh)
                        gt_boxes.append((x1, y1, x2, y2))

                    g_man_idx, _ = classify_maneuver(gt_xy)
                    v_gt_in_span += 1
                    total_gt_windows_in_span += 1
                    if g_man_idx != 0:  # non-static
                        v_gt_mov_in_span += 1
                        total_gt_moving_in_span += 1

                    # Match best auto track STRICTLY on observed steps t=0..7 (zero future peeking!)
                    cand_hits: dict[int, list[tuple[int, float, float, tuple]]] = defaultdict(list)
                    for t in range(OBS_LEN):
                        fr = win_f[t]
                        gx, gy = gt_xy[t]
                        gdiag = float(np.hypot(gt_wh[t, 0], gt_wh[t, 1]))
                        max_d = max(60.0, 1.8 * gdiag)
                        for atid, arec in auto_by_f.get(fr, ()):
                            dist = float(np.hypot(arec[0] - gx, arec[1] - gy))
                            iou = _bbox_iou(gt_boxes[t], arec[5:9])
                            if dist <= max_d or iou >= 0.10:
                                cand_hits[atid].append((t, dist, iou, arec))

                    best_atid = None
                    best_score = -1.0
                    for atid, hits in cand_hits.items():
                        if len(hits) < 3:
                            continue
                        # Must be observed at last step t=7 or t=6 so causal anchor is near t=7
                        ts = {h[0] for h in hits}
                        if (OBS_LEN - 1) not in ts and (OBS_LEN - 2) not in ts:
                            continue
                        mean_iou = float(np.mean([h[2] for h in hits]))
                        mean_dist = float(np.mean([h[1] for h in hits]))
                        score = len(hits) * 2.0 + mean_iou * 5.0 - mean_dist / 80.0
                        if score > best_score:
                            best_score = score
                            best_atid = atid

                    if best_atid is None:
                        continue

                    # Assemble auto observed history t=0..7 from matched auto track
                    auto_xy = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                    auto_wh = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                    auto_obs = np.zeros(SEQ_LEN, dtype=bool)
                    hit_dists, hit_ious = [], []
                    for t, dist, iou, arec in cand_hits[best_atid]:
                        auto_xy[t] = (arec[0], arec[1])
                        auto_wh[t] = (arec[2], arec[3])
                        auto_obs[t] = True
                        hit_dists.append(dist)
                        hit_ious.append(iou)

                    gt_obs = np.zeros(SEQ_LEN, dtype=bool)
                    gt_obs[:OBS_LEN] = True

                    r_ora = _run_synpre_forecast_query(core, I, scaler, Z_tr, gt_xy, gt_wh, gt_obs, gt_xy)
                    r_aut = _run_synpre_forecast_query(core, I, scaler, Z_tr, auto_xy, auto_wh, auto_obs, gt_xy)
                    if r_ora is None or r_aut is None:
                        continue

                    vis_c_idx = CLASS_NAMES.index(auto_labels[best_atid])
                    mean_d = float(np.mean(hit_dists))
                    mean_i = float(np.mean(hit_ious))

                    oracle_recs.append(r_ora)
                    auto_recs.append(r_aut)
                    gt_cls_all.append(g_cls_idx)
                    gt_man_all.append(g_man_idx)
                    vis_cls_all.append(vis_c_idx)
                    obs_errs.append(mean_d)
                    obs_ious.append(mean_i)

                    v_oracle.append(r_ora)
                    v_auto.append(r_aut)
                    v_gt_c.append(g_cls_idx)
                    v_gt_m.append(g_man_idx)
                    v_vis_c.append(vis_c_idx)
                    v_obs_err.append(mean_d)
                    v_obs_iou.append(mean_i)

                    # Also test 50% mid-history simulated occlusion (mask steps 2..5)
                    if auto_obs[:OBS_LEN].sum() >= 6:
                        gt_occ50 = gt_obs.copy()
                        gt_occ50[2:6] = False
                        au_occ50 = auto_obs.copy()
                        au_occ50[2:6] = False
                        ro50 = _run_synpre_forecast_query(core, I, scaler, Z_tr, gt_xy, gt_wh, gt_occ50, gt_xy)
                        ra50 = _run_synpre_forecast_query(core, I, scaler, Z_tr, auto_xy, auto_wh, au_occ50, gt_xy)
                        if ro50 is not None and ra50 is not None:
                            oracle_occ_recs.append((ro50, g_cls_idx, g_man_idx))
                            auto_occ_recs.append((ra50, g_cls_idx, g_man_idx))

                    # Keep diverse moving qualitative examples across ALL videos (up to 3 per video)
                    v_ex_cnt = sum(1 for ex in qual_examples if ex["video"] == vkey)
                    if v_ex_cnt < 3 and g_man_idx != 0 and auto_obs[:OBS_LEN].sum() >= 6:
                        qual_examples.append(
                            {
                                "video": vkey,
                                "start_frame": int(win_f[0]),
                                "gt_cls": CLASS_NAMES[g_cls_idx],
                                "vis_cls": CLASS_NAMES[vis_c_idx],
                                "ora_cls": CLASS_NAMES[r_ora["pred_cls"]],
                                "aut_cls": CLASS_NAMES[r_aut["pred_cls"]],
                                "gt_man": MANEUVER_NAMES[g_man_idx],
                                "ora_man": MANEUVER_NAMES[r_ora["pred_man"]],
                                "aut_man": MANEUVER_NAMES[r_aut["pred_man"]],
                                "gt_obs_xy": gt_xy[:OBS_LEN].tolist(),
                                "gt_fut_xy": gt_xy[OBS_LEN:].tolist(),
                                "auto_obs_xy": auto_xy[auto_obs].tolist(),
                                "ora_fut_xy": r_ora["pred_fut_xy"].tolist(),
                                "aut_fut_xy": r_aut["pred_fut_xy"].tolist(),
                                "ora_ade": round(r_ora["ade_mean"], 1),
                                "aut_ade": round(r_aut["ade_mean"], 1),
                            }
                        )

        per_video[vkey] = {
            "gt_windows_in_span": v_gt_in_span,
            "gt_moving_windows_in_span": v_gt_mov_in_span,
            "matched_windows": len(v_oracle),
            "mean_obs_center_err_px": round(float(np.mean(v_obs_err)), 2) if v_obs_err else None,
            "mean_obs_iou": round(float(np.mean(v_obs_iou)), 3) if v_obs_iou else None,
            "visual_annotator_cls_acc": round(float((np.array(v_vis_c) == np.array(v_gt_c)).mean()) * 100.0, 2) if v_gt_c else None,
            "oracle_gt": _aggregate_metrics(v_oracle, v_gt_c, v_gt_m),
            "auto_annotator": _aggregate_metrics(v_auto, v_gt_c, v_gt_m),
        }
        print(
            f"[Paired {vkey:14s}] matched={len(v_oracle):3d}/{v_gt_mov_in_span:3d} mov GT | "
            f"ObsErr={per_video[vkey]['mean_obs_center_err_px']}px | "
            f"Cls(Vis/AutoKin/OraKin)={per_video[vkey]['visual_annotator_cls_acc']}%/"
            f"{per_video[vkey]['auto_annotator'].get('cls_acc')}%/"
            f"{per_video[vkey]['oracle_gt'].get('cls_acc')}% | "
            f"ADE1(Ora/Auto)={per_video[vkey]['oracle_gt'].get('ade1_mean')}/"
            f"{per_video[vkey]['auto_annotator'].get('ade1_mean')} px"
        )

    agg_oracle = _aggregate_metrics(oracle_recs, gt_cls_all, gt_man_all)
    agg_auto = _aggregate_metrics(auto_recs, gt_cls_all, gt_man_all)
    vis_cls_acc = round(float((np.array(vis_cls_all) == np.array(gt_cls_all)).mean()) * 100.0, 2) if gt_cls_all else 0.0
    vis_cls_f1 = round(compute_macro_f1(np.array(gt_cls_all), np.array(vis_cls_all), N_CLASSES) * 100.0, 2) if gt_cls_all else 0.0

    agg_ora_occ50 = _aggregate_metrics([x[0] for x in oracle_occ_recs], [x[1] for x in oracle_occ_recs], [x[2] for x in oracle_occ_recs])
    agg_aut_occ50 = _aggregate_metrics([x[0] for x in auto_occ_recs], [x[1] for x in auto_occ_recs], [x[2] for x in auto_occ_recs])

    # =========================================================================
    # Benchmark B: Full Auto-Window Self-Consistency on sdd_processed_auto.npz
    # =========================================================================
    auto_npz = RESULTS_DIR / "sdd_processed_auto.npz"
    self_consistency: dict = {}
    if auto_npz.is_file():
        da = np.load(auto_npz, allow_pickle=True)
        a_xy, a_wh, a_cls, a_man = da["test_xy"], da["test_wh"], da["test_cls"], da["test_man"]
        n_auto_win = len(a_xy)
        if n_auto_win > 0:
            for mname in ("complete", "early_40", "center_25", "center_50", "end_50"):
                obs_m = TIME_MASKS[mname]
                pc_l, pm_l, ades, fdes, top20s = [], [], [], [], []
                for idx in range(n_auto_win):
                    z, fm, info = scaler.encode_query(a_xy[idx], a_wh[idx], obs_m)
                    T_eff = max(T0_DEFAULT * float(fm.mean()), 1e-4)
                    q = query_to_boundary(z, fm)
                    res = core.execute(I, minus=q, plus=None, temperature=T_eff, mode="exact", hard=False)
                    po = np.asarray(res["plus"], dtype=np.float64)
                    pc_l.append(int(np.argmax(po[:N_CLASSES])))
                    pm_l.append(int(np.argmax(po[N_CLASSES:])))
                    if mname in ("early_40", "center_25", "center_50"):
                        miss = ~obs_m
                        mz = np.asarray(res["minus"], dtype=np.float64)
                        if mname == "early_40":
                            rc = scaler.decode_positions_to_pixels(mz, info, anchor_shift_t=OBS_LEN - 1, true_xy_anchor=a_xy[idx, OBS_LEN - 1])
                        else:
                            rc = scaler.decode_positions_to_pixels(mz, info)
                        ade, fde, _ = compute_ade_fde(rc, a_xy[idx], miss)
                        ades.append(ade)
                        fdes.append(fde)
                        if mname == "early_40":
                            w = np.asarray(res["weights"], dtype=np.float64)
                            top20 = np.argpartition(-w, 19)[:20]
                            b20 = min(
                                compute_ade_fde(
                                    scaler.decode_positions_to_pixels(Z_tr[wi], info, anchor_shift_t=OBS_LEN - 1, true_xy_anchor=a_xy[idx, OBS_LEN - 1]),
                                    a_xy[idx],
                                    miss,
                                )[0]
                                for wi in top20
                            )
                            top20s.append(b20)
                self_consistency[mname] = {
                    "n_windows": n_auto_win,
                    "cls_agree_with_visual_pct": round(float((np.array(pc_l) == a_cls).mean()) * 100.0, 2),
                    "man_acc_pct": round(float((np.array(pm_l) == a_man).mean()) * 100.0, 2),
                    "ade_px": round(float(np.mean(ades)), 2) if ades else None,
                    "fde_px": round(float(np.mean(fdes)), 2) if fdes else None,
                    "top20_ade_px": round(float(np.mean(top20s)), 2) if top20s else None,
                }

    elapsed = round(time.perf_counter() - t_all, 2)
    payload = {
        "model": "progetti/esame unified Syn2Pre (rot_bbox_bal, N=16019, Core.execute exact)",
        "total_core_ticks": int(core.ticks),
        "elapsed_sec": elapsed,
        "paired_vs_true_gt": {
            "total_gt_windows_in_span": total_gt_windows_in_span,
            "total_gt_moving_windows_in_span": total_gt_moving_in_span,
            "matched_windows": len(oracle_recs),
            "mean_obs_center_err_px": round(float(np.mean(obs_errs)), 2) if obs_errs else None,
            "median_obs_center_err_px": round(float(np.median(obs_errs)), 2) if obs_errs else None,
            "mean_obs_iou": round(float(np.mean(obs_ious)), 3) if obs_ious else None,
            "visual_annotator_only": {"cls_acc": vis_cls_acc, "cls_f1": vis_cls_f1},
            "oracle_gt_input": agg_oracle,
            "auto_annotator_input": agg_auto,
            "occ50_oracle_gt_input": agg_ora_occ50,
            "occ50_auto_annotator_input": agg_aut_occ50,
            "per_video": per_video,
        },
        "self_consistency_all_auto_windows": self_consistency,
        "qualitative_examples": qual_examples,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / "comparison_gt_vs_annotator.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Build clean Markdown comparison report
    md_lines = [
        "# Confronto `progetti/esame`: Annotazioni GT (Oracolo) vs `sdd_video_annotator` (100% Syn²Pre End-to-End)\n",
        f"- **Modello cinematico:** identico a `progetti/esame` (`N=16.019` testimoni Train, `d-=116`, `d+=11`, `T0=1.0`, `{core.ticks:,}` tick live `Core.execute(mode='exact')`).",
        f"- **Finestre GT accoppiate (strictly on observed `t=0..7`):** `{len(oracle_recs)}` su `{total_gt_moving_in_span}` finestre mobili in span (errore medio centro input: `{payload['paired_vs_true_gt']['mean_obs_center_err_px']} px`, mediano: `{payload['paired_vs_true_gt']['median_obs_center_err_px']} px`, IoU medio osservato: `{payload['paired_vs_true_gt']['mean_obs_iou']}`).\n",
        "## 1. Benchmark A — Valutazione Accoppiata contro il VERO Ground Truth (`t=8..19` e label GT)\n",
        "| Input fornito a `esame` Syn²Pre | Class Acc | Class F1 | Maneuver Acc | ADE@1 Mean (px) | FDE@1 Mean (px) | Top-20 ADE (px) | Top-20 FDE (px) | Div-20 ADE (px) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Solo visual `sdd_video_annotator` (senza `esame`) | {vis_cls_acc:.2f}% | {vis_cls_f1:.2f}% | — | — | — | — | — | — |",
        f"| **`sdd_video_annotator` → `esame` (End-to-End Auto)** | **{agg_auto.get('cls_acc', 0):.2f}%** | **{agg_auto.get('cls_f1', 0):.2f}%** | **{agg_auto.get('man_acc', 0):.2f}%** | **{agg_auto.get('ade1_mean', 0):.2f}** | **{agg_auto.get('fde1_mean', 0):.2f}** | **{agg_auto.get('top20_ade', 0):.2f}** | **{agg_auto.get('top20_fde', 0):.2f}** | **{agg_auto.get('div20_ade', 0):.2f}** |",
        f"| Human GT → `esame` (Oracolo) | {agg_oracle.get('cls_acc', 0):.2f}% | {agg_oracle.get('cls_f1', 0):.2f}% | {agg_oracle.get('man_acc', 0):.2f}% | {agg_oracle.get('ade1_mean', 0):.2f} | {agg_oracle.get('fde1_mean', 0):.2f} | {agg_oracle.get('top20_ade', 0):.2f} | {agg_oracle.get('top20_fde', 0):.2f} | {agg_oracle.get('div20_ade', 0):.2f} |",
        f"| **Delta (`Auto − Oracolo`)** | {agg_auto.get('cls_acc', 0) - agg_oracle.get('cls_acc', 0):+.2f} pp | {agg_auto.get('cls_f1', 0) - agg_oracle.get('cls_f1', 0):+.2f} pp | {agg_auto.get('man_acc', 0) - agg_oracle.get('man_acc', 0):+.2f} pp | {agg_auto.get('ade1_mean', 0) - agg_oracle.get('ade1_mean', 0):+.2f} px | {agg_auto.get('fde1_mean', 0) - agg_oracle.get('fde1_mean', 0):+.2f} px | {agg_auto.get('top20_ade', 0) - agg_oracle.get('top20_ade', 0):+.2f} px | {agg_auto.get('top20_fde', 0) - agg_oracle.get('top20_fde', 0):+.2f} px | {agg_auto.get('div20_ade', 0) - agg_oracle.get('div20_ade', 0):+.2f} px |\n",
        "### Robustezza a Occlusione Simulata 50% della storia (`t=2..5` mascherati come `None`)\n",
        "| Input (`Occ50`) | N | Class Acc | Maneuver Acc | ADE@1 Mean (px) | Top-20 ADE (px) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `sdd_video_annotator` (Occ50) → `esame` | {agg_aut_occ50.get('n', 0)} | {agg_aut_occ50.get('cls_acc', 0):.2f}% | {agg_aut_occ50.get('man_acc', 0):.2f}% | {agg_aut_occ50.get('ade1_mean', 0):.2f} | {agg_aut_occ50.get('top20_ade', 0):.2f} |",
        f"| Human GT (Occ50) → `esame` | {agg_ora_occ50.get('n', 0)} | {agg_ora_occ50.get('cls_acc', 0):.2f}% | {agg_ora_occ50.get('man_acc', 0):.2f}% | {agg_ora_occ50.get('ade1_mean', 0):.2f} | {agg_ora_occ50.get('top20_ade', 0):.2f} |\n",
        "## 2. Breakdown per Video di Test TrajNet\n",
        "| Video | Matched | Obs Err (px) | Cls Visual | Cls Auto→`esame` | Cls GT→`esame` | ADE@1 Auto | ADE@1 GT | Top-20 Auto | Top-20 GT |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vk, vd in per_video.items():
        if vd["matched_windows"] == 0:
            continue
        oa, aa = vd["oracle_gt"], vd["auto_annotator"]
        md_lines.append(
            f"| `{vk}` | {vd['matched_windows']} | {vd['mean_obs_center_err_px']:.1f} | "
            f"{vd['visual_annotator_cls_acc']:.1f}% | **{aa['cls_acc']:.1f}%** | {oa['cls_acc']:.1f}% | "
            f"**{aa['ade1_mean']:.1f}** | {oa['ade1_mean']:.1f} | **{aa['top20_ade']:.1f}** | {oa['top20_ade']:.1f} |"
        )

    if self_consistency:
        md_lines.extend(
            [
                "\n## 3. Benchmark B — Self-Consistency su tutte le finestre 20-step di `sdd_processed_auto.npz`\n",
                "| Maschera | Finestre Auto | Accordo Classe (Kin vs Vis) | Maneuver Acc | ADE (px) | FDE (px) | Top-20 ADE (px) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mname, mv in self_consistency.items():
            ade_s = f"{mv['ade_px']:.2f}" if mv["ade_px"] is not None else "—"
            fde_s = f"{mv['fde_px']:.2f}" if mv["fde_px"] is not None else "—"
            t20_s = f"{mv['top20_ade_px']:.2f}" if mv["top20_ade_px"] is not None else "—"
            md_lines.append(
                f"| `{mname}` | {mv['n_windows']} | {mv['cls_agree_with_visual_pct']:.1f}% | "
                f"{mv['man_acc_pct']:.1f}% | {ade_s} | {fde_s} | {t20_s} |"
            )

    out_md = RESULTS_DIR / "comparison_gt_vs_annotator.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    _plot_comparison_figure(payload, FIGURES_DIR / "fig_gt_vs_annotator_comparison.png")
    print(f"[Compare] Saved report -> {out_md}")
    print(f"[Compare] Saved figure -> {FIGURES_DIR / 'fig_gt_vs_annotator_comparison.png'}")
    return payload


def _plot_comparison_figure(payload: dict, out_path: Path) -> None:
    p = payload["paired_vs_true_gt"]
    ora = p["oracle_gt_input"]
    aut = p["auto_annotator_input"]
    vis = p["visual_annotator_only"]
    if not ora.get("n"):
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.ravel():
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")

    # Panel A: Class & Maneuver Accuracy (including visual rescue!)
    ax = axes[0, 0]
    cats = ["Class Acc\n(Visual only)", "Class Acc\n(Auto -> esame)", "Class Acc\n(Oracle GT)", "Maneuver Acc\n(Auto -> esame)", "Maneuver Acc\n(Oracle GT)"]
    vals = [vis["cls_acc"], aut["cls_acc"], ora["cls_acc"], aut["man_acc"], ora["man_acc"]]
    cols = ["#f59e0b", "#38bdf8", "#22c55e", "#60a5fa", "#4ade80"]
    bars = ax.bar(range(len(cats)), vals, color=cols, width=0.62, edgecolor="#0f172a")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy vs True GT (%)")
    ax.set_title("A. Class & Maneuver Recognition (Kinematic Rescue)", fontweight="bold")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=9, fontweight="bold")

    # Panel B: Forecasting Error (ADE1, FDE1, Top-20 ADE, Div-20 ADE)
    ax = axes[0, 1]
    metrics = ["ADE@1\n(Mean)", "FDE@1\n(Mean)", "Top-20\nADE", "Top-20\nFDE", "Div-20\nADE"]
    v_ora = [ora["ade1_mean"], ora["fde1_mean"], ora["top20_ade"], ora["top20_fde"], ora["div20_ade"]]
    v_aut = [aut["ade1_mean"], aut["fde1_mean"], aut["top20_ade"], aut["top20_fde"], aut["div20_ade"]]
    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax.bar(x - w / 2, v_ora, w, label="Oracle GT -> esame", color="#22c55e")
    b2 = ax.bar(x + w / 2, v_aut, w, label="Auto Annotator -> esame", color="#38bdf8")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.5)
    ax.set_ylabel("Error vs True GT Future (px)")
    ax.set_title("B. 4.8s Forecasting Error (Oracle GT vs Auto Input)", fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f1f5f9", fontsize=8.5)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", color="#f8fafc", fontsize=8)

    # Panel C: Per-video ADE1 comparison
    ax = axes[1, 0]
    pv = [(k, v) for k, v in p["per_video"].items() if v["matched_windows"] > 0]
    if pv:
        vnames = [f"{k}\n(n={v['matched_windows']})" for k, v in pv]
        vo = [v["oracle_gt"]["ade1_mean"] for _, v in pv]
        va = [v["auto_annotator"]["ade1_mean"] for _, v in pv]
        xp = np.arange(len(vnames))
        ax.bar(xp - w / 2, vo, w, label="Oracle GT ADE@1", color="#22c55e")
        ax.bar(xp + w / 2, va, w, label="Auto Annotator ADE@1", color="#38bdf8")
        ax.set_xticks(xp)
        ax.set_xticklabels(vnames, fontsize=8.5)
        ax.set_ylabel("ADE@1 vs True GT (px)")
        ax.set_title("C. Per-Video Forecasting ADE@1 Breakdown", fontweight="bold")
        ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f1f5f9", fontsize=8.5)

    # Panel D: Qualitative trajectory overlay (1 clean example per video, well-spaced)
    ax = axes[1, 1]
    raw_ex = payload.get("qualitative_examples", [])
    # Pick 1 best-behaved moving example per distinct video
    picked: list[dict] = []
    seen_v: set[str] = set()
    for ex in raw_ex:
        if ex["video"] not in seen_v:
            picked.append(ex)
            seen_v.add(ex["video"])
        if len(picked) >= 4:
            break
    colors_ex = ["#38bdf8", "#f472b6", "#fbbf24", "#a78bfa"]
    for idx, ex in enumerate(picked):
        go = np.array(ex["gt_obs_xy"])
        gf = np.array(ex["gt_fut_xy"])
        ao = np.array(ex["auto_obs_xy"])
        of = np.array(ex["ora_fut_xy"])
        af = np.array(ex["aut_fut_xy"])
        origin = go[0]
        off_x = idx * 240.0
        c = colors_ex[idx % len(colors_ex)]
        ax.plot(go[:, 0] - origin[0] + off_x, -(go[:, 1] - origin[1]), "-o", color="#94a3b8", lw=1.6, ms=3, label="GT obs" if idx == 0 else None)
        ax.plot(gf[:, 0] - origin[0] + off_x, -(gf[:, 1] - origin[1]), "--", color="#22c55e", lw=2.0, label="True GT future" if idx == 0 else None)
        ax.plot(ao[:, 0] - origin[0] + off_x, -(ao[:, 1] - origin[1]), "s", color="#f59e0b", ms=3.5, label="Auto obs" if idx == 0 else None)
        ax.plot(of[:, 0] - origin[0] + off_x, -(of[:, 1] - origin[1]), ":", color="#86efac", lw=1.6, label="Oracle forecast" if idx == 0 else None)
        ax.plot(af[:, 0] - origin[0] + off_x, -(af[:, 1] - origin[1]), "-", color=c, lw=2.2, label="Auto forecast" if idx == 0 else None)
        y_top = float(max(np.max(-(gf[:, 1] - origin[1])), np.max(-(af[:, 1] - origin[1])), 20.0)) + 18.0
        ax.text(
            off_x,
            y_top,
            f"{ex['video'].split('/')[0]}\nGT:{ex['gt_cls'][:3]} Auto:{ex['aut_cls'][:3]}\nADE {ex['ora_ade']:.0f}->{ex['aut_ade']:.0f}px",
            color="#f8fafc",
            fontsize=7.5,
            ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec=c, alpha=0.85),
        )
    ax.margins(x=0.14, y=0.22)
    ax.set_title("D. Qualitative Trajectories (1 per Scene: Oracle vs Auto)", fontweight="bold")
    ax.set_xlabel("Relative X + Track Offset (px)")
    ax.set_ylabel("Relative -Y (px)")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f1f5f9", fontsize=7.5, loc="lower right")

    fig.suptitle(
        f"progetti/esame: Human GT Oracle vs sdd_video_annotator (100% Pure Syn²Pre End-to-End, N_matched={ora['n']})",
        color="#f8fafc", fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    run_comparison()
