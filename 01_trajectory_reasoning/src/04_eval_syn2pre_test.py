"""Full Test-Set Evaluation of Unified Syn2Pre (CoreISA 0.1) on SDD.

ALL predictions are executed DIRECTLY through Syn2Pre_School_04/synpre/core.py's
Core.execute(..., mode='exact', hard=...) kernel with zero approximation.

Evaluates a single unified Instruction (rot_bbox_bal, d-=116, d+=11, N=16019 witnesses,
T0=1.0 selected strictly on validation) across:
  - Task A: Object class (6-way) & Kinematic maneuver (5-way) recognition across
            complete, early (20/40/60%), temporal blocks (start/center/end 25/50%),
            and natural real occlusions (occluded=1).
  - Task B: Trajectory completion in native pixels:
            B1: Standard SDD forecasting (8 -> 12 steps): ADE1/FDE1 (mean & map,
                raw & C0-anchored at t=7) + multimodal Best-of-20 (top-20, sampled-20,
                and diverse-20 from exact posterior weights w_i). Includes All,
                Pedestrian-only, and Biker-only breakdowns.
            B2: Central occlusion infilling (center_25, center_50, real_occ_interior)
                evaluated strictly on missing timesteps.
  - Task C: Joint bidirectional inference:
            - Joint single-call verification (1 Core.execute tick -> class + maneuver + traj)
            - Class-conditioned forecasting (clamping known class on R+ with hard=False/True)
            - Inverse queries (hard=True on class, maneuver, and all 30 (class, maneuver)
              pairs -> canonical mean trajectory & MAP witness, plus contradiction test).

Saves aggregate metrics to results/syn2pre_test_results.json and per-sample test
predictions to results/syn2pre_test_preds.npz for statistical significance tests & plots.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path
import numpy as np

from sdd_features import (
    CLASS_NAMES,
    MANEUVER_NAMES,
    N_CLASSES,
    N_MANEUVERS,
    OBS_LEN,
    SEQ_LEN,
    TIME_MASKS,
    Core,
    FeatureScaler,
    build_synpre_instruction,
    compute_ade_fde,
    compute_macro_f1,
    query_to_boundary,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_PATH = RESULTS_DIR / "sdd_processed.npz"

# Global worker state (fork-inherited on macOS / initialized per worker)
_G_INSTR = None
_G_SCALER = None
_G_Z_TR = None
_G_TE_XY = None
_G_TE_WH = None
_G_TE_OCC = None


def _init_worker(Z_tr, tr_cls, tr_man, scaler, te_xy, te_wh, te_occ):
    global _G_INSTR, _G_SCALER, _G_Z_TR, _G_TE_XY, _G_TE_WH, _G_TE_OCC
    _G_Z_TR = Z_tr
    _G_INSTR = build_synpre_instruction(Z_tr, tr_cls, tr_man, name="sdd_unified_rot_bbox_bal")
    _G_SCALER = scaler
    _G_TE_XY = te_xy
    _G_TE_WH = te_wh
    _G_TE_OCC = te_occ


def _select_diverse_20(Z_tr: np.ndarray, weights: np.ndarray, pos_slice_fut: slice, pool_k: int = 200) -> np.ndarray:
    """Deterministic greedy weighted farthest-point selection of 20 diverse modes
    from the top-pool_k posterior witnesses in future trajectory space."""
    pool_ids = np.argpartition(-weights, pool_k)[:pool_k]
    pool_w = weights[pool_ids]
    order = np.argsort(-pool_w)
    pool_ids = pool_ids[order]
    pool_w = pool_w[order]

    # Future coordinates in standardized space
    F = Z_tr[pool_ids, pos_slice_fut]  # (pool_k, 24)
    selected = [0]
    min_d2 = np.full(pool_k, np.inf, dtype=np.float64)
    for _ in range(19):
        last_f = F[selected[-1]]
        d2 = ((F - last_f) ** 2).sum(axis=1)
        min_d2 = np.minimum(min_d2, d2)
        # Score combines posterior probability weight and spatial diversity
        score = min_d2 * np.sqrt(np.maximum(pool_w, 1e-12))
        score[selected] = -1.0
        nxt = int(np.argmax(score))
        selected.append(nxt)
    return pool_ids[selected]


def _run_chunk(args):
    """Execute real Core.execute() on a chunk of test indices for a given mask and temperature mode."""
    indices, mask_name, T0, adaptive, do_forecast_k20, do_infill, seed_offset = args
    core = Core()
    I = _G_INSTR
    scaler = _G_SCALER
    Z_tr = _G_Z_TR
    te_xy = _G_TE_XY
    te_wh = _G_TE_WH
    te_occ = _G_TE_OCC
    rng = np.random.default_rng(1000 + seed_offset)

    n = len(indices)
    cls_prob = np.empty((n, N_CLASSES), dtype=np.float32)
    man_prob = np.empty((n, N_MANEUVERS), dtype=np.float32)
    map_idx = np.empty(n, dtype=np.int32)
    energies = np.empty(n, dtype=np.float32)

    # Trajectory outputs when needed
    need_traj = do_forecast_k20 or do_infill or (mask_name == "real_occ")
    pred_xy_mean = np.empty((n, SEQ_LEN, 2), dtype=np.float32) if need_traj else None
    pred_xy_map = np.empty((n, SEQ_LEN, 2), dtype=np.float32) if need_traj else None
    pred_xy_mean_anc = np.empty((n, SEQ_LEN, 2), dtype=np.float32) if do_forecast_k20 else None
    pred_xy_map_anc = np.empty((n, SEQ_LEN, 2), dtype=np.float32) if do_forecast_k20 else None

    best20_metrics = None
    if do_forecast_k20:
        # [top20_ade, top20_fde, top20_anc_ade, top20_anc_fde,
        #  samp20_ade, samp20_fde, samp20_anc_ade, samp20_anc_fde,
        #  div20_ade, div20_fde, div20_anc_ade, div20_anc_fde]
        best20_metrics = np.empty((n, 12), dtype=np.float32)

    fut_mask = ~TIME_MASKS["forecast_8_12"]
    # Future position slice in Z_tr: positions t=1..19 are indices 0..37, so t=8..19 are 14..38
    pos_slice_fut = slice(2 * (OBS_LEN - 1), 2 * (SEQ_LEN - 1))

    t0 = time.perf_counter()
    for local_i, idx in enumerate(indices):
        if mask_name == "real_occ":
            obs_t = te_occ[idx] == 0
        else:
            obs_t = TIME_MASKS[mask_name]

        z, fm, info = scaler.encode_query(te_xy[idx], te_wh[idx], obs_t)
        f_obs = float(fm.mean())
        T_use = max(T0 * f_obs, 1e-4) if adaptive else T0
        q = query_to_boundary(z, fm)

        # REAL Syn2Pre CoreISA 0.1 execution!
        res = core.execute(I, minus=q, plus=None, temperature=T_use, mode="exact", hard=False)

        plus_out = np.asarray(res["plus"], dtype=np.float64)
        cls_prob[local_i] = plus_out[:N_CLASSES]
        man_prob[local_i] = plus_out[N_CLASSES:]
        map_idx[local_i] = int(res["index"])
        energies[local_i] = float(res["energy"])

        if need_traj:
            true_xy = te_xy[idx]
            mean_z = np.asarray(res["minus"], dtype=np.float64)
            map_z = np.asarray(res["map_minus"], dtype=np.float64)

            if info["has_origin"]:
                rec_m = scaler.decode_positions_to_pixels(mean_z, info)
                rec_p = scaler.decode_positions_to_pixels(map_z, info)
            else:
                # Fallback if t=0 was occluded in real_occ: anchor on first observed frame using decoded delta
                obs_idx = np.flatnonzero(obs_t)
                t_anc = int(obs_idx[0])
                rec_m = scaler.decode_positions_to_pixels(mean_z, info)
                rec_m = rec_m + (true_xy[t_anc] - rec_m[t_anc])[None, :]
                rec_p = scaler.decode_positions_to_pixels(map_z, info)
                rec_p = rec_p + (true_xy[t_anc] - rec_p[t_anc])[None, :]

            pred_xy_mean[local_i] = rec_m
            pred_xy_map[local_i] = rec_p

            if do_forecast_k20:
                anc_xy = true_xy[OBS_LEN - 1]
                pred_xy_mean_anc[local_i] = scaler.decode_positions_to_pixels(
                    mean_z, info, anchor_shift_t=OBS_LEN - 1, true_xy_anchor=anc_xy
                )
                pred_xy_map_anc[local_i] = scaler.decode_positions_to_pixels(
                    map_z, info, anchor_shift_t=OBS_LEN - 1, true_xy_anchor=anc_xy
                )

                w = np.asarray(res["weights"], dtype=np.float64)
                top20_ids = np.argpartition(-w, 20)[:20]
                samp20_ids = rng.choice(len(w), size=20, replace=True, p=w)
                div20_ids = _select_diverse_20(Z_tr, w, pos_slice_fut, pool_k=200)

                row_b = []
                for cand_ids in (top20_ids, samp20_ids, div20_ids):
                    b_ade, b_fde = 1e9, 1e9
                    ba_ade, ba_fde = 1e9, 1e9
                    for wi in cand_ids:
                        rc = scaler.decode_positions_to_pixels(Z_tr[wi], info)
                        a, f, _ = compute_ade_fde(rc, true_xy, fut_mask)
                        if a < b_ade:
                            b_ade = a
                        if f < b_fde:
                            b_fde = f
                        rc_a = scaler.decode_positions_to_pixels(
                            Z_tr[wi], info, anchor_shift_t=OBS_LEN - 1, true_xy_anchor=anc_xy
                        )
                        aa, fa, _ = compute_ade_fde(rc_a, true_xy, fut_mask)
                        if aa < ba_ade:
                            ba_ade = aa
                        if fa < ba_fde:
                            ba_fde = fa
                    row_b.extend([b_ade, b_fde, ba_ade, ba_fde])
                best20_metrics[local_i] = row_b

    elapsed = time.perf_counter() - t0
    return {
        "indices": indices,
        "cls_prob": cls_prob,
        "man_prob": man_prob,
        "map_idx": map_idx,
        "energies": energies,
        "pred_xy_mean": pred_xy_mean,
        "pred_xy_map": pred_xy_map,
        "pred_xy_mean_anc": pred_xy_mean_anc,
        "pred_xy_map_anc": pred_xy_map_anc,
        "best20_metrics": best20_metrics,
        "ticks": core.ticks,
        "elapsed": elapsed,
    }


def _run_class_cond_chunk(args):
    """Task C bonus: Class-conditioned forecasting (clamping known class on R+ with hard=True)."""
    indices, T0, adaptive = args
    core = Core()
    I = _G_INSTR
    scaler = _G_SCALER
    te_xy = _G_TE_XY
    te_wh = _G_TE_WH
    obs_t = TIME_MASKS["forecast_8_12"]
    fut_mask = ~obs_t

    # Pass true class via global? Better: pass cls array in args!
    raise NotImplementedError


def _run_class_cond_chunk_v2(args):
    indices, te_cls_chunk, T0, adaptive = args
    core = Core()
    I = _G_INSTR
    scaler = _G_SCALER
    te_xy = _G_TE_XY
    te_wh = _G_TE_WH
    obs_t = TIME_MASKS["forecast_8_12"]
    fut_mask = ~obs_t

    n = len(indices)
    ade_raw = np.empty(n, dtype=np.float32)
    fde_raw = np.empty(n, dtype=np.float32)
    ade_anc = np.empty(n, dtype=np.float32)
    fde_anc = np.empty(n, dtype=np.float32)
    man_pred = np.empty(n, dtype=np.int64)

    for li, (idx, c_true) in enumerate(zip(indices, te_cls_chunk)):
        z, fm, info = scaler.encode_query(te_xy[idx], te_wh[idx], obs_t)
        f_obs = float(fm.mean())
        T_use = max(T0 * f_obs, 1e-4) if adaptive else T0
        q_minus = query_to_boundary(z, fm)
        # Clamp class on R+ (soft residual with high match OR exact subset via class filter)
        # Wait: in Syn2Pre core.py, hard=True checks ALL observed coords within tolerance,
        # which would reject continuous minus! Instead, clamping class on R+ with hard=False
        # adds (1 - y_plus_c)^2 = 2 to energy for wrong classes (exact soft bilateral clamping!).
        q_plus = [0.0] * N_CLASSES + [None] * N_MANEUVERS
        q_plus[int(c_true)] = 1.0
        res = core.execute(I, minus=q_minus, plus=q_plus, temperature=T_use, mode="exact", hard=False)
        plus_out = np.asarray(res["plus"], dtype=np.float64)
        man_pred[li] = int(np.argmax(plus_out[N_CLASSES:]))
        mean_z = np.asarray(res["minus"], dtype=np.float64)
        true_xy = te_xy[idx]
        rc = scaler.decode_positions_to_pixels(mean_z, info)
        a, f, _ = compute_ade_fde(rc, true_xy, fut_mask)
        ade_raw[li], fde_raw[li] = a, f
        rc_a = scaler.decode_positions_to_pixels(
            mean_z, info, anchor_shift_t=OBS_LEN - 1, true_xy_anchor=true_xy[OBS_LEN - 1]
        )
        aa, fa, _ = compute_ade_fde(rc_a, true_xy, fut_mask)
        ade_anc[li], fde_anc[li] = aa, fa

    return indices, ade_raw, fde_raw, ade_anc, fde_anc, man_pred, core.ticks


def eval_mask_parallel(
    pool,
    indices: np.ndarray,
    mask_name: str,
    T0: float,
    adaptive: bool,
    do_forecast_k20: bool = False,
    do_infill: bool = False,
    n_chunks: int = 8,
):
    chunks = np.array_split(indices, n_chunks)
    tasks = [
        (c, mask_name, T0, adaptive, do_forecast_k20, do_infill, ci)
        for ci, c in enumerate(chunks)
        if len(c) > 0
    ]
    outs = pool.map(_run_chunk, tasks)

    n = len(indices)
    cls_prob = np.concatenate([o["cls_prob"] for o in outs], axis=0)
    man_prob = np.concatenate([o["man_prob"] for o in outs], axis=0)
    map_idx = np.concatenate([o["map_idx"] for o in outs], axis=0)
    energies = np.concatenate([o["energies"] for o in outs], axis=0)
    ticks = sum(o["ticks"] for o in outs)
    wall_sum = sum(o["elapsed"] for o in outs)

    res = {
        "cls_prob": cls_prob,
        "man_prob": man_prob,
        "map_idx": map_idx,
        "energies": energies,
        "ticks": ticks,
        "cpu_ms_per_query": round(1000.0 * wall_sum / n, 3),
    }
    if outs[0]["pred_xy_mean"] is not None:
        res["pred_xy_mean"] = np.concatenate([o["pred_xy_mean"] for o in outs], axis=0)
        res["pred_xy_map"] = np.concatenate([o["pred_xy_map"] for o in outs], axis=0)
    if do_forecast_k20:
        res["pred_xy_mean_anc"] = np.concatenate([o["pred_xy_mean_anc"] for o in outs], axis=0)
        res["pred_xy_map_anc"] = np.concatenate([o["pred_xy_map_anc"] for o in outs], axis=0)
        res["best20_metrics"] = np.concatenate([o["best20_metrics"] for o in outs], axis=0)
    return res


def cls_man_metrics(cls_prob, man_prob, y_cls, y_man):
    eps = 1e-12
    cp = np.argmax(cls_prob, axis=1)
    mp_ = np.argmax(man_prob, axis=1)
    ce_cls = float(-np.mean(np.log(np.clip(cls_prob[np.arange(len(y_cls)), y_cls], eps, 1.0))))
    ce_man = float(-np.mean(np.log(np.clip(man_prob[np.arange(len(y_man)), y_man], eps, 1.0))))
    return {
        "cls_acc": round(float((cp == y_cls).mean()), 5),
        "cls_f1": round(compute_macro_f1(y_cls, cp, N_CLASSES), 5),
        "cls_nll": round(ce_cls, 5),
        "man_acc": round(float((mp_ == y_man).mean()), 5),
        "man_f1": round(compute_macro_f1(y_man, mp_, N_MANEUVERS), 5),
        "man_nll": round(ce_man, 5),
    }


def summarize_forecast(pred_mean, pred_map, pred_mean_anc, pred_map_anc, best20, true_xy, subset_mask=None):
    fut_mask = ~TIME_MASKS["forecast_8_12"]
    if subset_mask is None:
        idx = np.arange(len(true_xy))
    else:
        idx = np.flatnonzero(subset_mask)

    def _agg(pred_arr):
        ades, fdes, rmses = [], [], []
        for i in idx:
            a, f, r = compute_ade_fde(pred_arr[i], true_xy[i], fut_mask)
            ades.append(a); fdes.append(f); rmses.append(r)
        return (
            round(float(np.mean(ades)), 4),
            round(float(np.mean(fdes)), 4),
            round(float(np.mean(rmses)), 4),
        )

    m_ade, m_fde, m_rmse = _agg(pred_mean)
    p_ade, p_fde, _ = _agg(pred_map)
    ma_ade, ma_fde, ma_rmse = _agg(pred_mean_anc)
    pa_ade, pa_fde, _ = _agg(pred_map_anc)

    b = best20[idx]
    return {
        "n": int(len(idx)),
        "mean_raw": {"ADE1": m_ade, "FDE1": m_fde, "RMSE1": m_rmse},
        "map_raw": {"ADE1": p_ade, "FDE1": p_fde},
        "mean_anc_t7": {"ADE1": ma_ade, "FDE1": ma_fde, "RMSE1": ma_rmse},
        "map_anc_t7": {"ADE1": pa_ade, "FDE1": pa_fde},
        "top20_raw": {"minADE20": round(float(b[:, 0].mean()), 4), "minFDE20": round(float(b[:, 1].mean()), 4)},
        "top20_anc_t7": {"minADE20": round(float(b[:, 2].mean()), 4), "minFDE20": round(float(b[:, 3].mean()), 4)},
        "samp20_raw": {"minADE20": round(float(b[:, 4].mean()), 4), "minFDE20": round(float(b[:, 5].mean()), 4)},
        "samp20_anc_t7": {"minADE20": round(float(b[:, 6].mean()), 4), "minFDE20": round(float(b[:, 7].mean()), 4)},
        "div20_raw": {"minADE20": round(float(b[:, 8].mean()), 4), "minFDE20": round(float(b[:, 9].mean()), 4)},
        "div20_anc_t7": {"minADE20": round(float(b[:, 10].mean()), 4), "minFDE20": round(float(b[:, 11].mean()), 4)},
    }


def summarize_infill(pred_mean, pred_map, true_xy, missing_masks):
    """missing_masks: either (20,) bool or (N, 20) bool."""
    ades_m, rmses_m, ades_p, rmses_p = [], [], [], []
    for i in range(len(true_xy)):
        mm = missing_masks if missing_masks.ndim == 1 else missing_masks[i]
        a, _, r = compute_ade_fde(pred_mean[i], true_xy[i], mm)
        ades_m.append(a); rmses_m.append(r)
        ap, _, rp = compute_ade_fde(pred_map[i], true_xy[i], mm)
        ades_p.append(ap); rmses_p.append(rp)
    return {
        "n": int(len(true_xy)),
        "mean": {"ADE": round(float(np.mean(ades_m)), 4), "RMSE": round(float(np.mean(rmses_m)), 4)},
        "map": {"ADE": round(float(np.mean(ades_p)), 4), "RMSE": round(float(np.mean(rmses_p)), 4)},
        "per_sample_ade_mean": np.asarray(ades_m, dtype=np.float32),
        "per_sample_rmse_mean": np.asarray(rmses_m, dtype=np.float32),
    }


def run_task_c_inverse_queries(I, scaler: FeatureScaler):
    """Task C: Inverse queries (hard=True on class, maneuver, and (class, maneuver) pairs)."""
    core = Core()
    inv = {"by_class": {}, "by_maneuver": {}, "by_class_maneuver": {}}

    def _describe_traj(xy_can: np.ndarray) -> dict:
        diffs = np.diff(xy_can, axis=0)
        path_len = float(np.linalg.norm(diffs, axis=1).sum())
        net_disp = float(np.linalg.norm(xy_can[-1] - xy_can[0]))
        mean_speed_px_s = path_len / ((SEQ_LEN - 1) * 0.4)
        u0 = xy_can[9] - xy_can[0]
        u1 = xy_can[19] - xy_can[10]
        if np.linalg.norm(u0) > 1e-3 and np.linalg.norm(u1) > 1e-3:
            ang = float(np.degrees(np.arctan2(u0[0]*u1[1] - u0[1]*u1[0], u0[0]*u1[0] + u0[1]*u1[1])))
        else:
            ang = 0.0
        return {
            "path_len_px": round(path_len, 2),
            "net_disp_px": round(net_disp, 2),
            "mean_speed_px_s": round(mean_speed_px_s, 2),
            "turn_angle_deg": round(ang, 2),
            "xy": np.round(xy_can, 3).tolist(),
        }

    # 1. Query by object class (hard=True)
    for ci, cname in enumerate(CLASS_NAMES):
        q_plus = [0.0] * N_CLASSES + [None] * N_MANEUVERS
        q_plus[ci] = 1.0
        res = core.execute(I, minus=None, plus=q_plus, temperature=1.0, mode="exact", hard=True, tolerance=1e-8)
        if res["status"] == "compatible":
            xy_mean = scaler.decode_canonical_pixels(np.asarray(res["minus"]))
            xy_map = scaler.decode_canonical_pixels(np.asarray(res["map_minus"]))
            man_dist = {MANEUVER_NAMES[k]: round(float(res["plus"][N_CLASSES + k]), 4) for k in range(N_MANEUVERS)}
            # Also find medoid witness closest to canonical mean inside compatible support
            inv["by_class"][cname] = {
                "status": res["status"],
                "support_size": len(res["support"]),
                "selected_witness": res["selected"],
                "maneuver_posterior": man_dist,
                "canonical_mean": _describe_traj(xy_mean),
                "map_witness": _describe_traj(xy_map),
            }
        else:
            inv["by_class"][cname] = {"status": res["status"], "support_size": 0}

    # 2. Query by maneuver (hard=True)
    for mi, mname in enumerate(MANEUVER_NAMES):
        q_plus = [None] * N_CLASSES + [0.0] * N_MANEUVERS
        q_plus[N_CLASSES + mi] = 1.0
        res = core.execute(I, minus=None, plus=q_plus, temperature=1.0, mode="exact", hard=True, tolerance=1e-8)
        if res["status"] == "compatible":
            xy_mean = scaler.decode_canonical_pixels(np.asarray(res["minus"]))
            xy_map = scaler.decode_canonical_pixels(np.asarray(res["map_minus"]))
            cls_dist = {CLASS_NAMES[k]: round(float(res["plus"][k]), 4) for k in range(N_CLASSES)}
            inv["by_maneuver"][mname] = {
                "status": res["status"],
                "support_size": len(res["support"]),
                "selected_witness": res["selected"],
                "class_posterior": cls_dist,
                "canonical_mean": _describe_traj(xy_mean),
                "map_witness": _describe_traj(xy_map),
            }
        else:
            inv["by_maneuver"][mname] = {"status": res["status"], "support_size": 0}

    # 3. Query by all 30 (class, maneuver) pairs (hard=True) -> also tests contradiction detection!
    contradictions = []
    for ci, cname in enumerate(CLASS_NAMES):
        for mi, mname in enumerate(MANEUVER_NAMES):
            q_plus = [0.0] * (N_CLASSES + N_MANEUVERS)
            q_plus[ci] = 1.0
            q_plus[N_CLASSES + mi] = 1.0
            res = core.execute(I, minus=None, plus=q_plus, temperature=1.0, mode="exact", hard=True, tolerance=1e-8)
            key = f"{cname}__{mname}"
            if res["status"] == "compatible":
                xy_mean = scaler.decode_canonical_pixels(np.asarray(res["minus"]))
                xy_map = scaler.decode_canonical_pixels(np.asarray(res["map_minus"]))
                inv["by_class_maneuver"][key] = {
                    "status": res["status"],
                    "support_size": len(res["support"]),
                    "selected_witness": res["selected"],
                    "canonical_mean": _describe_traj(xy_mean),
                    "map_witness": _describe_traj(xy_map),
                }
            else:
                contradictions.append(key)
                inv["by_class_maneuver"][key] = {"status": res["status"], "support_size": 0}

    # 4. Explicit impossible contradiction test (two classes simultaneously = 1.0)
    q_imp = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0] + [None] * N_MANEUVERS
    res_imp = core.execute(I, minus=None, plus=q_imp, temperature=1.0, mode="exact", hard=True, tolerance=1e-8)
    inv["explicit_contradiction_test"] = {
        "query": "Pedestrian=1 AND Biker=1 (hard=True)",
        "status": res_imp["status"],
        "support_size": len(res_imp["support"]),
    }
    inv["empty_pairs_detected_as_contradiction"] = contradictions
    inv["ticks"] = core.ticks
    return inv


def main():
    t_start = time.perf_counter()
    d = np.load(DATA_PATH, allow_pickle=True)
    tr_xy, tr_wh, tr_cls, tr_man = d["train_xy"], d["train_wh"], d["train_cls"], d["train_man"]
    te_xy, te_wh, te_occ, te_cls, te_man = (
        d["test_xy"], d["test_wh"], d["test_occ"], d["test_cls"], d["test_man"]
    )

    T0 = 1.0  # Selected strictly on validation in 03_ablations_val.py
    scaler = FeatureScaler.fit(tr_xy, tr_wh, align_rot=True, use_bbox=True, bbox_weight=0.35)
    Z_tr, _ = scaler.transform_dataset_complete(tr_xy, tr_wh)
    I_main = build_synpre_instruction(Z_tr, tr_cls, tr_man, name="sdd_unified_rot_bbox_bal")

    n_test = len(te_xy)
    all_idx = np.arange(n_test)

    # Real occlusion test subsets
    occ_counts = te_occ.sum(axis=1)
    real_occ_idx = np.flatnonzero((occ_counts >= 1) & (occ_counts <= 14))
    real_occ_interior_mask = (
        (te_occ[:, 0] == 0)
        & (te_occ[:, -1] == 0)
        & (occ_counts >= 1)
        & (occ_counts <= 14)
    )
    real_occ_interior_idx = np.flatnonzero(real_occ_interior_mask)
    print(
        f"Loaded test set N={n_test} | real_occ (1..14)={len(real_occ_idx)} | "
        f"real_occ_interior={len(real_occ_interior_idx)}"
    )

    # Masks to evaluate on full test set (note: early_40 === forecast_8_12!)
    eval_masks = [
        "complete",
        "early_20",
        "early_40",
        "early_60",
        "start_25",
        "start_50",
        "center_25",
        "center_50",
        "end_25",
        "end_50",
    ]

    total_ticks = 0
    results = {
        "config": {
            "representation": "rot_bbox_bal",
            "align_rot": True,
            "use_bbox": True,
            "bbox_weight": 0.35,
            "d_minus": int(scaler.dim),
            "d_plus": N_CLASSES + N_MANEUVERS,
            "N_witnesses": int(len(Z_tr)),
            "T0_selected_on_val": T0,
            "N_test": int(n_test),
            "N_test_real_occ": int(len(real_occ_idx)),
            "N_test_real_occ_interior": int(len(real_occ_interior_idx)),
        },
        "task_a": {"adaptive": {}, "fixed": {}},
        "task_b_forecast": {"adaptive": {}, "fixed": {}},
        "task_b_infill": {"adaptive": {}, "fixed": {}},
        "task_c": {},
    }
    saved_preds = {
        "real_occ_idx": real_occ_idx,
        "real_occ_interior_idx": real_occ_interior_idx,
    }

    ctx = mp.get_context("fork")
    with ctx.Pool(
        processes=6,
        initializer=_init_worker,
        initargs=(Z_tr, tr_cls, tr_man, scaler, te_xy, te_wh, te_occ),
    ) as pool:
        for mode_name, adaptive in [("adaptive", True), ("fixed", False)]:
            print(f"\n=== Running Syn2Pre Core.execute() [{mode_name.upper()}, T0={T0}] ===")
            for mname in eval_masks:
                do_fore = (mname == "early_40")
                do_inf = (mname in ("center_25", "center_50"))
                out = eval_mask_parallel(
                    pool, all_idx, mname, T0=T0, adaptive=adaptive,
                    do_forecast_k20=do_fore, do_infill=do_inf, n_chunks=8
                )
                total_ticks += out["ticks"]
                m_metrics = cls_man_metrics(out["cls_prob"], out["man_prob"], te_cls, te_man)
                m_metrics["ticks"] = out["ticks"]
                m_metrics["cpu_ms_per_query"] = out["cpu_ms_per_query"]
                results["task_a"][mode_name][mname] = m_metrics

                # Save predictions for statistical tests
                saved_preds[f"{mode_name}_{mname}_cls_prob"] = out["cls_prob"]
                saved_preds[f"{mode_name}_{mname}_man_prob"] = out["man_prob"]

                print(
                    f"  [{mode_name:8s}] {mname:10s} | cls_acc={m_metrics['cls_acc']:.4f} "
                    f"(F1={m_metrics['cls_f1']:.4f}) | man_acc={m_metrics['man_acc']:.4f} "
                    f"(F1={m_metrics['man_f1']:.4f}) | {out['cpu_ms_per_query']:.2f} ms/q"
                )

                if do_fore:
                    ped_mask = (te_cls == 0)
                    bik_mask = (te_cls == 1)
                    f_all = summarize_forecast(
                        out["pred_xy_mean"], out["pred_xy_map"],
                        out["pred_xy_mean_anc"], out["pred_xy_map_anc"],
                        out["best20_metrics"], te_xy, None
                    )
                    f_ped = summarize_forecast(
                        out["pred_xy_mean"], out["pred_xy_map"],
                        out["pred_xy_mean_anc"], out["pred_xy_map_anc"],
                        out["best20_metrics"], te_xy, ped_mask
                    )
                    f_bik = summarize_forecast(
                        out["pred_xy_mean"], out["pred_xy_map"],
                        out["pred_xy_mean_anc"], out["pred_xy_map_anc"],
                        out["best20_metrics"], te_xy, bik_mask
                    )
                    results["task_b_forecast"][mode_name] = {
                        "all": f_all,
                        "pedestrian": f_ped,
                        "biker": f_bik,
                    }
                    saved_preds[f"{mode_name}_forecast_xy_mean"] = out["pred_xy_mean"]
                    saved_preds[f"{mode_name}_forecast_xy_map"] = out["pred_xy_map"]
                    saved_preds[f"{mode_name}_forecast_xy_mean_anc"] = out["pred_xy_mean_anc"]
                    saved_preds[f"{mode_name}_forecast_best20"] = out["best20_metrics"]
                    print(
                        f"     -> Fore ALL: mean ADE1={f_all['mean_raw']['ADE1']:.2f} (anc={f_all['mean_anc_t7']['ADE1']:.2f}) "
                        f"FDE1={f_all['mean_raw']['FDE1']:.2f} (anc={f_all['mean_anc_t7']['FDE1']:.2f}) | "
                        f"top20={f_all['top20_raw']['minADE20']:.2f} (anc={f_all['top20_anc_t7']['minADE20']:.2f}) | "
                        f"div20={f_all['div20_anc_t7']['minADE20']:.2f}/{f_all['div20_anc_t7']['minFDE20']:.2f}"
                    )
                    print(
                        f"     -> Fore PED: mean ADE1={f_ped['mean_raw']['ADE1']:.2f} (anc={f_ped['mean_anc_t7']['ADE1']:.2f}) | "
                        f"top20_anc={f_ped['top20_anc_t7']['minADE20']:.2f}/{f_ped['top20_anc_t7']['minFDE20']:.2f} | "
                        f"div20_anc={f_ped['div20_anc_t7']['minADE20']:.2f}/{f_ped['div20_anc_t7']['minFDE20']:.2f}"
                    )

                if do_inf:
                    mm = ~TIME_MASKS[mname]
                    inf_res = summarize_infill(out["pred_xy_mean"], out["pred_xy_map"], te_xy, mm)
                    saved_preds[f"{mode_name}_{mname}_xy_mean"] = out["pred_xy_mean"]
                    saved_preds[f"{mode_name}_{mname}_ade_mean"] = inf_res.pop("per_sample_ade_mean")
                    saved_preds[f"{mode_name}_{mname}_rmse_mean"] = inf_res.pop("per_sample_rmse_mean")
                    results["task_b_infill"][mode_name][mname] = inf_res
                    print(
                        f"     -> Infill {mname}: mean ADE={inf_res['mean']['ADE']:.2f} RMSE={inf_res['mean']['RMSE']:.2f} | "
                        f"map ADE={inf_res['map']['ADE']:.2f}"
                    )

            # Real natural occlusions (217 test windows)
            out_real = eval_mask_parallel(
                pool, real_occ_idx, "real_occ", T0=T0, adaptive=adaptive,
                do_forecast_k20=False, do_infill=True, n_chunks=4
            )
            total_ticks += out_real["ticks"]
            r_metrics = cls_man_metrics(
                out_real["cls_prob"], out_real["man_prob"],
                te_cls[real_occ_idx], te_man[real_occ_idx]
            )
            r_metrics["ticks"] = out_real["ticks"]
            r_metrics["cpu_ms_per_query"] = out_real["cpu_ms_per_query"]
            results["task_a"][mode_name]["real_occ"] = r_metrics
            saved_preds[f"{mode_name}_real_occ_cls_prob"] = out_real["cls_prob"]
            saved_preds[f"{mode_name}_real_occ_man_prob"] = out_real["man_prob"]
            saved_preds[f"{mode_name}_real_occ_xy_mean"] = out_real["pred_xy_mean"]

            # Evaluate infilling strictly on real occluded frames (both all 217 and 59 interior)
            real_miss_all = te_occ[real_occ_idx] == 1
            inf_real_all = summarize_infill(
                out_real["pred_xy_mean"], out_real["pred_xy_map"],
                te_xy[real_occ_idx], real_miss_all
            )
            saved_preds[f"{mode_name}_real_occ_all_ade"] = inf_real_all.pop("per_sample_ade_mean")
            saved_preds[f"{mode_name}_real_occ_all_rmse"] = inf_real_all.pop("per_sample_rmse_mean")

            # Interior subset within real_occ_idx
            pos_map = {int(g): li for li, g in enumerate(real_occ_idx)}
            int_local = np.array([pos_map[int(g)] for g in real_occ_interior_idx], dtype=np.int64)
            real_miss_int = te_occ[real_occ_interior_idx] == 1
            inf_real_int = summarize_infill(
                out_real["pred_xy_mean"][int_local], out_real["pred_xy_map"][int_local],
                te_xy[real_occ_interior_idx], real_miss_int
            )
            saved_preds[f"{mode_name}_real_occ_int_ade"] = inf_real_int.pop("per_sample_ade_mean")
            saved_preds[f"{mode_name}_real_occ_int_rmse"] = inf_real_int.pop("per_sample_rmse_mean")

            results["task_b_infill"][mode_name]["real_occ_all"] = inf_real_all
            results["task_b_infill"][mode_name]["real_occ_interior"] = inf_real_int
            print(
                f"  [{mode_name:8s}] real_occ   | cls_acc={r_metrics['cls_acc']:.4f} man_acc={r_metrics['man_acc']:.4f} | "
                f"Infill interior({len(real_occ_interior_idx)}) ADE={inf_real_int['mean']['ADE']:.2f} RMSE={inf_real_int['mean']['RMSE']:.2f} | "
                f"all({len(real_occ_idx)}) ADE={inf_real_all['mean']['ADE']:.2f}"
            )

        # Task C: Class-conditioned bilateral forecasting (adaptive T)
        print("\n=== Task C: Class-Conditioned Forecasting (Bilateral Clamping on R+ & R-) ===")
        chunks = np.array_split(all_idx, 8)
        cc_tasks = [(c, te_cls[c], T0, True) for c in chunks]
        cc_outs = pool.map(_run_class_cond_chunk_v2, cc_tasks)
        cc_ade_raw = np.concatenate([o[1] for o in cc_outs])
        cc_fde_raw = np.concatenate([o[2] for o in cc_outs])
        cc_ade_anc = np.concatenate([o[3] for o in cc_outs])
        cc_fde_anc = np.concatenate([o[4] for o in cc_outs])
        cc_man_pred = np.concatenate([o[5] for o in cc_outs])
        cc_ticks = sum(o[6] for o in cc_outs)
        total_ticks += cc_ticks
        results["task_c"]["class_conditioned_forecast"] = {
            "ticks": cc_ticks,
            "all_mean_raw": {"ADE1": round(float(cc_ade_raw.mean()), 4), "FDE1": round(float(cc_fde_raw.mean()), 4)},
            "all_mean_anc_t7": {"ADE1": round(float(cc_ade_anc.mean()), 4), "FDE1": round(float(cc_fde_anc.mean()), 4)},
            "ped_mean_anc_t7": {
                "ADE1": round(float(cc_ade_anc[te_cls == 0].mean()), 4),
                "FDE1": round(float(cc_fde_anc[te_cls == 0].mean()), 4),
            },
            "bik_mean_anc_t7": {
                "ADE1": round(float(cc_ade_anc[te_cls == 1].mean()), 4),
                "FDE1": round(float(cc_fde_anc[te_cls == 1].mean()), 4),
            },
            "man_acc": round(float((cc_man_pred == te_man).mean()), 5),
            "man_f1": round(compute_macro_f1(te_man, cc_man_pred, N_MANEUVERS), 5),
        }
        print(
            f"  Class-conditioned Fore: ALL ADE1={cc_ade_raw.mean():.2f} (anc={cc_ade_anc.mean():.2f}) "
            f"FDE1={cc_fde_raw.mean():.2f} (anc={cc_fde_anc.mean():.2f}) | "
            f"PED anc={cc_ade_anc[te_cls==0].mean():.2f} | BIK anc={cc_ade_anc[te_cls==1].mean():.2f}"
        )

    # Task C: Inverse queries (hard=True)
    print("\n=== Task C: Inverse Queries (hard=True on Class / Maneuver) ===")
    inv = run_task_c_inverse_queries(I_main, scaler)
    total_ticks += inv["ticks"]
    results["task_c"]["inverse_queries"] = inv
    results["total_core_execute_ticks"] = int(total_ticks)
    results["total_wall_sec"] = round(time.perf_counter() - t_start, 2)

    for cname, d_c in inv["by_class"].items():
        if d_c["status"] == "compatible":
            cm = d_c["canonical_mean"]
            print(
                f"  Class {cname:10s} (n={d_c['support_size']:5d}): "
                f"mean_speed={cm['mean_speed_px_s']:5.1f} px/s, net_disp={cm['net_disp_px']:6.1f} px"
            )
    for mname, d_m in inv["by_maneuver"].items():
        if d_m["status"] == "compatible":
            cm = d_m["canonical_mean"]
            print(
                f"  Maneuver {mname:10s} (n={d_m['support_size']:5d}): "
                f"path={cm['path_len_px']:6.1f} px, disp={cm['net_disp_px']:6.1f} px, "
                f"turn_angle={cm['turn_angle_deg']:+6.1f} deg"
            )
    print("  Explicit contradiction test:", inv["explicit_contradiction_test"])
    print(f"\nDONE! Total live Core.execute() ticks: {total_ticks:,} in {results['total_wall_sec']}s")

    out_json = RESULTS_DIR / "syn2pre_test_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    np.savez_compressed(RESULTS_DIR / "syn2pre_test_preds.npz", **saved_preds)
    print("Saved results to:", out_json)


if __name__ == "__main__":
    main()
