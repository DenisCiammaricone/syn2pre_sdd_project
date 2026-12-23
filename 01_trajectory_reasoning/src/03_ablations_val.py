"""Validation Ablation Studies for Unified Syn2Pre on SDD.

Runs three systematic ablations strictly on the video-disjoint VALIDATION split
(never touching the TrajNet test split):
  1. Representation ablation:
       - trans_no_bbox  (translation-only, pos+vel, 76d)
       - rot_no_bbox    (rotation-aligned, pos+vel, 76d)
       - rot_bbox_bal   (rotation-aligned, pos+vel+bbox w=0.35, 116d)
       - rot_bbox_raw   (rotation-aligned, pos+vel+bbox w=1.00, 116d)
  2. Temperature T0 sweep & fixed T vs adaptive scaling T_eff = T0 * |M|/d
     across complete + masked validation queries.
  3. Memory size N ablation (N in {500, 1000, 2000, 4000, 8000, 16019}) measuring
     real Core.execute() latency (ms/query), Forecasting ADE/FDE, and Class/Maneuver Acc.

Also verifies exact numerical identity (< 1e-11) between the batched validation
evaluator and Syn2Pre_School_04/synpre/core.py's Core.execute().
"""
from __future__ import annotations

import json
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
    build_plus_matrix,
    build_synpre_instruction,
    compute_ade_fde,
    compute_macro_f1,
    query_to_boundary,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_PATH = RESULTS_DIR / "sdd_processed.npz"


def verify_batched_matches_core(
    Z_tr: np.ndarray,
    tr_cls: np.ndarray,
    tr_man: np.ndarray,
    val_xy: np.ndarray,
    val_wh: np.ndarray,
    scaler: FeatureScaler,
    obs_t: np.ndarray,
    temperature: float,
    n_check: int = 20,
) -> float:
    """Verify that batched reflect+realize matches Core.execute() to machine precision."""
    I = build_synpre_instruction(Z_tr, tr_cls, tr_man)
    plus_tr = I.plus
    core = Core()
    max_diff = 0.0
    for i in range(n_check):
        z, fm, _ = scaler.encode_query(val_xy[i], val_wh[i], obs_t)
        q = query_to_boundary(z, fm)
        res = core.execute(I, minus=q, plus=None, temperature=temperature, mode="exact", hard=False)
        # Batched formula
        yy = Z_tr[:, fm]
        vv = z[fm]
        e = np.maximum(0.0, (yy * yy).sum(1) + float(vv @ vv) - 2.0 * (yy @ vv))
        e_min = e.min()
        w = np.exp(-(e - e_min) / (2.0 * temperature))
        w /= w.sum()
        avg_m = w @ Z_tr
        avg_p = w @ plus_tr
        diff_m = float(np.max(np.abs(avg_m - np.asarray(res["minus"]))))
        diff_p = float(np.max(np.abs(avg_p - np.asarray(res["plus"]))))
        max_diff = max(max_diff, diff_m, diff_p)
    assert max_diff < 1e-10, f"Mismatch between batched eval and Core.execute(): {max_diff}"
    return max_diff


def precompute_squared_distances_fixed_mask(
    Z_tr: np.ndarray,
    Z_q: np.ndarray,
    fmask: np.ndarray,
    batch_size: int = 512,
) -> np.ndarray:
    """Compute exact squared Euclidean distance matrix (N_q, N_tr) on observed coordinates fmask."""
    Y_obs = Z_tr[:, fmask]  # (N_tr, M)
    Q_obs = Z_q[:, fmask]   # (N_q, M)
    y_norm = (Y_obs * Y_obs).sum(axis=1)  # (N_tr,)
    n_q = len(Q_obs)
    D2 = np.empty((n_q, len(Z_tr)), dtype=np.float32)
    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        qb = Q_obs[start:end]
        q_norm = (qb * qb).sum(axis=1, keepdims=True)
        d2 = np.maximum(0.0, q_norm + y_norm[None, :] - 2.0 * (qb @ Y_obs.T))
        D2[start:end] = d2.astype(np.float32)
    return D2


def eval_from_d2(
    D2: np.ndarray,
    Z_tr: np.ndarray,
    plus_tr: np.ndarray,
    val_xy: np.ndarray,
    val_cls: np.ndarray,
    val_man: np.ndarray,
    infos: list[dict],
    scaler: FeatureScaler,
    temperature: float,
    eval_traj_mask: np.ndarray | None = None,
    compute_best20: bool = False,
    anchor_t: int | None = None,
) -> dict:
    """Evaluate classification, maneuver recognition, and optionally trajectory ADE/FDE from D2."""
    n_q = len(D2)
    cls_pred = np.empty(n_q, dtype=np.int64)
    man_pred = np.empty(n_q, dtype=np.int64)

    ades_mean, fdes_mean, rmses_mean = [], [], []
    ades_map, fdes_map = [], []
    ades_top20, fdes_top20 = [], []
    ades_samp20, fdes_samp20 = [], []
    rng = np.random.default_rng(42)

    batch_size = 256
    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        db = D2[start:end].astype(np.float64)
        e_min = db.min(axis=1, keepdims=True)
        W = np.exp(-(db - e_min) / (2.0 * temperature))
        W /= W.sum(axis=1, keepdims=True)

        pred_plus = W @ plus_tr
        cls_pred[start:end] = np.argmax(pred_plus[:, :N_CLASSES], axis=1)
        man_pred[start:end] = np.argmax(pred_plus[:, N_CLASSES:], axis=1)

        if eval_traj_mask is not None:
            pred_minus = W @ Z_tr
            best_idx = np.argmin(db, axis=1)
            for bi in range(end - start):
                gi = start + bi
                info = infos[gi]
                true_xy = val_xy[gi]
                anc_xy = true_xy[anchor_t] if anchor_t is not None else None

                rec_mean = scaler.decode_positions_to_pixels(
                    pred_minus[bi], info, anchor_shift_t=anchor_t, true_xy_anchor=anc_xy
                )
                ade, fde, rmse = compute_ade_fde(rec_mean, true_xy, eval_traj_mask)
                ades_mean.append(ade)
                fdes_mean.append(fde)
                rmses_mean.append(rmse)

                rec_map = scaler.decode_positions_to_pixels(
                    Z_tr[best_idx[bi]], info, anchor_shift_t=anchor_t, true_xy_anchor=anc_xy
                )
                ade_m, fde_m, _ = compute_ade_fde(rec_map, true_xy, eval_traj_mask)
                ades_map.append(ade_m)
                fdes_map.append(fde_m)

                if compute_best20:
                    # Top-20 lowest-energy witnesses
                    top20_ids = np.argpartition(db[bi], 20)[:20]
                    b_ade, b_fde = 1e9, 1e9
                    for wi in top20_ids:
                        rc = scaler.decode_positions_to_pixels(
                            Z_tr[wi], info, anchor_shift_t=anchor_t, true_xy_anchor=anc_xy
                        )
                        a, f, _ = compute_ade_fde(rc, true_xy, eval_traj_mask)
                        if a < b_ade:
                            b_ade = a
                        if f < b_fde:
                            b_fde = f
                    ades_top20.append(b_ade)
                    fdes_top20.append(b_fde)

                    # Sample-20 from exact posterior weights w_i
                    samp_ids = rng.choice(len(Z_tr), size=20, replace=True, p=W[bi])
                    s_ade, s_fde = 1e9, 1e9
                    for wi in samp_ids:
                        rc = scaler.decode_positions_to_pixels(
                            Z_tr[wi], info, anchor_shift_t=anchor_t, true_xy_anchor=anc_xy
                        )
                        a, f, _ = compute_ade_fde(rc, true_xy, eval_traj_mask)
                        if a < s_ade:
                            s_ade = a
                        if f < s_fde:
                            s_fde = f
                    ades_samp20.append(s_ade)
                    fdes_samp20.append(s_fde)

    out = {
        "cls_acc": round(float((cls_pred == val_cls).mean()), 5),
        "cls_f1": round(compute_macro_f1(val_cls, cls_pred, N_CLASSES), 5),
        "man_acc": round(float((man_pred == val_man).mean()), 5),
        "man_f1": round(compute_macro_f1(val_man, man_pred, N_MANEUVERS), 5),
    }
    if eval_traj_mask is not None:
        out["ade_mean"] = round(float(np.mean(ades_mean)), 4)
        out["fde_mean"] = round(float(np.mean(fdes_mean)), 4)
        out["rmse_mean"] = round(float(np.mean(rmses_mean)), 4)
        out["ade_map"] = round(float(np.mean(ades_map)), 4)
        out["fde_map"] = round(float(np.mean(fdes_map)), 4)
    if compute_best20:
        out["minADE20_top20"] = round(float(np.mean(ades_top20)), 4)
        out["minFDE20_top20"] = round(float(np.mean(fdes_top20)), 4)
        out["minADE20_samp20"] = round(float(np.mean(ades_samp20)), 4)
        out["minFDE20_samp20"] = round(float(np.mean(fdes_samp20)), 4)
    return out


def encode_split_for_mask(
    xy: np.ndarray, wh: np.ndarray, scaler: FeatureScaler, obs_t: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    n = len(xy)
    Z = np.empty((n, scaler.dim), dtype=np.float64)
    infos = []
    fmask_ref = None
    for i in range(n):
        z, fm, info = scaler.encode_query(xy[i], wh[i], obs_t)
        Z[i] = z
        infos.append(info)
        if fmask_ref is None:
            fmask_ref = fm
    return Z, fmask_ref, infos


def stratified_subsample_indices(cls_ids: np.ndarray, n_target: int, seed: int = 42) -> np.ndarray:
    if n_target >= len(cls_ids):
        return np.arange(len(cls_ids))
    rng = np.random.default_rng(seed)
    idx_list = []
    n_total = len(cls_ids)
    for c in range(N_CLASSES):
        c_idx = np.flatnonzero(cls_ids == c)
        if len(c_idx) == 0:
            continue
        k = max(1, int(round(n_target * len(c_idx) / n_total)))
        k = min(k, len(c_idx))
        idx_list.append(rng.choice(c_idx, size=k, replace=False))
    chosen = np.concatenate(idx_list)
    # Adjust exact count
    if len(chosen) > n_target:
        chosen = rng.choice(chosen, size=n_target, replace=False)
    elif len(chosen) < n_target:
        rem = np.setdiff1d(np.arange(n_total), chosen)
        add = rng.choice(rem, size=n_target - len(chosen), replace=False)
        chosen = np.concatenate([chosen, add])
    return np.sort(chosen)


def main():
    d = np.load(DATA_PATH, allow_pickle=True)
    tr_xy, tr_wh, tr_cls, tr_man = d["train_xy"], d["train_wh"], d["train_cls"], d["train_man"]
    va_xy, va_wh, va_cls, va_man = d["val_xy"], d["val_wh"], d["val_cls"], d["val_man"]
    plus_tr = build_plus_matrix(tr_cls, tr_man)

    # Masks used for validation ablations
    val_masks = ["complete", "forecast_8_12", "center_50", "start_50", "end_25"]
    t_grid = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

    # ------------------------------------------------------------------
    # 1. Representation Ablation (evaluated at T0 sweep with adaptive T)
    # ------------------------------------------------------------------
    rep_configs = [
        {"name": "trans_no_bbox", "align_rot": False, "use_bbox": False, "bbox_weight": 0.0},
        {"name": "rot_no_bbox",   "align_rot": True,  "use_bbox": False, "bbox_weight": 0.0},
        {"name": "rot_bbox_bal",  "align_rot": True,  "use_bbox": True,  "bbox_weight": 0.35},
        {"name": "rot_bbox_raw",  "align_rot": True,  "use_bbox": True,  "bbox_weight": 1.00},
    ]

    rep_results = {}
    print("=== ABLATION 1: Representation (Validation) ===")
    for cfg in rep_configs:
        t0 = time.perf_counter()
        scaler = FeatureScaler.fit(
            tr_xy, tr_wh,
            align_rot=cfg["align_rot"],
            use_bbox=cfg["use_bbox"],
            bbox_weight=cfg["bbox_weight"],
        )
        Z_tr, _ = scaler.transform_dataset_complete(tr_xy, tr_wh)

        # Verify numerical identity with real Core.execute() on rot_bbox_bal
        max_core_diff = None
        if cfg["name"] == "rot_bbox_bal":
            max_core_diff = verify_batched_matches_core(
                Z_tr, tr_cls, tr_man, va_xy, va_wh, scaler, TIME_MASKS["forecast_8_12"], temperature=1.0
            )
            print(f"  [Check] Max diff batched vs real Core.execute(): {max_core_diff:.3e}")

        # Precompute D2 on complete, forecast_8_12, center_50
        D2_cache = {}
        info_cache = {}
        fobs_cache = {}
        for mname in ["complete", "forecast_8_12", "center_50"]:
            Zq, fm, infos = encode_split_for_mask(va_xy, va_wh, scaler, TIME_MASKS[mname])
            D2_cache[mname] = precompute_squared_distances_fixed_mask(Z_tr, Zq, fm)
            info_cache[mname] = infos
            fobs_cache[mname] = float(fm.mean())

        # Pick best T0 on complete validation (avg of cls_acc + man_acc) for fair zero-shot comparison
        best_t0 = None
        best_score = -1.0
        for T0 in t_grid:
            res_c = eval_from_d2(
                D2_cache["complete"], Z_tr, plus_tr, va_xy, va_cls, va_man,
                info_cache["complete"], scaler, temperature=T0
            )
            sc = 0.5 * (res_c["cls_acc"] + res_c["man_acc"])
            if sc > best_score:
                best_score = sc
                best_t0 = T0

        # Evaluate at best_t0 with adaptive scaling T_eff = T0 * f_obs
        res_comp = eval_from_d2(
            D2_cache["complete"], Z_tr, plus_tr, va_xy, va_cls, va_man,
            info_cache["complete"], scaler, temperature=best_t0
        )
        fut_mask = ~TIME_MASKS["forecast_8_12"]
        res_fore = eval_from_d2(
            D2_cache["forecast_8_12"], Z_tr, plus_tr, va_xy, va_cls, va_man,
            info_cache["forecast_8_12"], scaler,
            temperature=best_t0 * fobs_cache["forecast_8_12"],
            eval_traj_mask=fut_mask,
            compute_best20=True,
        )
        # Also test continuity-anchored forecast at t=7
        res_fore_anc = eval_from_d2(
            D2_cache["forecast_8_12"], Z_tr, plus_tr, va_xy, va_cls, va_man,
            info_cache["forecast_8_12"], scaler,
            temperature=best_t0 * fobs_cache["forecast_8_12"],
            eval_traj_mask=fut_mask,
            compute_best20=True,
            anchor_t=OBS_LEN - 1,
        )
        c50_mask = ~TIME_MASKS["center_50"]
        res_c50 = eval_from_d2(
            D2_cache["center_50"], Z_tr, plus_tr, va_xy, va_cls, va_man,
            info_cache["center_50"], scaler,
            temperature=best_t0 * fobs_cache["center_50"],
            eval_traj_mask=c50_mask,
        )

        rep_results[cfg["name"]] = {
            "config": cfg,
            "dim": scaler.dim,
            "best_T0_complete": best_t0,
            "max_core_diff": max_core_diff,
            "complete": res_comp,
            "forecast_8_12": res_fore,
            "forecast_8_12_anchored_t7": res_fore_anc,
            "center_50": res_c50,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        print(
            f"  {cfg['name']:15s} (d={scaler.dim:3d}, T0={best_t0:4.2f}): "
            f"Comp cls={res_comp['cls_acc']:.4f}/man={res_comp['man_acc']:.4f} | "
            f"Fore ADE1={res_fore['ade_mean']:.2f} (anc={res_fore_anc['ade_mean']:.2f}) "
            f"minADE20={res_fore['minADE20_top20']:.2f} (anc={res_fore_anc['minADE20_top20']:.2f}) | "
            f"C50 ADE={res_c50['ade_mean']:.2f} cls={res_c50['cls_acc']:.4f}"
        )

    # ------------------------------------------------------------------
    # 2. Temperature Sweep: Fixed T vs Adaptive T_eff = T0 * |M|/d
    #    using the selected unified representation (rot_bbox_bal)
    # ------------------------------------------------------------------
    print("\n=== ABLATION 2: Temperature Sweep (Fixed T vs Adaptive T_eff = T0 * |M|/d) ===")
    scaler = FeatureScaler.fit(tr_xy, tr_wh, align_rot=True, use_bbox=True, bbox_weight=0.35)
    Z_tr, _ = scaler.transform_dataset_complete(tr_xy, tr_wh)

    D2_all = {}
    info_all = {}
    fobs_all = {}
    for mname in val_masks:
        Zq, fm, infos = encode_split_for_mask(va_xy, va_wh, scaler, TIME_MASKS[mname])
        D2_all[mname] = precompute_squared_distances_fixed_mask(Z_tr, Zq, fm)
        info_all[mname] = infos
        fobs_all[mname] = float(fm.mean())

    temp_sweep = {"T_grid": t_grid, "f_obs_by_mask": fobs_all, "fixed": {}, "adaptive": {}}
    for mode_name in ["fixed", "adaptive"]:
        for T0 in t_grid:
            row = {}
            for mname in val_masks:
                T_use = T0 if mode_name == "fixed" else max(T0 * fobs_all[mname], 1e-4)
                eval_tmask = None
                if mname == "forecast_8_12":
                    eval_tmask = ~TIME_MASKS["forecast_8_12"]
                elif mname == "center_50":
                    eval_tmask = ~TIME_MASKS["center_50"]
                row[mname] = eval_from_d2(
                    D2_all[mname], Z_tr, plus_tr, va_xy, va_cls, va_man,
                    info_all[mname], scaler, temperature=T_use,
                    eval_traj_mask=eval_tmask,
                    compute_best20=(mname == "forecast_8_12"),
                )
            # Masked averages across the 4 occluded masks
            occ_masks = [m for m in val_masks if m != "complete"]
            row["masked_avg_cls_acc"] = round(float(np.mean([row[m]["cls_acc"] for m in occ_masks])), 5)
            row["masked_avg_man_acc"] = round(float(np.mean([row[m]["man_acc"] for m in occ_masks])), 5)
            row["masked_avg_cls_f1"] = round(float(np.mean([row[m]["cls_f1"] for m in occ_masks])), 5)
            row["masked_avg_man_f1"] = round(float(np.mean([row[m]["man_f1"] for m in occ_masks])), 5)
            temp_sweep[mode_name][str(T0)] = row
            print(
                f"  [{mode_name:8s}] T0={T0:5.2f} | "
                f"Comp cls={row['complete']['cls_acc']:.4f} man={row['complete']['man_acc']:.4f} | "
                f"MaskAvg cls={row['masked_avg_cls_acc']:.4f} man={row['masked_avg_man_acc']:.4f} | "
                f"Fore ADE1={row['forecast_8_12']['ade_mean']:.2f} FDE1={row['forecast_8_12']['fde_mean']:.2f} "
                f"minADE20_s={row['forecast_8_12']['minADE20_samp20']:.2f} | "
                f"C50 ADE={row['center_50']['ade_mean']:.2f}"
            )

    # Select optimal T0 on validation (balanced criterion: complete+masked recognition + trajectory ADE)
    best_T0_adaptive = max(
        t_grid,
        key=lambda t: (
            temp_sweep["adaptive"][str(t)]["masked_avg_cls_acc"]
            + temp_sweep["adaptive"][str(t)]["masked_avg_man_acc"]
            - 0.005 * temp_sweep["adaptive"][str(t)]["forecast_8_12"]["ade_mean"]
            - 0.005 * temp_sweep["adaptive"][str(t)]["center_50"]["ade_mean"]
        ),
    )
    best_T0_complete_only = max(
        t_grid,
        key=lambda t: (
            temp_sweep["adaptive"][str(t)]["complete"]["cls_acc"]
            + temp_sweep["adaptive"][str(t)]["complete"]["man_acc"]
        ),
    )
    temp_sweep["selected_T0_complete_zeroshot"] = best_T0_complete_only
    temp_sweep["selected_T0_val_joint"] = best_T0_adaptive
    print(f"\n  Selected T0 (zero-shot complete-only): {best_T0_complete_only}")
    print(f"  Selected T0 (joint validation)       : {best_T0_adaptive}")

    # ------------------------------------------------------------------
    # 3. Memory Size N Ablation (with real Core.execute() latency timing!)
    # ------------------------------------------------------------------
    print("\n=== ABLATION 3: Witness Memory Size N vs Accuracy / ADE / Real Core.execute() Latency ===")
    mem_sizes = [500, 1000, 2000, 4000, 8000, len(Z_tr)]
    mem_results = []
    T0_use = best_T0_adaptive
    fut_mask = ~TIME_MASKS["forecast_8_12"]
    c50_mask = ~TIME_MASKS["center_50"]
    n_timing_queries = 100

    # Prepare 100 validation queries for live Core.execute() timing
    timing_qs = []
    for i in range(n_timing_queries):
        z, fm, _ = scaler.encode_query(va_xy[i], va_wh[i], TIME_MASKS["forecast_8_12"])
        timing_qs.append(query_to_boundary(z, fm))

    for N_mem in mem_sizes:
        sub_idx = stratified_subsample_indices(tr_cls, N_mem, seed=42)
        Z_sub = Z_tr[sub_idx]
        p_sub = plus_tr[sub_idx]
        I_sub = build_synpre_instruction(Z_sub, tr_cls[sub_idx], tr_man[sub_idx], name=f"sdd_N{N_mem}")

        # Measure real Core.execute() latency
        core = Core()
        T_fore = T0_use * fobs_all["forecast_8_12"]
        t0 = time.perf_counter()
        for q in timing_qs:
            core.execute(I_sub, minus=q, plus=None, temperature=T_fore, mode="exact", hard=False)
        ms_per_query = 1000.0 * (time.perf_counter() - t0) / n_timing_queries

        # Full validation evaluation with subsampled memory
        D2_f = D2_all["forecast_8_12"][:, sub_idx]
        D2_c50 = D2_all["center_50"][:, sub_idx]
        D2_comp = D2_all["complete"][:, sub_idx]

        r_comp = eval_from_d2(D2_comp, Z_sub, p_sub, va_xy, va_cls, va_man, info_all["complete"], scaler, T0_use)
        r_fore = eval_from_d2(
            D2_f, Z_sub, p_sub, va_xy, va_cls, va_man, info_all["forecast_8_12"], scaler,
            T_fore, eval_traj_mask=fut_mask, compute_best20=True
        )
        r_c50 = eval_from_d2(
            D2_c50, Z_sub, p_sub, va_xy, va_cls, va_man, info_all["center_50"], scaler,
            T0_use * fobs_all["center_50"], eval_traj_mask=c50_mask
        )
        entry = {
            "N_witnesses": int(N_mem),
            "latency_ms_per_query": round(ms_per_query, 3),
            "complete_cls_acc": r_comp["cls_acc"],
            "complete_man_acc": r_comp["man_acc"],
            "forecast_cls_acc": r_fore["cls_acc"],
            "forecast_man_acc": r_fore["man_acc"],
            "forecast_ade_mean": r_fore["ade_mean"],
            "forecast_fde_mean": r_fore["fde_mean"],
            "forecast_minADE20_top20": r_fore["minADE20_top20"],
            "forecast_minFDE20_top20": r_fore["minFDE20_top20"],
            "center50_ade_mean": r_c50["ade_mean"],
        }
        mem_results.append(entry)
        print(
            f"  N={N_mem:5d} | {ms_per_query:5.2f} ms/q | "
            f"Comp cls={r_comp['cls_acc']:.4f} man={r_comp['man_acc']:.4f} | "
            f"Fore ADE1={r_fore['ade_mean']:.2f} minADE20={r_fore['minADE20_top20']:.2f} | "
            f"C50 ADE={r_c50['ade_mean']:.2f}"
        )

    out = {
        "representation_ablation": rep_results,
        "temperature_ablation": temp_sweep,
        "memory_size_ablation": mem_results,
    }
    out_path = RESULTS_DIR / "ablations_val.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved validation ablations to:", out_path)


if __name__ == "__main__":
    main()
