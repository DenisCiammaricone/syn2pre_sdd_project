"""Local Baselines Evaluation on the EXACT SAME SDD Splits, Features, and Masks.

Implements and evaluates:
  1. Constant Velocity (CV): instantaneous (last-step) and smoothed (3-step) for SDD Forecasting (8->12).
  2. Linear & Natural Cubic Spline Interpolation: for Central Occlusion Infilling
     (center_25, center_50, real_occ_interior_59).
  3. Observed-Subspace k-NN (1-NN and distance-weighted 5-NN): exact same rot_bbox_bal features
     and observed feature subspace M across all Task A & Task B benchmarks.
  4. PyTorch Neural Baselines (trained on Train with early stopping on Val, identical data):
     - MLP_clean (imp): Multi-task Residual MLP trained on complete trajectories + train-mean imputation.
     - MLP_end_mask: Mask-aware Residual MLP ([z_obs, fmask]) trained on forecasting/end-block masks,
       evaluated In-Distribution (forecasting/early/end) AND Out-of-Distribution (start/center/real_occ).
     - GRU_clean (imp): Multi-task Bidirectional GRU trained on complete sequences + zero/mean imputation.
     - GRU_end_mask: Mask-aware BiGRU ([step_features, obs_flag]) trained on forecasting/end-block masks,
       evaluated In-Distribution AND Out-of-Distribution (start/center/real_occ).

Saves aggregate metrics to results/baselines_test_results.json and per-sample predictions
to results/baselines_test_preds.npz for paired statistical testing against Syn2Pre.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sdd_features import (
    CLASS_NAMES,
    MANEUVER_NAMES,
    N_CLASSES,
    N_MANEUVERS,
    OBS_LEN,
    POS_DIM,
    SEQ_LEN,
    TIME_MASKS,
    FeatureScaler,
    build_plus_matrix,
    compute_ade_fde,
    compute_macro_f1,
    rotate_2d,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_PATH = RESULTS_DIR / "sdd_processed.npz"

EVAL_MASKS = [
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


# =============================================================================
# 1. Constant Velocity (CV) Baseline for Forecasting (8 -> 12)
# =============================================================================
def eval_constant_velocity(te_xy: np.ndarray, te_cls: np.ndarray) -> tuple[dict, dict]:
    fut_mask = ~TIME_MASKS["forecast_8_12"]
    n = len(te_xy)
    pred_last = np.zeros_like(te_xy)
    pred_smooth3 = np.zeros_like(te_xy)

    steps = np.arange(1, SEQ_LEN - OBS_LEN + 1, dtype=np.float64)[:, None]  # (12, 1)
    for i in range(n):
        xy = te_xy[i].astype(np.float64)
        pred_last[i, :OBS_LEN] = xy[:OBS_LEN]
        pred_smooth3[i, :OBS_LEN] = xy[:OBS_LEN]
        v_last = xy[OBS_LEN - 1] - xy[OBS_LEN - 2]
        v_s3 = (xy[OBS_LEN - 1] - xy[OBS_LEN - 4]) / 3.0
        pred_last[i, OBS_LEN:] = xy[OBS_LEN - 1][None, :] + steps * v_last[None, :]
        pred_smooth3[i, OBS_LEN:] = xy[OBS_LEN - 1][None, :] + steps * v_s3[None, :]

    def _agg(pred_arr, mask_sub=None):
        idx = np.arange(n) if mask_sub is None else np.flatnonzero(mask_sub)
        ades, fdes, rmses = [], [], []
        for i in idx:
            a, f, r = compute_ade_fde(pred_arr[i], te_xy[i], fut_mask)
            ades.append(a); fdes.append(f); rmses.append(r)
        return (
            {"n": int(len(idx)), "ADE1": round(float(np.mean(ades)), 4),
             "FDE1": round(float(np.mean(fdes)), 4), "RMSE1": round(float(np.mean(rmses)), 4)},
            np.asarray(ades, dtype=np.float32),
            np.asarray(fdes, dtype=np.float32),
        )

    out = {}
    preds = {}
    for name, arr in [("cv_last_step", pred_last), ("cv_smooth_3step", pred_smooth3)]:
        all_m, ade_all, fde_all = _agg(arr, None)
        ped_m, _, _ = _agg(arr, te_cls == 0)
        bik_m, _, _ = _agg(arr, te_cls == 1)
        out[name] = {"all": all_m, "pedestrian": ped_m, "biker": bik_m}
        preds[f"{name}_xy"] = arr.astype(np.float32)
        preds[f"{name}_ade"] = ade_all
        preds[f"{name}_fde"] = fde_all
        print(
            f"  [{name:16s}] ALL ADE1={all_m['ADE1']:.2f} FDE1={all_m['FDE1']:.2f} | "
            f"PED ADE1={ped_m['ADE1']:.2f} FDE1={ped_m['FDE1']:.2f} | "
            f"BIK ADE1={bik_m['ADE1']:.2f}"
        )
    return out, preds


# =============================================================================
# 2. Linear & Natural Cubic Spline Interpolation for Infilling
# =============================================================================
def natural_cubic_spline_1d(x_obs: np.ndarray, y_obs: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Exact C2 Natural Cubic Spline interpolation in pure NumPy."""
    n = len(x_obs)
    if n < 2:
        return np.full_like(x_eval, y_obs[0], dtype=np.float64)
    if n == 2:
        return np.interp(x_eval, x_obs, y_obs)

    h = np.diff(x_obs)
    # Solve tridiagonal system for second derivatives M (M_0 = M_{n-1} = 0)
    m_inner = n - 2
    A = np.zeros((m_inner, m_inner), dtype=np.float64)
    rhs = np.zeros(m_inner, dtype=np.float64)
    for i in range(m_inner):
        A[i, i] = 2.0 * (h[i] + h[i + 1])
        if i > 0:
            A[i, i - 1] = h[i]
        if i < m_inner - 1:
            A[i, i + 1] = h[i + 1]
        rhs[i] = 6.0 * ((y_obs[i + 2] - y_obs[i + 1]) / h[i + 1] - (y_obs[i + 1] - y_obs[i]) / h[i])

    M = np.zeros(n, dtype=np.float64)
    M[1:-1] = np.linalg.solve(A, rhs)

    out = np.empty(len(x_eval), dtype=np.float64)
    for k, xv in enumerate(x_eval):
        if xv <= x_obs[0]:
            out[k] = y_obs[0]
        elif xv >= x_obs[-1]:
            out[k] = y_obs[-1]
        else:
            j = int(np.searchsorted(x_obs, xv) - 1)
            j = max(0, min(j, n - 2))
            hj = h[j]
            a = (x_obs[j + 1] - xv) / hj
            b = (xv - x_obs[j]) / hj
            out[k] = (
                a * y_obs[j]
                + b * y_obs[j + 1]
                + ((a ** 3 - a) * M[j] + (b ** 3 - b) * M[j + 1]) * (hj ** 2) / 6.0
            )
    return out


def eval_interpolation_infill(te_xy: np.ndarray, te_occ: np.ndarray, real_int_idx: np.ndarray) -> tuple[dict, dict]:
    t_all = np.arange(SEQ_LEN, dtype=np.float64)
    out = {"linear": {}, "cubic": {}}
    preds = {}

    cases = [
        ("center_25", np.arange(len(te_xy)), None),
        ("center_50", np.arange(len(te_xy)), None),
        ("real_occ_interior", real_int_idx, "real"),
    ]

    for cname, idxs, mode in cases:
        n = len(idxs)
        lin_xy = np.zeros((n, SEQ_LEN, 2), dtype=np.float32)
        cub_xy = np.zeros((n, SEQ_LEN, 2), dtype=np.float32)
        ades_l, rmses_l, ades_c, rmses_c = [], [], [], []

        for li, idx in enumerate(idxs):
            true_xy = te_xy[idx].astype(np.float64)
            obs_t = (te_occ[idx] == 0) if mode == "real" else TIME_MASKS[cname]
            miss_t = ~obs_t
            t_obs = t_all[obs_t]
            t_miss = t_all[miss_t]

            rec_l = true_xy.copy()
            rec_c = true_xy.copy()
            for dim in range(2):
                rec_l[miss_t, dim] = np.interp(t_miss, t_obs, true_xy[obs_t, dim])
                rec_c[miss_t, dim] = natural_cubic_spline_1d(t_obs, true_xy[obs_t, dim], t_miss)

            lin_xy[li] = rec_l
            cub_xy[li] = rec_c
            al, _, rl = compute_ade_fde(rec_l, true_xy, miss_t)
            ac, _, rc = compute_ade_fde(rec_c, true_xy, miss_t)
            ades_l.append(al); rmses_l.append(rl)
            ades_c.append(ac); rmses_c.append(rc)

        out["linear"][cname] = {"n": n, "ADE": round(float(np.mean(ades_l)), 4), "RMSE": round(float(np.mean(rmses_l)), 4)}
        out["cubic"][cname] = {"n": n, "ADE": round(float(np.mean(ades_c)), 4), "RMSE": round(float(np.mean(rmses_c)), 4)}
        preds[f"interp_linear_{cname}_ade"] = np.asarray(ades_l, dtype=np.float32)
        preds[f"interp_cubic_{cname}_ade"] = np.asarray(ades_c, dtype=np.float32)
        if cname != "real_occ_interior":
            preds[f"interp_linear_{cname}_xy"] = lin_xy
            preds[f"interp_cubic_{cname}_xy"] = cub_xy
        else:
            preds[f"interp_linear_{cname}_xy"] = lin_xy
            preds[f"interp_cubic_{cname}_xy"] = cub_xy
        print(
            f"  [Interp {cname:20s}] Linear ADE={out['linear'][cname]['ADE']:.2f} RMSE={out['linear'][cname]['RMSE']:.2f} | "
            f"Cubic ADE={out['cubic'][cname]['ADE']:.2f} RMSE={out['cubic'][cname]['RMSE']:.2f}"
        )
    return out, preds


# =============================================================================
# 3. Observed-Subspace k-NN (1-NN & Distance-Weighted 5-NN)
# =============================================================================
def eval_knn_baselines(
    Z_tr: np.ndarray,
    plus_tr: np.ndarray,
    te_xy: np.ndarray,
    te_wh: np.ndarray,
    te_occ: np.ndarray,
    te_cls: np.ndarray,
    te_man: np.ndarray,
    scaler: FeatureScaler,
    real_occ_idx: np.ndarray,
    real_int_idx: np.ndarray,
) -> tuple[dict, dict]:
    out = {
        "knn1": {"task_a": {}, "task_b_forecast": {}, "task_b_infill": {}},
        "knn5": {"task_a": {}, "task_b_forecast": {}, "task_b_infill": {}},
    }
    preds = {}
    n_test = len(te_xy)
    fut_mask = ~TIME_MASKS["forecast_8_12"]

    def _run_knn_fixed_mask(mname: str):
        obs_t = TIME_MASKS[mname]
        Zq = np.empty((n_test, scaler.dim), dtype=np.float64)
        infos = []
        fm_ref = None
        for i in range(n_test):
            z, fm, info = scaler.encode_query(te_xy[i], te_wh[i], obs_t)
            Zq[i] = z
            infos.append(info)
            if fm_ref is None:
                fm_ref = fm

        Y_obs = Z_tr[:, fm_ref]
        Q_obs = Zq[:, fm_ref]
        y_norm = (Y_obs * Y_obs).sum(axis=1)

        cp1 = np.empty(n_test, dtype=np.int64)
        mp1 = np.empty(n_test, dtype=np.int64)
        cp5 = np.empty(n_test, dtype=np.int64)
        mp5 = np.empty(n_test, dtype=np.int64)

        need_traj = mname in ("early_40", "center_25", "center_50")
        p1_xy = np.empty((n_test, SEQ_LEN, 2), dtype=np.float32) if need_traj else None
        p5_xy = np.empty((n_test, SEQ_LEN, 2), dtype=np.float32) if need_traj else None
        p1_anc = np.empty((n_test, SEQ_LEN, 2), dtype=np.float32) if mname == "early_40" else None
        p5_anc = np.empty((n_test, SEQ_LEN, 2), dtype=np.float32) if mname == "early_40" else None

        bs = 256
        for start in range(0, n_test, bs):
            end = min(start + bs, n_test)
            qb = Q_obs[start:end]
            d2 = np.maximum(0.0, (qb * qb).sum(axis=1, keepdims=True) + y_norm[None, :] - 2.0 * (qb @ Y_obs.T))
            top5 = np.argpartition(d2, 5, axis=1)[:, :5]
            for bi in range(end - start):
                gi = start + bi
                ids = top5[bi]
                dists = np.sqrt(np.maximum(d2[bi, ids], 0.0))
                order = np.argsort(dists)
                ids = ids[order]
                dists = dists[order]

                # 1-NN
                w1_p = plus_tr[ids[0]]
                cp1[gi] = int(np.argmax(w1_p[:N_CLASSES]))
                mp1[gi] = int(np.argmax(w1_p[N_CLASSES:]))

                # 5-NN inverse-distance weighted
                w5 = 1.0 / (dists + 1e-6)
                w5 /= w5.sum()
                w5_p = w5 @ plus_tr[ids]
                cp5[gi] = int(np.argmax(w5_p[:N_CLASSES]))
                mp5[gi] = int(np.argmax(w5_p[N_CLASSES:]))

                if need_traj:
                    z1 = Z_tr[ids[0]]
                    z5 = w5 @ Z_tr[ids]
                    p1_xy[gi] = scaler.decode_positions_to_pixels(z1, infos[gi])
                    p5_xy[gi] = scaler.decode_positions_to_pixels(z5, infos[gi])
                    if mname == "early_40":
                        anc = te_xy[gi, OBS_LEN - 1]
                        p1_anc[gi] = scaler.decode_positions_to_pixels(z1, infos[gi], OBS_LEN - 1, anc)
                        p5_anc[gi] = scaler.decode_positions_to_pixels(z5, infos[gi], OBS_LEN - 1, anc)

        for kname, cp, mp_ in [("knn1", cp1, mp1), ("knn5", cp5, mp5)]:
            out[kname]["task_a"][mname] = {
                "cls_acc": round(float((cp == te_cls).mean()), 5),
                "cls_f1": round(compute_macro_f1(te_cls, cp, N_CLASSES), 5),
                "man_acc": round(float((mp_ == te_man).mean()), 5),
                "man_f1": round(compute_macro_f1(te_man, mp_, N_MANEUVERS), 5),
            }
            preds[f"{kname}_{mname}_cls_pred"] = cp.astype(np.int16)
            preds[f"{kname}_{mname}_man_pred"] = mp_.astype(np.int16)

        if mname == "early_40":
            for kname, raw_arr, anc_arr in [("knn1", p1_xy, p1_anc), ("knn5", p5_xy, p5_anc)]:
                def _fagg(arr, sub=None):
                    idx = np.arange(n_test) if sub is None else np.flatnonzero(sub)
                    ades, fdes = [], []
                    for i in idx:
                        a, f, _ = compute_ade_fde(arr[i], te_xy[i], fut_mask)
                        ades.append(a); fdes.append(f)
                    return {"ADE1": round(float(np.mean(ades)), 4), "FDE1": round(float(np.mean(fdes)), 4)}, np.asarray(ades, dtype=np.float32)

                r_all, ade_r = _fagg(raw_arr)
                a_all, ade_a = _fagg(anc_arr)
                r_ped, _ = _fagg(raw_arr, te_cls == 0)
                a_ped, _ = _fagg(anc_arr, te_cls == 0)
                a_bik, _ = _fagg(anc_arr, te_cls == 1)
                out[kname]["task_b_forecast"] = {
                    "all_raw": r_all, "all_anc_t7": a_all,
                    "ped_raw": r_ped, "ped_anc_t7": a_ped,
                    "bik_anc_t7": a_bik,
                }
                preds[f"{kname}_fore_raw_ade"] = ade_r
                preds[f"{kname}_fore_anc_ade"] = ade_a

        if mname in ("center_25", "center_50"):
            mm = ~TIME_MASKS[mname]
            for kname, arr in [("knn1", p1_xy), ("knn5", p5_xy)]:
                ades, rmses = [], []
                for i in range(n_test):
                    a, _, r = compute_ade_fde(arr[i], te_xy[i], mm)
                    ades.append(a); rmses.append(r)
                out[kname]["task_b_infill"][mname] = {
                    "ADE": round(float(np.mean(ades)), 4),
                    "RMSE": round(float(np.mean(rmses)), 4),
                }
                preds[f"{kname}_{mname}_ade"] = np.asarray(ades, dtype=np.float32)

    for mname in EVAL_MASKS:
        _run_knn_fixed_mask(mname)

    # Real occlusions (variable mask per sample)
    n_real = len(real_occ_idx)
    cp1_r = np.empty(n_real, dtype=np.int64); mp1_r = np.empty(n_real, dtype=np.int64)
    cp5_r = np.empty(n_real, dtype=np.int64); mp5_r = np.empty(n_real, dtype=np.int64)
    p1_rxy = np.empty((n_real, SEQ_LEN, 2), dtype=np.float32)
    p5_rxy = np.empty((n_real, SEQ_LEN, 2), dtype=np.float32)

    for li, idx in enumerate(real_occ_idx):
        obs_t = te_occ[idx] == 0
        z, fm, info = scaler.encode_query(te_xy[idx], te_wh[idx], obs_t)
        yy = Z_tr[:, fm]
        vv = z[fm]
        d2 = np.maximum(0.0, (yy * yy).sum(1) + float(vv @ vv) - 2.0 * (yy @ vv))
        ids = np.argpartition(d2, 5)[:5]
        dists = np.sqrt(np.maximum(d2[ids], 0.0))
        order = np.argsort(dists)
        ids = ids[order]; dists = dists[order]

        cp1_r[li] = int(np.argmax(plus_tr[ids[0], :N_CLASSES]))
        mp1_r[li] = int(np.argmax(plus_tr[ids[0], N_CLASSES:]))
        w5 = 1.0 / (dists + 1e-6); w5 /= w5.sum()
        w5_p = w5 @ plus_tr[ids]
        cp5_r[li] = int(np.argmax(w5_p[:N_CLASSES]))
        mp5_r[li] = int(np.argmax(w5_p[N_CLASSES:]))

        for arr_out, z_rec in [(p1_rxy, Z_tr[ids[0]]), (p5_rxy, w5 @ Z_tr[ids])]:
            rec = scaler.decode_positions_to_pixels(z_rec, info)
            if not info["has_origin"]:
                t_anc = int(np.flatnonzero(obs_t)[0])
                rec = rec + (te_xy[idx, t_anc] - rec[t_anc])[None, :]
            arr_out[li] = rec

    pos_map = {int(g): li for li, g in enumerate(real_occ_idx)}
    int_local = np.array([pos_map[int(g)] for g in real_int_idx], dtype=np.int64)

    for kname, cp, mp_, rxy in [("knn1", cp1_r, mp1_r, p1_rxy), ("knn5", cp5_r, mp5_r, p5_rxy)]:
        out[kname]["task_a"]["real_occ"] = {
            "cls_acc": round(float((cp == te_cls[real_occ_idx]).mean()), 5),
            "cls_f1": round(compute_macro_f1(te_cls[real_occ_idx], cp, N_CLASSES), 5),
            "man_acc": round(float((mp_ == te_man[real_occ_idx]).mean()), 5),
            "man_f1": round(compute_macro_f1(te_man[real_occ_idx], mp_, N_MANEUVERS), 5),
        }
        preds[f"{kname}_real_occ_cls_pred"] = cp.astype(np.int16)
        preds[f"{kname}_real_occ_man_pred"] = mp_.astype(np.int16)

        ades_i, rmses_i = [], []
        for li_int, g in zip(int_local, real_int_idx):
            a, _, r = compute_ade_fde(rxy[li_int], te_xy[g], te_occ[g] == 1)
            ades_i.append(a); rmses_i.append(r)
        out[kname]["task_b_infill"]["real_occ_interior"] = {
            "ADE": round(float(np.mean(ades_i)), 4),
            "RMSE": round(float(np.mean(rmses_i)), 4),
        }
        preds[f"{kname}_real_occ_int_ade"] = np.asarray(ades_i, dtype=np.float32)

    print(
        f"  [1-NN] Comp cls={out['knn1']['task_a']['complete']['cls_acc']:.4f} "
        f"man={out['knn1']['task_a']['complete']['man_acc']:.4f} | "
        f"Fore ADE1={out['knn1']['task_b_forecast']['all_raw']['ADE1']:.2f} "
        f"(anc={out['knn1']['task_b_forecast']['all_anc_t7']['ADE1']:.2f}) | "
        f"C50 ADE={out['knn1']['task_b_infill']['center_50']['ADE']:.2f}"
    )
    print(
        f"  [5-NN] Comp cls={out['knn5']['task_a']['complete']['cls_acc']:.4f} "
        f"man={out['knn5']['task_a']['complete']['man_acc']:.4f} | "
        f"Fore ADE1={out['knn5']['task_b_forecast']['all_raw']['ADE1']:.2f} "
        f"(anc={out['knn5']['task_b_forecast']['all_anc_t7']['ADE1']:.2f}) | "
        f"C50 ADE={out['knn5']['task_b_infill']['center_50']['ADE']:.2f}"
    )
    return out, preds


# =============================================================================
# 4. PyTorch Neural Baselines: Multi-Task Residual MLP & Multi-Task BiGRU
#    Trained in 2 regimes:
#      (a) clean (complete data, train-mean/zero imputation at inference)
#      (b) end_mask (mask-conditioned on forecasting / end-block masks only -> OOD test!)
# =============================================================================
class MultiTaskMLP(nn.Module):
    def __init__(self, in_dim: int, out_pos_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.head_cls = nn.Linear(hidden, N_CLASSES)
        self.head_man = nn.Linear(hidden, N_MANEUVERS)
        self.head_pos = nn.Linear(hidden, out_pos_dim)

    def forward(self, x):
        h = self.net(x)
        return self.head_cls(h), self.head_man(h), self.head_pos(h)


class MultiTaskBiGRU(nn.Module):
    def __init__(self, step_in_dim: int, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(
            step_in_dim, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.15
        )
        self.head_pos = nn.Linear(2 * hidden, 2)
        self.head_cls = nn.Sequential(
            nn.Linear(4 * hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, N_CLASSES),
        )
        self.head_man = nn.Sequential(
            nn.Linear(4 * hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, N_MANEUVERS),
        )

    def forward(self, x_seq):
        # x_seq: (B, 20, step_in_dim)
        h_seq, _ = self.gru(x_seq)  # (B, 20, 2*H)
        pos_out = self.head_pos(h_seq[:, 1:, :]).reshape(x_seq.size(0), -1)  # (B, 38) for t=1..19
        h_pool = torch.cat([h_seq.mean(dim=1), h_seq.max(dim=1).values], dim=1)  # (B, 4*H)
        return self.head_cls(h_pool), self.head_man(h_pool), pos_out


def z_to_seq_tensor(Z: np.ndarray, fmask: np.ndarray, include_mask: bool) -> np.ndarray:
    """Convert standardized flat feature vector(s) (N, 116) + fmask (N, 116) to per-step
    sequence (N, 20, 6) [dx, dy, vx, vy, w, h] or (N, 20, 9) with [pos_m, vel_m, bb_m]."""
    n = len(Z)
    seq = np.zeros((n, SEQ_LEN, 6), dtype=np.float32)
    # Positions t=1..19 (t=0 is origin 0,0)
    seq[:, 1:, 0:2] = Z[:, :POS_DIM].reshape(n, SEQ_LEN - 1, 2)
    # Velocities t=1..19 (t=0 is 0,0)
    seq[:, 1:, 2:4] = Z[:, POS_DIM : POS_DIM + POS_DIM].reshape(n, SEQ_LEN - 1, 2)
    # Bbox t=0..19
    seq[:, :, 4:6] = Z[:, 2 * POS_DIM :].reshape(n, SEQ_LEN, 2)

    if not include_mask:
        return seq

    mseq = np.zeros((n, SEQ_LEN, 3), dtype=np.float32)
    # pos mask: t=0 observed if any pos observed, t=1..19 from fmask
    pm = fmask[:, :POS_DIM].reshape(n, SEQ_LEN - 1, 2)[:, :, 0]
    mseq[:, 1:, 0] = pm
    mseq[:, 0, 0] = (pm.sum(axis=1) > 0).astype(np.float32)
    vm = fmask[:, POS_DIM : 2 * POS_DIM].reshape(n, SEQ_LEN - 1, 2)[:, :, 0]
    mseq[:, 1:, 1] = vm
    bm = fmask[:, 2 * POS_DIM :].reshape(n, SEQ_LEN, 2)[:, :, 0]
    mseq[:, :, 2] = bm
    return np.concatenate([seq, mseq], axis=2)


def sample_end_block_fmasks(batch_size: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample training masks strictly from the forecasting / end-block family:
    keeping first k steps observed (k in {4, 6, 8, 10, 12, 15, 20}) and occluding the tail."""
    # Precomputed feature masks for end-block family (t=0 always observed!)
    k_choices = [4, 6, 8, 10, 12, 15, 20]
    ks = rng.choice(k_choices, size=batch_size, p=[0.12, 0.12, 0.28, 0.14, 0.14, 0.10, 0.10])
    fm = np.zeros((batch_size, dim), dtype=np.float32)
    for i, k in enumerate(ks):
        # positions t=1..k-1
        if k > 1:
            fm[i, : 2 * (k - 1)] = 1.0
            fm[i, POS_DIM : POS_DIM + 2 * (k - 1)] = 1.0
        # bbox t=0..k-1
        fm[i, 2 * POS_DIM : 2 * POS_DIM + 2 * k] = 1.0
    return fm


def train_neural_model(
    arch: str,
    regime: str,
    Z_tr: np.ndarray,
    tr_cls: np.ndarray,
    tr_man: np.ndarray,
    Z_va: np.ndarray,
    va_cls: np.ndarray,
    va_man: np.ndarray,
    seed: int = 42,
    epochs: int = 35,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    dim = Z_tr.shape[1]
    use_mask_input = (regime == "end_mask")

    if arch == "mlp":
        model = MultiTaskMLP(in_dim=dim * 2 if use_mask_input else dim, out_pos_dim=POS_DIM, hidden=256)
    elif arch == "gru":
        model = MultiTaskBiGRU(step_in_dim=9 if use_mask_input else 6, hidden=128)
    else:
        raise ValueError(arch)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce_loss = nn.CrossEntropyLoss()
    huber_loss = nn.SmoothL1Loss(beta=0.5)

    n_tr = len(Z_tr)
    bs = 256
    full_fm_va = np.ones((len(Z_va), dim), dtype=np.float32)
    # Fixed validation mask for end_mask regime: 50% forecast (k=8) + 50% complete
    va_fm_end = np.ones((len(Z_va), dim), dtype=np.float32)
    va_fm_end[: len(Z_va) // 2] = sample_end_block_fmasks(len(Z_va) // 2, dim, np.random.default_rng(999))

    best_val_loss = float("inf")
    best_state = None
    patience = 7
    no_imp = 0

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            zb = Z_tr[idx].astype(np.float32)
            cb = torch.from_numpy(tr_cls[idx])
            mb = torch.from_numpy(tr_man[idx])
            pos_tgt = torch.from_numpy(zb[:, :POS_DIM])

            if use_mask_input:
                fm = sample_end_block_fmasks(len(idx), dim, rng)
                zb_in = zb * fm
            else:
                fm = np.ones_like(zb)
                zb_in = zb

            if arch == "mlp":
                x_in = np.concatenate([zb_in, fm], axis=1) if use_mask_input else zb_in
                x_t = torch.from_numpy(x_in)
            else:
                x_t = torch.from_numpy(z_to_seq_tensor(zb_in, fm, include_mask=use_mask_input))

            opt.zero_grad()
            lc, lm, lp = model(x_t)
            loss = ce_loss(lc, cb) + ce_loss(lm, mb) + 2.0 * huber_loss(lp, pos_tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        sched.step()

        # Validation loss
        model.eval()
        with torch.no_grad():
            zv = Z_va.astype(np.float32)
            fm_v = va_fm_end if use_mask_input else full_fm_va
            zv_in = zv * fm_v
            if arch == "mlp":
                xv = np.concatenate([zv_in, fm_v], axis=1) if use_mask_input else zv_in
                xv_t = torch.from_numpy(xv)
            else:
                xv_t = torch.from_numpy(z_to_seq_tensor(zv_in, fm_v, include_mask=use_mask_input))
            lc, lm, lp = model(xv_t)
            vloss = float(
                ce_loss(lc, torch.from_numpy(va_cls))
                + ce_loss(lm, torch.from_numpy(va_man))
                + 2.0 * huber_loss(lp, torch.from_numpy(zv[:, :POS_DIM]))
            )

        if vloss < best_val_loss - 1e-4:
            best_val_loss = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, ep + 1, round(best_val_loss, 4)


def eval_neural_model(
    model: nn.Module,
    arch: str,
    regime: str,
    te_xy: np.ndarray,
    te_wh: np.ndarray,
    te_occ: np.ndarray,
    te_cls: np.ndarray,
    te_man: np.ndarray,
    scaler: FeatureScaler,
    real_occ_idx: np.ndarray,
    real_int_idx: np.ndarray,
) -> tuple[dict, dict]:
    use_mask_input = (regime == "end_mask")
    n_test = len(te_xy)
    fut_mask = ~TIME_MASKS["forecast_8_12"]
    out = {"task_a": {}, "task_b_forecast": {}, "task_b_infill": {}}
    preds = {}
    tag = f"{arch}_{regime}"

    def _predict_batch(Z_q: np.ndarray, fm_q: np.ndarray):
        with torch.no_grad():
            z_in = (Z_q * fm_q).astype(np.float32)
            fm_f = fm_q.astype(np.float32)
            if arch == "mlp":
                x = np.concatenate([z_in, fm_f], axis=1) if use_mask_input else z_in
                x_t = torch.from_numpy(x)
            else:
                x_t = torch.from_numpy(z_to_seq_tensor(z_in, fm_f, include_mask=use_mask_input))
            lc, lm, lp = model(x_t)
            c_prob = torch.softmax(lc, dim=1).numpy()
            m_prob = torch.softmax(lm, dim=1).numpy()
            p_pred = lp.numpy()
        return c_prob, m_prob, p_pred

    def _decode_pos(p_pred_38: np.ndarray, info: dict, anchor_t: int | None = None, anc_xy=None):
        z_full = np.zeros(scaler.dim, dtype=np.float64)
        z_full[:POS_DIM] = p_pred_38
        return scaler.decode_positions_to_pixels(z_full, info, anchor_shift_t=anchor_t, true_xy_anchor=anc_xy)

    for mname in EVAL_MASKS:
        obs_t = TIME_MASKS[mname]
        Zq = np.empty((n_test, scaler.dim), dtype=np.float64)
        FM = np.empty((n_test, scaler.dim), dtype=np.float64)
        infos = []
        for i in range(n_test):
            z, fm, info = scaler.encode_query(te_xy[i], te_wh[i], obs_t)
            Zq[i] = z
            FM[i] = fm.astype(np.float64)
            infos.append(info)

        c_prob, m_prob, p_pred = _predict_batch(Zq, FM)
        cp = np.argmax(c_prob, axis=1)
        mp_ = np.argmax(m_prob, axis=1)
        out["task_a"][mname] = {
            "cls_acc": round(float((cp == te_cls).mean()), 5),
            "cls_f1": round(compute_macro_f1(te_cls, cp, N_CLASSES), 5),
            "man_acc": round(float((mp_ == te_man).mean()), 5),
            "man_f1": round(compute_macro_f1(te_man, mp_, N_MANEUVERS), 5),
        }
        preds[f"{tag}_{mname}_cls_pred"] = cp.astype(np.int16)
        preds[f"{tag}_{mname}_man_pred"] = mp_.astype(np.int16)

        if mname == "early_40":
            raw_xy = np.empty((n_test, SEQ_LEN, 2), dtype=np.float32)
            anc_xy_arr = np.empty((n_test, SEQ_LEN, 2), dtype=np.float32)
            for i in range(n_test):
                raw_xy[i] = _decode_pos(p_pred[i], infos[i])
                anc_xy_arr[i] = _decode_pos(p_pred[i], infos[i], OBS_LEN - 1, te_xy[i, OBS_LEN - 1])

            def _fagg(arr, sub=None):
                idx = np.arange(n_test) if sub is None else np.flatnonzero(sub)
                ades, fdes = [], []
                for i in idx:
                    a, f, _ = compute_ade_fde(arr[i], te_xy[i], fut_mask)
                    ades.append(a); fdes.append(f)
                return {"ADE1": round(float(np.mean(ades)), 4), "FDE1": round(float(np.mean(fdes)), 4)}, np.asarray(ades, dtype=np.float32)

            r_all, ade_r = _fagg(raw_xy)
            a_all, ade_a = _fagg(anc_xy_arr)
            r_ped, _ = _fagg(raw_xy, te_cls == 0)
            a_ped, _ = _fagg(anc_xy_arr, te_cls == 0)
            a_bik, _ = _fagg(anc_xy_arr, te_cls == 1)
            out["task_b_forecast"] = {
                "all_raw": r_all, "all_anc_t7": a_all,
                "ped_raw": r_ped, "ped_anc_t7": a_ped,
                "bik_anc_t7": a_bik,
            }
            preds[f"{tag}_fore_raw_ade"] = ade_r
            preds[f"{tag}_fore_anc_ade"] = ade_a
            preds[f"{tag}_fore_xy_anc"] = anc_xy_arr

        if mname in ("center_25", "center_50"):
            mm = ~TIME_MASKS[mname]
            ades, rmses = [], []
            rec_arr = np.empty((n_test, SEQ_LEN, 2), dtype=np.float32)
            for i in range(n_test):
                rec = _decode_pos(p_pred[i], infos[i])
                rec_arr[i] = rec
                a, _, r = compute_ade_fde(rec, te_xy[i], mm)
                ades.append(a); rmses.append(r)
            out["task_b_infill"][mname] = {
                "ADE": round(float(np.mean(ades)), 4),
                "RMSE": round(float(np.mean(rmses)), 4),
            }
            preds[f"{tag}_{mname}_ade"] = np.asarray(ades, dtype=np.float32)
            preds[f"{tag}_{mname}_xy"] = rec_arr

    # Real occlusions (217 windows)
    n_real = len(real_occ_idx)
    Zq = np.empty((n_real, scaler.dim), dtype=np.float64)
    FM = np.empty((n_real, scaler.dim), dtype=np.float64)
    infos = []
    for li, idx in enumerate(real_occ_idx):
        obs_t = te_occ[idx] == 0
        z, fm, info = scaler.encode_query(te_xy[idx], te_wh[idx], obs_t)
        Zq[li] = z; FM[li] = fm.astype(np.float64); infos.append(info)

    c_prob, m_prob, p_pred = _predict_batch(Zq, FM)
    cp = np.argmax(c_prob, axis=1); mp_ = np.argmax(m_prob, axis=1)
    out["task_a"]["real_occ"] = {
        "cls_acc": round(float((cp == te_cls[real_occ_idx]).mean()), 5),
        "cls_f1": round(compute_macro_f1(te_cls[real_occ_idx], cp, N_CLASSES), 5),
        "man_acc": round(float((mp_ == te_man[real_occ_idx]).mean()), 5),
        "man_f1": round(compute_macro_f1(te_man[real_occ_idx], mp_, N_MANEUVERS), 5),
    }
    preds[f"{tag}_real_occ_cls_pred"] = cp.astype(np.int16)
    preds[f"{tag}_real_occ_man_pred"] = mp_.astype(np.int16)

    pos_map = {int(g): li for li, g in enumerate(real_occ_idx)}
    int_local = np.array([pos_map[int(g)] for g in real_int_idx], dtype=np.int64)
    ades_i, rmses_i = [], []
    for li_int, g in zip(int_local, real_int_idx):
        rec = _decode_pos(p_pred[li_int], infos[li_int])
        a, _, r = compute_ade_fde(rec, te_xy[g], te_occ[g] == 1)
        ades_i.append(a); rmses_i.append(r)
    out["task_b_infill"]["real_occ_interior"] = {
        "ADE": round(float(np.mean(ades_i)), 4),
        "RMSE": round(float(np.mean(rmses_i)), 4),
    }
    preds[f"{tag}_real_occ_int_ade"] = np.asarray(ades_i, dtype=np.float32)

    # Summary print highlighting In-Distribution vs OOD!
    id_masks = ["early_20", "early_40", "early_60", "end_25", "end_50"]
    ood_masks = ["start_25", "start_50", "center_25", "center_50", "real_occ"]
    id_cls = np.mean([out["task_a"][m]["cls_acc"] for m in id_masks])
    id_man = np.mean([out["task_a"][m]["man_acc"] for m in id_masks])
    ood_cls = np.mean([out["task_a"][m]["cls_acc"] for m in ood_masks])
    ood_man = np.mean([out["task_a"][m]["man_acc"] for m in ood_masks])
    print(
        f"  [{tag:13s}] Comp cls={out['task_a']['complete']['cls_acc']:.4f} man={out['task_a']['complete']['man_acc']:.4f} | "
        f"ID(end) cls={id_cls:.4f} man={id_man:.4f} | OOD(start/ctr/real) cls={ood_cls:.4f} man={ood_man:.4f} | "
        f"Fore anc={out['task_b_forecast']['all_anc_t7']['ADE1']:.2f} | "
        f"C50 ADE={out['task_b_infill']['center_50']['ADE']:.2f} | RealInt ADE={out['task_b_infill']['real_occ_interior']['ADE']:.2f}"
    )
    return out, preds


def main():
    t0 = time.perf_counter()
    d = np.load(DATA_PATH, allow_pickle=True)
    tr_xy, tr_wh, tr_cls, tr_man = d["train_xy"], d["train_wh"], d["train_cls"], d["train_man"]
    va_xy, va_wh, va_cls, va_man = d["val_xy"], d["val_wh"], d["val_cls"], d["val_man"]
    te_xy, te_wh, te_occ, te_cls, te_man = (
        d["test_xy"], d["test_wh"], d["test_occ"], d["test_cls"], d["test_man"]
    )

    occ_counts = te_occ.sum(axis=1)
    real_occ_idx = np.flatnonzero((occ_counts >= 1) & (occ_counts <= 14))
    real_int_idx = np.flatnonzero(
        (te_occ[:, 0] == 0)
        & (te_occ[:, -1] == 0)
        & (occ_counts >= 1)
        & (occ_counts <= 14)
    )

    scaler = FeatureScaler.fit(tr_xy, tr_wh, align_rot=True, use_bbox=True, bbox_weight=0.35)
    Z_tr, _ = scaler.transform_dataset_complete(tr_xy, tr_wh)
    Z_va, _ = scaler.transform_dataset_complete(va_xy, va_wh)
    plus_tr = build_plus_matrix(tr_cls, tr_man)

    all_res = {}
    all_preds = {}

    print("=== 1. Constant Velocity Baselines (Forecasting 8->12) ===")
    cv_res, cv_preds = eval_constant_velocity(te_xy, te_cls)
    all_res["constant_velocity"] = cv_res
    all_preds.update(cv_preds)

    print("\n=== 2. Linear & Cubic Spline Interpolation (Infilling) ===")
    int_res, int_preds = eval_interpolation_infill(te_xy, te_occ, real_int_idx)
    all_res["interpolation"] = int_res
    all_preds.update(int_preds)

    print("\n=== 3. Observed-Subspace k-NN (1-NN & 5-NN) ===")
    knn_res, knn_preds = eval_knn_baselines(
        Z_tr, plus_tr, te_xy, te_wh, te_occ, te_cls, te_man, scaler, real_occ_idx, real_int_idx
    )
    all_res.update(knn_res)
    all_preds.update(knn_preds)

    print("\n=== 4. PyTorch Neural Baselines (MLP & BiGRU: Clean-Imputed vs End-Mask-Trained) ===")
    for arch in ["mlp", "gru"]:
        for regime in ["clean", "end_mask"]:
            t_tr = time.perf_counter()
            model, ep_done, best_vl = train_neural_model(
                arch, regime, Z_tr, tr_cls, tr_man, Z_va, va_cls, va_man, seed=42, epochs=35
            )
            tr_sec = round(time.perf_counter() - t_tr, 2)
            n_res, n_preds = eval_neural_model(
                model, arch, regime, te_xy, te_wh, te_occ, te_cls, te_man, scaler, real_occ_idx, real_int_idx
            )
            n_res["training_info"] = {
                "arch": arch, "regime": regime, "epochs_run": ep_done,
                "best_val_loss": best_vl, "train_sec": tr_sec,
            }
            all_res[f"{arch}_{regime}"] = n_res
            all_preds.update(n_preds)

    all_res["total_wall_sec"] = round(time.perf_counter() - t0, 2)
    out_json = RESULTS_DIR / "baselines_test_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    np.savez_compressed(RESULTS_DIR / "baselines_test_preds.npz", **all_preds)
    print(f"\nDONE! Saved baseline results to {out_json} in {all_res['total_wall_sec']}s")


if __name__ == "__main__":
    main()
