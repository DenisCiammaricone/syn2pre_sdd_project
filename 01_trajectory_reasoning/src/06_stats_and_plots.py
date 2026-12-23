"""Statistical Significance Analysis, Diagnostic Breakdowns, CSV Tables,
and Publication-Grade Figures for the SDD Syn2Pre Study.

Reads:
  - results/sdd_eda.json
  - results/sdd_processed.npz & sdd_processed_meta.json
  - results/ablations_val.json
  - results/syn2pre_test_results.json & syn2pre_test_preds.npz
  - results/baselines_test_results.json & baselines_test_preds.npz

Writes:
  - results/statistical_tests.json
  - results/table_task_a_class.csv
  - results/table_task_a_maneuver.csv
  - results/table_task_b_forecast.csv
  - results/table_task_b_infill.csv
  - figures/fig1_eda_sdd.png ... fig6_task_c_inverse_queries.png
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sdd_features import (
    CLASS_NAMES,
    MANEUVER_NAMES,
    OBS_LEN,
    SEQ_LEN,
    TIME_MASKS,
    FeatureScaler,
    compute_ade_fde,
)

BASE_DIR = Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

EVAL_MASKS = [
    "complete", "early_20", "early_40", "early_60",
    "start_25", "start_50", "center_25", "center_50",
    "end_25", "end_50", "real_occ",
]
ID_MASKS = ["early_20", "early_40", "early_60", "end_25", "end_50"]
OOD_MASKS = ["start_25", "start_50", "center_25", "center_50", "real_occ"]


# =============================================================================
# Statistical Helpers (Pure NumPy + math, exact & fast)
# =============================================================================
def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """Two-sided 95% percentile bootstrap CI and empirical P(diff > 0) for paired differences."""
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_diff": round(float(diff.mean()), 5),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
        "p_gt_zero": round(float((means > 0).mean()), 4),
    }


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact/continuity-corrected McNemar test for paired binary accuracy (A - B)."""
    ca = np.asarray(correct_a, dtype=bool)
    cb = np.asarray(correct_b, dtype=bool)
    b = int((ca & ~cb).sum())  # A right, B wrong
    c = int((~ca & cb).sum())  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        p = 1.0
    elif n_disc <= 40:
        # Exact two-sided binomial p-value
        k = min(b, c)
        total = sum(math.comb(n_disc, i) for i in range(k + 1))
        p = min(1.0, 2.0 * total / (2 ** n_disc))
    else:
        # Continuity-corrected McNemar chi2 with 1 dof -> p = erfc(sqrt(chi2 / 2))
        chi2 = ((abs(b - c) - 1.0) ** 2) / n_disc
        p = math.erfc(math.sqrt(chi2 / 2.0))
    return {"a_only": b, "b_only": c, "p_value": float(p)}


def paired_t_and_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired t-test (large-sample normal approx) and Wilcoxon signed-rank test on (a - b)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    mean_d = float(d.mean())
    std_d = float(d.std(ddof=1)) if n > 1 else 0.0
    if std_d < 1e-12:
        t_p = 1.0
    else:
        z = abs(mean_d) / (std_d / math.sqrt(n))
        t_p = math.erfc(z / math.sqrt(2.0))

    # Wilcoxon signed-rank on nonzero differences
    nz = d[np.abs(d) > 1e-12]
    m = len(nz)
    if m < 5:
        w_p = 1.0
    else:
        abs_nz = np.abs(nz)
        order = np.argsort(abs_nz)
        ranks = np.empty(m, dtype=np.float64)
        ranks[order] = np.arange(1, m + 1, dtype=np.float64)
        w_plus = float(ranks[nz > 0].sum())
        mu = m * (m + 1) / 4.0
        sigma = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
        z_w = abs(w_plus - mu) / max(sigma, 1e-12)
        w_p = math.erfc(z_w / math.sqrt(2.0))

    return {
        "mean_diff": round(mean_d, 4),
        "median_diff": round(float(np.median(d)), 4),
        "paired_t_p": float(t_p),
        "wilcoxon_p": float(w_p),
    }


def fmt_p(p: float) -> str:
    if p < 1e-15:
        return "< 1e-15"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


# =============================================================================
# Main Analysis
# =============================================================================
def run_analysis():
    eda = json.load(open(RES_DIR / "sdd_eda.json"))
    meta = json.load(open(RES_DIR / "sdd_processed_meta.json"))
    abl = json.load(open(RES_DIR / "ablations_val.json"))
    syn = json.load(open(RES_DIR / "syn2pre_test_results.json"))
    bas = json.load(open(RES_DIR / "baselines_test_results.json"))

    data = np.load(RES_DIR / "sdd_processed.npz", allow_pickle=True)
    sp = np.load(RES_DIR / "syn2pre_test_preds.npz", allow_pickle=True)
    bp = np.load(RES_DIR / "baselines_test_preds.npz", allow_pickle=True)

    te_xy = data["test_xy"]
    te_wh = data["test_wh"]
    te_occ = data["test_occ"]
    te_cls = data["test_cls"]
    te_man = data["test_man"]
    real_occ_idx = sp["real_occ_idx"]
    real_int_idx = sp["real_occ_interior_idx"]
    fut_mask = ~TIME_MASKS["forecast_8_12"]

    # ------------------------------------------------------------------
    # 1. Per-sample Forecast ADE/FDE arrays for Syn2Pre
    # ------------------------------------------------------------------
    n_test = len(te_xy)
    syn_fore_raw_ade = np.empty(n_test, dtype=np.float64)
    syn_fore_anc_ade = np.empty(n_test, dtype=np.float64)
    syn_fore_anc_fde = np.empty(n_test, dtype=np.float64)
    syn_fix_anc_ade = np.empty(n_test, dtype=np.float64)

    for i in range(n_test):
        a, _, _ = compute_ade_fde(sp["adaptive_forecast_xy_mean"][i], te_xy[i], fut_mask)
        syn_fore_raw_ade[i] = a
        aa, fa, _ = compute_ade_fde(sp["adaptive_forecast_xy_mean_anc"][i], te_xy[i], fut_mask)
        syn_fore_anc_ade[i] = aa
        syn_fore_anc_fde[i] = fa
        af, _, _ = compute_ade_fde(sp["fixed_forecast_xy_mean_anc"][i], te_xy[i], fut_mask)
        syn_fix_anc_ade[i] = af

    syn_top20_anc_ade = sp["adaptive_forecast_best20"][:, 2].astype(np.float64)
    syn_top20_anc_fde = sp["adaptive_forecast_best20"][:, 3].astype(np.float64)

    # ------------------------------------------------------------------
    # 2. Paired Statistical Tests
    # ------------------------------------------------------------------
    stat_tests = {
        "forecast_all_ade_paired": {},
        "forecast_ped_ade_paired": {},
        "infill_center50_ade_paired": {},
        "infill_real_int_ade_paired": {},
        "classification_ood_paired": {},
        "classification_id_paired": {},
        "adaptive_vs_fixed_T": {},
        "maneuver_breakdowns": {},
    }

    # Helper: gather pooled OOD & ID correctness vectors across masks
    def get_pred_cls_man(model_key: str, mname: str):
        if model_key in ("syn_adaptive", "syn_fixed"):
            pref = "adaptive" if model_key == "syn_adaptive" else "fixed"
            cp = np.argmax(sp[f"{pref}_{mname}_cls_prob"], axis=1)
            mp_ = np.argmax(sp[f"{pref}_{mname}_man_prob"], axis=1)
        else:
            cp = bp[f"{model_key}_{mname}_cls_pred"]
            mp_ = bp[f"{model_key}_{mname}_man_pred"]
        y_c = te_cls[real_occ_idx] if mname == "real_occ" else te_cls
        y_m = te_man[real_occ_idx] if mname == "real_occ" else te_man
        return (cp == y_c), (mp_ == y_m)

    def pooled_correct(model_key: str, mask_list: list[str]):
        cs, ms = [], []
        for m in mask_list:
            c, mn = get_pred_cls_man(model_key, m)
            cs.append(c); ms.append(mn)
        return np.concatenate(cs), np.concatenate(ms)

    # Classification OOD & ID paired tests (Syn2Pre Adaptive vs each competitor)
    syn_ood_c, syn_ood_m = pooled_correct("syn_adaptive", OOD_MASKS)
    syn_id_c, syn_id_m = pooled_correct("syn_adaptive", ID_MASKS)

    for comp in ["syn_fixed", "knn1", "knn5", "mlp_clean", "mlp_end_mask", "gru_clean", "gru_end_mask"]:
        c_ood, m_ood = pooled_correct(comp, OOD_MASKS)
        stat_tests["classification_ood_paired"][f"syn_adaptive_vs_{comp}"] = {
            "class_acc_syn": round(float(syn_ood_c.mean()), 5),
            "class_acc_comp": round(float(c_ood.mean()), 5),
            "class_diff_pp": round(100.0 * float(syn_ood_c.mean() - c_ood.mean()), 3),
            "class_boot": paired_bootstrap_ci(100.0 * (syn_ood_c.astype(float) - c_ood.astype(float))),
            "class_mcnemar": mcnemar_test(syn_ood_c, c_ood),
            "man_acc_syn": round(float(syn_ood_m.mean()), 5),
            "man_acc_comp": round(float(m_ood.mean()), 5),
            "man_diff_pp": round(100.0 * float(syn_ood_m.mean() - m_ood.mean()), 3),
            "man_boot": paired_bootstrap_ci(100.0 * (syn_ood_m.astype(float) - m_ood.astype(float))),
            "man_mcnemar": mcnemar_test(syn_ood_m, m_ood),
        }

        c_id, m_id = pooled_correct(comp, ID_MASKS)
        stat_tests["classification_id_paired"][f"syn_adaptive_vs_{comp}"] = {
            "class_acc_syn": round(float(syn_id_c.mean()), 5),
            "class_acc_comp": round(float(c_id.mean()), 5),
            "class_diff_pp": round(100.0 * float(syn_id_c.mean() - c_id.mean()), 3),
            "class_mcnemar": mcnemar_test(syn_id_c, c_id),
            "man_acc_syn": round(float(syn_id_m.mean()), 5),
            "man_acc_comp": round(float(m_id.mean()), 5),
            "man_diff_pp": round(100.0 * float(syn_id_m.mean() - m_id.mean()), 3),
            "man_mcnemar": mcnemar_test(syn_id_m, m_id),
        }

    # Forecasting paired tests (negative diff = Syn2Pre has LOWER error!)
    fore_competitors = {
        "syn_fixed_mean_anc": syn_fix_anc_ade,
        "cv_last_step": bp["cv_last_step_ade"].astype(np.float64),
        "cv_smooth_3step": bp["cv_smooth_3step_ade"].astype(np.float64),
        "knn1_anc": bp["knn1_fore_anc_ade"].astype(np.float64),
        "knn5_anc": bp["knn5_fore_anc_ade"].astype(np.float64),
        "mlp_clean_anc": bp["mlp_clean_fore_anc_ade"].astype(np.float64),
        "mlp_end_mask_anc": bp["mlp_end_mask_fore_anc_ade"].astype(np.float64),
        "gru_clean_anc": bp["gru_clean_fore_anc_ade"].astype(np.float64),
        "gru_end_mask_anc": bp["gru_end_mask_fore_anc_ade"].astype(np.float64),
    }
    ped_m = (te_cls == 0)
    for cname, arr in fore_competitors.items():
        stat_tests["forecast_all_ade_paired"][f"syn_mean_anc_vs_{cname}"] = {
            "boot": paired_bootstrap_ci(syn_fore_anc_ade - arr),
            "tests": paired_t_and_wilcoxon(syn_fore_anc_ade, arr),
        }
        stat_tests["forecast_all_ade_paired"][f"syn_top20_anc_vs_{cname}"] = {
            "boot": paired_bootstrap_ci(syn_top20_anc_ade - arr),
            "tests": paired_t_and_wilcoxon(syn_top20_anc_ade, arr),
        }
        stat_tests["forecast_ped_ade_paired"][f"syn_top20_anc_vs_{cname}"] = {
            "boot": paired_bootstrap_ci(syn_top20_anc_ade[ped_m] - arr[ped_m]),
            "tests": paired_t_and_wilcoxon(syn_top20_anc_ade[ped_m], arr[ped_m]),
        }

    # Infilling paired tests (center_50 & real_occ_interior)
    syn_c50 = sp["adaptive_center_50_ade_mean"].astype(np.float64)
    syn_c50_fix = sp["fixed_center_50_ade_mean"].astype(np.float64)
    for cname, arr in {
        "syn_fixed": syn_c50_fix,
        "interp_linear": bp["interp_linear_center_50_ade"].astype(np.float64),
        "interp_cubic": bp["interp_cubic_center_50_ade"].astype(np.float64),
        "knn1": bp["knn1_center_50_ade"].astype(np.float64),
        "knn5": bp["knn5_center_50_ade"].astype(np.float64),
        "mlp_clean": bp["mlp_clean_center_50_ade"].astype(np.float64),
        "mlp_end_mask": bp["mlp_end_mask_center_50_ade"].astype(np.float64),
        "gru_clean": bp["gru_clean_center_50_ade"].astype(np.float64),
        "gru_end_mask": bp["gru_end_mask_center_50_ade"].astype(np.float64),
    }.items():
        stat_tests["infill_center50_ade_paired"][f"syn_adaptive_vs_{cname}"] = {
            "boot": paired_bootstrap_ci(syn_c50 - arr),
            "tests": paired_t_and_wilcoxon(syn_c50, arr),
        }

    syn_ri = sp["adaptive_real_occ_int_ade"].astype(np.float64)
    syn_ri_fix = sp["fixed_real_occ_int_ade"].astype(np.float64)
    for cname, arr in {
        "syn_fixed": syn_ri_fix,
        "interp_linear": bp["interp_linear_real_occ_interior_ade"].astype(np.float64),
        "interp_cubic": bp["interp_cubic_real_occ_interior_ade"].astype(np.float64),
        "knn1": bp["knn1_real_occ_int_ade"].astype(np.float64),
        "knn5": bp["knn5_real_occ_int_ade"].astype(np.float64),
        "mlp_clean": bp["mlp_clean_real_occ_int_ade"].astype(np.float64),
        "mlp_end_mask": bp["mlp_end_mask_real_occ_int_ade"].astype(np.float64),
        "gru_clean": bp["gru_clean_real_occ_int_ade"].astype(np.float64),
        "gru_end_mask": bp["gru_end_mask_real_occ_int_ade"].astype(np.float64),
    }.items():
        stat_tests["infill_real_int_ade_paired"][f"syn_adaptive_vs_{cname}"] = {
            "boot": paired_bootstrap_ci(syn_ri - arr),
            "tests": paired_t_and_wilcoxon(syn_ri, arr),
        }

    # ------------------------------------------------------------------
    # 3. Diagnostic Breakdown by Maneuver Type (Forecasting & Infilling!)
    # ------------------------------------------------------------------
    fore_by_man = {}
    c50_by_man = {}
    for mi, mname in enumerate(MANEUVER_NAMES):
        mm = (te_man == mi)
        fore_by_man[mname] = {
            "n": int(mm.sum()),
            "syn_mean_anc": round(float(syn_fore_anc_ade[mm].mean()), 2),
            "syn_top20_anc": round(float(syn_top20_anc_ade[mm].mean()), 2),
            "cv_smooth_3step": round(float(bp["cv_smooth_3step_ade"][mm].mean()), 2),
            "gru_end_mask": round(float(bp["gru_end_mask_fore_anc_ade"][mm].mean()), 2),
            "mlp_end_mask": round(float(bp["mlp_end_mask_fore_anc_ade"][mm].mean()), 2),
            "mlp_clean": round(float(bp["mlp_clean_fore_anc_ade"][mm].mean()), 2),
        }
        c50_by_man[mname] = {
            "n": int(mm.sum()),
            "syn_adaptive": round(float(syn_c50[mm].mean()), 2),
            "interp_linear": round(float(bp["interp_linear_center_50_ade"][mm].mean()), 2),
            "interp_cubic": round(float(bp["interp_cubic_center_50_ade"][mm].mean()), 2),
            "knn5": round(float(bp["knn5_center_50_ade"][mm].mean()), 2),
            "mlp_end_mask": round(float(bp["mlp_end_mask_center_50_ade"][mm].mean()), 2),
            "gru_end_mask": round(float(bp["gru_end_mask_center_50_ade"][mm].mean()), 2),
            "mlp_clean": round(float(bp["mlp_clean_center_50_ade"][mm].mean()), 2),
        }
    stat_tests["maneuver_breakdowns"] = {
        "forecast_ade_by_maneuver": fore_by_man,
        "center50_infill_ade_by_maneuver": c50_by_man,
    }

    with open(RES_DIR / "statistical_tests.json", "w", encoding="utf-8") as f:
        json.dump(stat_tests, f, indent=2)

    # Print headline statistical summaries
    print("=== FORECASTING ADE BY MANEUVER (px) ===")
    for mn, r in fore_by_man.items():
        print(
            f"  {mn:11s} (n={r['n']:4d}): CV={r['cv_smooth_3step']:6.2f} | "
            f"GRU_end={r['gru_end_mask']:6.2f} | Syn_mean={r['syn_mean_anc']:6.2f} | "
            f"Syn_top20={r['syn_top20_anc']:6.2f}"
        )
    print("\n=== CENTER-50 INFILLING ADE BY MANEUVER (px) ===")
    for mn, r in c50_by_man.items():
        print(
            f"  {mn:11s} (n={r['n']:4d}): Lin={r['interp_linear']:5.2f} Cub={r['interp_cubic']:5.2f} | "
            f"Syn={r['syn_adaptive']:5.2f} | MLP_end={r['mlp_end_mask']:5.2f} GRU_end={r['gru_end_mask']:5.2f}"
        )
    print("\n=== OOD CLASSIFICATION PAIRED TESTS (Syn2Pre Adaptive vs Competitors) ===")
    for k, v in stat_tests["classification_ood_paired"].items():
        print(
            f"  {k:32s} | Cls diff={v['class_diff_pp']:+6.2f} pp (p={fmt_p(v['class_mcnemar']['p_value'])}) | "
            f"Man diff={v['man_diff_pp']:+6.2f} pp (p={fmt_p(v['man_mcnemar']['p_value'])})"
        )

    # ------------------------------------------------------------------
    # 4. Save clean CSV Summary Tables
    # ------------------------------------------------------------------
    models_a = [
        ("Syn2Pre (Adap T)", syn["task_a"]["adaptive"]),
        ("Syn2Pre (Fixed T)", syn["task_a"]["fixed"]),
        ("1-NN (obs)", bas["knn1"]["task_a"]),
        ("5-NN (obs)", bas["knn5"]["task_a"]),
        ("MLP Clean (imp)", bas["mlp_clean"]["task_a"]),
        ("MLP End-Mask", bas["mlp_end_mask"]["task_a"]),
        ("BiGRU Clean (imp)", bas["gru_clean"]["task_a"]),
        ("BiGRU End-Mask", bas["gru_end_mask"]["task_a"]),
    ]
    for metric_key, fname in [("cls_acc", "table_task_a_class.csv"), ("man_acc", "table_task_a_maneuver.csv")]:
        with open(RES_DIR / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Model"] + EVAL_MASKS + ["ID_Avg", "OOD_Avg"])
            for mlabel, d_m in models_a:
                vals = [round(100.0 * d_m[mk][metric_key], 2) for mk in EVAL_MASKS]
                id_avg = round(100.0 * float(np.mean([d_m[mk][metric_key] for mk in ID_MASKS])), 2)
                ood_avg = round(100.0 * float(np.mean([d_m[mk][metric_key] for mk in OOD_MASKS])), 2)
                w.writerow([mlabel] + vals + [id_avg, ood_avg])

    with open(RES_DIR / "table_task_b_forecast.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Mode", "All_ADE", "All_FDE", "Ped_ADE", "Ped_FDE", "Bik_ADE"])
        sa = syn["task_b_forecast"]["adaptive"]
        sf = syn["task_b_forecast"]["fixed"]
        w.writerow(["Syn2Pre (Adap T) mean raw", "K=1", sa["all"]["mean_raw"]["ADE1"], sa["all"]["mean_raw"]["FDE1"], sa["pedestrian"]["mean_raw"]["ADE1"], sa["pedestrian"]["mean_raw"]["FDE1"], sa["biker"]["mean_raw"]["ADE1"]])
        w.writerow(["Syn2Pre (Adap T) mean anc", "K=1", sa["all"]["mean_anc_t7"]["ADE1"], sa["all"]["mean_anc_t7"]["FDE1"], sa["pedestrian"]["mean_anc_t7"]["ADE1"], sa["pedestrian"]["mean_anc_t7"]["FDE1"], sa["biker"]["mean_anc_t7"]["ADE1"]])
        w.writerow(["Syn2Pre (Adap T) map anc", "K=1", sa["all"]["map_anc_t7"]["ADE1"], sa["all"]["map_anc_t7"]["FDE1"], sa["pedestrian"]["map_anc_t7"]["ADE1"], sa["pedestrian"]["map_anc_t7"]["FDE1"], sa["biker"]["map_anc_t7"]["ADE1"]])
        w.writerow(["Syn2Pre (Fixed T) mean anc", "K=1", sf["all"]["mean_anc_t7"]["ADE1"], sf["all"]["mean_anc_t7"]["FDE1"], sf["pedestrian"]["mean_anc_t7"]["ADE1"], sf["pedestrian"]["mean_anc_t7"]["FDE1"], sf["biker"]["mean_anc_t7"]["ADE1"]])
        w.writerow(["Syn2Pre Top-20 raw", "K=20", sa["all"]["top20_raw"]["minADE20"], sa["all"]["top20_raw"]["minFDE20"], sa["pedestrian"]["top20_raw"]["minADE20"], sa["pedestrian"]["top20_raw"]["minFDE20"], sa["biker"]["top20_raw"]["minADE20"]])
        w.writerow(["Syn2Pre Top-20 anc", "K=20", sa["all"]["top20_anc_t7"]["minADE20"], sa["all"]["top20_anc_t7"]["minFDE20"], sa["pedestrian"]["top20_anc_t7"]["minADE20"], sa["pedestrian"]["top20_anc_t7"]["minFDE20"], sa["biker"]["top20_anc_t7"]["minADE20"]])
        w.writerow(["Syn2Pre Samp-20 anc", "K=20", sa["all"]["samp20_anc_t7"]["minADE20"], sa["all"]["samp20_anc_t7"]["minFDE20"], sa["pedestrian"]["samp20_anc_t7"]["minADE20"], sa["pedestrian"]["samp20_anc_t7"]["minFDE20"], sa["biker"]["samp20_anc_t7"]["minADE20"]])
        w.writerow(["Syn2Pre Div-20 anc", "K=20", sa["all"]["div20_anc_t7"]["minADE20"], sa["all"]["div20_anc_t7"]["minFDE20"], sa["pedestrian"]["div20_anc_t7"]["minADE20"], sa["pedestrian"]["div20_anc_t7"]["minFDE20"], sa["biker"]["div20_anc_t7"]["minADE20"]])
        for cvk, lbl in [("cv_last_step", "CV (last-step)"), ("cv_smooth_3step", "CV (smooth 3-step)")]:
            c = bas["constant_velocity"][cvk]
            w.writerow([lbl, "K=1", c["all"]["ADE1"], c["all"]["FDE1"], c["pedestrian"]["ADE1"], c["pedestrian"]["FDE1"], c["biker"]["ADE1"]])
        for bk, lbl in [("knn1", "1-NN anc"), ("knn5", "5-NN anc"), ("mlp_clean", "MLP Clean anc"), ("mlp_end_mask", "MLP End-Mask anc"), ("gru_clean", "BiGRU Clean anc"), ("gru_end_mask", "BiGRU End-Mask anc")]:
            b = bas[bk]["task_b_forecast"]
            w.writerow([lbl, "K=1", b["all_anc_t7"]["ADE1"], b["all_anc_t7"]["FDE1"], b["ped_anc_t7"]["ADE1"], b["ped_anc_t7"]["FDE1"], b["bik_anc_t7"]["ADE1"]])

    with open(RES_DIR / "table_task_b_infill.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Center25_ADE", "Center25_RMSE", "Center50_ADE", "Center50_RMSE", "RealInt57_ADE", "RealInt57_RMSE"])
        for lbl, d_in in [
            ("Syn2Pre (Adap T) mean", {k: syn["task_b_infill"]["adaptive"][k]["mean"] for k in ("center_25", "center_50", "real_occ_interior")}),
            ("Syn2Pre (Fixed T) mean", {k: syn["task_b_infill"]["fixed"][k]["mean"] for k in ("center_25", "center_50", "real_occ_interior")}),
            ("Linear Interp", bas["interpolation"]["linear"]),
            ("Cubic Spline Interp", bas["interpolation"]["cubic"]),
            ("1-NN (obs)", bas["knn1"]["task_b_infill"]),
            ("5-NN (obs)", bas["knn5"]["task_b_infill"]),
            ("MLP Clean (imp)", bas["mlp_clean"]["task_b_infill"]),
            ("MLP End-Mask (OOD)", bas["mlp_end_mask"]["task_b_infill"]),
            ("BiGRU Clean (imp)", bas["gru_clean"]["task_b_infill"]),
            ("BiGRU End-Mask (OOD)", bas["gru_end_mask"]["task_b_infill"]),
        ]:
            w.writerow([
                lbl,
                d_in["center_25"]["ADE"], d_in["center_25"]["RMSE"],
                d_in["center_50"]["ADE"], d_in["center_50"]["RMSE"],
                d_in["real_occ_interior"]["ADE"], d_in["real_occ_interior"]["RMSE"],
            ])

    # ------------------------------------------------------------------
    # 5. Publication-Grade Figures
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 160,
    })

    # --- FIG 1: SDD EDA ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    # (a) Class distribution across splits (log scale for rare classes)
    x = np.arange(len(CLASS_NAMES))
    w_bar = 0.26
    for si, (sp_n, col) in enumerate([("train", "#2563eb"), ("val", "#f59e0b"), ("test", "#10b981")]):
        cnts = [meta["splits"][sp_n]["class_counts"][c] for c in CLASS_NAMES]
        axes[0].bar(x + (si - 1) * w_bar, cnts, width=w_bar, label=f"{sp_n.capitalize()} ({meta['splits'][sp_n]['num_windows']:,})", color=col)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CLASS_NAMES, rotation=22, ha="right")
    axes[0].set_ylabel("20-step Windows (log scale)")
    axes[0].set_title("(a) Object Class Distribution (TrajNet Split)")
    axes[0].legend(fontsize=8)

    # (b) Maneuver distribution across splits (% within split)
    xm = np.arange(len(MANEUVER_NAMES))
    for si, (sp_n, col) in enumerate([("train", "#2563eb"), ("val", "#f59e0b"), ("test", "#10b981")]):
        tot = meta["splits"][sp_n]["num_windows"]
        pcts = [100.0 * meta["splits"][sp_n]["maneuver_counts"][m] / tot for m in MANEUVER_NAMES]
        axes[1].bar(xm + (si - 1) * w_bar, pcts, width=w_bar, label=sp_n.capitalize(), color=col)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(MANEUVER_NAMES, rotation=18, ha="right")
    axes[1].set_ylabel("Share of Windows (%)")
    axes[1].set_title("(b) Kinematic Maneuver Distribution")
    axes[1].legend(fontsize=8)

    # (c) Per-scene tracks & occlusion percentage
    scenes = eda["scenes"]
    xs = np.arange(len(scenes))
    s_tracks = [eda["scene_stats"][s]["num_tracks"] for s in scenes]
    s_occ = [eda["scene_stats"][s]["occluded_pct"] for s in scenes]
    ax2 = axes[2]
    bars = ax2.bar(xs, s_tracks, color="#64748b", alpha=0.82, label="Total Tracks")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(scenes, rotation=28, ha="right")
    ax2.set_ylabel("Tracks", color="#334155")
    ax2.set_title("(c) Tracks & Occlusion Rate by Campus Scene")
    ax2_r = ax2.twinx()
    ax2_r.plot(xs, s_occ, "o-", color="#dc2626", lw=2, label="Occluded rows (%)")
    ax2_r.set_ylabel("Occluded Rows (%)", color="#dc2626")
    ax2_r.grid(False)
    # Highlight held-out scenes
    for hi_s in ["little", "quad"]:
        idx_s = scenes.index(hi_s)
        bars[idx_s].set_color("#10b981")
    ax2.text(0.02, 0.92, "Green = 100% Unseen Test Scenes", transform=ax2.transAxes, fontsize=8, color="#059669", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_eda_sdd.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 2: Task A Occlusion Robustness & OOD Mask Collapse ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    mask_labels = ["Full", "E20", "E40", "E60", "End25", "End50", "St25", "St50", "Ctr25", "Ctr50", "Real"]
    ordered_masks = ["complete", "early_20", "early_40", "early_60", "end_25", "end_50", "start_25", "start_50", "center_25", "center_50", "real_occ"]
    xm = np.arange(len(ordered_masks))

    plot_series = [
        ("Syn²Pre (Adap T, ZS)", syn["task_a"]["adaptive"], "#2563eb", "o-", 2.4),
        ("Syn²Pre (Fixed T, ZS)", syn["task_a"]["fixed"], "#0ea5e9", "s--", 1.8),
        ("5-NN (obs)", bas["knn5"]["task_a"], "#10b981", "^:", 1.8),
        ("MLP Clean (imp)", bas["mlp_clean"]["task_a"], "#f59e0b", "x--", 1.8),
        ("MLP End-Mask", bas["mlp_end_mask"]["task_a"], "#ea580c", "D-", 2.0),
        ("BiGRU Clean (imp)", bas["gru_clean"]["task_a"], "#a855f7", "+--", 1.8),
        ("BiGRU End-Mask", bas["gru_end_mask"]["task_a"], "#dc2626", "v-", 2.0),
    ]

    for ax, mkey, title in [
        (axes[0], "cls_acc", "(a) Object Class Accuracy Across Occlusion Geometries"),
        (axes[1], "man_acc", "(b) Kinematic Maneuver Accuracy Across Occlusion Geometries"),
    ]:
        # Shaded OOD region (St25..Real)
        ax.axvspan(5.5, 10.5, color="#fee2e2", alpha=0.45, label="OOD Mask Geometries (for End-Mask NN)")
        ax.axvspan(0.5, 5.5, color="#dcfce7", alpha=0.35, label="ID Mask Geometries (for End-Mask NN)")
        for lbl, d_m, col, fmt, lw in plot_series:
            ys = [100.0 * d_m[mk][mkey] for mk in ordered_masks]
            ax.plot(xm, ys, fmt, color=col, lw=lw, markersize=5, label=lbl)
        ax.set_xticks(xm)
        ax.set_xticklabels(mask_labels, rotation=22)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title)
        ax.axvline(5.5, color="#991b1b", ls="--", lw=1.0, alpha=0.7)

    axes[0].set_ylim(68, 95)
    axes[1].set_ylim(58, 99)
    axes[1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_task_a_occlusion_robustness.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 3: Task B Forecasting & Infilling Benchmarks ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.9))
    # (a) Forecasting ADE (All vs Pedestrian)
    f_models = [
        "Syn²Pre\nTop-20", "Syn²Pre\nDiv-20", "CV\nSmooth3", "BiGRU\nEnd-Mask",
        "MLP\nEnd-Mask", "5-NN\n(obs)", "Syn²Pre\nMean", "MLP\nClean", "BiGRU\nClean"
    ]
    sa = syn["task_b_forecast"]["adaptive"]
    all_ades = [
        sa["all"]["top20_anc_t7"]["minADE20"],
        sa["all"]["div20_anc_t7"]["minADE20"],
        bas["constant_velocity"]["cv_smooth_3step"]["all"]["ADE1"],
        bas["gru_end_mask"]["task_b_forecast"]["all_anc_t7"]["ADE1"],
        bas["mlp_end_mask"]["task_b_forecast"]["all_anc_t7"]["ADE1"],
        bas["knn5"]["task_b_forecast"]["all_anc_t7"]["ADE1"],
        sa["all"]["mean_anc_t7"]["ADE1"],
        bas["mlp_clean"]["task_b_forecast"]["all_anc_t7"]["ADE1"],
        bas["gru_clean"]["task_b_forecast"]["all_anc_t7"]["ADE1"],
    ]
    ped_ades = [
        sa["pedestrian"]["top20_anc_t7"]["minADE20"],
        sa["pedestrian"]["div20_anc_t7"]["minADE20"],
        bas["constant_velocity"]["cv_smooth_3step"]["pedestrian"]["ADE1"],
        bas["gru_end_mask"]["task_b_forecast"]["ped_anc_t7"]["ADE1"],
        bas["mlp_end_mask"]["task_b_forecast"]["ped_anc_t7"]["ADE1"],
        bas["knn5"]["task_b_forecast"]["ped_anc_t7"]["ADE1"],
        sa["pedestrian"]["mean_anc_t7"]["ADE1"],
        bas["mlp_clean"]["task_b_forecast"]["ped_anc_t7"]["ADE1"],
        bas["gru_clean"]["task_b_forecast"]["ped_anc_t7"]["ADE1"],
    ]
    xf = np.arange(len(f_models))
    axes[0].bar(xf - 0.19, all_ades, width=0.38, label="All Classes (N=3,969)", color="#2563eb")
    axes[0].bar(xf + 0.19, ped_ades, width=0.38, label="Pedestrian Only (N=3,022)", color="#10b981")
    # Literature reference lines (Pedestrian K=20 TrajNet benchmarks)
    axes[0].axhline(9.96, color="#7c3aed", ls="--", lw=1.2, label="Lit. PECNet K=20 (9.96 px)")
    axes[0].axhline(7.85, color="#dc2626", ls=":", lw=1.3, label="Lit. Y-Net K=20 (7.85 px)")
    axes[0].set_xticks(xf)
    axes[0].set_xticklabels(f_models, fontsize=8)
    axes[0].set_ylabel("Forecasting ADE (native pixels, ↓ better)")
    axes[0].set_title("(a) Standard SDD Forecasting (8→12 steps, 4.8 s)")
    axes[0].set_ylim(0, 128)
    for i, (va, vp) in enumerate(zip(all_ades, ped_ades)):
        axes[0].text(i - 0.19, va + 1.5, f"{va:.1f}", ha="center", va="bottom", fontsize=7, color="#1e3a8a")
        axes[0].text(i + 0.19, vp + 1.5, f"{vp:.1f}", ha="center", va="bottom", fontsize=7, color="#065f46")
    axes[0].legend(fontsize=7.5, loc="upper left")

    # (b) Infilling ADE across Center-25, Center-50, Real Interior (N=57)
    inf_models = ["Linear\nInterp", "Cubic\nInterp", "5-NN\n(obs)", "Syn²Pre\n(Adap T)", "MLP\nEnd(OOD)", "BiGRU\nEnd(OOD)", "MLP\nClean", "BiGRU\nClean"]
    c25_v = [
        bas["interpolation"]["linear"]["center_25"]["ADE"],
        bas["interpolation"]["cubic"]["center_25"]["ADE"],
        bas["knn5"]["task_b_infill"]["center_25"]["ADE"],
        syn["task_b_infill"]["adaptive"]["center_25"]["mean"]["ADE"],
        bas["mlp_end_mask"]["task_b_infill"]["center_25"]["ADE"],
        bas["gru_end_mask"]["task_b_infill"]["center_25"]["ADE"],
        bas["mlp_clean"]["task_b_infill"]["center_25"]["ADE"],
        bas["gru_clean"]["task_b_infill"]["center_25"]["ADE"],
    ]
    c50_v = [
        bas["interpolation"]["linear"]["center_50"]["ADE"],
        bas["interpolation"]["cubic"]["center_50"]["ADE"],
        bas["knn5"]["task_b_infill"]["center_50"]["ADE"],
        syn["task_b_infill"]["adaptive"]["center_50"]["mean"]["ADE"],
        bas["mlp_end_mask"]["task_b_infill"]["center_50"]["ADE"],
        bas["gru_end_mask"]["task_b_infill"]["center_50"]["ADE"],
        bas["mlp_clean"]["task_b_infill"]["center_50"]["ADE"],
        bas["gru_clean"]["task_b_infill"]["center_50"]["ADE"],
    ]
    ri_v = [
        bas["interpolation"]["linear"]["real_occ_interior"]["ADE"],
        bas["interpolation"]["cubic"]["real_occ_interior"]["ADE"],
        bas["knn5"]["task_b_infill"]["real_occ_interior"]["ADE"],
        syn["task_b_infill"]["adaptive"]["real_occ_interior"]["mean"]["ADE"],
        bas["mlp_end_mask"]["task_b_infill"]["real_occ_interior"]["ADE"],
        bas["gru_end_mask"]["task_b_infill"]["real_occ_interior"]["ADE"],
        bas["mlp_clean"]["task_b_infill"]["real_occ_interior"]["ADE"],
        bas["gru_clean"]["task_b_infill"]["real_occ_interior"]["ADE"],
    ]
    xi = np.arange(len(inf_models))
    wb = 0.26
    axes[1].bar(xi - wb, c25_v, width=wb, label="Center-25% (5 steps)", color="#38bdf8")
    axes[1].bar(xi, c50_v, width=wb, label="Center-50% (10 steps)", color="#2563eb")
    axes[1].bar(xi + wb, ri_v, width=wb, label="Real Occluded Interior (N=57)", color="#dc2626")
    axes[1].set_xticks(xi)
    axes[1].set_xticklabels(inf_models, fontsize=8)
    axes[1].set_ylabel("Infilling ADE on Missing Frames (px, ↓ better)")
    axes[1].set_title("(b) Central & Real Occlusion Infilling (OOD for End-Mask NN)")
    axes[1].legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_task_b_forecast_infill.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 4: Validation Ablations (Representation, Temperature, Memory Size N) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    # (a) Representation ablation
    r_keys = ["trans_no_bbox", "rot_no_bbox", "rot_bbox_bal", "rot_bbox_raw"]
    r_lbls = ["Trans\n(76d)", "Rot\n(76d)", "Rot+BB\nw=0.35", "Rot+BB\nw=1.00"]
    xr = np.arange(len(r_keys))
    fore_r = [abl["representation_ablation"][k]["forecast_8_12"]["ade_mean"] for k in r_keys]
    c50_r = [abl["representation_ablation"][k]["center_50"]["ade_mean"] for k in r_keys]
    axes[0].bar(xr - 0.18, fore_r, width=0.36, label="Forecast ADE1 (px)", color="#2563eb")
    axes[0].bar(xr + 0.18, c50_r, width=0.36, label="Center-50 ADE (px)", color="#10b981")
    axes[0].set_xticks(xr)
    axes[0].set_xticklabels(r_lbls)
    axes[0].set_ylabel("Validation ADE (px, ↓ better)")
    axes[0].set_title("(a) Representation Ablation")
    axes[0].legend(fontsize=8)

    # (b) Fixed T vs Adaptive T_eff = T0 * |M|/d
    tg = abl["temperature_ablation"]["T_grid"]
    fix_fore = [abl["temperature_ablation"]["fixed"][str(t)]["forecast_8_12"]["ade_mean"] for t in tg]
    adp_fore = [abl["temperature_ablation"]["adaptive"][str(t)]["forecast_8_12"]["ade_mean"] for t in tg]
    fix_c50 = [abl["temperature_ablation"]["fixed"][str(t)]["center_50"]["ade_mean"] for t in tg]
    adp_c50 = [abl["temperature_ablation"]["adaptive"][str(t)]["center_50"]["ade_mean"] for t in tg]
    axes[1].semilogx(tg, fix_fore, "o--", color="#dc2626", lw=1.8, label="Forecast ADE (Fixed T)")
    axes[1].semilogx(tg, adp_fore, "o-", color="#2563eb", lw=2.2, label="Forecast ADE (Adaptive T)")
    axes[1].semilogx(tg, fix_c50, "s--", color="#f59e0b", lw=1.8, label="Center-50 ADE (Fixed T)")
    axes[1].semilogx(tg, adp_c50, "s-", color="#10b981", lw=2.2, label="Center-50 ADE (Adaptive T)")
    axes[1].axvline(1.0, color="#334155", ls=":", lw=1.2, label="Selected T0=1.0")
    axes[1].set_xlabel("Base Temperature T0 (log scale)")
    axes[1].set_ylabel("Validation ADE (px, ↓ better)")
    axes[1].set_title("(b) Fixed T vs Adaptive T_eff = T0·|M|/d")
    axes[1].legend(fontsize=7.5)

    # (c) Memory Size N vs ADE & Latency
    mems = abl["memory_size_ablation"]
    ns = [m["N_witnesses"] for m in mems]
    lats = [m["latency_ms_per_query"] for m in mems]
    f_ades = [m["forecast_ade_mean"] for m in mems]
    m20_ades = [m["forecast_minADE20_top20"] for m in mems]
    c50_ades = [m["center50_ade_mean"] for m in mems]
    axc = axes[2]
    axc.semilogx(ns, f_ades, "o-", color="#2563eb", lw=2, label="Forecast ADE1")
    axc.semilogx(ns, m20_ades, "s-", color="#7c3aed", lw=2, label="Forecast minADE20")
    axc.semilogx(ns, c50_ades, "^-", color="#10b981", lw=2, label="Center-50 ADE")
    axc.set_xlabel("Witness Memory Size N (log scale)")
    axc.set_ylabel("Validation ADE (px, ↓ better)")
    axc.set_title("(c) Memory Size N: Accuracy vs Latency")
    axc_r = axc.twinx()
    axc_r.semilogx(ns, lats, "d--", color="#dc2626", lw=1.8, label="Core.execute() ms/query")
    axc_r.set_ylabel("Latency (ms/query)", color="#dc2626")
    axc_r.grid(False)
    lines1, labels1 = axc.get_legend_handles_labels()
    lines2, labels2 = axc_r.get_legend_handles_labels()
    axc.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="center right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_ablations.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 5: Qualitative Trajectory Examples (Forecasting + Infilling + Real Occlusion) ---
    # Reconstruct top-20 witnesses for 3 illustrative forecasting test cases (straight, turn, biker)
    tr_xy, tr_wh = data["train_xy"], data["train_wh"]
    scaler = FeatureScaler.fit(tr_xy, tr_wh, align_rot=True, use_bbox=True, bbox_weight=0.35)
    Z_tr, _ = scaler.transform_dataset_complete(tr_xy, tr_wh)

    # Pick 3 illustrative forecasting examples:
    # 1) Pedestrian turn_left where Syn2Pre top-20 beats CV strongly
    # 2) Pedestrian turn_right where Syn2Pre top-20 beats CV strongly
    # 3) Biker moving fast with multimodal fork
    cv_ade = bp["cv_smooth_3step_ade"]
    gain = cv_ade - syn_top20_anc_ade

    cand_tl = np.flatnonzero((te_cls == 0) & (te_man == 2) & (cv_ade > 30) & (syn_top20_anc_ade < 15))
    idx_f1 = int(cand_tl[np.argmax(gain[cand_tl])]) if len(cand_tl) else int(np.flatnonzero(te_man == 2)[0])
    cand_tr = np.flatnonzero((te_cls == 0) & (te_man == 3) & (cv_ade > 30) & (syn_top20_anc_ade < 15))
    idx_f2 = int(cand_tr[np.argmax(gain[cand_tr])]) if len(cand_tr) else int(np.flatnonzero(te_man == 3)[0])
    cand_bk = np.flatnonzero((te_cls == 1) & (te_man == 2) & (cv_ade > 40) & (syn_top20_anc_ade < 25))
    idx_f3 = int(cand_bk[np.argmax(gain[cand_bk])]) if len(cand_bk) else int(np.flatnonzero(te_cls == 1)[0])

    # Pick 3 illustrative infilling examples:
    # 1) Center-50 turn_left (Syn2Pre beats GRU_end_mask OOD)
    # 2) Center-50 u_turn (nonlinear curve!)
    # 3) Real occluded interior trajectory (N=57)
    cand_c1 = np.flatnonzero((te_man == 2) & (syn_c50 < 12) & (bp["gru_end_mask_center_50_ade"] > 20))
    idx_i1 = int(cand_c1[0]) if len(cand_c1) else int(np.flatnonzero(te_man == 2)[0])
    cand_c2 = np.flatnonzero((te_man == 4) & (syn_c50 < 18))
    idx_i2 = int(cand_c2[0]) if len(cand_c2) else int(np.flatnonzero(te_man == 4)[0])
    # Best illustrative real interior occlusion with >= 3 occluded steps
    real_occ_lens = np.array([int(te_occ[g].sum()) for g in real_int_idx])
    cand_ri = np.flatnonzero((real_occ_lens >= 3) & (syn_ri < 25) & (bp["gru_end_mask_real_occ_int_ade"] > syn_ri + 5))
    li_ri = int(cand_ri[0]) if len(cand_ri) else int(np.argmax(real_occ_lens >= 2))
    idx_i3 = int(real_int_idx[li_ri])

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.0))
    obs_f = TIME_MASKS["forecast_8_12"]

    for ax, idx, tag in [
        (axes[0, 0], idx_f1, "Forecast: Ped Turn-Left"),
        (axes[0, 1], idx_f2, "Forecast: Ped Turn-Right"),
        (axes[0, 2], idx_f3, "Forecast: Biker Turn"),
    ]:
        true_xy = te_xy[idx]
        # Compute top-20 witnesses for fan visualization
        z, fm, info = scaler.encode_query(true_xy, te_wh[idx], obs_f)
        yy = Z_tr[:, fm]; vv = z[fm]
        d2 = np.maximum(0.0, (yy * yy).sum(1) + float(vv @ vv) - 2.0 * (yy @ vv))
        top20 = np.argpartition(d2, 20)[:20]
        anc_xy = true_xy[OBS_LEN - 1]
        for k_i, wi in enumerate(top20):
            rc = scaler.decode_positions_to_pixels(Z_tr[wi], info, OBS_LEN - 1, anc_xy)
            ax.plot(rc[OBS_LEN - 1 :, 0], rc[OBS_LEN - 1 :, 1], "-", color="#93c5fd", alpha=0.45, lw=1.0,
                    label="Syn²Pre Top-20 Witnesses" if k_i == 0 else None)

        ax.plot(true_xy[:OBS_LEN, 0], true_xy[:OBS_LEN, 1], "ko-", lw=2.2, ms=4, label="Observed (0..7)")
        ax.plot(true_xy[OBS_LEN - 1 :, 0], true_xy[OBS_LEN - 1 :, 1], "g.-", lw=2.5, ms=5, label="Ground Truth (8..19)")
        cv_xy = bp["cv_smooth_3step_xy"][idx]
        ax.plot(cv_xy[OBS_LEN - 1 :, 0], cv_xy[OBS_LEN - 1 :, 1], "--", color="#dc2626", lw=2.0, label=f"CV (ADE={cv_ade[idx]:.1f})")
        syn_m = sp["adaptive_forecast_xy_mean_anc"][idx]
        ax.plot(syn_m[OBS_LEN - 1 :, 0], syn_m[OBS_LEN - 1 :, 1], "-", color="#1d4ed8", lw=2.2,
                label=f"Syn²Pre Mean ({syn_fore_anc_ade[idx]:.1f}, Top20={syn_top20_anc_ade[idx]:.1f})")
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"{tag} (#{idx})")
        ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
        ax.legend(fontsize=7, loc="best")

    # Bottom row: Infilling (center_50 x2 + real interior occlusion)
    c50_obs = TIME_MASKS["center_50"]
    c50_miss = ~c50_obs
    for ax, idx, tag in [
        (axes[1, 0], idx_i1, "Infill Center-50%: Turn-Left"),
        (axes[1, 1], idx_i2, "Infill Center-50%: U-Turn"),
    ]:
        true_xy = te_xy[idx]
        ax.plot(true_xy[:5, 0], true_xy[:5, 1], "ko-", lw=2.2, ms=4, label="Observed (start & end)")
        ax.plot(true_xy[15:, 0], true_xy[15:, 1], "ko-", lw=2.2, ms=4)
        ax.plot(true_xy[4:16, 0], true_xy[4:16, 1], "g.-", lw=2.5, ms=5, label="Ground Truth (occluded)")
        lin_xy = bp["interp_linear_center_50_xy"][idx]
        ax.plot(lin_xy[4:16, 0], lin_xy[4:16, 1], ":", color="#059669", lw=2.0,
                label=f"Linear Interp ({bp['interp_linear_center_50_ade'][idx]:.1f} px)")
        gru_xy = bp["gru_end_mask_center_50_xy"][idx]
        ax.plot(gru_xy[c50_miss, 0], gru_xy[c50_miss, 1], "--", color="#dc2626", lw=2.0,
                label=f"BiGRU End-Mask OOD ({bp['gru_end_mask_center_50_ade'][idx]:.1f} px)")
        syn_xy = sp["adaptive_center_50_xy_mean"][idx]
        ax.plot(syn_xy[c50_miss, 0], syn_xy[c50_miss, 1], "s-", color="#1d4ed8", lw=2.0, ms=4,
                label=f"Syn²Pre ZS ({syn_c50[idx]:.1f} px)")
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"{tag} (#{idx})")
        ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
        ax.legend(fontsize=7, loc="best")

    # Bottom right: Real occluded interior trajectory
    ax = axes[1, 2]
    true_xy = te_xy[idx_i3]
    obs_r = (te_occ[idx_i3] == 0)
    miss_r = ~obs_r
    pos_map = {int(g): li for li, g in enumerate(real_occ_idx)}
    syn_r_xy = sp["adaptive_real_occ_xy_mean"][pos_map[idx_i3]]
    lin_r_xy = bp["interp_linear_real_occ_interior_xy"][li_ri]
    ax.scatter(true_xy[obs_r, 0], true_xy[obs_r, 1], c="black", s=26, zorder=4, label="Observed (occ=0)")
    ax.plot(true_xy[:, 0], true_xy[:, 1], "g-", lw=2.2, alpha=0.85, label="Ground Truth")
    ax.scatter(true_xy[miss_r, 0], true_xy[miss_r, 1], c="#16a34a", marker="x", s=45, zorder=5, label=f"Real Occluded ({miss_r.sum()} steps)")
    ax.plot(lin_r_xy[miss_r, 0], lin_r_xy[miss_r, 1], ":", color="#059669", lw=2.0,
            label=f"Linear ({bp['interp_linear_real_occ_interior_ade'][li_ri]:.1f} px)")
    ax.plot(syn_r_xy[miss_r, 0], syn_r_xy[miss_r, 1], "s-", color="#1d4ed8", lw=2.0, ms=4,
            label=f"Syn²Pre ZS ({syn_ri[li_ri]:.1f} px)")
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"Real SDD Occlusion (#{idx_i3}, {CLASS_NAMES[te_cls[idx_i3]]})")
    ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
    ax.legend(fontsize=7, loc="best")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_qualitative_trajectories.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 6: Task C Inverse Queries (hard=True Canonical Prototypes) ---
    inv = syn["task_c"]["inverse_queries"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    cls_cols = ["#2563eb", "#dc2626", "#f59e0b", "#10b981", "#6b7280", "#7c3aed"]
    for cname, col in zip(CLASS_NAMES, cls_cols):
        d_c = inv["by_class"][cname]
        xy_c = np.asarray(d_c["canonical_mean"]["xy"])
        spd = d_c["canonical_mean"]["mean_speed_px_s"]
        axes[0].plot(xy_c[:, 0], xy_c[:, 1], "o-", color=col, lw=2.3, ms=3.5,
                     label=f"{cname} (n={d_c['support_size']:,}, {spd:.1f} px/s)")
        axes[0].scatter(xy_c[-1, 0], xy_c[-1, 1], color=col, s=55, zorder=5)
    axes[0].scatter([0], [0], color="black", s=70, marker="*", zorder=6, label="Origin t=0")
    axes[0].set_xlabel("Canonical Longitudinal Δx' (px)")
    axes[0].set_ylabel("Canonical Lateral Δy' (px)")
    axes[0].set_title("(a) Inverse Query (hard=True): Canonical Mean by Object Class")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].set_ylim(-60, 60)

    man_cols = ["#64748b", "#2563eb", "#10b981", "#ea580c", "#dc2626"]
    for mname, col in zip(MANEUVER_NAMES, man_cols):
        d_m = inv["by_maneuver"][mname]
        xy_m = np.asarray(d_m["canonical_mean"]["xy"])
        ang = d_m["canonical_mean"]["turn_angle_deg"]
        axes[1].plot(xy_m[:, 0], xy_m[:, 1], "o-", color=col, lw=2.4, ms=4,
                     label=f"{mname} (n={d_m['support_size']:,}, Δθ={ang:+.1f}°)")
        axes[1].scatter(xy_m[-1, 0], xy_m[-1, 1], color=col, s=55, zorder=5)
    axes[1].scatter([0], [0], color="black", s=70, marker="*", zorder=6, label="Origin t=0")
    axes[1].invert_yaxis()  # Match image y-down convention so turn_left goes upward (CCW)
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].set_xlabel("Canonical Longitudinal Δx' (px)")
    axes[1].set_ylabel("Canonical Lateral Δy' (px, y-down)")
    axes[1].set_title("(b) Inverse Query (hard=True): Canonical Mean by Maneuver")
    axes[1].legend(fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_task_c_inverse_queries.png", bbox_inches="tight")
    plt.close(fig)

    print("\nSaved statistical_tests.json, 4 CSV tables, and 6 PNG figures in:", FIG_DIR)


if __name__ == "__main__":
    run_analysis()
