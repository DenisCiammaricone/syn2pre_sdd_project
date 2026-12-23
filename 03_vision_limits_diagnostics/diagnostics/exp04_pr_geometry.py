"""Experiment 4: Precision-Recall Curves, Calibration (ECE) & Witness-Space Overlap.

Demonstrates threshold-independently why tuning a confidence threshold cannot resolve
Syn²Pre's visual limitations on natural images:
1. Full Precision-Recall curves & Average Precision (AUC-PR) across all thresholds.
2. Calibration curve & Expected Calibration Error (ECE) of ``p_object``.
3. Geometric separability inside Syn²Pre's witness feature space:
   - Intra-class vs inter-class Euclidean distance ratio (near 1.0 = heavy overlap!).
   - 2D PCA projection showing ``Background``, ``Pedestrian``, ``Biker``, ``Car`` colliding.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .data_loader import (
    ROOT_DIR,
    auroc_binary,
    fit_and_eval_syn2pre_table,
    load_or_build_real_sdd_crops,
    resize_rgb_u8,
)
from src.syn2pre_bridge import BipolarOS
from src.visual_features import Syn2PreVisualBank


def _precision_recall_curve(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-scores)
    y = y_true[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    n_pos = max(int(y.sum()), 1)
    rec = tp / n_pos
    prec = tp / np.maximum(tp + fp, 1)
    # Standard area under PR curve (step integral)
    rec_ext = np.concatenate([[0.0], rec])
    prec_ext = np.concatenate([[1.0], prec])
    ap = float(np.sum(np.diff(rec_ext) * prec_ext[1:]))
    return rec, prec, ap


def _calibration_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info = []
    n = max(len(y_true), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        conf = float(probs[m].mean())
        acc = float(y_true[m].mean())
        ece += (cnt / n) * abs(acc - conf)
        bins_info.append({"bin_mid": round(0.5 * (lo + hi), 3), "count": cnt, "conf": round(conf, 4), "acc": round(acc, 4)})
    return float(ece), bins_info


def _intra_inter_ratio(X: np.ndarray, y: np.ndarray) -> dict:
    """Compare average Euclidean distance within same class vs between different classes."""
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-4, X.std(axis=0), 1.0)
    Z = (X[:500] - mu) / sd
    yy = y[:500]
    d2 = np.maximum(0.0, (Z * Z).sum(1)[:, None] + (Z * Z).sum(1)[None, :] - 2.0 * (Z @ Z.T))
    d = np.sqrt(d2)
    tri = np.triu(np.ones_like(d, dtype=bool), k=1)
    same = (yy[:, None] == yy[None, :]) & tri
    diff = (yy[:, None] != yy[None, :]) & tri
    d_intra = float(d[same].mean()) if same.any() else 0.0
    d_inter = float(d[diff].mean()) if diff.any() else 1.0
    # 1-NN leave-one-out accuracy in Euclidean space
    d_no_self = d + np.eye(len(Z)) * 1e9
    nn_acc = float(np.mean(yy[np.argmin(d_no_self, axis=1)] == yy))
    return {
        "mean_intra_dist": round(d_intra, 3),
        "mean_inter_dist": round(d_inter, 3),
        "intra_over_inter_ratio": round(d_intra / max(d_inter, 1e-6), 4),
        "loo_1nn_acc": round(nn_acc, 4),
    }


def _plot_exp04(
    pr_raw: tuple,
    pr_vis: tuple,
    ece_vis: tuple,
    X_pca: np.ndarray,
    y_pca: np.ndarray,
    out_png: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)

    # Panel A: Full Precision-Recall Curves
    ax = axes[0]
    r1, p1, ap1 = pr_raw
    r2, p2, ap2 = pr_vis
    ax.plot(r1 * 100, p1 * 100, lw=2.2, color="#e74c3c", label=f"Pixel Grezzi 16×16 (AP={ap1*100:.1f}%)")
    ax.plot(r2 * 100, p2 * 100, lw=2.4, color="#2980b9", label=f"Syn²Pre Filtri+Box (AP={ap2*100:.1f}%)")
    ax.set_xlabel("Recall (%) — Oggetti reali trovati")
    ax.set_ylabel("Precision (%) — Predizioni corrette")
    ax.set_xlim(0, 102); ax.set_ylim(0, 102)
    ax.set_title("A. Curva Precision–Recall Completa (Tutte le Soglie)")
    ax.legend(fontsize=8.5, loc="lower left"); ax.grid(alpha=0.3)

    # Panel B: Reliability Diagram / Calibration
    ax2 = axes[1]
    ece_val, bins = ece_vis
    confs = [b["conf"] * 100 for b in bins]
    accs = [b["acc"] * 100 for b in bins]
    ax2.plot([0, 100], [0, 100], "k--", lw=1.3, label="Calibrazione perfetta")
    ax2.plot(confs, accs, "o-", lw=2.3, color="#16a085", label=f"Syn²Pre (ECE={ece_val*100:.1f}%)")
    ax2.set_xlabel("Confidenza stimata da Syn²Pre (p_object %)")
    ax2.set_ylabel("Frequenza reale di veri oggetti (%)")
    ax2.set_xlim(0, 100); ax2.set_ylim(0, 100)
    ax2.set_title("B. Calibrazione della Confidenza (Reliability)")
    ax2.legend(fontsize=8.5, loc="upper left"); ax2.grid(alpha=0.3)

    # Panel C: 2D PCA of Syn²Pre Feature Space showing Class Overlap
    ax3 = axes[2]
    show_cls = [(0, "Background (Sfondo)", "#95a5a6", 0.35), (1, "Pedestrian", "#2ecc71", 0.65), (2, "Biker", "#3498db", 0.70), (5, "Car", "#e74c3c", 0.80)]
    for cid, name, col, alp in show_cls:
        m = y_pca == cid
        if m.any():
            ax3.scatter(X_pca[m, 0], X_pca[m, 1], s=14, alpha=alp, color=col, label=name, edgecolors="none")
    ax3.set_xlabel("Componente Principale 1 (PCA)")
    ax3.set_ylabel("Componente Principale 2 (PCA)")
    ax3.set_title("C. Sovrapposizione nello Spazio dei Witness (Scene Unseen)")
    ax3.legend(fontsize=8, loc="best"); ax3.grid(alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_experiment() -> dict:
    t0 = time.perf_counter()
    tr, te = load_or_build_real_sdd_crops()
    y_tr, y_te = tr["labels"], te["labels"]
    y_bin_te = (y_te > 0).astype(int)

    # Raw 16x16 pixels
    Xtr_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in tr["crops_64"]], dtype=np.float64)
    Xte_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in te["crops_64"]], dtype=np.float64)
    ev_raw = fit_and_eval_syn2pre_table(Xtr_raw, y_tr, Xte_raw, y_te, max_witnesses=800, temperature=1.0, seed=42)
    p_obj_raw = 1.0 - ev_raw["probs"][:, 0]
    pr_raw = _precision_recall_curve(y_bin_te, p_obj_raw)
    geom_raw = _intra_inter_ratio(Xte_raw, y_te)

    # VisualBank + Geometry features
    os_vb = BipolarOS()
    vb = Syn2PreVisualBank(os_vb, name="vb_pr", n_learned_filters=8)
    vb.educate_patch_bank([resize_rgb_u8(c, 8).astype(np.float64) / 255.0 for c in tr["crops_64"][:250]], seed=42)

    def _enc(d: dict) -> np.ndarray:
        arr = []
        for c64, box, hw in zip(d["crops_64"], d["boxes"], d["orig_hws"]):
            bw, bh = max(1.0, float(box[2] - box[0])), max(1.0, float(box[3] - box[1]))
            fv = vb.encode_crop(c64, (8.0, 8.0, 56.0, 56.0), motion_features=None, frame_ref_diag=float(np.hypot(hw[1], hw[0])), box_wh_override=(bw, bh))
            arr.append(fv[:-3])
        return np.asarray(arr, dtype=np.float64)

    Xtr_vis = _enc(tr)
    Xte_vis = _enc(te)
    ev_vis = fit_and_eval_syn2pre_table(Xtr_vis, y_tr, Xte_vis, y_te, max_witnesses=800, temperature=1.1, seed=42)
    p_obj_vis = 1.0 - ev_vis["probs"][:, 0]
    pr_vis = _precision_recall_curve(y_bin_te, p_obj_vis)
    ece_vis = _calibration_ece(y_bin_te, p_obj_vis, n_bins=10)
    ood_auroc_vis = auroc_binary(y_bin_te, -ev_vis["energies"])
    geom_vis = _intra_inter_ratio(Xte_vis, y_te)

    # 2D PCA via pure NumPy SVD on standardized unseen visual features
    mu = Xte_vis.mean(axis=0)
    sd = np.where(Xte_vis.std(axis=0) > 1e-4, Xte_vis.std(axis=0), 1.0)
    Z = (Xte_vis - mu) / sd
    _, _, vt = np.linalg.svd(Z, full_matrices=False)
    X_pca = Z @ vt[:2].T

    print(
        f"[Exp04 PR ] Raw AP={pr_raw[2]*100:.1f}% (intra/inter={geom_raw['intra_over_inter_ratio']:.3f}) | "
        f"Vis+Geom AP={pr_vis[2]*100:.1f}% ECE={ece_vis[0]*100:.1f}% OOD-AUROC={ood_auroc_vis*100:.1f}% "
        f"(intra/inter={geom_vis['intra_over_inter_ratio']:.3f}, 1NN={geom_vis['loo_1nn_acc']*100:.1f}%)",
        flush=True,
    )

    fig_p = ROOT_DIR / "figures" / "fig04_pr_curves_and_geometry.png"
    _plot_exp04(pr_raw, pr_vis, ece_vis, X_pca, y_te, fig_p)

    out = {
        "experiment": "04_pr_curves_and_geometry",
        "raw_pixels": {
            "average_precision": round(pr_raw[2], 4),
            "obj_auroc": ev_raw["obj_auroc"],
            "geometry": geom_raw,
        },
        "visual_plus_geometry": {
            "average_precision": round(pr_vis[2], 4),
            "obj_auroc": ev_vis["obj_auroc"],
            "ece": round(ece_vis[0], 4),
            "calibration_bins": ece_vis[1],
            "ood_energy_auroc": round(ood_auroc_vis, 4),
            "geometry": geom_vis,
        },
        "figure": str(fig_p),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    res_p = ROOT_DIR / "results" / "exp04_pr_geometry.json"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_experiment()
