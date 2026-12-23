"""Experiment 1: Curse of Dimensionality & Distance Concentration in Raw-Pixel Syn²Pre.

Tests native ``BipolarOS`` directly on real SDD image patches at increasing
pixel resolutions (4x4 -> 64x64) and increasing witness counts (50 -> 1400):
1. Measures Beyer distance concentration: ``(d_max - d_min) / d_min`` and
   relative contrast ``(d_p90 - d_p10) / d_p50`` as pixel dimension D grows.
2. Measures raw-pixel Syn²Pre Object-vs-BG AUROC and 6-Class Accuracy across D.
3. Measures raw-pixel learning curve vs witness count N (sample complexity).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .data_loader import (
    ROOT_DIR,
    fit_and_eval_syn2pre_table,
    load_or_build_real_sdd_crops,
    resize_rgb_u8,
)


def _flatten_crops(crops_64: np.ndarray, res: int) -> np.ndarray:
    if res == 64:
        return (crops_64.reshape(len(crops_64), -1).astype(np.float64)) / 255.0
    out = np.empty((len(crops_64), res * res * 3), dtype=np.float64)
    for i, c in enumerate(crops_64):
        out[i] = resize_rgb_u8(c, res).ravel() / 255.0
    return out


def _distance_concentration(X_ref: np.ndarray, X_q: np.ndarray) -> dict:
    """Measure Euclidean distance concentration (Beyer et al. 1999) in standardized space."""
    mu = X_ref.mean(axis=0)
    sd = np.where(X_ref.std(axis=0) > 1e-4, X_ref.std(axis=0), 1.0)
    A = (X_q[:200] - mu) / sd
    B = (X_ref[:400] - mu) / sd
    # Pairwise Euclidean distances (200 x 400)
    d2 = np.maximum(0.0, (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T))
    d = np.sqrt(d2)
    d_min = np.maximum(d.min(axis=1), 1e-6)
    d_max = d.max(axis=1)
    d_p10 = np.percentile(d, 10, axis=1)
    d_p50 = np.maximum(np.percentile(d, 50, axis=1), 1e-6)
    d_p90 = np.percentile(d, 90, axis=1)
    return {
        "rel_contrast_max_min": round(float(np.mean((d_max - d_min) / d_min)), 4),
        "rel_spread_p90_p10": round(float(np.mean((d_p90 - d_p10) / d_p50)), 4),
        "cv_distance": round(float(np.mean(d.std(axis=1) / d_p50)), 4),
    }


def _plot_exp01(res_sweep: list[dict], n_sweep: list[dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7), dpi=150)

    # Panel A: Distance Concentration vs Dimension D
    dims = [r["dim"] for r in res_sweep]
    lbls = [f"{r['res']}×{r['res']}\n(D={r['dim']:,})" for r in res_sweep]
    x = np.arange(len(dims))
    ax = axes[0]
    ax.plot(x, [r["concentration"]["rel_spread_p90_p10"] for r in res_sweep], "o-", lw=2.3, color="#e74c3c", label="Escursione relativa (p90-p10)/p50")
    ax.plot(x, [r["concentration"]["cv_distance"] for r in res_sweep], "s--", lw=2.0, color="#8e44ad", label="Coeff. variazione distanze (σ/μ)")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8)
    ax.set_ylabel("Contrasto relativo tra distanze")
    ax.set_title("A. Concentrazione delle Distanze al Crescere dei Pixel")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Panel B: Raw-Pixel Syn2Pre Accuracy vs Resolution
    ax2 = axes[1]
    ax2.plot(x, [r["obj_auroc"] * 100 for r in res_sweep], "o-", lw=2.3, color="#2980b9", label="Oggetto vs Sfondo (AUROC %)")
    ax2.plot(x, [r["cls_acc"] * 100 for r in res_sweep], "^-", lw=2.3, color="#e67e22", label="Accuratezza 6 Classi (%)")
    ax2.axhline(50.0, color="#7f8c8d", ls=":", lw=1.3, label="Tirare a caso (50% binario)")
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=8)
    ax2.set_ylabel("Prestazione su Scene Unseen (%)"); ax2.set_ylim(0, 100)
    ax2.set_title("B. Syn²Pre Diretto su Pixel Grezzi (SDD Reale)")
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    # Panel C: Sample Complexity (Witness Count N on 16x16 raw pixels)
    ax3 = axes[2]
    xn = [r["n_witnesses"] for r in n_sweep]
    ax3.plot(xn, [r["obj_auroc"] * 100 for r in n_sweep], "o-", lw=2.3, color="#2980b9", label="Oggetto vs Sfondo (AUROC %)")
    ax3.plot(xn, [r["cls_acc"] * 100 for r in n_sweep], "^-", lw=2.3, color="#e67e22", label="Accuratezza 6 Classi (%)")
    ax3.plot(xn, [r["cls_macro_f1"] * 100 for r in n_sweep], "d--", lw=2.0, color="#16a085", label="Macro-F1 6 Classi (%)")
    ax3.set_xlabel("Numero di Witness (esempi memorizzati da Syn²Pre)")
    ax3.set_ylabel("Prestazione su Scene Unseen (%)"); ax3.set_ylim(0, 100)
    ax3.set_title("C. Curva di Apprendimento su Pixel 16×16 (D=768)")
    ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_experiment() -> dict:
    t0 = time.perf_counter()
    tr, te = load_or_build_real_sdd_crops()
    y_tr, y_te = tr["labels"], te["labels"]

    # Subsample test set to 450 crops for fast exact BipolarOS sweeps across all resolutions
    rng = np.random.default_rng(42)
    te_idx = rng.choice(len(y_te), size=min(450, len(y_te)), replace=False)
    te_crops = te["crops_64"][te_idx]
    y_te_sub = y_te[te_idx]

    res_sweep = []
    for res in (4, 8, 16, 32, 64):
        Xtr = _flatten_crops(tr["crops_64"], res)
        Xte = _flatten_crops(te_crops, res)
        conc = _distance_concentration(Xtr, Xte)
        ev = fit_and_eval_syn2pre_table(Xtr, y_tr, Xte, y_te_sub, max_witnesses=600, temperature=1.0, seed=42)
        ev.pop("probs"); ev.pop("energies")
        row = {"res": res, "dim": res * res * 3, "concentration": conc, **ev}
        res_sweep.append(row)
        print(
            f"[Exp01 Dim] {res:2d}x{res:2d} (D={res*res*3:5d}) | spread={conc['rel_spread_p90_p10']:.3f} "
            f"| Obj-AUROC={ev['obj_auroc']*100:5.1f}% | 6-Cls={ev['cls_acc']*100:5.1f}% | MacroF1={ev['cls_macro_f1']*100:5.1f}%",
            flush=True,
        )

    # Witness sample-complexity curve on 16x16 raw pixels (D=768)
    Xtr16 = _flatten_crops(tr["crops_64"], 16)
    Xte16 = _flatten_crops(te_crops, 16)
    n_sweep = []
    for nw in (50, 150, 400, 800, 1400):
        ev = fit_and_eval_syn2pre_table(Xtr16, y_tr, Xte16, y_te_sub, max_witnesses=nw, temperature=1.0, seed=42)
        ev.pop("probs"); ev.pop("energies")
        n_sweep.append(ev)
        print(
            f"[Exp01 N  ] W={ev['n_witnesses']:4d} (16x16) | Obj-AUROC={ev['obj_auroc']*100:5.1f}% "
            f"| 6-Cls={ev['cls_acc']*100:5.1f}% | MacroF1={ev['cls_macro_f1']*100:5.1f}%",
            flush=True,
        )

    fig_p = ROOT_DIR / "figures" / "fig01_curse_of_dimensionality.png"
    _plot_exp01(res_sweep, n_sweep, fig_p)
    out = {
        "experiment": "01_curse_of_dimensionality",
        "train_crops": int(len(y_tr)),
        "test_crops": int(len(y_te_sub)),
        "resolution_sweep": res_sweep,
        "witness_sweep_16x16": n_sweep,
        "figure": str(fig_p),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    res_p = ROOT_DIR / "results" / "exp01_dimensionality.json"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_experiment()
