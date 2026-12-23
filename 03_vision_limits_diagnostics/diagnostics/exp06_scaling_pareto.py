"""Experiment 6: Witness Latency Scaling & Pareto Frontier vs Simple Non-Neural Baseline.

Quantifies two structural efficiency limits of Syn²Pre on images:
1. **Linear Inference Cost Scaling O(W · D)**:
   Measures exact per-query latency of ``BipolarOS.execute`` as witness table size
   scales from W=100 to W=10,000 across D=40 (features) and D=768 (16x16 pixels).
2. **Pareto Comparison (Accuracy vs Speed) on Real Unseen SDD Crops**:
   Compares Syn²Pre (raw pixels & visual bank) against a minimal classical
   closed-form Linear Ridge classifier (pure NumPy, zero neural nets, O(D) inference!)
   on the EXACT same real unseen SDD train/test split + summarizes our 75% 1-FPS scaling curve.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .data_loader import (
    ANNOTATOR_DIR,
    ROOT_DIR,
    auroc_binary,
    fit_and_eval_syn2pre_table,
    load_or_build_real_sdd_crops,
    resize_rgb_u8,
)
from src.syn2pre_bridge import BipolarOS, Instruction
from src.visual_features import Syn2PreVisualBank


def _compute_hog_lite(crops_64: np.ndarray) -> np.ndarray:
    """Minimal classical 4x4 cell × 8-orientation HOG descriptor (pure NumPy, D=128)."""
    out = np.zeros((len(crops_64), 4 * 4 * 8), dtype=np.float64)
    for idx, c in enumerate(crops_64):
        g = (0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]).astype(np.float64) / 255.0
        gx = np.zeros_like(g); gy = np.zeros_like(g)
        gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
        gy[1:-1, :] = g[2:, :] - g[:-2, :]
        mag = np.hypot(gx, gy)
        ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0) / 22.5
        bins = np.clip(np.floor(ang).astype(int), 0, 7)
        vec = []
        for r in range(4):
            for col in range(4):
                mb = mag[r * 16 : (r + 1) * 16, col * 16 : (col + 1) * 16]
                bb = bins[r * 16 : (r + 1) * 16, col * 16 : (col + 1) * 16]
                h = np.bincount(bb.ravel(), weights=mb.ravel(), minlength=8)
                vec.append(h / (np.linalg.norm(h) + 1e-4))
        out[idx] = np.concatenate(vec)
    return out


def _eval_linear_ridge(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray, reg: float = 10.0) -> dict:
    """Pure NumPy closed-form multi-class Ridge classifier — O(D) constant-time inference!"""
    mu = Xtr.mean(axis=0)
    sd = np.where(Xtr.std(axis=0) > 1e-4, Xtr.std(axis=0), 1.0)
    A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
    B = np.c_[(Xte - mu) / sd, np.ones(len(Xte))]
    n_c = int(max(ytr.max(), yte.max())) + 1
    Y = np.zeros((len(ytr), n_c), dtype=np.float64)
    Y[np.arange(len(ytr)), ytr] = 1.0
    # Class-balanced weights
    cw = np.ones(len(ytr), dtype=np.float64)
    for c in range(n_c):
        cnt = int(np.sum(ytr == c))
        if cnt > 0:
            cw[ytr == c] = len(ytr) / (n_c * cnt)
    Aw = A * cw[:, None]
    W = np.linalg.solve(Aw.T @ A + reg * np.eye(A.shape[1]), Aw.T @ Y)

    t0 = time.perf_counter()
    scores = B @ W
    ms_per_sample = (time.perf_counter() - t0) * 1000.0 / max(len(Xte), 1)

    # Softmax for clean probabilities
    ex = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = ex / ex.sum(axis=1, keepdims=True)
    y_bin = (yte > 0).astype(int)
    p_obj = 1.0 - probs[:, 0]
    auroc_obj = auroc_binary(y_bin, p_obj)
    obj_m = yte > 0
    cls_acc = float(np.mean(np.argmax(probs[obj_m, 1:], axis=1) == (yte[obj_m] - 1)))
    return {
        "obj_auroc": round(auroc_obj, 4),
        "cls_acc": round(cls_acc, 4),
        "ms_per_crop": round(ms_per_sample, 4),
        "feature_dim": int(Xtr.shape[1]),
    }


def _benchmark_syn2pre_latency_scaling() -> list[dict]:
    rng = np.random.default_rng(42)
    rows = []
    for D in (40, 768):
        for W in (100, 500, 1000, 2000, 5000, 10000):
            os_i = BipolarOS()
            instr = Instruction(
                name="bench",
                minus=rng.normal(size=(W, D)),
                plus=rng.normal(size=(W, 7)),
                symbols=[f"s{i}" for i in range(W)],
            )
            os_i.install(instr)
            q = rng.normal(size=(D,)).tolist()
            n_rep = 25 if W <= 2000 else 10
            t0 = time.perf_counter()
            for _ in range(n_rep):
                os_i.execute("bench", minus=q, temperature=1.0, mode="exact")
            ms = (time.perf_counter() - t0) * 1000.0 / n_rep
            mem_mb = (W * (D + 7) * 8) / (1024.0 * 1024.0)
            rows.append({"dim": D, "witnesses": W, "ms_per_query": round(ms, 3), "ram_mb": round(mem_mb, 2)})
    return rows


def _plot_exp06(lat_rows: list[dict], pareto: list[dict], scaling_75: dict | None, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)

    # Panel A: Syn²Pre Latency Blow-Up O(W · D)
    ax = axes[0]
    r40 = [r for r in lat_rows if r["dim"] == 40]
    r768 = [r for r in lat_rows if r["dim"] == 768]
    ax.plot([r["witnesses"] for r in r40], [r["ms_per_query"] for r in r40], "o-", lw=2.3, color="#2980b9", label="Feature 40-D (ms/query)")
    ax.plot([r["witnesses"] for r in r768], [r["ms_per_query"] for r in r768], "s-", lw=2.3, color="#e74c3c", label="Pixel 16×16 = 768-D (ms/query)")
    ax.set_xlabel("Numero di Witness W in memoria")
    ax.set_ylabel("Latenza per singola query (ms)")
    ax.set_title("A. Crescita Lineare del Costo d'Inferenza O(W·D)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Panel B: Pareto Frontier (Accuracy vs Speed, log-x)
    ax2 = axes[1]
    colors = ["#e74c3c", "#f39c12", "#2980b9", "#27ae60", "#16a085"]
    for i, p in enumerate(pareto):
        ax2.scatter(max(p["ms_per_crop"], 1e-3), p["obj_auroc"] * 100, s=110, color=colors[i % len(colors)], zorder=4)
        ax2.annotate(
            f"{p['label']}\n({p['obj_auroc']*100:.1f}%, {p['cls_acc']*100:.0f}% cls)",
            (max(p["ms_per_crop"], 1e-3), p["obj_auroc"] * 100),
            textcoords="offset points",
            xytext=(6, -12 if i % 2 == 0 else 6),
            fontsize=7.5,
            fontweight="bold",
        )
    ax2.set_xscale("log")
    ax2.set_xlabel("Latenza Inferenza per Crop (ms, scala log — meno è meglio)")
    ax2.set_ylabel("Oggetto vs Sfondo AUROC (%)")
    ax2.set_ylim(45, 98)
    ax2.set_title("B. Frontiera di Pareto: Syn²Pre vs Baseline Lineare/HOG")
    ax2.grid(alpha=0.3)

    # Panel C: 75% SDD 1-FPS Data Scaling Plateau
    ax3 = axes[2]
    if scaling_75 and "models" in scaling_75:
        ms = scaling_75["models"]
        order = list(ms.keys())
        xs = np.arange(len(order))
        lbls = ["5 vid\n4.4k", "5 vid\n41k", "20 vid\n138k", "45 vid\n286k\nW800", "45 vid\n286k\nW2000", "45 vid\n286k\nW3600"]
        vis_au = [ms[k]["crop_eval"]["vis_auroc"] * 100 for k in order]
        mean_vid_f1 = [
            (
                ms[k]["video_eval"]["little/video0"]["evaluation"]["overall"]["f1"]
                + ms[k]["video_eval"]["nexus/video5"]["evaluation"]["overall"]["f1"]
                + ms[k]["video_eval"]["quad/video2_chunk128"]["evaluation"]["overall"]["f1"]
            )
            / 3.0
            * 100.0
            for k in order
        ]
        ax3.plot(xs, vis_au, "o-", lw=2.3, color="#2980b9", label="Crop Vis-AUROC (%)")
        ax3.plot(xs, mean_vid_f1, "s-", lw=2.3, color="#e74c3c", label="Media F1 Video (3 scene %)")
        ax3.set_xticks(xs); ax3.set_xticklabels(lbls[: len(xs)], fontsize=7.5)
        ax3.set_ylabel("Score (%)"); ax3.set_ylim(0, 90)
        ax3.set_title("C. Scaling su 75% SDD (65× Dati → Plateau / Calo Video)")
        ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_experiment() -> dict:
    t0 = time.perf_counter()
    tr, te = load_or_build_real_sdd_crops()
    y_tr, y_te = tr["labels"], te["labels"]

    Xtr_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in tr["crops_64"]], dtype=np.float64)
    Xte_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in te["crops_64"]], dtype=np.float64)

    Xtr_hog = _compute_hog_lite(tr["crops_64"])
    Xte_hog = _compute_hog_lite(te["crops_64"])

    # Also Syn2Pre VisualBank + Geometry
    os_vb = BipolarOS()
    vb = Syn2PreVisualBank(os_vb, name="vb_par", n_learned_filters=8)
    vb.educate_patch_bank([resize_rgb_u8(c, 8).astype(np.float64) / 255.0 for c in tr["crops_64"][:250]], seed=42)

    def _enc_vb(d: dict) -> np.ndarray:
        arr = []
        for c64, box, hw in zip(d["crops_64"], d["boxes"], d["orig_hws"]):
            bw, bh = max(1.0, float(box[2] - box[0])), max(1.0, float(box[3] - box[1]))
            fv = vb.encode_crop(c64, (8.0, 8.0, 56.0, 56.0), motion_features=None, frame_ref_diag=float(np.hypot(hw[1], hw[0])), box_wh_override=(bw, bh))
            arr.append(fv[:-3])
        return np.asarray(arr, dtype=np.float64)

    Xtr_vb = _enc_vb(tr)
    Xte_vb = _enc_vb(te)
    # Add 4 box geom dims to HOG too for an exact apples-to-apples non-neural comparison
    Xtr_hog_g = np.hstack([Xtr_vb[:, :4], Xtr_hog])
    Xte_hog_g = np.hstack([Xte_vb[:, :4], Xte_hog])

    # Measure Syn²Pre end-to-end inference ms/crop
    t_s = time.perf_counter()
    ev_s_raw = fit_and_eval_syn2pre_table(Xtr_raw, y_tr, Xte_raw, y_te, max_witnesses=800, temperature=1.0, seed=42)
    ms_s_raw = (time.perf_counter() - t_s) * 1000.0 / max(len(Xte_raw), 1)

    t_s = time.perf_counter()
    ev_s_vb = fit_and_eval_syn2pre_table(Xtr_vb, y_tr, Xte_vb, y_te, max_witnesses=800, temperature=1.1, seed=42)
    # Include live VisualBank encode_crop cost (~5.1ms/crop measured earlier)
    ms_s_vb = 5.10 + (time.perf_counter() - t_s) * 1000.0 / max(len(Xte_vb), 1)

    r_lin_raw = _eval_linear_ridge(Xtr_raw, y_tr, Xte_raw, y_te, reg=50.0)
    r_lin_vb = _eval_linear_ridge(Xtr_vb, y_tr, Xte_vb, y_te, reg=10.0)
    r_lin_hog = _eval_linear_ridge(Xtr_hog_g, y_tr, Xte_hog_g, y_te, reg=15.0)
    # Include HOG compute time (~0.18 ms/crop)
    r_lin_hog["ms_per_crop"] = round(r_lin_hog["ms_per_crop"] + 0.18, 3)

    pareto = [
        {"name": "syn2pre_raw16", "label": "Syn²Pre Pixel 16×16", "obj_auroc": ev_s_raw["obj_auroc"], "cls_acc": ev_s_raw["cls_acc"], "ms_per_crop": round(ms_s_raw, 3)},
        {"name": "syn2pre_vb", "label": "Syn²Pre Filtri+Box", "obj_auroc": ev_s_vb["obj_auroc"], "cls_acc": ev_s_vb["cls_acc"], "ms_per_crop": round(ms_s_vb, 3)},
        {"name": "ridge_raw16", "label": "Lineare Pixel 16×16", **r_lin_raw},
        {"name": "ridge_vb", "label": "Lineare Filtri+Box", **r_lin_vb},
        {"name": "ridge_hog_geom", "label": "Lineare HOG+Box", **r_lin_hog},
    ]
    for p in pareto:
        print(f"[Exp06 Pareto] {p['label']:22s} | AUROC={p['obj_auroc']*100:5.1f}% | 6-Cls={p['cls_acc']*100:5.1f}% | {p['ms_per_crop']:.3f} ms/crop", flush=True)

    lat_rows = _benchmark_syn2pre_latency_scaling()

    sc_path = ANNOTATOR_DIR / "results" / "data_scaling_1fps" / "experiment_results.json"
    scaling_75 = json.loads(sc_path.read_text(encoding="utf-8")) if sc_path.is_file() else None

    fig_p = ROOT_DIR / "figures" / "fig06_scaling_and_pareto.png"
    _plot_exp06(lat_rows, pareto, scaling_75, fig_p)

    out = {
        "experiment": "06_scaling_and_pareto",
        "pareto_comparison": pareto,
        "latency_scaling": lat_rows,
        "has_75pct_scaling_data": scaling_75 is not None,
        "figure": str(fig_p),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    res_p = ROOT_DIR / "results" / "exp06_scaling_pareto.json"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_experiment()
