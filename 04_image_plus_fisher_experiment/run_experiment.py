"""Esperimento 04: Educazione Congiunta Immagine Classica + (Onde Localizzate + Fisher + Sfera Unitaria) in Syn²Pre.

Confronta in modo rigoroso, a parità esatta di testimoni ``BipolarOS`` e di split train/test
senza alcuna rete neurale (100% algebra lineare + trasformate analitiche + kernel nativo Syn²Pre):

  1. ``only_image``           : Solo Immagine Classica (pixel RGB standardizzati)
  2. ``only_fisher_sphere``   : Solo Onde localizzate (Wavelet Log-Scattering 2D di Mallat)
                                + Proiezione lineare di Fisher (1936) + Sfera Unitaria L2
  3. ``joint_raw_concat``     : Educazione Congiunta Diretta ``[Immagine Classica, Onde+Fisher+Sfera]``
                                (concatenazione grezza delle coordinate nello stesso testimone)
  4. ``joint_balanced_sphere``: Educazione Congiunta Bilanciata 1:1 sulla Sfera Unitaria
                                ``[1/sqrt(2) * Immagine_Sfera, 1/sqrt(2) * (Onde+Fisher+Sfera)]``
                                (stessa energia totale 50% / 50% tra pixel e spazio di Fisher)

Include inoltre:
  - Curva continua di bilanciamento energetico ``alpha in [0, 1]`` (da 100% Immagine a 100% Onde+Fisher+Sfera);
  - Interrogazioni parziali / cross-modali sulla singola tabella ``BipolarOS`` educata congiuntamente
    (passando ``None`` sui pixel o ``None`` su Fisher e ricostruendo la modalità mancante);
  - Esportazione completa di metriche JSON, grafici PNG e cache ``.npz`` per la GUI Web interattiva.
"""
from __future__ import annotations

import io
import base64
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve()
EXP_DIR = _HERE.parent
PROJECT_ROOT = EXP_DIR.parent
DIAG_DIR = PROJECT_ROOT / "03_vision_limits_diagnostics"
ANNOTATOR_DIR = PROJECT_ROOT / "02_video_annotator"
WORKSPACE_ROOT = next(
    (p for p in _HERE.parents if (p / "synpre" / "core.py").is_file()),
    PROJECT_ROOT.parents[1],
)

for p in (WORKSPACE_ROOT, ANNOTATOR_DIR, DIAG_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synpre.core import Instruction  # noqa: E402
from synpre.os import BipolarOS  # noqa: E402
from src.color_preprocess import apply_color_perturbation  # noqa: E402
from src.sdd_format import ALL_DETECTOR_CLASSES, CLASS_NAMES  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.spectral_syn2pre import compute_object_spectrum_preview  # noqa: E402
from diagnostics.data_loader import (  # noqa: E402
    TEST_SCENES,
    TRAIN_SCENES,
    auroc_binary,
    load_or_build_real_sdd_crops,
    resize_rgb_u8,
)
from diagnostics.exp02_invariance import CLASSES_4, _render_object_canvas  # noqa: E402
from diagnostics.exp07_spectral_spaces import (  # noqa: E402
    _fit_fisher_sphere,
    _l2_normalize_rows,
    extract_wavelet_scattering_2d,
)


# ---------------------------------------------------------------------------
# Helpers: Stratified Witness Selection, Standardization, Dual-Sphere Fusion
# ---------------------------------------------------------------------------

def select_stratified_witnesses(y_train: np.ndarray, max_witnesses: int = 800, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified witness selection identical to ``fit_and_eval_syn2pre_table``."""
    rng = np.random.default_rng(seed)
    ytr = np.asarray(y_train, dtype=int)
    present = sorted(set(ytr.tolist()))
    per_c = max(8, max_witnesses // max(len(present), 1))
    sel_idx = []
    masses = []
    for c in present:
        ci = np.flatnonzero(ytr == c)
        pick = rng.choice(ci, size=per_c, replace=False) if len(ci) > per_c else ci
        sel_idx.append(pick)
        masses.append(np.full(len(pick), 1.0 / max(len(pick), 1), dtype=np.float64))
    return np.concatenate(sel_idx), np.concatenate(masses)


def standardize_fit_transform(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit z-score mean/std on training vectors only and transform train & test."""
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd > 1e-4, sd, 1.0)
    return (X_tr - mu) / sd, (X_te - mu) / sd, mu, sd


def build_dual_sphere_vectors(
    X_img_sphere: np.ndarray,
    Z_fisher_sphere: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Combine L2-unit-sphere Image and L2-unit-sphere Fisher vectors with energy share ``alpha`` in [0, 1].

    Since ||x_img||_2 = 1 and ||z_fisher||_2 = 1:
      v(alpha) = [sqrt(1 - alpha) * x_img, sqrt(alpha) * z_fisher]
    satisfies ||v(alpha)||_2^2 = (1 - alpha) + alpha = 1 (exact unit sphere!), and the Syn²Pre
    witness energy splits additively as:
      ||v(alpha) - w(alpha)||_2^2 = (1 - alpha) * ||x_img - w_img||_2^2 + alpha * ||z_f - w_f||_2^2.
    """
    a = float(np.clip(alpha, 0.0, 1.0))
    w_img = np.sqrt(1.0 - a)
    w_fis = np.sqrt(a)
    if a <= 0.0:
        return X_img_sphere.copy()
    if a >= 1.0:
        return Z_fisher_sphere.copy()
    return np.hstack([w_img * X_img_sphere, w_fis * Z_fisher_sphere])


def calibrate_sphere_temperature_on_witnesses(
    W_alpha: np.ndarray,
    W_fisher_ref: np.ndarray,
    t_eff_fisher_ref: float,
    k_neighbor: int = 8,
) -> float:
    """Calibrate Boltzmann effective temperature strictly on training witnesses (zero test leakage).

    Scales ``t_eff`` proportionally to the median (k-th NN minus 1st NN) energy gap on the
    training witness table so that ``alpha = 1.0`` matches ``t_eff_fisher_ref`` exactly.
    """
    def _median_gap(M: np.ndarray) -> float:
        d2 = np.maximum(0.0, 2.0 - 2.0 * (M @ M.T))
        np.fill_diagonal(d2, np.inf)
        s = np.sort(d2, axis=1)
        k_idx = min(k_neighbor - 1, s.shape[1] - 1)
        gaps = np.maximum(s[:, k_idx] - s[:, 0], 1e-6)
        return float(np.median(gaps))

    g_ref = _median_gap(W_fisher_ref)
    g_cur = _median_gap(W_alpha)
    return max(1e-4, float(t_eff_fisher_ref) * (g_cur / max(g_ref, 1e-6)))


# ---------------------------------------------------------------------------
# Native BipolarOS Evaluation & Detailed Metrics
# ---------------------------------------------------------------------------

def evaluate_bipolar_instruction(
    M_minus: np.ndarray,
    y_witnesses: np.ndarray,
    M_mass: np.ndarray,
    X_queries: list[list[float | None]] | np.ndarray,
    y_test: np.ndarray,
    *,
    n_classes: int,
    t_eff: float,
    instr_name: str = "exp04_clf",
    return_details: bool = False,
    split_dim: int | None = None,
) -> dict:
    """Install one ``Instruction`` into native ``BipolarOS`` and evaluate all test queries."""
    M_plus = np.zeros((len(M_minus), n_classes), dtype=np.float64)
    M_plus[np.arange(len(M_minus)), y_witnesses] = 1.0

    os_inst = BipolarOS()
    instr = Instruction(
        name=instr_name,
        minus=M_minus,
        plus=M_plus,
        symbols=[f"w_{i}" for i in range(len(M_minus))],
        mass=M_mass,
        provenance={"role": instr_name, "t_eff": round(float(t_eff), 6)},
    )
    os_inst.install(instr)

    n_te = len(y_test)
    probs = np.zeros((n_te, n_classes), dtype=np.float64)
    energies = np.zeros(n_te, dtype=np.float64)
    best_witness = np.zeros(n_te, dtype=np.int32)
    recon_minus = (
        np.zeros((n_te, M_minus.shape[1]), dtype=np.float32)
        if return_details
        else None
    )

    is_ndarray = isinstance(X_queries, np.ndarray)
    for i in range(n_te):
        q = X_queries[i].tolist() if is_ndarray else X_queries[i]
        res = os_inst.execute(instr_name, minus=q, temperature=float(t_eff), mode="exact")
        p = np.clip(np.asarray(res["plus"], dtype=np.float64), 0.0, 1.0)
        s = float(p.sum())
        probs[i] = p / s if s > 1e-12 else np.full(n_classes, 1.0 / n_classes)
        energies[i] = float(res["energy"])
        best_witness[i] = int(res["index"])
        if recon_minus is not None:
            recon_minus[i] = np.asarray(res["minus"], dtype=np.float32)

    yte = np.asarray(y_test, dtype=int)
    metrics: dict = {
        "n_witnesses": int(len(M_minus)),
        "feature_dim": int(M_minus.shape[1]),
        "t_eff": round(float(t_eff), 6),
        "mean_energy": round(float(energies.mean()), 4),
        "syn2pre_ticks": int(os_inst.core.ticks),
    }

    if n_classes == 7:
        # Real SDD: 0 = Background, 1..6 = 6 SDD object classes
        y_bin = (yte > 0).astype(int)
        p_obj = 1.0 - probs[:, 0]
        auroc_obj = auroc_binary(y_bin, p_obj)
        pred_bin = (p_obj >= 0.50).astype(int)
        tp = int(np.sum((pred_bin == 1) & (y_bin == 1)))
        fp = int(np.sum((pred_bin == 1) & (y_bin == 0)))
        fn = int(np.sum((pred_bin == 0) & (y_bin == 1)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1_obj = 2.0 * prec * rec / max(prec + rec, 1e-12)

        obj_mask = yte > 0
        cls_true = yte[obj_mask] - 1
        cls_pred = np.argmax(probs[obj_mask, 1:], axis=1)
        cls_acc = float(np.mean(cls_true == cls_pred))

        per_class = {}
        f1s = []
        conf_mat_6 = np.zeros((6, 6), dtype=int)
        for t_c, p_c in zip(cls_true.tolist(), cls_pred.tolist()):
            conf_mat_6[t_c, p_c] += 1

        for c in range(6):
            cname = CLASS_NAMES[c]
            support = int(np.sum(cls_true == c))
            ctp = int(np.sum((cls_pred == c) & (cls_true == c)))
            cfp = int(np.sum((cls_pred == c) & (cls_true != c)))
            cfn = int(np.sum((cls_pred != c) & (cls_true == c)))
            cp = ctp / max(ctp + cfp, 1)
            cr = ctp / max(ctp + cfn, 1)
            cf1 = 2.0 * cp * cr / max(cp + cr, 1e-12)
            if support > 0:
                f1s.append(cf1)
            per_class[cname] = {
                "support": support,
                "precision": round(cp, 4),
                "recall": round(cr, 4),
                "f1": round(cf1, 4),
                "acc": round(ctp / max(support, 1), 4),
            }

        # Overall 7-class accuracy (Background + 6 object classes)
        pred_7 = np.argmax(probs, axis=1)
        acc_7 = float(np.mean(pred_7 == yte))

        metrics.update(
            {
                "obj_auroc": round(auroc_obj, 4),
                "obj_f1": round(f1_obj, 4),
                "obj_prec": round(prec, 4),
                "obj_rec": round(rec, 4),
                "cls_acc": round(cls_acc, 4),
                "cls_macro_f1": round(float(np.mean(f1s)), 4),
                "all7_acc": round(acc_7, 4),
                "per_class_6": per_class,
                "confusion_6x6": conf_mat_6.tolist(),
            }
        )
    else:
        acc = float(np.mean(np.argmax(probs, axis=1) == yte))
        metrics["acc"] = round(acc, 4)

    # Energy decomposition between image block and Fisher block when split_dim is provided
    if split_dim is not None and is_ndarray and 0 < split_dim < M_minus.shape[1]:
        w_sel = M_minus[best_witness]
        diff = X_queries - w_sel
        e_img = np.sum(diff[:, :split_dim] ** 2, axis=1)
        e_fis = np.sum(diff[:, split_dim:] ** 2, axis=1)
        tot = np.maximum(e_img + e_fis, 1e-12)
        metrics["energy_split"] = {
            "mean_e_image": round(float(e_img.mean()), 4),
            "mean_e_fisher": round(float(e_fis.mean()), 4),
            "image_energy_share": round(float(np.mean(e_img / tot)), 4),
            "fisher_energy_share": round(float(np.mean(e_fis / tot)), 4),
        }

    if return_details:
        metrics["_probs"] = probs
        metrics["_energies"] = energies
        metrics["_best_witness"] = best_witness
        metrics["_recon_minus"] = recon_minus
    return metrics


# ---------------------------------------------------------------------------
# Part 1: Real Unseen SDD Crops Benchmark + Alpha Sweep + Partial Queries
# ---------------------------------------------------------------------------

def run_real_sdd_benchmark() -> tuple[dict, dict]:
    print("=== [1/2] Benchmark su Ritagli Reali SDD (Scene Mai Viste, SOLO Immagine) ===", flush=True)
    cache_p = DIAG_DIR / "results" / "real_sdd_crops_64.npz"
    tr, te = load_or_build_real_sdd_crops(cache_p if cache_p.is_file() else None)

    y_tr = tr["labels"].astype(int)
    y_te = te["labels"].astype(int)
    tr_c = tr["crops_64"]
    te_c = te["crops_64"]

    # 1) Classical Image 16x16x3 = 768 dims
    Xtr_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in tr_c], dtype=np.float64)
    Xte_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in te_c], dtype=np.float64)
    Xtr_img_std, Xte_img_std, img_mu, img_sd = standardize_fit_transform(Xtr_raw, Xte_raw)
    Xtr_img_sph = _l2_normalize_rows(Xtr_img_std)
    Xte_img_sph = _l2_normalize_rows(Xte_img_std)

    # 2) Localized Waves (2D Morlet Wavelet Log-Scattering, 81 dims) + Fisher (6 dims) + Unit Sphere
    Xtr_scat = extract_wavelet_scattering_2d(tr_c)
    Xte_scat = extract_wavelet_scattering_2d(te_c)
    Ztr_fis, Zte_fis = _fit_fisher_sphere(Xtr_scat, y_tr, Xte_scat, reg=0.25)

    # Exact shared witness set (439 witnesses across 7 classes)
    sel, M_mass = select_stratified_witnesses(y_tr, max_witnesses=800, seed=42)
    y_wit = y_tr[sel]

    D_img = Xtr_img_std.shape[1]   # 768
    D_fis = Ztr_fis.shape[1]       # 6
    t_eff_img = 1.0 * (D_img / 40.0)
    t_eff_fis = 0.08 * (D_fis / 40.0)  # 0.012 (matches Exp07)

    # Regime 1: Solo Immagine Classica
    m_only_img = evaluate_bipolar_instruction(
        Xtr_img_std[sel], y_wit, M_mass, Xte_img_std, y_te,
        n_classes=7, t_eff=t_eff_img, instr_name="only_image", return_details=True,
    )

    # Regime 2: Solo Onde localizzate + Fisher + Sfera unitaria
    m_only_fis = evaluate_bipolar_instruction(
        Ztr_fis[sel], y_wit, M_mass, Zte_fis, y_te,
        n_classes=7, t_eff=t_eff_fis, instr_name="only_fisher_sphere", return_details=True,
    )

    # Regime 3: Educazione Congiunta Diretta (Concatenazione Grezza [Immagine std, Fisher+Sfera])
    Xtr_concat = np.hstack([Xtr_img_std, Ztr_fis])
    Xte_concat = np.hstack([Xte_img_std, Zte_fis])
    t_eff_concat = 1.0 * (Xtr_concat.shape[1] / 40.0)
    m_joint_concat = evaluate_bipolar_instruction(
        Xtr_concat[sel], y_wit, M_mass, Xte_concat, y_te,
        n_classes=7, t_eff=t_eff_concat, instr_name="joint_raw_concat",
        return_details=True, split_dim=D_img,
    )

    # Regime 4: Educazione Congiunta Bilanciata 1:1 sulla Sfera Unitaria (alpha = 0.50)
    Xtr_bal = build_dual_sphere_vectors(Xtr_img_sph, Ztr_fis, alpha=0.50)
    Xte_bal = build_dual_sphere_vectors(Xte_img_sph, Zte_fis, alpha=0.50)
    t_eff_bal = calibrate_sphere_temperature_on_witnesses(Xtr_bal[sel], Ztr_fis[sel], t_eff_fis)
    m_joint_bal = evaluate_bipolar_instruction(
        Xtr_bal[sel], y_wit, M_mass, Xte_bal, y_te,
        n_classes=7, t_eff=t_eff_bal, instr_name="joint_balanced_sphere",
        return_details=True, split_dim=D_img,
    )

    main_models = [
        {
            "id": "only_image",
            "title": "1. Solo Immagine Classica (Pixel 16×16×3)",
            "short": "Solo Immagine",
            "description": "Pixel RGB 16×16×3 (768 coordinate) standardizzati z-score in BipolarOS.",
            **{k: v for k, v in m_only_img.items() if not k.startswith("_")},
        },
        {
            "id": "only_fisher_sphere",
            "title": "2. Solo Onde Localizzate + Fisher + Sfera Unitaria",
            "short": "Solo Onde+Fisher+Sfera",
            "description": "Wavelet Scattering 2D di Mallat (81 dim) → sottospazio di Fisher (6 dim) → sfera unitaria L2.",
            **{k: v for k, v in m_only_fis.items() if not k.startswith("_")},
        },
        {
            "id": "joint_raw_concat",
            "title": "3. Congiunto Diretto (Immagine + Onde/Fisher concatenati)",
            "short": "Congiunto Diretto",
            "description": "Concatenazione diretta [768 pixel std + 6 assi Fisher su sfera] = 774 coordinate.",
            **{k: v for k, v in m_joint_concat.items() if not k.startswith("_")},
        },
        {
            "id": "joint_balanced_sphere",
            "title": "4. Congiunto Bilanciato 1:1 su Doppia Sfera (50% Immagine + 50% Fisher)",
            "short": "Congiunto Bilanciato 1:1",
            "description": "Entrambi i blocchi normalizzati L2 con pari budget energetico [1/√2·Img_Sfera, 1/√2·Fisher_Sfera].",
            **{k: v for k, v in m_joint_bal.items() if not k.startswith("_")},
        },
    ]

    for row in main_models:
        print(
            f"  {row['title']:68s} | AUROC={row['obj_auroc']*100:5.1f}% | ObjF1={row['obj_f1']*100:5.1f}% "
            f"| 6-Cls={row['cls_acc']*100:5.1f}% | MacroF1={row['cls_macro_f1']*100:5.1f}%",
            flush=True,
        )

    # Alpha Sweep: continuous transition from 100% Classical Image Sphere (alpha=0) to 100% Fisher Sphere (alpha=1)
    alphas = [0.0, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.85, 0.92, 0.96, 1.0]
    alpha_curve = []
    for a in alphas:
        Vtr = build_dual_sphere_vectors(Xtr_img_sph, Ztr_fis, alpha=a)
        Vte = build_dual_sphere_vectors(Xte_img_sph, Zte_fis, alpha=a)
        ta = calibrate_sphere_temperature_on_witnesses(Vtr[sel], Ztr_fis[sel], t_eff_fis)
        sd_arg = D_img if 0.0 < a < 1.0 else None
        ev_a = evaluate_bipolar_instruction(
            Vtr[sel], y_wit, M_mass, Vte, y_te,
            n_classes=7, t_eff=ta, instr_name=f"alpha_{int(round(a*100))}",
            return_details=False, split_dim=sd_arg,
        )
        alpha_curve.append(
            {
                "alpha_fisher": a,
                "weight_image": round(1.0 - a, 2),
                "t_eff": ev_a["t_eff"],
                "obj_auroc": ev_a["obj_auroc"],
                "obj_f1": ev_a["obj_f1"],
                "cls_acc": ev_a["cls_acc"],
                "cls_macro_f1": ev_a["cls_macro_f1"],
                "all7_acc": ev_a["all7_acc"],
                "mean_energy": ev_a["mean_energy"],
            }
        )

    # Native Syn²Pre Partial-Boundary Queries on the SINGLE Jointly-Educated Balanced Instruction!
    # Query A: Both present -> already m_joint_bal
    # Query B: Only Image coordinates given, Fisher coordinates = None (missing at test time)
    q_only_img_part = [row[:D_img].tolist() + [None] * D_fis for row in Xte_bal]
    t_part_img = calibrate_sphere_temperature_on_witnesses(Xtr_img_sph[sel], Ztr_fis[sel], t_eff_fis) * 0.5
    m_partial_img = evaluate_bipolar_instruction(
        Xtr_bal[sel], y_wit, M_mass, q_only_img_part, y_te,
        n_classes=7, t_eff=t_part_img, instr_name="joint_table_query_image_only", return_details=True,
    )
    # Cosine similarity of reconstructed Fisher coordinates vs true Fisher coordinates
    rec_fis = m_partial_img["_recon_minus"][:, D_img:] / np.sqrt(0.5)
    rec_fis_norm = _l2_normalize_rows(rec_fis.astype(np.float64))
    fisher_recon_cos = float(np.mean(np.sum(rec_fis_norm * Zte_fis, axis=1)))

    # Query C: Only Fisher coordinates given, Image coordinates = None (768 pixel coords masked out!)
    q_only_fis_part = [[None] * D_img + row[D_img:].tolist() for row in Xte_bal]
    t_part_fis = t_eff_fis * 0.5  # energy scaled by alpha=0.5
    m_partial_fis = evaluate_bipolar_instruction(
        Xtr_bal[sel], y_wit, M_mass, q_only_fis_part, y_te,
        n_classes=7, t_eff=t_part_fis, instr_name="joint_table_query_fisher_only", return_details=True,
    )

    partial_queries = [
        {
            "query_mode": "both_observed",
            "label": "Tabella Congiunta interrogata con Immagine + Onde/Fisher",
            "observed_dims": f"{D_img + D_fis} / {D_img + D_fis}",
            "obj_auroc": m_joint_bal["obj_auroc"],
            "obj_f1": m_joint_bal["obj_f1"],
            "cls_acc": m_joint_bal["cls_acc"],
            "cls_macro_f1": m_joint_bal["cls_macro_f1"],
        },
        {
            "query_mode": "only_image_observed",
            "label": "Stessa Tabella Congiunta interrogata SOLO con Immagine (Fisher = None)",
            "observed_dims": f"{D_img} / {D_img + D_fis}",
            "obj_auroc": m_partial_img["obj_auroc"],
            "obj_f1": m_partial_img["obj_f1"],
            "cls_acc": m_partial_img["cls_acc"],
            "cls_macro_f1": m_partial_img["cls_macro_f1"],
            "reconstructed_fisher_cosine": round(fisher_recon_cos, 4),
        },
        {
            "query_mode": "only_fisher_observed",
            "label": "Stessa Tabella Congiunta interrogata SOLO con Onde/Fisher (768 pixel = None)",
            "observed_dims": f"{D_fis} / {D_img + D_fis}",
            "obj_auroc": m_partial_fis["obj_auroc"],
            "obj_f1": m_partial_fis["obj_f1"],
            "cls_acc": m_partial_fis["cls_acc"],
            "cls_macro_f1": m_partial_fis["cls_macro_f1"],
        },
    ]

    # Reconstruct 16x16x3 RGB prototype images produced by BipolarOS from Fisher-only queries
    recon_img_sph = m_partial_fis["_recon_minus"][:, :D_img].astype(np.float64) / np.sqrt(0.5)
    # Undo z-score with representative pixel std norm
    avg_norm = float(np.median(np.linalg.norm(Xtr_img_std, axis=1)))
    recon_rgb_16 = np.clip((recon_img_sph * avg_norm * img_sd[None, :] + img_mu[None, :]) * 255.0, 0, 255).astype(
        np.uint8
    ).reshape(-1, 16, 16, 3)

    # Energy breakdown per test sample for joint models (for interactive explorer!)
    w_concat_sel = Xtr_concat[sel][m_joint_concat["_best_witness"]]
    d_concat = Xte_concat - w_concat_sel
    e_concat_img = np.sum(d_concat[:, :D_img] ** 2, axis=1).astype(np.float32)
    e_concat_fis = np.sum(d_concat[:, D_img:] ** 2, axis=1).astype(np.float32)

    w_bal_sel = Xtr_bal[sel][m_joint_bal["_best_witness"]]
    d_bal = Xte_bal - w_bal_sel
    e_bal_img = np.sum(d_bal[:, :D_img] ** 2, axis=1).astype(np.float32)
    e_bal_fis = np.sum(d_bal[:, D_img:] ** 2, axis=1).astype(np.float32)

    summary = {
        "train_scenes": list(TRAIN_SCENES),
        "test_scenes": list(TEST_SCENES),
        "n_train_total": int(len(y_tr)),
        "n_witnesses": int(len(sel)),
        "n_test_total": int(len(y_te)),
        "n_test_objects": int(np.sum(y_te > 0)),
        "n_test_background": int(np.sum(y_te == 0)),
        "detector_classes": list(ALL_DETECTOR_CLASSES),
        "object_classes": list(CLASS_NAMES),
        "models": main_models,
        "alpha_sweep": alpha_curve,
        "partial_queries_on_joint_table": partial_queries,
    }

    npz_bundle = {
        "te_crops_64": te_c,
        "te_labels": y_te.astype(np.int16),
        "te_video_keys": te["video_keys"].astype("U32"),
        "te_boxes": te["boxes"].astype(np.float32),
        "te_fisher_6d": Zte_fis.astype(np.float32),
        "wit_crops_64": tr_c[sel],
        "wit_labels": y_wit.astype(np.int16),
        "wit_video_keys": tr["video_keys"][sel].astype("U32"),
        "wit_fisher_6d": Ztr_fis[sel].astype(np.float32),
        "probs_only_image": m_only_img["_probs"].astype(np.float32),
        "probs_only_fisher": m_only_fis["_probs"].astype(np.float32),
        "probs_joint_concat": m_joint_concat["_probs"].astype(np.float32),
        "probs_joint_balanced": m_joint_bal["_probs"].astype(np.float32),
        "energy_only_image": m_only_img["_energies"].astype(np.float32),
        "energy_only_fisher": m_only_fis["_energies"].astype(np.float32),
        "energy_joint_concat": m_joint_concat["_energies"].astype(np.float32),
        "energy_joint_balanced": m_joint_bal["_energies"].astype(np.float32),
        "best_wit_only_image": m_only_img["_best_witness"],
        "best_wit_only_fisher": m_only_fis["_best_witness"],
        "best_wit_joint_concat": m_joint_concat["_best_witness"],
        "best_wit_joint_balanced": m_joint_bal["_best_witness"],
        "e_concat_img": e_concat_img,
        "e_concat_fis": e_concat_fis,
        "e_bal_img": e_bal_img,
        "e_bal_fis": e_bal_fis,
        "recon_rgb_16_from_fisher": recon_rgb_16,
    }
    return summary, npz_bundle


# ---------------------------------------------------------------------------
# Part 2: Controlled 9-Perturbation Invariance Stress Test
# ---------------------------------------------------------------------------

def run_invariance_stress_benchmark() -> dict:
    print("\n=== [2/2] Stress Test di Invarianza (Traslazioni, Rotazioni, Scala, Sfondi, Colori) ===", flush=True)
    palettes = [
        ((48, 62, 92), (195, 200, 210)),
        ((60, 64, 72), (180, 185, 192)),
        ((175, 180, 188), (58, 65, 78)),
    ]
    tr_imgs, tr_y = [], []
    for ci, cname in enumerate(CLASSES_4):
        for k in range(30):
            col, acc = palettes[k % len(palettes)]
            tr_imgs.append(_render_object_canvas(cname, obj_color=col, accent=acc, seed=ci * 100 + k))
            tr_y.append(ci)
    tr_arr = np.asarray(tr_imgs, dtype=np.uint8)
    y_tr = np.asarray(tr_y, dtype=int)

    specs = [
        ("Originale", {}),
        ("Trasl. +6px", {"dx": 6, "dy": 4}),
        ("Trasl. +8px", {"dx": 8, "dy": -5}),
        ("Rotaz. 45°", {"angle_deg": 45.0}),
        ("Rotaz. 90°", {"angle_deg": 90.0}),
        ("Scala 0.75×", {"scale": 0.75}),
        ("Sfondo Erba", {"bg_rgb": (74, 145, 68), "bg_noise": 8.0}),
        ("Sfondo Ombra", {"bg_rgb": (62, 68, 86), "bg_noise": 5.0}),
        ("Colore Hue+120°", {"color_pert": "hue_shift_120"}),
        ("Tinta Fredda", {"color_pert": "cool_tint"}),
    ]

    Xtr_raw = np.asarray([resize_rgb_u8(c, 24).ravel() / 255.0 for c in tr_arr], dtype=np.float64)
    Xtr_scat = extract_wavelet_scattering_2d(tr_arr)

    sel, M_mass = select_stratified_witnesses(y_tr, max_witnesses=120, seed=42)
    y_wit = y_tr[sel]
    D_img = Xtr_raw.shape[1]  # 1728
    D_fis = len(CLASSES_4) - 1  # 3
    t_eff_img = 0.8 * (D_img / 40.0)
    t_eff_fis = 0.08 * (D_fis / 40.0)

    model_keys = (
        "only_image",
        "only_fisher_sphere",
        "joint_raw_concat",
        "joint_balanced_sphere",
    )
    results: dict[str, dict[str, float]] = {k: {} for k in model_keys}

    for pname, kw in specs:
        kw_c = dict(kw)
        pert = kw_c.pop("color_pert", None)
        imgs, ys = [], []
        for ci, cname in enumerate(CLASSES_4):
            for k in range(15):
                col, acc = palettes[k % len(palettes)]
                im = _render_object_canvas(cname, obj_color=col, accent=acc, seed=5000 + ci * 100 + k, **kw_c)
                if pert:
                    im = apply_color_perturbation(im, pert)
                imgs.append(im)
                ys.append(ci)
        te_arr = np.asarray(imgs, dtype=np.uint8)
        y_te = np.asarray(ys, dtype=int)

        Xte_raw = np.asarray([resize_rgb_u8(c, 24).ravel() / 255.0 for c in te_arr], dtype=np.float64)
        Xtr_img_std, Xte_img_std, _, _ = standardize_fit_transform(Xtr_raw, Xte_raw)
        Xtr_img_sph = _l2_normalize_rows(Xtr_img_std)
        Xte_img_sph = _l2_normalize_rows(Xte_img_std)

        Xte_scat = extract_wavelet_scattering_2d(te_arr)
        Ztr_fis, Zte_fis = _fit_fisher_sphere(Xtr_scat, y_tr, Xte_scat, reg=0.20)

        Xtr_concat = np.hstack([Xtr_img_std, Ztr_fis])
        Xte_concat = np.hstack([Xte_img_std, Zte_fis])
        t_eff_concat = 0.8 * (Xtr_concat.shape[1] / 40.0)

        Xtr_bal = build_dual_sphere_vectors(Xtr_img_sph, Ztr_fis, alpha=0.50)
        Xte_bal = build_dual_sphere_vectors(Xte_img_sph, Zte_fis, alpha=0.50)
        t_eff_bal = calibrate_sphere_temperature_on_witnesses(Xtr_bal[sel], Ztr_fis[sel], t_eff_fis)

        ev_img = evaluate_bipolar_instruction(Xtr_img_std[sel], y_wit, M_mass, Xte_img_std, y_te, n_classes=4, t_eff=t_eff_img)
        ev_fis = evaluate_bipolar_instruction(Ztr_fis[sel], y_wit, M_mass, Zte_fis, y_te, n_classes=4, t_eff=t_eff_fis)
        ev_con = evaluate_bipolar_instruction(Xtr_concat[sel], y_wit, M_mass, Xte_concat, y_te, n_classes=4, t_eff=t_eff_concat)
        ev_bal = evaluate_bipolar_instruction(Xtr_bal[sel], y_wit, M_mass, Xte_bal, y_te, n_classes=4, t_eff=t_eff_bal)

        results["only_image"][pname] = ev_img["acc"]
        results["only_fisher_sphere"][pname] = ev_fis["acc"]
        results["joint_raw_concat"][pname] = ev_con["acc"]
        results["joint_balanced_sphere"][pname] = ev_bal["acc"]

    labels_it = {
        "only_image": "Solo Immagine Classica",
        "only_fisher_sphere": "Solo Onde+Fisher+Sfera",
        "joint_raw_concat": "Congiunto Diretto (Concat.)",
        "joint_balanced_sphere": "Congiunto Bilanciato 1:1",
    }
    for mk in model_keys:
        d = results[mk]
        mean_pert = float(np.mean([v for k, v in d.items() if k != "Originale"]))
        d["Media_Perturbazioni"] = round(mean_pert, 4)
        print(
            f"  {labels_it[mk]:28s} | Orig={d['Originale']*100:5.1f}% | +6px={d['Trasl. +6px']*100:5.1f}% "
            f"| Rot90={d['Rotaz. 90°']*100:5.1f}% | Erba={d['Sfondo Erba']*100:5.1f}% "
            f"| Ombra={d['Sfondo Ombra']*100:5.1f}% | MEDIA PERT={mean_pert*100:5.1f}%",
            flush=True,
        )

    return {
        "conditions": [s[0] for s in specs],
        "classes": list(CLASSES_4),
        "by_model": results,
    }


# ---------------------------------------------------------------------------
# Summary Figure (3 Panels)
# ---------------------------------------------------------------------------

def plot_summary_figure(real_summary: dict, stress_summary: dict, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4), dpi=150)

    models = real_summary["models"]
    short_names = ["Solo\nImmagine", "Solo Onde+\nFisher+Sfera", "Congiunto\nDiretto", "Congiunto\nBilanciato 1:1"]
    x = np.arange(len(models))
    w = 0.26

    # Panel A: Real Unseen SDD Crops
    ax0 = axes[0]
    auroc_v = [m["obj_auroc"] * 100 for m in models]
    cls_v = [m["cls_acc"] * 100 for m in models]
    mf1_v = [m["cls_macro_f1"] * 100 for m in models]
    b1 = ax0.bar(x - w, auroc_v, w, color="#2563eb", label="Oggetto/Sfondo AUROC (%)")
    b2 = ax0.bar(x, cls_v, w, color="#16a34a", label="Accuratezza 6 Classi (%)")
    b3 = ax0.bar(x + w, mf1_v, w, color="#d97706", label="Macro-F1 6 Classi (%)")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax0.text(b.get_x() + b.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", fontsize=7.5, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(short_names, fontsize=8.5)
    ax0.set_ylim(0, 102)
    ax0.set_ylabel("Punteggio su Scene SDD Mai Viste (%)")
    ax0.set_title("A. SDD Reale Unseen (863 Ritagli, Zero Taglia Box)")
    ax0.legend(fontsize=8, loc="upper left")
    ax0.grid(axis="y", alpha=0.3)

    # Panel B: Continuous Alpha Energy Balance Curve
    ax1 = axes[1]
    ac = real_summary["alpha_sweep"]
    alphas = [r["alpha_fisher"] * 100 for r in ac]
    ax1.plot(alphas, [r["obj_auroc"] * 100 for r in ac], "o-", lw=2.3, color="#2563eb", label="Oggetto/Sfondo AUROC (%)")
    ax1.plot(alphas, [r["obj_f1"] * 100 for r in ac], "s--", lw=1.9, color="#0891b2", label="Oggetto/Sfondo F1 (%)")
    ax1.plot(alphas, [r["cls_acc"] * 100 for r in ac], "D-", lw=2.5, color="#16a34a", label="Accuratezza 6 Classi (%)")
    ax1.plot(alphas, [r["cls_macro_f1"] * 100 for r in ac], "^-", lw=1.9, color="#d97706", label="Macro-F1 6 Classi (%)")
    ax1.axvline(50.0, color="#64748b", ls=":", lw=1.5, label="50% Immagine + 50% Fisher")
    ax1.set_xlabel("Quota Energetica α su Onde+Fisher+Sfera (%) [100−α = Immagine]")
    ax1.set_ylabel("Performance su SDD Reale (%)")
    ax1.set_ylim(0, 96)
    ax1.set_title("B. Curva di Bilanciamento Energetico su Doppia Sfera")
    ax1.legend(fontsize=7.8, loc="lower right")
    ax1.grid(alpha=0.3)

    # Panel C: Invariance Stress Test (Original vs Mean of 9 Perturbations)
    ax2 = axes[2]
    mkeys = ["only_image", "only_fisher_sphere", "joint_raw_concat", "joint_balanced_sphere"]
    orig_s = [stress_summary["by_model"][k]["Originale"] * 100 for k in mkeys]
    pert_s = [stress_summary["by_model"][k]["Media_Perturbazioni"] * 100 for k in mkeys]
    shift6_s = [stress_summary["by_model"][k]["Trasl. +6px"] * 100 for k in mkeys]
    s1 = ax2.bar(x - w, orig_s, w, color="#94a3b8", label="Immagine Originale (%)")
    s2 = ax2.bar(x, pert_s, w, color="#7c3aed", label="Media 9 Perturbazioni (%)")
    s3 = ax2.bar(x + w, shift6_s, w, color="#e11d48", label="Traslazione +6 px (%)")
    for bars in (s1, s2, s3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8.5)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Accuratezza Syn²Pre (%)")
    ax2.set_title("C. Stress Test di Invarianza (Trasl., Rotaz., Sfondo, Colore)")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_all() -> dict:
    t0 = time.perf_counter()
    real_summary, npz_bundle = run_real_sdd_benchmark()
    stress_summary = run_invariance_stress_benchmark()

    fig_path = EXP_DIR / "figures" / "fig_image_vs_fisher_vs_joint.png"
    plot_summary_figure(real_summary, stress_summary, fig_path)

    forbidden = verify_no_neural_libraries()
    assert forbidden == [], f"Librerie neurali vietate rilevate: {forbidden}"

    res_dir = EXP_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    npz_path = res_dir / "predictions_and_samples.npz"
    np.savez_compressed(npz_path, **npz_bundle)

    payload = {
        "experiment": "04_image_plus_fisher_experiment",
        "title": "Confronto Syn²Pre: Solo Immagine vs Solo (Onde Localizzate + Fisher + Sfera) vs Educazione Congiunta",
        "real_sdd": real_summary,
        "invariance_stress": stress_summary,
        "figure_path": str(fig_path),
        "samples_npz_path": str(npz_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "forbidden_neural_modules": forbidden,
    }
    json_path = res_dir / "experiment_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[COMPLETATO in {payload['elapsed_sec']}s] Risultati -> {json_path}", flush=True)
    return payload


if __name__ == "__main__":
    run_all()
