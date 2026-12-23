"""Esperimento 07 — Video Annotation in Syn²Pre puro con Immagine RGB + Filtri Spettrali
(Fourier-Mellin, Wavelet Scattering 2D, Zernike, Fisher Linear Discriminant + Sfera Unitaria).

Questo script esegue in modo rigoroso e riproducibile (100% algebra lineare + trasformate
analitiche + kernel nativo ``BipolarOS``, ZERO reti neurali):

  1. AUDIT ESATTO DEI PARAMETRI IN INPUT A SYN²PRE:
     Calcola per ogni singola modalità e combinazione:
       - dimensione del vettore ``minus`` per singolo testimone (``d_minus``);
       - dimensione del vettore ``plus`` (``d_plus = 7`` classi SDD);
       - numero totale di parametri memorizzati nella tabella ``BipolarOS``:
         ``N_witnesses * (d_minus + d_plus + 1)`` (inclusa la ``mass`` del testimone);
       - parametri analitici di normalizzazione/proiezione (z-score ``mu, sigma``, Fisher ``D x 6``);
       - decomposizione energetica media (perché la concatenazione grezza fa dominare i pixel).

  2. BENCHMARK CONTROLLATO SU RITAGLI REALI SDD (scene MAI viste, ZERO scorciatoia taglia box):
     Confronta 12 configurazioni sugli stessi identici 439 testimoni e 863 ritagli di test:
       - Solo RGB 16x16x3 (768), Solo RGB 8x8x3 (192)
       - Solo Fourier-Mellin 2D (93), Solo Wavelet Scattering 2D (81), Solo Zernike (75), Solo Fisher (6)
       - Concatenazioni grezze (RGB16+Fisher 774, RGB16+FM+WS 942)
       - Multi-Sfera bilanciate (RGB16+Fisher 774, RGB16+FM+WS+Fisher 948,
         RGB8+FM+WS+Fisher 372, RGB16+FM+WS+Zernike+Fisher 1023)
     Include curva continua del peso energetico RGB vs Spettrale e test di robustezza colore
     (``Originale``, ``cool_tint``, ``hue_shift_120``).

  3. BENCHMARK END-TO-END DI VIDEO ANNOTATION SU SDD REALE (file ``annotations.txt`` 10 colonne):
     Educa modelli puri ``BipolarOS`` su 4 scene di training (``bookstore/video0``, ``coupa/video2``,
     ``deathCircle/video0``, ``gates/video8``) con **vere immagini RGB grezze** + filtri spettrali,
     estrae una sola volta le proposte ``SharpChangeProposalEngine`` su 3 scene di test mai viste
     (``little/video0``, ``nexus/video5``, ``quad/video2``) e valuta **7 configurazioni** a parità
     esatta di proposte e tracker (``Syn2PreTracker`` + ``evaluate_files(..., iou_thresh=0.30)``):
       - ``va_only_rgb16`` (768)
       - ``va_only_fm_ws`` (174)
       - ``va_only_fisher`` (6)
       - ``va_rgb16_fm_ws_fisher_raw`` (948, concat grezza)
       - ``va_rgb16_fm_ws_fisher_balanced`` (948, multi-sfera bilanciata)
       - ``va_rgb8_fm_ws_fisher_balanced`` (372, multi-sfera compatta)
       - ``va_rgb16_fm_ws_fisher_aux_balanced`` (956, multi-sfera + 8 cue fisici/scala)

  4. GENERAZIONE FIGURE AD ALTA RISOLUZIONE (``figures/*.png``) + ``results/experiment_results.json``.
"""
from __future__ import annotations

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
from src.evaluation import evaluate_files  # noqa: E402
from src.sdd_format import (  # noqa: E402
    ALL_DETECTOR_CLASSES,
    CLASS_NAMES,
    DETECTOR_CLASS_TO_IDX,
    AnnotationRow,
    bbox_iou,
    discover_sdd_videos,
    group_by_frame,
    read_annotations,
    write_annotations,
)
from src.sharp_change import (  # noqa: E402
    SharpChangeProposalEngine,
    compute_box_physical_cues,
    default_sharp_lag,
    scale_box_to_work,
)
from src.spectral_syn2pre import (  # noqa: E402
    _box_geom_and_cues,
    _extract_context_patch_32,
    compute_fourier_mellin_descriptor,
    compute_image16_descriptor,
    compute_wavelet_scattering_descriptor,
)
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.video_io import VideoReader  # noqa: E402
from diagnostics.data_loader import (  # noqa: E402
    TEST_SCENES,
    TRAIN_SCENES,
    auroc_binary,
    load_or_build_real_sdd_crops,
    resize_rgb_u8,
)
from diagnostics.exp07_spectral_spaces import (  # noqa: E402
    _l2_normalize_rows,
    extract_zernike_space,
)


SDD_ROOT = PROJECT_ROOT.parents[0] / "SDD"
VA_TRAIN_KEYS: tuple[str, ...] = (
    "bookstore/video0",
    "coupa/video2",
    "deathCircle/video0",
    "gates/video8",
)
VA_TEST_VIDEOS: tuple[tuple[str, int], ...] = (
    ("little/video0", 0),
    ("nexus/video5", 500),
    ("quad/video2", 0),
)
VA_TEST_KEYS: tuple[str, ...] = tuple(k for k, _ in VA_TEST_VIDEOS)


# ---------------------------------------------------------------------------
# Helpers: Stratified Witnesses, Z-score, Regularized Fisher, Multi-Sphere
# ---------------------------------------------------------------------------

def select_stratified_witnesses(
    y_train: np.ndarray,
    max_witnesses: int = 800,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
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


def fit_zscore(X_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd > 1e-4, sd, 1.0)
    return mu, sd


def apply_zscore(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (X - mu) / sd


def fit_fisher_transform(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    reg: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form classical Fisher Linear Discriminant (1936). Returns (mu, sd, W)."""
    mu, sd = fit_zscore(X_tr)
    Z_tr = apply_zscore(X_tr, mu, sd)
    classes = sorted(set(y_tr.tolist()))
    D = Z_tr.shape[1]
    mean_all = Z_tr.mean(axis=0)
    S_B = np.zeros((D, D), dtype=np.float64)
    S_W = np.zeros((D, D), dtype=np.float64)
    for c in classes:
        Zc = Z_tr[y_tr == c]
        if len(Zc) == 0:
            continue
        mc = Zc.mean(axis=0)
        dm = (mc - mean_all)[:, None]
        S_B += (1.0 / len(classes)) * (dm @ dm.T)
        centered = Zc - mc[None, :]
        S_W += (1.0 / len(classes)) * ((centered.T @ centered) / max(len(Zc), 1))

    S_W_reg = (1.0 - reg) * S_W + reg * (np.trace(S_W) / max(D, 1)) * np.eye(D)
    L = np.linalg.cholesky(S_W_reg + 1e-6 * np.eye(D))
    L_inv = np.linalg.inv(L)
    M = L_inv @ S_B @ L_inv.T
    eigvals, eigvecs = np.linalg.eigh(0.5 * (M + M.T))
    order = np.argsort(eigvals)[::-1]
    k = min(max(len(classes) - 1, 2), D)
    W = L_inv.T @ eigvecs[:, order[:k]]
    return mu, sd, W


def apply_fisher_sphere(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, W: np.ndarray) -> np.ndarray:
    return _l2_normalize_rows(apply_zscore(X, mu, sd) @ W)


def build_weighted_spheres(blocks: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Concatenate L2-normalized blocks weighted by sqrt(w_i / sum(w)), staying on unit sphere."""
    ws = np.asarray(weights, dtype=np.float64)
    ws = ws / max(float(ws.sum()), 1e-12)
    parts = [np.sqrt(w) * b for b, w in zip(blocks, ws) if w > 0.0]
    return np.hstack(parts)


def calibrate_sphere_temperature(
    W_cur: np.ndarray,
    t_eff_ref: float = 0.012,
    W_ref: np.ndarray | None = None,
    k_neighbor: int = 8,
) -> float:
    """Calibrate Boltzmann temperature strictly on training witnesses (no test leakage)."""
    def _median_gap(M: np.ndarray) -> float:
        if M.shape[0] <= 2:
            return 0.1
        # Works for unit-sphere or general vectors
        nrm2 = np.sum(M * M, axis=1, keepdims=True)
        d2 = np.maximum(0.0, nrm2 + nrm2.T - 2.0 * (M @ M.T))
        np.fill_diagonal(d2, np.inf)
        s = np.sort(d2, axis=1)
        k_idx = min(k_neighbor - 1, s.shape[1] - 1)
        return float(np.median(np.maximum(s[:, k_idx] - s[:, 0], 1e-6)))

    g_cur = _median_gap(W_cur)
    if W_ref is None:
        return max(1e-4, float(g_cur) * 0.35)
    g_ref = _median_gap(W_ref)
    return max(1e-4, float(t_eff_ref) * (g_cur / max(g_ref, 1e-6)))


def compute_rgb_flat_batch(crops_u8: np.ndarray, size: int) -> np.ndarray:
    return np.asarray([resize_rgb_u8(c, size).ravel() / 255.0 for c in crops_u8], dtype=np.float64)


def compute_fm_ws_batch_raw_rgb(crops_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Fourier-Mellin (93) and Wavelet Scattering 2D (81) directly on RAW RGB crops."""
    n = len(crops_u8)
    fm = np.empty((n, 93), dtype=np.float64)
    ws = np.empty((n, 81), dtype=np.float64)
    for i, c in enumerate(crops_u8):
        p32 = resize_rgb_u8(c, 32).astype(np.float64) * (1.0 / 255.0)
        fm[i] = compute_fourier_mellin_descriptor(p32)
        ws[i] = compute_wavelet_scattering_descriptor(p32)
    return fm, ws


# ---------------------------------------------------------------------------
# Native BipolarOS Classification & Parameter Audit
# ---------------------------------------------------------------------------

def evaluate_bipolar(
    M_minus: np.ndarray,
    y_wit: np.ndarray,
    M_mass: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    n_classes: int = 7,
    t_eff: float,
    instr_name: str,
    block_dims: list[tuple[str, int]] | None = None,
    proj_params: int = 0,
    zscore_params: int = 0,
) -> dict:
    M_plus = np.zeros((len(M_minus), n_classes), dtype=np.float64)
    M_plus[np.arange(len(M_minus)), y_wit] = 1.0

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

    n_te = len(y_te)
    probs = np.zeros((n_te, n_classes), dtype=np.float64)
    energies = np.zeros(n_te, dtype=np.float64)
    best_wit = np.zeros(n_te, dtype=np.int32)

    for i in range(n_te):
        res = os_inst.execute(instr_name, minus=X_te[i].tolist(), temperature=float(t_eff), mode="exact")
        p = np.clip(np.asarray(res["plus"], dtype=np.float64), 0.0, 1.0)
        s = float(p.sum())
        probs[i] = p / s if s > 1e-12 else np.full(n_classes, 1.0 / n_classes)
        energies[i] = float(res["energy"])
        best_wit[i] = int(res["index"])

    yte = np.asarray(y_te, dtype=int)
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

    f1s = []
    for c in range(n_classes - 1):
        sup = int(np.sum(cls_true == c))
        if sup == 0:
            continue
        ctp = int(np.sum((cls_pred == c) & (cls_true == c)))
        cfp = int(np.sum((cls_pred == c) & (cls_true != c)))
        cfn = int(np.sum((cls_pred != c) & (cls_true == c)))
        cp = ctp / max(ctp + cfp, 1)
        cr = ctp / max(ctp + cfn, 1)
        f1s.append(2.0 * cp * cr / max(cp + cr, 1e-12))

    acc_all7 = float(np.mean(np.argmax(probs, axis=1) == yte))

    d_minus = int(M_minus.shape[1])
    n_wit = int(M_minus.shape[0])
    table_params = n_wit * (d_minus + n_classes + 1)

    energy_shares = {}
    if block_dims is not None:
        w_sel = M_minus[best_wit]
        diff2 = (X_te - w_sel) ** 2
        offset = 0
        e_blocks = {}
        for bname, bdim in block_dims:
            e_blocks[bname] = np.sum(diff2[:, offset : offset + bdim], axis=1)
            offset += bdim
        tot = np.maximum(sum(e_blocks.values()), 1e-12)
        energy_shares = {
            bname: {
                "mean_energy": round(float(ev.mean()), 4),
                "share_pct": round(float(np.mean(ev / tot) * 100.0), 2),
            }
            for bname, ev in e_blocks.items()
        }

    return {
        "d_minus": d_minus,
        "d_plus": n_classes,
        "n_witnesses": n_wit,
        "bipolar_table_params": table_params,
        "zscore_params": int(zscore_params),
        "fisher_proj_params": int(proj_params),
        "total_stored_params": int(table_params + zscore_params + proj_params),
        "t_eff": round(float(t_eff), 6),
        "mean_energy": round(float(energies.mean()), 4),
        "syn2pre_ticks": int(os_inst.core.ticks),
        "obj_auroc": round(auroc_obj, 4),
        "obj_f1": round(f1_obj, 4),
        "obj_prec": round(prec, 4),
        "obj_rec": round(rec, 4),
        "cls_acc": round(cls_acc, 4),
        "cls_macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "all7_acc": round(acc_all7, 4),
        "energy_shares": energy_shares,
    }


# ---------------------------------------------------------------------------
# Part 1 & 2: Crop-Level Controlled Benchmark + Parameter Audit + Robustness
# ---------------------------------------------------------------------------

def run_crop_benchmark() -> dict:
    cache_json = EXP_DIR / "results" / "crop_benchmark_cache.json"
    if cache_json.is_file():
        print(f"=== [1/3] Caricamento benchmark ritagli da cache {cache_json.name} ===", flush=True)
        return json.loads(cache_json.read_text(encoding="utf-8"))
    print("=== [1/3] Benchmark Controllato su Ritagli Reali SDD (Scene Mai Viste, ZERO Taglia Box) ===", flush=True)
    cache_p = DIAG_DIR / "results" / "real_sdd_crops_64.npz"
    tr, te = load_or_build_real_sdd_crops(cache_p if cache_p.is_file() else None)
    y_tr = tr["labels"].astype(int)
    y_te = te["labels"].astype(int)
    tr_c = tr["crops_64"]
    te_c = te["crops_64"]

    sel, M_mass = select_stratified_witnesses(y_tr, max_witnesses=800, seed=42)
    y_wit = y_tr[sel]

    # Extract raw RGB + spectral descriptors (ZERO neural libs!)
    print("  Estrazione descrittori RGB (16x16, 8x8), Fourier-Mellin (93), Wavelet Scattering (81), Zernike (75)...", flush=True)
    rgb16_tr = compute_rgb_flat_batch(tr_c, 16)
    rgb16_te = compute_rgb_flat_batch(te_c, 16)
    rgb8_tr = compute_rgb_flat_batch(tr_c, 8)
    rgb8_te = compute_rgb_flat_batch(te_c, 8)

    fm_tr, ws_tr = compute_fm_ws_batch_raw_rgb(tr_c)
    fm_te, ws_te = compute_fm_ws_batch_raw_rgb(te_c)

    # Zernike orthogonal moments (75 dims)
    zern_tr = extract_zernike_space(tr_c)
    zern_te = extract_zernike_space(te_c)

    # Fit z-score strictly on train
    mu_r16, sd_r16 = fit_zscore(rgb16_tr)
    mu_r8, sd_r8 = fit_zscore(rgb8_tr)
    mu_fm, sd_fm = fit_zscore(fm_tr)
    mu_ws, sd_ws = fit_zscore(ws_tr)
    mu_zn, sd_zn = fit_zscore(zern_tr)

    r16_tr_s, r16_te_s = apply_zscore(rgb16_tr, mu_r16, sd_r16), apply_zscore(rgb16_te, mu_r16, sd_r16)
    r8_tr_s, r8_te_s = apply_zscore(rgb8_tr, mu_r8, sd_r8), apply_zscore(rgb8_te, mu_r8, sd_r8)
    fm_tr_s, fm_te_s = apply_zscore(fm_tr, mu_fm, sd_fm), apply_zscore(fm_te, mu_fm, sd_fm)
    ws_tr_s, ws_te_s = apply_zscore(ws_tr, mu_ws, sd_ws), apply_zscore(ws_te, mu_ws, sd_ws)
    zn_tr_s, zn_te_s = apply_zscore(zern_tr, mu_zn, sd_zn), apply_zscore(zern_te, mu_zn, sd_zn)

    # Unit-sphere representations
    r16_tr_u, r16_te_u = _l2_normalize_rows(r16_tr_s), _l2_normalize_rows(r16_te_s)
    r8_tr_u, r8_te_u = _l2_normalize_rows(r8_tr_s), _l2_normalize_rows(r8_te_s)
    fm_tr_u, fm_te_u = _l2_normalize_rows(fm_tr_s), _l2_normalize_rows(fm_te_s)
    ws_tr_u, ws_te_u = _l2_normalize_rows(ws_tr_s), _l2_normalize_rows(ws_te_s)
    zn_tr_u, zn_te_u = _l2_normalize_rows(zn_tr_s), _l2_normalize_rows(zn_te_s)

    # Classical Fisher Linear Discriminant (1936) on Wavelet+FM (174 -> 6)
    spec_tr = np.hstack([fm_tr, ws_tr])
    spec_te = np.hstack([fm_te, ws_te])
    mu_sp, sd_sp, W_fis = fit_fisher_transform(spec_tr, y_tr, reg=0.25)
    fis_tr_u = apply_fisher_sphere(spec_tr, mu_sp, sd_sp, W_fis)
    fis_te_u = apply_fisher_sphere(spec_te, mu_sp, sd_sp, W_fis)

    # Fisher reference temperature (matches Exp04 & Exp07: 0.08 * 6 / 40 = 0.012)
    t_fis_ref = 0.08 * (6.0 / 40.0)

    def _run(cid, label, family, Xtr, Xte, block_dims, z_p, f_p, raw_mode=False):
        if raw_mode:
            t_e = 1.0 * (Xtr.shape[1] / 40.0)
        else:
            t_e = calibrate_sphere_temperature(Xtr[sel], t_eff_ref=t_fis_ref, W_ref=fis_tr_u[sel])
        m = evaluate_bipolar(
            Xtr[sel], y_wit, M_mass, Xte, y_te,
            n_classes=7, t_eff=t_e, instr_name=cid,
            block_dims=block_dims, zscore_params=z_p, proj_params=f_p,
        )
        m["id"] = cid
        m["label"] = label
        m["family"] = family
        m["normalization"] = "zscore_raw" if raw_mode else "multi_sphere_L2"
        print(
            f"  {label:42s} | d={m['d_minus']:4d} | Param={m['total_stored_params']:7,d} | "
            f"AUROC={m['obj_auroc']*100:5.1f}% | ObjF1={m['obj_f1']*100:5.1f}% | "
            f"6-Cls={m['cls_acc']*100:5.1f}% | MF1={m['cls_macro_f1']*100:5.1f}%",
            flush=True,
        )
        return m

    configs = [
        _run("only_rgb_16", "1. Solo RGB 16x16x3", "singola", r16_tr_u, r16_te_u, [("RGB16", 768)], 2 * 768, 0),
        _run("only_rgb_8", "2. Solo RGB 8x8x3", "singola", r8_tr_u, r8_te_u, [("RGB8", 192)], 2 * 192, 0),
        _run("only_fm", "3. Solo Fourier-Mellin 2D", "singola", fm_tr_u, fm_te_u, [("FM", 93)], 2 * 93, 0),
        _run("only_wavelet", "4. Solo Wavelet Scattering 2D", "singola", ws_tr_u, ws_te_u, [("WS", 81)], 2 * 81, 0),
        _run("only_zernike", "5. Solo Momenti Zernike 2D", "singola", zn_tr_u, zn_te_u, [("Zernike", 75)], 2 * 75, 0),
        _run("only_fisher", "6. Solo Fisher(FM+Wavelet)", "singola", fis_tr_u, fis_te_u, [("Fisher", 6)], 2 * 174, 174 * 6),
        _run(
            "rgb16_fisher_raw", "7. RGB16 + Fisher (Concat Grezza)", "raw_concat",
            np.hstack([r16_tr_s, fis_tr_u]), np.hstack([r16_te_s, fis_te_u]),
            [("RGB16", 768), ("Fisher", 6)], 2 * (768 + 174), 174 * 6, raw_mode=True,
        ),
        _run(
            "rgb16_fm_ws_raw", "8. RGB16 + FM + Wavelet (Concat Grezza)", "raw_concat",
            np.hstack([r16_tr_s, fm_tr_s, ws_tr_s]), np.hstack([r16_te_s, fm_te_s, ws_te_s]),
            [("RGB16", 768), ("FM", 93), ("WS", 81)], 2 * (768 + 93 + 81), 0, raw_mode=True,
        ),
        _run(
            "rgb16_fisher_sphere", "9. RGB16 + Fisher (Doppia Sfera 1:1)", "multi_sphere",
            build_weighted_spheres([r16_tr_u, fis_tr_u], [0.5, 0.5]),
            build_weighted_spheres([r16_te_u, fis_te_u], [0.5, 0.5]),
            [("RGB16", 768), ("Fisher", 6)], 2 * (768 + 174), 174 * 6,
        ),
        _run(
            "rgb16_fm_ws_fisher_sphere", "10. RGB16 + FM + WS + Fisher (Quad-Sfera)", "multi_sphere",
            build_weighted_spheres([r16_tr_u, fm_tr_u, ws_tr_u, fis_tr_u], [0.25, 0.25, 0.25, 0.25]),
            build_weighted_spheres([r16_te_u, fm_te_u, ws_te_u, fis_te_u], [0.25, 0.25, 0.25, 0.25]),
            [("RGB16", 768), ("FM", 93), ("WS", 81), ("Fisher", 6)], 2 * (768 + 174), 174 * 6,
        ),
        _run(
            "rgb8_fm_ws_fisher_sphere", "11. RGB8 + FM + WS + Fisher (Compatta)", "multi_sphere",
            build_weighted_spheres([r8_tr_u, fm_tr_u, ws_tr_u, fis_tr_u], [0.25, 0.25, 0.25, 0.25]),
            build_weighted_spheres([r8_te_u, fm_te_u, ws_te_u, fis_te_u], [0.25, 0.25, 0.25, 0.25]),
            [("RGB8", 192), ("FM", 93), ("WS", 81), ("Fisher", 6)], 2 * (192 + 174), 174 * 6,
        ),
        _run(
            "rgb16_fm_ws_zern_fisher_sphere", "12. RGB16+FM+WS+Zernike+Fisher (Penta)", "multi_sphere",
            build_weighted_spheres([r16_tr_u, fm_tr_u, ws_tr_u, zn_tr_u, fis_tr_u], [0.2, 0.2, 0.2, 0.2, 0.2]),
            build_weighted_spheres([r16_te_u, fm_te_u, ws_te_u, zn_te_u, fis_te_u], [0.2, 0.2, 0.2, 0.2, 0.2]),
            [("RGB16", 768), ("FM", 93), ("WS", 81), ("Zernike", 75), ("Fisher", 6)], 2 * (768 + 174 + 75), 174 * 6,
        ),
    ]

    # Weight sweep: w_rgb in [0, 1] vs remaining spectral budget (FM 0.25, WS 0.25, Fisher 0.50 of spectral)
    print("\n  Sweep peso energetico RGB vs Spettrale (FM+WS+Fisher):", flush=True)
    w_sweep = []
    for w_rgb in (0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.0):
        rem = 1.0 - w_rgb
        ws_list = [w_rgb, rem * 0.25, rem * 0.25, rem * 0.50]
        Vtr = build_weighted_spheres([r16_tr_u, fm_tr_u, ws_tr_u, fis_tr_u], ws_list)
        Vte = build_weighted_spheres([r16_te_u, fm_te_u, ws_te_u, fis_te_u], ws_list)
        ta = calibrate_sphere_temperature(Vtr[sel], t_eff_ref=t_fis_ref, W_ref=fis_tr_u[sel])
        m = evaluate_bipolar(Vtr[sel], y_wit, M_mass, Vte, y_te, n_classes=7, t_eff=ta, instr_name=f"wrgb_{int(w_rgb*100)}")
        w_sweep.append({
            "w_rgb": w_rgb,
            "w_fm": round(rem * 0.25, 4),
            "w_ws": round(rem * 0.25, 4),
            "w_fisher": round(rem * 0.50, 4),
            "obj_auroc": m["obj_auroc"],
            "obj_f1": m["obj_f1"],
            "cls_acc": m["cls_acc"],
            "cls_macro_f1": m["cls_macro_f1"],
            "all7_acc": m["all7_acc"],
        })
        print(
            f"    w_RGB={w_rgb*100:5.1f}% | AUROC={m['obj_auroc']*100:5.1f}% | ObjF1={m['obj_f1']*100:5.1f}% | "
            f"6-Cls={m['cls_acc']*100:5.1f}% | MF1={m['cls_macro_f1']*100:5.1f}%",
            flush=True,
        )

    # Color robustness on real unseen SDD crops
    print("\n  Test robustezza a shift cromatici su ritagli SDD reali:", flush=True)
    color_robustness = {}
    for pert in ("none", "cool_tint", "hue_shift_120"):
        if pert == "none":
            te_p = te_c
        else:
            te_p = np.asarray([apply_color_perturbation(c, pert) for c in te_c], dtype=np.uint8)
        r16_p = _l2_normalize_rows(apply_zscore(compute_rgb_flat_batch(te_p, 16), mu_r16, sd_r16))
        fm_p, ws_p = compute_fm_ws_batch_raw_rgb(te_p)
        fm_pu = _l2_normalize_rows(apply_zscore(fm_p, mu_fm, sd_fm))
        ws_pu = _l2_normalize_rows(apply_zscore(ws_p, mu_ws, sd_ws))
        fis_pu = apply_fisher_sphere(np.hstack([fm_p, ws_p]), mu_sp, sd_sp, W_fis)

        # Evaluate 4 representative models
        res_p = {}
        for mname, Mtr, Mte in [
            ("only_rgb_16", r16_tr_u, r16_p),
            ("only_fisher", fis_tr_u, fis_pu),
            ("rgb16_fm_ws_fisher_raw", np.hstack([r16_tr_s, fm_tr_s, ws_tr_s, fis_tr_u]), np.hstack([apply_zscore(compute_rgb_flat_batch(te_p, 16), mu_r16, sd_r16), apply_zscore(fm_p, mu_fm, sd_fm), apply_zscore(ws_p, mu_ws, sd_ws), fis_pu])),
            ("rgb16_fm_ws_fisher_sphere", build_weighted_spheres([r16_tr_u, fm_tr_u, ws_tr_u, fis_tr_u], [0.25, 0.25, 0.25, 0.25]), build_weighted_spheres([r16_p, fm_pu, ws_pu, fis_pu], [0.25, 0.25, 0.25, 0.25])),
        ]:
            t_e = 1.0 * (Mtr.shape[1] / 40.0) if mname.endswith("_raw") else calibrate_sphere_temperature(Mtr[sel], t_eff_ref=t_fis_ref, W_ref=fis_tr_u[sel])
            ev = evaluate_bipolar(Mtr[sel], y_wit, M_mass, Mte, y_te, n_classes=7, t_eff=t_e, instr_name=f"col_{pert}_{mname}")
            res_p[mname] = {
                "obj_auroc": ev["obj_auroc"],
                "cls_acc": ev["cls_acc"],
                "cls_macro_f1": ev["cls_macro_f1"],
            }
        color_robustness[pert] = res_p
        print(
            f"    {pert:14s} | RGB16={res_p['only_rgb_16']['cls_acc']*100:4.1f}% | "
            f"Fisher={res_p['only_fisher']['cls_acc']*100:4.1f}% | "
            f"RawConcat={res_p['rgb16_fm_ws_fisher_raw']['cls_acc']*100:4.1f}% | "
            f"QuadSphere={res_p['rgb16_fm_ws_fisher_sphere']['cls_acc']*100:4.1f}%",
            flush=True,
        )

    out_crop = {
        "train_scenes": list(TRAIN_SCENES),
        "test_scenes": list(TEST_SCENES),
        "n_train_total": int(len(y_tr)),
        "n_witnesses": int(len(sel)),
        "n_test_total": int(len(y_te)),
        "n_test_objects": int(np.sum(y_te > 0)),
        "n_test_background": int(np.sum(y_te == 0)),
        "configs": configs,
        "rgb_weight_sweep": w_sweep,
        "color_robustness": color_robustness,
    }
    cache_json.parent.mkdir(parents=True, exist_ok=True)
    cache_json.write_text(json.dumps(out_crop, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_crop


# ---------------------------------------------------------------------------
# Part 3: End-to-End SDD Video Annotation (Raw RGB + Spectral Filters)
# ---------------------------------------------------------------------------

def _extract_raw_train_samples(entries_map: dict, train_keys: tuple[str, ...], cache_path: Path) -> dict[str, np.ndarray]:
    """Extract raw RGB patches + FM + WS + aux cues from training SDD videos (cached)."""
    if cache_path.is_file():
        print(f"  [Cache] Caricamento campioni training RGB+Spettrali da {cache_path.name}", flush=True)
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    print(f"  Estrazione campioni training RGB+Spettrali da {len(train_keys)} video SDD...", flush=True)
    rng = np.random.default_rng(42)
    rgb16_l, rgb8_l, fm_l, ws_l, aux_l, cls_l = [], [], [], [], [], []
    n_frames_per_vid = 12
    frame_stride = 5

    for vkey in train_keys:
        if vkey not in entries_map:
            continue
        entry = entries_map[vkey]
        gt_rows = read_annotations(entry.annotations_path, keep_lost=False)
        gt_by_f = group_by_frame(gt_rows, include_lost=False)
        with VideoReader(entry.video_path) as vr:
            total_v = vr.meta.frame_count
            W, H = vr.meta.width, vr.meta.height
            ref_diag = float(np.hypot(W, H))
            lag = default_sharp_lag(vr.meta.fps)
            sharp_eng = SharpChangeProposalEngine(
                work_max_dim=720, max_proposals=45, suppress_shadows=True, trim_shadow_tails=True, compute_flow=True
            )
            avail = sorted(f for f in gt_by_f.keys() if 0 <= f < total_v)
            if not avail:
                continue
            pick_idx = np.linspace(0, len(avail) - 1, min(n_frames_per_vid, len(avail)), dtype=int)
            picked = [avail[i] for i in sorted(set(pick_idx.tolist()))]

            triplets = []
            for ff in picked[:: max(1, len(picked) // 6)][:6]:
                fp_i = max(0, ff - lag) if ff >= lag else min(total_v - 1, ff + lag)
                fn_i = min(total_v - 1, ff + lag) if ff + lag < total_v else max(0, ff - 2 * lag)
                fm_f, fc_f, fp_f = vr.read_frame(fp_i), vr.read_frame(ff), vr.read_frame(fn_i)
                if fm_f is not None and fc_f is not None and fp_f is not None:
                    triplets.append((fm_f, fc_f, fp_f))
            if len(triplets) >= 4:
                sharp_eng.fit_flicker_mask(triplets)

            def _add_raw(frame_rgb: np.ndarray, box, mfeat, cues, cidx: int) -> None:
                p32 = _extract_context_patch_32(frame_rgb, box, context_scale=1.45)
                p_u8 = np.clip(p32 * 255.0, 0, 255).astype(np.uint8)
                rgb16_l.append(compute_image16_descriptor(p32))
                rgb8_l.append((np.asarray(Image.fromarray(p_u8).resize((8, 8), Image.BILINEAR), dtype=np.float64) / 255.0).ravel())
                fm_l.append(compute_fourier_mellin_descriptor(p32))
                ws_l.append(compute_wavelet_scattering_descriptor(p32))
                aux_l.append(_box_geom_and_cues(box, ref_diag, mfeat, cues))
                cls_l.append(cidx)

            for fidx in picked:
                fp_i = max(0, fidx - lag) if fidx >= lag else min(total_v - 1, fidx + lag)
                fn_i = min(total_v - 1, fidx + lag) if fidx + lag < total_v else max(0, fidx - 2 * lag)
                fm_f, fc_f, fp_f = vr.read_frame(fp_i), vr.read_frame(fidx), vr.read_frame(fn_i)
                if fm_f is None or fc_f is None or fp_f is None:
                    continue
                props, sres = sharp_eng.propose(fm_f, fc_f, fp_f)
                gts = [r for r in gt_by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in DETECTOR_CLASS_TO_IDX]
                if len(gts) > 16:
                    sel_g = rng.choice(len(gts), size=16, replace=False)
                    gts = [gts[i] for i in sel_g]
                gt_boxes = [r.box for r in gts]

                # Positive GT boxes
                for r in gts:
                    wb = scale_box_to_work(r.box, sres.scale, sres.tensor_u8.shape[:2])
                    patch_fg = sres.fg_norm[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])]
                    me = float(patch_fg.mean()) if patch_fg.size else 0.35
                    ff = float((patch_fg >= 0.25).mean()) if patch_fg.size else 0.35
                    cues = compute_box_physical_cues(sres, wb)
                    _add_raw(fc_f, r.box, (me, ff, 0.0), cues, DETECTOR_CLASS_TO_IDX[r.label])

                # Hard motion negatives from SharpChange (IoU < 0.15 with GT)
                negs = [mp for mp in props if not gt_boxes or max(bbox_iou(mp.box, gb) for gb in gt_boxes) < 0.15]
                if len(negs) > 10:
                    negs = [negs[i] for i in rng.choice(len(negs), 10, replace=False)]
                for mp in negs:
                    wb = scale_box_to_work(mp.box, sres.scale, sres.tensor_u8.shape[:2])
                    cues = compute_box_physical_cues(sres, wb)
                    _add_raw(fc_f, mp.box, mp.motion_features, cues, 0)
        print(f"    {vkey}: accumulati {len(cls_l)} campioni", flush=True)

    bundle = {
        "rgb16": np.asarray(rgb16_l, dtype=np.float32),
        "rgb8": np.asarray(rgb8_l, dtype=np.float32),
        "fm": np.asarray(fm_l, dtype=np.float32),
        "ws": np.asarray(ws_l, dtype=np.float32),
        "aux": np.asarray(aux_l, dtype=np.float32),
        "cls": np.asarray(cls_l, dtype=np.int16),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **bundle)
    return bundle


def _extract_test_proposals_once(entry, *, start_frame: int = 0, max_frames: int = 35, frame_stride: int = 5) -> dict:
    """Run SharpChangeProposalEngine once per test video and cache raw RGB + spectral features per proposal."""
    frames_data = []
    with VideoReader(entry.video_path) as vr:
        total_v = vr.meta.frame_count
        fps = float(vr.meta.fps)
        W, H = int(vr.meta.width), int(vr.meta.height)
        ref_diag = float(np.hypot(W, H))
        lag = default_sharp_lag(fps)
        sharp_eng = SharpChangeProposalEngine(
            work_max_dim=720, max_proposals=45, suppress_shadows=True, trim_shadow_tails=True, compute_flow=True
        )
        # Fit flicker mask on first 6 evenly spaced triplets
        f_indices = [start_frame + s * frame_stride for s in range(max_frames) if start_frame + s * frame_stride < total_v]
        triplets = []
        for fi in f_indices[:: max(1, len(f_indices) // 6)][:6]:
            fp_i = max(0, fi - lag) if fi >= lag else min(total_v - 1, fi + lag)
            fn_i = min(total_v - 1, fi + lag) if fi + lag < total_v else max(0, fi - 2 * lag)
            fm_f, fc_f, fp_f = vr.read_frame(fp_i), vr.read_frame(fi), vr.read_frame(fn_i)
            if fm_f is not None and fc_f is not None and fp_f is not None:
                triplets.append((fm_f, fc_f, fp_f))
        if len(triplets) >= 4:
            sharp_eng.fit_flicker_mask(triplets)

        for fi in f_indices:
            fp_i = max(0, fi - lag) if fi >= lag else min(total_v - 1, fi + lag)
            fn_i = min(total_v - 1, fi + lag) if fi + lag < total_v else max(0, fi - 2 * lag)
            fm_f, fc_f, fp_f = vr.read_frame(fp_i), vr.read_frame(fi), vr.read_frame(fn_i)
            if fm_f is None or fc_f is None or fp_f is None:
                continue
            props, sres = sharp_eng.propose(fm_f, fc_f, fp_f)
            n_b = len(props)
            if n_b == 0:
                frames_data.append({
                    "frame_idx": fi,
                    "fps": fps,
                    "W": W,
                    "H": H,
                    "boxes": np.zeros((0, 4), dtype=np.float64),
                    "rgb16": np.zeros((0, 768), dtype=np.float64),
                    "rgb8": np.zeros((0, 192), dtype=np.float64),
                    "fm": np.zeros((0, 93), dtype=np.float64),
                    "ws": np.zeros((0, 81), dtype=np.float64),
                    "aux": np.zeros((0, 8), dtype=np.float64),
                })
                continue
            r16 = np.empty((n_b, 768), dtype=np.float64)
            r8 = np.empty((n_b, 192), dtype=np.float64)
            fm = np.empty((n_b, 93), dtype=np.float64)
            ws = np.empty((n_b, 81), dtype=np.float64)
            aux = np.empty((n_b, 8), dtype=np.float64)
            boxes = np.empty((n_b, 4), dtype=np.float64)
            for j, mp in enumerate(props):
                bx = mp.box
                boxes[j] = [float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])]
                p32 = _extract_context_patch_32(fc_f, bx, context_scale=1.45)
                p_u8 = np.clip(p32 * 255.0, 0, 255).astype(np.uint8)
                r16[j] = compute_image16_descriptor(p32)
                r8[j] = (np.asarray(Image.fromarray(p_u8).resize((8, 8), Image.BILINEAR), dtype=np.float64) / 255.0).ravel()
                fm[j] = compute_fourier_mellin_descriptor(p32)
                ws[j] = compute_wavelet_scattering_descriptor(p32)
                wb = scale_box_to_work(bx, sres.scale, sres.tensor_u8.shape[:2])
                cues = compute_box_physical_cues(sres, wb)
                aux[j] = _box_geom_and_cues(bx, ref_diag, mp.motion_features, cues)
            frames_data.append({
                "frame_idx": fi,
                "fps": fps,
                "W": W,
                "H": H,
                "boxes": boxes,
                "rgb16": r16,
                "rgb8": r8,
                "fm": fm,
                "ws": ws,
                "aux": aux,
            })
    return {"video_key": entry.key, "gt_path": entry.annotations_path, "frames": frames_data}


def _annotate_from_proposals(
    os_inst: BipolarOS,
    instr_name: str,
    t_eff: float,
    feature_fn,
    test_bundle: dict,
    out_txt: Path,
    *,
    obj_thresh: float = 0.50,
    min_hits: int = 3,
    max_occlusion_steps: int = 2,
    match_max_dist_px: float = 58.0,
) -> dict:
    """Evaluate one BipolarOS instruction on shared proposals with a pure constant-velocity tracker."""
    t0 = time.perf_counter()
    frames = test_bundle["frames"]
    if not frames:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0, "class_acc": 0.0, "mean_iou": 0.0, "mota": 0.0, "tracks": 0}
    ticks_start = int(os_inst.core.ticks)
    n_det_total = 0

    next_tid = 0
    tracks: list[dict] = []  # active & finished tracks
    finished_tracks: list[dict] = []

    for fd in frames:
        fi = int(fd["frame_idx"])
        boxes = fd["boxes"]
        dets: list[dict] = []
        if len(boxes) > 0:
            X = feature_fn(fd)
            for j in range(len(boxes)):
                res = os_inst.execute(instr_name, minus=X[j].tolist(), temperature=float(t_eff), mode="exact")
                p = np.clip(np.asarray(res["plus"], dtype=np.float64), 0.0, 1.0)
                s = float(p.sum())
                probs = p / s if s > 1e-12 else np.full(7, 1.0 / 7.0)
                p_obj = float(1.0 - probs[0])
                if p_obj < obj_thresh:
                    continue
                cls_probs = probs[1:]
                cls_probs = cls_probs / max(float(cls_probs.sum()), 1e-12)
                bx = boxes[j]
                dets.append({
                    "box": (float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])),
                    "cx": 0.5 * (float(bx[0]) + float(bx[2])),
                    "cy": 0.5 * (float(bx[1]) + float(bx[3])),
                    "p_obj": p_obj,
                    "cls_probs": cls_probs,
                })
        n_det_total += len(dets)

        # Greedy association by centroid distance + mild IoU bonus
        pairs = []
        for ti, trk in enumerate(tracks):
            px = trk["cx"] + trk["vx"]
            py = trk["cy"] + trk["vy"]
            for di, d in enumerate(dets):
                dist = float(np.hypot(d["cx"] - px, d["cy"] - py))
                iou = bbox_iou(trk["box"], d["box"])
                if dist <= match_max_dist_px or iou >= 0.15:
                    cost = dist - 25.0 * iou
                    pairs.append((cost, ti, di))
        pairs.sort(key=lambda t: t[0])
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            trk = tracks[ti]
            d = dets[di]
            dt_f = max(1, fi - trk["last_frame"])
            nvx = (d["cx"] - trk["cx"]) / dt_f * 5.0
            nvy = (d["cy"] - trk["cy"]) / dt_f * 5.0
            trk["vx"] = 0.6 * trk["vx"] + 0.4 * nvx
            trk["vy"] = 0.6 * trk["vy"] + 0.4 * nvy
            trk["cx"], trk["cy"] = d["cx"], d["cy"]
            trk["box"] = d["box"]
            trk["last_frame"] = fi
            trk["misses"] = 0
            trk["hits"] += 1
            trk["cls_sum"] += d["cls_probs"]
            trk["obs"].append((fi, d["box"]))

        still_active = []
        for ti, trk in enumerate(tracks):
            if ti not in used_t:
                trk["misses"] += 1
                trk["cx"] += trk["vx"]
                trk["cy"] += trk["vy"]
            if trk["misses"] <= max_occlusion_steps:
                still_active.append(trk)
            else:
                finished_tracks.append(trk)
        tracks = still_active

        for di, d in enumerate(dets):
            if di in used_d:
                continue
            tracks.append({
                "tid": next_tid,
                "cx": d["cx"],
                "cy": d["cy"],
                "vx": 0.0,
                "vy": 0.0,
                "box": d["box"],
                "last_frame": fi,
                "misses": 0,
                "hits": 1,
                "cls_sum": d["cls_probs"].copy(),
                "obs": [(fi, d["box"])],
            })
            next_tid += 1

    all_tracks = finished_tracks + tracks
    rows: list[AnnotationRow] = []
    n_confirmed = 0
    for trk in all_tracks:
        if trk["hits"] < min_hits:
            continue
        label = CLASS_NAMES[int(np.argmax(trk["cls_sum"]))]
        tid = n_confirmed
        n_confirmed += 1
        for fi, bx in trk["obs"]:
            rows.append(AnnotationRow(
                track_id=tid,
                xmin=int(round(bx[0])),
                ymin=int(round(bx[1])),
                xmax=int(round(bx[2])),
                ymax=int(round(bx[3])),
                frame=int(fi),
                lost=0,
                occluded=0,
                generated=0,
                label=label,
            ))

    rows.sort(key=lambda r: (r.frame, r.track_id))
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    write_annotations(out_txt, rows)

    fr = (frames[0]["frame_idx"], frames[-1]["frame_idx"])
    ev = evaluate_files(test_bundle["gt_path"], out_txt, iou_thresh=0.30, frame_range=fr)
    ov = ev["overall"]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "precision": round(float(ov["precision"]), 4),
        "recall": round(float(ov["recall"]), 4),
        "f1": round(float(ov["f1"]), 4),
        "class_acc": round(float(ov["class_accuracy_on_matched"]), 4),
        "mean_iou": round(float(ov["mean_iou"]), 4),
        "mota": round(float(ov["mota"]), 4),
        "center_hit_recall": round(float(ov.get("center_hit_recall", 0.0)), 4),
        "gt_boxes": int(ov["gt_boxes"]),
        "pred_boxes": int(ov["pred_boxes"]),
        "tracks": int(ov["pred_tracks"]),
        "detections_raw": int(n_det_total),
        "ms_per_frame": round(elapsed_ms / max(len(frames), 1), 2),
        "syn2pre_ticks": int(os_inst.core.ticks - ticks_start),
        "annotations_path": str(out_txt),
    }


def run_video_annotation_benchmark() -> dict:
    print("\n=== [2/3] Benchmark End-to-End Video Annotation su SDD (annotations.txt reali) ===", flush=True)
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    cache_p = EXP_DIR / "results" / "raw_rgb_spectral_train_cache.npz"
    tr = _extract_raw_train_samples(entries_map, VA_TRAIN_KEYS, cache_p)

    r16_tr = tr["rgb16"].astype(np.float64)
    r8_tr = tr["rgb8"].astype(np.float64)
    fm_tr = tr["fm"].astype(np.float64)
    ws_tr = tr["ws"].astype(np.float64)
    aux_tr = tr["aux"].astype(np.float64)
    y_tr = tr["cls"].astype(int)

    sel, M_mass = select_stratified_witnesses(y_tr, max_witnesses=560, seed=42)
    y_wit = y_tr[sel]
    vals, cnts = np.unique(y_wit, return_counts=True)
    print(f"  Testimoni BipolarOS: {len(sel)} (da {len(y_tr)} campioni) | classi={dict(zip(vals.tolist(), cnts.tolist()))}", flush=True)

    # Fit analytical transforms strictly on train
    mu_r16, sd_r16 = fit_zscore(r16_tr)
    mu_r8, sd_r8 = fit_zscore(r8_tr)
    mu_fm, sd_fm = fit_zscore(fm_tr)
    mu_ws, sd_ws = fit_zscore(ws_tr)
    mu_aux, sd_aux = fit_zscore(aux_tr)

    r16_s = apply_zscore(r16_tr, mu_r16, sd_r16)
    r8_s = apply_zscore(r8_tr, mu_r8, sd_r8)
    fm_s = apply_zscore(fm_tr, mu_fm, sd_fm)
    ws_s = apply_zscore(ws_tr, mu_ws, sd_ws)
    aux_s = apply_zscore(aux_tr, mu_aux, sd_aux)

    r16_u = _l2_normalize_rows(r16_s)
    r8_u = _l2_normalize_rows(r8_s)
    fm_u = _l2_normalize_rows(fm_s)
    ws_u = _l2_normalize_rows(ws_s)
    aux_u = _l2_normalize_rows(aux_s)

    spec_tr = np.hstack([fm_tr, ws_tr])
    mu_sp, sd_sp, W_fis = fit_fisher_transform(spec_tr, y_tr, reg=0.25)
    fis_u = apply_fisher_sphere(spec_tr, mu_sp, sd_sp, W_fis)
    t_fis_ref = 0.08 * (6.0 / 40.0)

    # Helper transform functions for test frames
    def _tr_r16_s(fd): return apply_zscore(fd["rgb16"], mu_r16, sd_r16)
    def _tr_r16_u(fd): return _l2_normalize_rows(_tr_r16_s(fd))
    def _tr_r8_u(fd): return _l2_normalize_rows(apply_zscore(fd["rgb8"], mu_r8, sd_r8))
    def _tr_fm_s(fd): return apply_zscore(fd["fm"], mu_fm, sd_fm)
    def _tr_fm_u(fd): return _l2_normalize_rows(_tr_fm_s(fd))
    def _tr_ws_s(fd): return apply_zscore(fd["ws"], mu_ws, sd_ws)
    def _tr_ws_u(fd): return _l2_normalize_rows(_tr_ws_s(fd))
    def _tr_aux_u(fd): return _l2_normalize_rows(apply_zscore(fd["aux"], mu_aux, sd_aux))
    def _tr_fis_u(fd): return apply_fisher_sphere(np.hstack([fd["fm"], fd["ws"]]), mu_sp, sd_sp, W_fis)

    model_specs = [
        (
            "va_only_rgb16",
            "Solo RGB 16x16x3 (Sfera)",
            r16_u,
            _tr_r16_u,
            False,
        ),
        (
            "va_only_fm_ws",
            "Solo FM + Wavelet (Doppia Sfera)",
            build_weighted_spheres([fm_u, ws_u], [0.5, 0.5]),
            lambda fd: build_weighted_spheres([_tr_fm_u(fd), _tr_ws_u(fd)], [0.5, 0.5]),
            False,
        ),
        (
            "va_only_fisher",
            "Solo Fisher(FM+WS) (Sfera)",
            fis_u,
            _tr_fis_u,
            False,
        ),
        (
            "va_rgb16_fm_ws_fisher_raw",
            "RGB16 + FM + WS + Fisher (Concat Grezza)",
            np.hstack([r16_s, fm_s, ws_s, fis_u]),
            lambda fd: np.hstack([_tr_r16_s(fd), _tr_fm_s(fd), _tr_ws_s(fd), _tr_fis_u(fd)]),
            True,
        ),
        (
            "va_rgb16_fm_ws_fisher_balanced",
            "RGB16 + FM + WS + Fisher (Quad-Sfera)",
            build_weighted_spheres([r16_u, fm_u, ws_u, fis_u], [0.25, 0.25, 0.25, 0.25]),
            lambda fd: build_weighted_spheres([_tr_r16_u(fd), _tr_fm_u(fd), _tr_ws_u(fd), _tr_fis_u(fd)], [0.25, 0.25, 0.25, 0.25]),
            False,
        ),
        (
            "va_rgb8_fm_ws_fisher_balanced",
            "RGB8 + FM + WS + Fisher (Compatta)",
            build_weighted_spheres([r8_u, fm_u, ws_u, fis_u], [0.25, 0.25, 0.25, 0.25]),
            lambda fd: build_weighted_spheres([_tr_r8_u(fd), _tr_fm_u(fd), _tr_ws_u(fd), _tr_fis_u(fd)], [0.25, 0.25, 0.25, 0.25]),
            False,
        ),
        (
            "va_rgb16_fm_ws_fisher_aux_balanced",
            "RGB16 + FM + WS + Fisher + Aux (Penta-Sfera)",
            build_weighted_spheres([r16_u, fm_u, ws_u, fis_u, aux_u], [0.20, 0.20, 0.20, 0.25, 0.15]),
            lambda fd: build_weighted_spheres([_tr_r16_u(fd), _tr_fm_u(fd), _tr_ws_u(fd), _tr_fis_u(fd), _tr_aux_u(fd)], [0.20, 0.20, 0.20, 0.25, 0.15]),
            False,
        ),
    ]

    # Pre-install all 7 models in native BipolarOS
    installed = []
    for mid, mlabel, M_all, ffn, is_raw in model_specs:
        M_wit = M_all[sel]
        M_plus = np.zeros((len(sel), 7), dtype=np.float64)
        M_plus[np.arange(len(sel)), y_wit] = 1.0
        os_inst = BipolarOS()
        os_inst.install(Instruction(
            name=mid,
            minus=M_wit,
            plus=M_plus,
            symbols=[f"w_{i}" for i in range(len(sel))],
            mass=M_mass,
            provenance={"role": mid},
        ))
        t_eff = 1.0 * (M_wit.shape[1] / 40.0) if is_raw else calibrate_sphere_temperature(M_wit, t_eff_ref=t_fis_ref, W_ref=fis_u[sel])
        installed.append((mid, mlabel, os_inst, float(t_eff), int(M_wit.shape[1]), ffn))

    # Extract test proposals ONCE per video so all 7 models see identical candidates
    test_bundles = {}
    for vkey, sf in VA_TEST_VIDEOS:
        print(f"  Estrazione proposte SharpChange su {vkey} (start={sf}, 35 frame, stride=5)...", flush=True)
        test_bundles[vkey] = _extract_test_proposals_once(entries_map[vkey], start_frame=sf, max_frames=35, frame_stride=5)
        n_prop = sum(len(fd["boxes"]) for fd in test_bundles[vkey]["frames"])
        print(f"    {vkey}: {n_prop} proposte totali estratte.", flush=True)

    videos_out = {}
    ann_root = EXP_DIR / "annotations"
    for vkey, tb in test_bundles.items():
        print(f"\n  --- Video Test: {vkey} ---", flush=True)
        v_res = {}
        for mid, mlabel, os_inst, t_eff, d_m, ffn in installed:
            out_txt = ann_root / vkey.replace("/", "_") / mid / "annotations.txt"
            r = _annotate_from_proposals(
                os_inst, mid, t_eff, ffn, tb, out_txt,
                obj_thresh=0.50, min_hits=3, max_occlusion_steps=2,
            )
            r["label"] = mlabel
            r["d_minus"] = d_m
            r["t_eff"] = round(t_eff, 6)
            v_res[mid] = r
            print(
                f"    {mlabel:44s} | d={d_m:3d} | F1={r['f1']*100:5.1f}% (P={r['precision']*100:5.1f}% R={r['recall']*100:5.1f}%) "
                f"| Cls={r['class_acc']*100:5.1f}% | IoU={r['mean_iou']:.3f} | MOTA={r['mota']*100:+6.1f}% | {r['ms_per_frame']:5.1f} ms/fr",
                flush=True,
            )
        videos_out[vkey] = v_res

    # Compute macro-average across the 3 held-out test videos
    macro_avg = {}
    for mid, mlabel, _, t_eff, d_m, _ in installed:
        rows = [videos_out[v][mid] for v in VA_TEST_KEYS]
        macro_avg[mid] = {
            "label": mlabel,
            "d_minus": d_m,
            "mean_f1": round(float(np.mean([r["f1"] for r in rows])), 4),
            "mean_precision": round(float(np.mean([r["precision"] for r in rows])), 4),
            "mean_recall": round(float(np.mean([r["recall"] for r in rows])), 4),
            "mean_class_acc": round(float(np.mean([r["class_acc"] for r in rows])), 4),
            "mean_iou": round(float(np.mean([r["mean_iou"] for r in rows])), 4),
            "mean_mota": round(float(np.mean([r["mota"] for r in rows])), 4),
            "mean_ms_per_frame": round(float(np.mean([r["ms_per_frame"] for r in rows])), 2),
        }

    return {
        "train_videos": list(VA_TRAIN_KEYS),
        "test_videos": list(VA_TEST_KEYS),
        "n_train_samples": int(len(y_tr)),
        "n_witnesses": int(len(sel)),
        "class_counts_witnesses": {ALL_DETECTOR_CLASSES[int(k)]: int(v) for k, v in zip(vals, cnts)},
        "by_video": videos_out,
        "macro_average_3_videos": macro_avg,
    }


# ---------------------------------------------------------------------------
# Part 4: Figures
# ---------------------------------------------------------------------------

def generate_figures(crop_res: dict, va_res: dict, fig_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # Figure 1: Input Dimensions & Crop Benchmark
    cfgs = crop_res["configs"]
    labels = [c["label"].split(". ", 1)[1] for c in cfgs]
    y_pos = np.arange(len(cfgs))

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.4), dpi=150)

    # Panel A: AUROC vs 6-Class Acc vs Macro-F1
    ax = axes[0]
    h = 0.27
    ax.barh(y_pos - h, [c["obj_auroc"] * 100 for c in cfgs], h, color="#2563eb", label="AUROC Ogg./Sfondo (%)")
    ax.barh(y_pos, [c["cls_acc"] * 100 for c in cfgs], h, color="#16a34a", label="Accuratezza 6 Classi (%)")
    ax.barh(y_pos + h, [c["cls_macro_f1"] * 100 for c in cfgs], h, color="#d97706", label="Macro-F1 6 Classi (%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Punteggio su SDD Reale Mai Visto (%)")
    ax.set_title("A. Ritagli Reali SDD (863 test, ZERO Taglia Box)")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    # Panel B: d_minus (parameters per witness) vs 6-class Acc
    ax = axes[1]
    fam_colors = {"singola": "#64748b", "raw_concat": "#dc2626", "multi_sphere": "#16a34a"}
    for c in cfgs:
        col = fam_colors[c["family"]]
        ax.scatter(c["d_minus"], c["cls_acc"] * 100, s=110, color=col, edgecolor="black", linewidth=0.6, zorder=4)
        ax.annotate(
            f"{c['label'].split('.')[0]} ({c['d_minus']})",
            (c["d_minus"], c["cls_acc"] * 100),
            textcoords="offset points", xytext=(5, 4), fontsize=7.5,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Parametri in input per testimone d_minus (scala log)")
    ax.set_ylabel("Accuratezza 6 Classi (%)")
    ax.set_title("B. Dimensione Input vs Accuratezza (Verde=Multi-Sfera, Rosso=Concat)")
    ax.grid(True, alpha=0.3)

    # Panel C: Energy dominance comparison for joint models
    ax = axes[2]
    joint_ids = ["rgb16_fisher_raw", "rgb16_fm_ws_raw", "rgb16_fisher_sphere", "rgb16_fm_ws_fisher_sphere", "rgb8_fm_ws_fisher_sphere"]
    j_cfgs = [c for c in cfgs if c["id"] in joint_ids]
    jx = np.arange(len(j_cfgs))
    rgb_pct = []
    spec_pct = []
    for c in j_cfgs:
        es = c["energy_shares"]
        rp = es.get("RGB16", es.get("RGB8", {"share_pct": 0.0}))["share_pct"]
        rgb_pct.append(rp)
        spec_pct.append(100.0 - rp)
    ax.bar(jx, rgb_pct, width=0.55, color="#ef4444", label="Quota Energia RGB (%)")
    ax.bar(jx, spec_pct, width=0.55, bottom=rgb_pct, color="#0ea5e9", label="Quota Energia Filtri Spettrali (%)")
    for i, (rp, sp) in enumerate(zip(rgb_pct, spec_pct)):
        ax.text(i, rp / 2, f"{rp:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if sp >= 8:
            ax.text(i, rp + sp / 2, f"{sp:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax.set_xticks(jx)
    ax.set_xticklabels(["RGB16+\nFisher\nRaw", "RGB16+\nFM+WS\nRaw", "RGB16+\nFisher\nSfera", "RGB16+FM\n+WS+Fis\nSfera", "RGB8+FM\n+WS+Fis\nSfera"], fontsize=8)
    ax.set_ylabel("Quota di Energia nella Distanza BipolarOS (%)")
    ax.set_title("C. Diagnosi Dominanza Energetica (Raw vs Multi-Sfera)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    p1 = fig_dir / "fig01_params_and_crop_accuracy.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # Figure 2: Weight Sweep & Color Shift Robustness
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=150)

    ax = axes[0]
    ws = crop_res["rgb_weight_sweep"]
    xs = [r["w_rgb"] * 100 for r in ws]
    ax.plot(xs, [r["obj_auroc"] * 100 for r in ws], "o-", lw=2.2, color="#2563eb", label="AUROC Ogg./Sfondo (%)")
    ax.plot(xs, [r["obj_f1"] * 100 for r in ws], "s--", lw=1.9, color="#0891b2", label="F1 Ogg./Sfondo (%)")
    ax.plot(xs, [r["cls_acc"] * 100 for r in ws], "D-", lw=2.4, color="#16a34a", label="Accuratezza 6 Classi (%)")
    ax.plot(xs, [r["cls_macro_f1"] * 100 for r in ws], "^-", lw=1.9, color="#d97706", label="Macro-F1 6 Classi (%)")
    ax.set_xlabel("Quota Energetica RGB (%)  [Resto: 25% FM + 25% WS + 50% Fisher]")
    ax.set_ylabel("Punteggio su SDD Reale Mai Visto (%)")
    ax.set_title("A. Bilanciamento Energetico RGB vs Spettrale (Multi-Sfera)")
    ax.set_ylim(0, 95)
    ax.legend(fontsize=8.2)
    ax.grid(alpha=0.3)

    ax = axes[1]
    cr = crop_res["color_robustness"]
    perts = ["none", "cool_tint", "hue_shift_120"]
    plabels = ["Originale", "cool_tint", "hue_shift_120"]
    xp = np.arange(len(perts))
    w = 0.2
    series = [
        ("only_rgb_16", "Solo RGB16", "#64748b"),
        ("only_fisher", "Solo Fisher", "#0ea5e9"),
        ("rgb16_fm_ws_fisher_raw", "Raw Concat", "#dc2626"),
        ("rgb16_fm_ws_fisher_sphere", "Quad-Sfera", "#16a34a"),
    ]
    for si, (k, nm, col) in enumerate(series):
        vals = [cr[p][k]["cls_acc"] * 100 for p in perts]
        bars = ax.bar(xp + (si - 1.5) * w, vals, w, color=col, label=nm)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(plabels)
    ax.set_ylabel("Accuratezza 6 Classi (%)")
    ax.set_title("B. Robustezza a Shift Cromatici su SDD Reale")
    ax.set_ylim(0, 62)
    ax.legend(fontsize=8.2)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    p2 = fig_dir / "fig02_rgb_weight_sweep_and_color_robustness.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # Figure 3: End-to-End Video Annotation Benchmark across 3 held-out SDD videos
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), dpi=150)
    m_keys = list(va_res["macro_average_3_videos"].keys())
    short_va = ["RGB16\nSfera", "FM+WS\nSfera", "Fisher\nSfera", "RGB16+Spec\nRaw", "RGB16+Spec\nQuad-Sfera", "RGB8+Spec\nCompatta", "RGB16+Spec\n+Aux"]
    colors_va = ["#64748b", "#38bdf8", "#0284c7", "#dc2626", "#16a34a", "#22c55e", "#7c3aed"]
    xv = np.arange(len(m_keys))

    for ax, metric, title, ylim in [
        (axes[0], "mean_f1", "A. Detection F1 Medio (3 Video Mai Visti)", 60),
        (axes[1], "mean_class_acc", "B. Accuratezza 6-Classi su Match (%)", 100),
        (axes[2], "mean_iou", "C. Mean IoU Medio (Riquadri Matched)", 0.65),
    ]:
        vals = [va_res["macro_average_3_videos"][k][metric] * (100 if metric != "mean_iou" else 1.0) for k in m_keys]
        bars = ax.bar(xv, vals, color=colors_va, width=0.62)
        for b, v in zip(bars, vals):
            fmt = f"{v:.1f}%" if metric != "mean_iou" else f"{v:.3f}"
            ax.text(b.get_x() + b.get_width() / 2, v + ylim * 0.02, fmt, ha="center", fontsize=8, fontweight="bold")
        ax.set_xticks(xv)
        ax.set_xticklabels(short_va, fontsize=7.6)
        ax.set_ylim(0, ylim)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    p3 = fig_dir / "fig03_video_annotation_benchmark.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def main() -> None:
    t0 = time.perf_counter()
    crop_res = run_crop_benchmark()
    va_res = run_video_annotation_benchmark()

    print("\n=== [3/3] Generazione Grafici e Audit Librerie Neurali ===", flush=True)
    figs = generate_figures(crop_res, va_res, EXP_DIR / "figures")
    forbidden = verify_no_neural_libraries()
    assert forbidden == [], f"Librerie neurali rilevate: {forbidden}"

    payload = {
        "experiment": "07_rgb_plus_spectral_video_annotation",
        "title": "Video Annotation in Syn²Pre puro: Immagine RGB + Filtri Spettrali (Fourier-Mellin, Wavelet Scattering, Zernike, Fisher)",
        "crop_benchmark": crop_res,
        "video_annotation_benchmark": va_res,
        "figures": figs,
        "forbidden_neural_modules": forbidden,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = EXP_DIR / "results" / "experiment_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[COMPLETATO in {payload['elapsed_sec']}s] JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
