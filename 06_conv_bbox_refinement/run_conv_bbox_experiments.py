"""Esperimento 06: Convoluzione Nativa Syn²Pre per il Raffinamento delle Bounding Box su SDD.

Implementa 4 paradigmi convoluzionali 100% puri in Syn²Pre (BipolarOS + Instruction,
ZERO reti neurali, ZERO scipy/sklearn/torch) e li confronta con i migliori baseline
dell'Esperimento 05 sullo stesso identico split rigoroso per scena:
  TRAIN       : bookstore/video0, coupa/video2, deathCircle/video0, gates/video8
  TEST UNSEEN : little/video0, nexus/video5, quad/video2

Architetture convoluzionali testate:
  1. Conv-Sep (2D->1D Separable Conv):
     Banco di istruzioni bipolari 2D condivise (Sobel X, Sobel Y, DoG/center-surround)
     fatte scorrere sulla patch via BipolarOS.execute, seguite da pooling separabile
     su profili 1D X/Y e convoluzione 1D di rilevazione bordo salita/discesa (step edge).
  2. Conv-Heatmap (Dense Object/Shadow Sliding Window):
     Una singola istruzione convoluzionale condivisa addestrata su patch locali
     (oggetto / ombra / sfondo) fatta scorrere su griglia 7x7 dentro la finestra di ricerca
     espansa (1.6x). Produce una mappa di calore 2D equivariante alla traslazione
     da cui si decodifica geometricamente il centro e la taglia del box.
  3. Conv-Side (Weight-Shared 4-Side Bilateral Edge Voter):
     Un'unica istruzione BipolarOS condivisa sui 4 lati (L, R, T, B) dopo rotazione/flip
     nel sistema canonico outward->inward. Moltiplica per 4x i testimoni di addestramento
     e rende la stima del bordo equivariante al lato e resistente alle code d'ombra.
  4. Conv-Fusion (Multi-Sphere Fusion):
     Fusione bilanciata su sfere unitarie di Conv-Sep + Conv-Heatmap + profili 4-lati + 24 cue bordi.
  5. Conv-Cascade (2-Stage Residual Cascade Out-of-Fold):
     Secondo stadio dedicato (nuova Instruction BipolarOS) addestrato sui RESIDUI REALI
     (out-of-fold per scena) del primo stadio a scala più stretta (1.28x), eliminando
     il distribution shift che penalizzava il 2-step ingenuo nell'Esperimento 05.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve()
EXP_DIR = _HERE.parent
PROJECT_ROOT = EXP_DIR.parent
EXP05_DIR = PROJECT_ROOT / "05_bbox_accuracy_experiments"
ANNOTATOR_DIR = PROJECT_ROOT / "02_video_annotator"
DIAG_DIR = PROJECT_ROOT / "03_vision_limits_diagnostics"
SDD_ROOT = PROJECT_ROOT.parent / "SDD"
WORKSPACE_ROOT = next(
    (p for p in _HERE.parents if (p / "synpre" / "core.py").is_file()),
    PROJECT_ROOT.parents[1],
)

for p in (WORKSPACE_ROOT, ANNOTATOR_DIR, DIAG_DIR, EXP05_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synpre.core import Instruction  # noqa: E402
from synpre.os import BipolarOS  # noqa: E402
from src.sdd_format import bbox_iou, discover_sdd_videos  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from diagnostics.data_loader import TEST_SCENES, TRAIN_SCENES  # noqa: E402
from diagnostics.exp07_spectral_spaces import _l2_normalize_rows  # noqa: E402

import run_bbox_experiments as exp05  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Primitiva Convoluzionale Nativa BipolarOS (Weight Sharing Esatto)
# ---------------------------------------------------------------------------

def _install_bipolar_filter(
    os_inst: BipolarOS,
    name: str,
    kernel: np.ndarray,
    bias: float = 0.0,
    alpha: float = 1e-4,
) -> None:
    """Installa un filtro convoluzionale lineare esatto in BipolarOS (2 testimoni)."""
    k_vec = np.asarray(kernel, dtype=np.float64).ravel()
    c_plus = max(0.0, -4.0 * alpha * float(bias))
    c_minus = max(0.0, 4.0 * alpha * float(bias))
    t_val = 1.0
    plus_ep = np.asarray([[t_val / alpha], [-t_val / alpha]], dtype=np.float64)
    instr = Instruction(
        name=name,
        minus=np.vstack([alpha * k_vec, -alpha * k_vec]),
        plus=plus_ep,
        symbols=["+f", "-f"],
        mass=np.array([1.0, 1.0], dtype=np.float64),
        cost=np.array([c_plus, c_minus], dtype=np.float64),
        provenance={"type": "bipolar_conv_filter", "shape": list(kernel.shape)},
    )
    os_inst.install(instr)


def _conv2d_bipolar(
    os_inst: BipolarOS,
    filter_name: str,
    img2d: np.ndarray,
    kh: int,
    kw: int,
    stride: int = 1,
) -> np.ndarray:
    """Applica un'istruzione condivisa BipolarOS su tutte le finestre locali (valid)."""
    H, W = img2d.shape[:2]
    oh = (H - kh) // stride + 1
    ow = (W - kw) // stride + 1
    out = np.empty((oh, ow), dtype=np.float64)
    for r in range(oh):
        r0 = r * stride
        for c in range(ow):
            c0 = c * stride
            patch = img2d[r0 : r0 + kh, c0 : c0 + kw].ravel().tolist()
            res = os_inst.execute(filter_name, minus=patch, temperature=1.0, mode="exact")
            out[r, c] = float(res["plus"][0])
    return out


def _conv1d_bipolar(
    os_inst: BipolarOS,
    filter_name: str,
    sig1d: np.ndarray,
    klen: int,
) -> np.ndarray:
    """Convoluzione 1D con padding replica ai bordi tramite BipolarOS.execute."""
    pad = klen // 2
    padded = np.pad(sig1d, (pad, klen - 1 - pad), mode="edge")
    out = np.empty(len(sig1d), dtype=np.float64)
    for i in range(len(sig1d)):
        win = padded[i : i + klen].tolist()
        res = os_inst.execute(filter_name, minus=win, temperature=1.0, mode="exact")
        out[i] = float(res["plus"][0])
    return out


def _build_conv_bank(os_inst: BipolarOS) -> None:
    """Installa il banco condiviso di kernel 2D e 1D in BipolarOS."""
    sobel_x = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
    sobel_y = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) / 8.0
    dog_3x3 = np.array([[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]) / 8.0
    step_rise = np.array([-1.0, -1.0, 1.0, 1.0]) / 4.0
    step_fall = np.array([1.0, 1.0, -1.0, -1.0]) / 4.0

    _install_bipolar_filter(os_inst, "conv2d.sobel_x", sobel_x)
    _install_bipolar_filter(os_inst, "conv2d.sobel_y", sobel_y)
    _install_bipolar_filter(os_inst, "conv2d.dog", dog_3x3)
    _install_bipolar_filter(os_inst, "conv1d.rise", step_rise)
    _install_bipolar_filter(os_inst, "conv1d.fall", step_fall)


def _crop_context_rgb(
    frame_u8: np.ndarray,
    box: Sequence[float],
    context_scale: float = 1.55,
    out_size: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Ritaglia una finestra contestuale attorno al box (float [0,1]) e restituisce anche il bg locale."""
    H, W = frame_u8.shape[:2]
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    bw = max(6.0, float(box[2]) - float(box[0]))
    bh = max(6.0, float(box[3]) - float(box[1]))
    ew, eh = bw * context_scale, bh * context_scale

    x1 = int(np.clip(np.floor(cx - 0.5 * ew), 0, W - 2))
    y1 = int(np.clip(np.floor(cy - 0.5 * eh), 0, H - 2))
    x2 = int(np.clip(np.ceil(cx + 0.5 * ew), x1 + 2, W))
    y2 = int(np.clip(np.ceil(cy + 0.5 * eh), y1 + 2, H))

    sub = frame_u8[y1:y2, x1:x2]
    arr = np.asarray(Image.fromarray(sub).resize((out_size, out_size), Image.BILINEAR), dtype=np.float64) / 255.0

    # Local background RGB from the outer border ring (immune to object interior)
    ring = np.concatenate([
        arr[0, :, :], arr[-1, :, :], arr[1:-1, 0, :], arr[1:-1, -1, :]
    ], axis=0)
    bg_rgb = np.median(ring, axis=0)
    return arr, bg_rgb


# ---------------------------------------------------------------------------
# 2. Idea 1: Separable 2D->1D Conv Profiles via BipolarOS
# ---------------------------------------------------------------------------

def extract_conv_sep_features(
    os_inst: BipolarOS,
    frame_u8: np.ndarray,
    box: Sequence[float],
    context_scale: float = 1.55,
    grid_size: int = 18,
) -> np.ndarray:
    """Estrae profili separabili X/Y da mappe di risposta convoluzionali BipolarOS."""
    rgb, bg_rgb = _crop_context_rgb(frame_u8, box, context_scale=context_scale, out_size=grid_size)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    bg_luma = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]) + 1e-4

    # Real BipolarOS 2D convolutions (weight sharing!)
    gx = _conv2d_bipolar(os_inst, "conv2d.sobel_x", luma, 3, 3, stride=1)
    gy = _conv2d_bipolar(os_inst, "conv2d.sobel_y", luma, 3, 3, stride=1)
    dog = _conv2d_bipolar(os_inst, "conv2d.dog", luma, 3, 3, stride=1)
    gmag = np.hypot(gx, gy)
    adx = np.abs(gx)
    ady = np.abs(gy)
    adog = np.abs(dog)

    # Interior foreground & shadow contrast maps (same cropped grid)
    inner = rgb[1:-1, 1:-1]
    diff_bg = np.linalg.norm(inner - bg_rgb[None, None, :], axis=-1)
    luma_rel = (luma[1:-1, 1:-1] - bg_luma) / (bg_luma + 0.08)

    # Separable 1D projections (X = mean over rows, Y = mean over cols)
    # Focus on central band (rows/cols 2:-2) to suppress background clutter at corners
    c = slice(2, -2)
    prof_fg_x = diff_bg[c, :].mean(axis=0)
    prof_fg_y = diff_bg[:, c].mean(axis=1)
    prof_edge_x = adx[c, :].mean(axis=0)
    prof_edge_y = ady[:, c].mean(axis=1)
    prof_dog_x = adog[c, :].mean(axis=0)
    prof_dog_y = adog[:, c].mean(axis=1)
    prof_luma_x = luma_rel[c, :].mean(axis=0)
    prof_luma_y = luma_rel[:, c].mean(axis=1)

    # Real BipolarOS 1D step-edge convolutions to pinpoint rising (x1/y1) and falling (x2/y2) edges!
    rise_x = _conv1d_bipolar(os_inst, "conv1d.rise", prof_fg_x, 4)
    fall_x = _conv1d_bipolar(os_inst, "conv1d.fall", prof_fg_x, 4)
    rise_y = _conv1d_bipolar(os_inst, "conv1d.rise", prof_fg_y, 4)
    fall_y = _conv1d_bipolar(os_inst, "conv1d.fall", prof_fg_y, 4)

    n = len(prof_fg_x)  # 16
    coords = np.linspace(-0.5 * context_scale, 0.5 * context_scale, n)

    def _soft_peak(sig: np.ndarray) -> tuple[float, float]:
        s_pos = np.maximum(sig, 0.0)
        p = s_pos ** 2
        denom = float(p.sum()) + 1e-8
        mu = float((coords * p).sum() / denom)
        sd = float(np.sqrt((((coords - mu) ** 2) * p).sum() / denom))
        return mu, sd

    # Analytic edge location estimates from 1D conv responses
    est_x1, sd_x1 = _soft_peak(rise_x)
    est_x2, sd_x2 = _soft_peak(fall_x)
    est_y1, sd_y1 = _soft_peak(rise_y)
    est_y2, sd_y2 = _soft_peak(fall_y)
    est_cx_fg, est_sx_fg = _soft_peak(prof_fg_x)
    est_cy_fg, est_sy_fg = _soft_peak(prof_fg_y)
    est_cx_gm, est_sx_gm = _soft_peak(gmag[c, :].mean(axis=0))
    est_cy_gm, est_sy_gm = _soft_peak(gmag[:, c].mean(axis=1))

    # Compact downsampled 1D profiles (8 bins each)
    def _bin8(v: np.ndarray) -> np.ndarray:
        return v.reshape(8, -1).mean(axis=1)

    geo_summary = np.asarray([
        est_x1, est_x2, est_x2 - est_x1, 0.5 * (est_x1 + est_x2),
        est_y1, est_y2, est_y2 - est_y1, 0.5 * (est_y1 + est_y2),
        sd_x1, sd_x2, sd_y1, sd_y2,
        est_cx_fg, est_cy_fg, est_sx_fg, est_sy_fg,
        est_cx_gm, est_cy_gm, est_sx_gm, est_sy_gm,
        # Dark-vs-edge ratio per quadrant (shadow indicator!)
        float(np.maximum(-prof_luma_x[: n // 2], 0).mean() - np.maximum(-prof_luma_x[n // 2 :], 0).mean()),
        float(np.maximum(-prof_luma_y[: n // 2], 0).mean() - np.maximum(-prof_luma_y[n // 2 :], 0).mean()),
        float(np.log1p(max(2.0, float(box[2]) - float(box[0])) / 24.0)),
        float(np.log1p(max(2.0, float(box[3]) - float(box[1])) / 24.0)),
    ], dtype=np.float64)

    return np.concatenate([
        geo_summary,
        _bin8(prof_fg_x), _bin8(prof_fg_y),
        _bin8(prof_edge_x), _bin8(prof_edge_y),
        _bin8(prof_dog_x), _bin8(prof_dog_y),
        _bin8(prof_luma_x), _bin8(prof_luma_y),
        _bin8(rise_x), _bin8(fall_x),
        _bin8(rise_y), _bin8(fall_y),
    ])


# ---------------------------------------------------------------------------
# 3. Idea 2: Convolutional Dense Object/Shadow Heatmap (Translation-Equivariant)
# ---------------------------------------------------------------------------

def _cell_descriptor(rgb_patch: np.ndarray, bg_rgb: np.ndarray, bg_luma: float) -> np.ndarray:
    """Descrittore locale compatto (12 dim) invariante alla scena per una cella 3x3."""
    p = rgb_patch
    luma = 0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2]
    diff = np.linalg.norm(p - bg_rgb[None, None, :], axis=-1)
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    grad = np.hypot(gx, gy)
    luma_rel = (luma - bg_luma) / (bg_luma + 0.06)
    # Shadow signature: darker than background, low chroma shift, low internal gradient
    mean_rgb = p.mean(axis=(0, 1))
    chroma_vec = (mean_rgb / (mean_rgb.sum() + 1e-4)) - (bg_rgb / (bg_rgb.sum() + 1e-4))
    chroma_dist = float(np.linalg.norm(chroma_vec))
    return np.asarray([
        float(diff.mean()),
        float(diff.max()),
        float(grad.mean()),
        float(grad.max()),
        float(luma_rel.mean()),
        float(luma_rel.min()),
        float(luma_rel.max()),
        float(luma.std()),
        chroma_dist,
        float(chroma_vec[0]),
        float(chroma_vec[1]),
        float(chroma_vec[2]),
    ], dtype=np.float64)


def _extract_grid_descriptors(
    frame_u8: np.ndarray,
    box: Sequence[float],
    context_scale: float = 1.65,
    grid_n: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Restituisce (G x G x 12) descrittori locali e (G x G x 2) coordinate normalizzate rispetto al box."""
    win_sz = grid_n * 3  # 21x21 -> 7x7 cells of 3x3
    rgb, bg_rgb = _crop_context_rgb(frame_u8, box, context_scale=context_scale, out_size=win_sz)
    bg_luma = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]) + 1e-4
    desc = np.empty((grid_n, grid_n, 12), dtype=np.float64)
    for r in range(grid_n):
        for c in range(grid_n):
            cell = rgb[r * 3 : (r + 1) * 3, c * 3 : (c + 1) * 3, :]
            desc[r, c] = _cell_descriptor(cell, bg_rgb, bg_luma)

    # Normalized cell center coordinates in proposal-box units ([-0.5, +0.5] = inside proposal)
    lin = np.linspace(-0.5 * context_scale + 0.5 * context_scale / grid_n,
                      0.5 * context_scale - 0.5 * context_scale / grid_n,
                      grid_n)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    coords = np.stack([xx, yy], axis=-1)
    return desc, coords


def _fit_conv_heatmap_instruction(
    os_inst: BipolarOS,
    tr_recs: list[dict],
    context_scale: float = 1.65,
    grid_n: int = 7,
    max_per_class: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Addestra un'unica Instruction convoluzionale (bg / shadow / object) sulle celle locali di TRAIN."""
    rng = np.random.default_rng(seed)
    X_obj, X_sh, X_bg = [], [], []

    for rec in tr_recs:
        fr = rec["frame"]
        pb = rec["prop_box"]
        gb = rec["gt_box"]
        desc, _ = _extract_grid_descriptors(fr, pb, context_scale=context_scale, grid_n=grid_n)

        pcx = 0.5 * (pb[0] + pb[2])
        pcy = 0.5 * (pb[1] + pb[3])
        pw = max(4.0, pb[2] - pb[0])
        ph = max(4.0, pb[3] - pb[1])
        ew, eh = pw * context_scale, ph * context_scale
        x0, y0 = pcx - 0.5 * ew, pcy - 0.5 * eh

        for r in range(grid_n):
            for c in range(grid_n):
                wx = x0 + (c + 0.5) / grid_n * ew
                wy = y0 + (r + 0.5) / grid_n * eh
                in_gt = (gb[0] <= wx <= gb[2]) and (gb[1] <= wy <= gb[3])
                in_prop = (pb[0] <= wx <= pb[2]) and (pb[1] <= wy <= pb[3])
                if in_gt:
                    X_obj.append(desc[r, c])
                elif in_prop and not in_gt:
                    # Inside proposal but outside GT -> shadow tail / false foreground!
                    X_sh.append(desc[r, c])
                else:
                    X_bg.append(desc[r, c])

    X_obj_a = np.asarray(X_obj, dtype=np.float64)
    X_sh_a = np.asarray(X_sh, dtype=np.float64)
    X_bg_a = np.asarray(X_bg, dtype=np.float64)
    X_all = np.vstack([X_obj_a, X_sh_a, X_bg_a])
    mu = X_all.mean(axis=0)
    sd = np.where(X_all.std(axis=0) > 1e-5, X_all.std(axis=0), 1.0)

    def _pick(arr: np.ndarray, k: int) -> np.ndarray:
        if len(arr) > k:
            idx = rng.choice(len(arr), size=k, replace=False)
            return arr[idx]
        return arr

    S_bg = _l2_normalize_rows((_pick(X_bg_a, max_per_class) - mu) / sd)
    S_sh = _l2_normalize_rows((_pick(X_sh_a, max_per_class) - mu) / sd)
    S_obj = _l2_normalize_rows((_pick(X_obj_a, max_per_class) - mu) / sd)

    M_minus = np.vstack([S_bg, S_sh, S_obj])
    y_cls = np.concatenate([
        np.zeros(len(S_bg), dtype=int),
        np.ones(len(S_sh), dtype=int),
        np.full(len(S_obj), 2, dtype=int),
    ])
    M_plus = np.zeros((len(M_minus), 3), dtype=np.float64)
    M_plus[np.arange(len(M_minus)), y_cls] = 1.0
    mass = np.concatenate([
        np.full(len(S_bg), 1.0 / max(len(S_bg), 1)),
        np.full(len(S_sh), 1.0 / max(len(S_sh), 1)),
        np.full(len(S_obj), 1.0 / max(len(S_obj), 1)),
    ])
    os_inst.install(Instruction(
        "conv_obj_shadow",
        M_minus,
        M_plus,
        [f"p_{i}" for i in range(len(M_minus))],
        mass=mass,
        provenance={"type": "convolutional_obj_shadow_heatmap"},
    ))
    return mu, sd


def extract_conv_heatmap_features(
    os_inst: BipolarOS,
    frame_u8: np.ndarray,
    box: Sequence[float],
    mu: np.ndarray,
    sd: np.ndarray,
    context_scale: float = 1.65,
    grid_n: int = 7,
    t_eff: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Esegue la convoluzione densa 7x7 tramite BipolarOS.execute e restituisce:
    - heatmap_feats: descrittore geometrico compatto + mappe di probabilità oggetto/ombra
    - direct_delta: decodifica geometrica diretta (dx, dy, dlogw, dlogh) dalla heatmap
    """
    desc, coords = _extract_grid_descriptors(frame_u8, box, context_scale=context_scale, grid_n=grid_n)
    flat_z = _l2_normalize_rows((desc.reshape(-1, 12) - mu) / sd)
    probs = np.empty((len(flat_z), 3), dtype=np.float64)
    for i in range(len(flat_z)):
        res = os_inst.execute("conv_obj_shadow", minus=flat_z[i].tolist(), temperature=t_eff, mode="exact")
        p = np.clip(np.asarray(res["plus"], dtype=np.float64), 0.0, 1.0)
        s = float(p.sum())
        probs[i] = p / s if s > 1e-12 else np.array([1 / 3, 1 / 3, 1 / 3])

    h_bg = probs[:, 0].reshape(grid_n, grid_n)
    h_sh = probs[:, 1].reshape(grid_n, grid_n)
    h_obj = probs[:, 2].reshape(grid_n, grid_n)

    # Pure geometric decode from objectness - shadow score
    score = np.clip(h_obj - 0.55 * h_sh, 0.0, 1.0)
    w = score ** 2 + 1e-6
    w_sum = float(w.sum())
    cx_est = float((coords[..., 0] * w).sum() / w_sum)
    cy_est = float((coords[..., 1] * w).sum() / w_sum)
    sx_est = float(np.sqrt((((coords[..., 0] - cx_est) ** 2) * w).sum() / w_sum))
    sy_est = float(np.sqrt((((coords[..., 1] - cy_est) ** 2) * w).sum() / w_sum))

    # For a uniform box in [-0.5, 0.5], std = 1/sqrt(12) ≈ 0.289
    w_ratio = float(np.clip(sx_est / 0.289, 0.55, 1.65))
    h_ratio = float(np.clip(sy_est / 0.289, 0.55, 1.65))
    direct_delta = np.asarray([
        np.clip(cx_est, -0.5, 0.5),
        np.clip(cy_est, -0.5, 0.5),
        np.log(w_ratio),
        np.log(h_ratio),
    ], dtype=np.float64)

    # Shadow center-of-mass asymmetry
    ws = h_sh ** 2 + 1e-6
    sh_cx = float((coords[..., 0] * ws).sum() / ws.sum())
    sh_cy = float((coords[..., 1] * ws).sum() / ws.sum())

    # 1D row/col pooled maps (translation-aware compact summary!)
    feats = np.concatenate([
        direct_delta,
        np.array([
            float(h_obj.mean()), float(h_sh.mean()), float(h_bg.mean()),
            sh_cx, sh_cy, sh_cx - cx_est, sh_cy - cy_est,
            float(h_obj[:, :3].mean() - h_obj[:, 4:].mean()),
            float(h_obj[:3, :].mean() - h_obj[4:, :].mean()),
            float(h_sh[:, :3].mean() - h_sh[:, 4:].mean()),
            float(h_sh[:3, :].mean() - h_sh[4:, :].mean()),
        ]),
        h_obj.mean(axis=0), h_obj.mean(axis=1),
        h_sh.mean(axis=0), h_sh.mean(axis=1),
    ])
    return feats, direct_delta


# ---------------------------------------------------------------------------
# 4. Idea 3: Weight-Shared 4-Side Bilateral Edge Voter (Outward -> Inward)
# ---------------------------------------------------------------------------

def extract_canonical_4side_strips(
    os_inst: BipolarOS,
    frame_u8: np.ndarray,
    box: Sequence[float],
    span: float = 0.42,
    n_normal: int = 16,
    n_tangent: int = 12,
) -> np.ndarray:
    """Estrae 4 strip locali (Left, Right, Top, Bottom) ruotate/flippate nel frame canonico
    (sinistra = fuori dal box, destra = dentro il box, 0.5 = bordo proposto).
    Restituisce array (4, D_side).
    """
    H, W = frame_u8.shape[:2]
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = max(6.0, x2 - x1)
    bh = max(6.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    # Local background RGB from expanded 1.5x context border
    _, bg_rgb = _crop_context_rgb(frame_u8, box, context_scale=1.50, out_size=20)
    bg_luma = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]) + 1e-4

    def _sample_patch(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        xi = np.clip(np.round(xs).astype(int), 0, W - 1)
        yi = np.clip(np.round(ys).astype(int), 0, H - 1)
        return frame_u8[yi, xi].astype(np.float64) / 255.0

    # Tangent coordinate stays inside [0.15, 0.85] of the edge length (avoids corner artifacts!)
    t_vals = np.linspace(0.15, 0.85, n_tangent)
    u_vals = np.linspace(-span, +span, n_normal)  # -span = outside, +span = inside

    sides_rgb = []
    # Left (x1): outward is -x, inward is +x
    uu, tt = np.meshgrid(u_vals, t_vals)
    sides_rgb.append(_sample_patch(x1 + uu * bw, y1 + tt * bh))
    # Right (x2): outward is +x, inward is -x
    sides_rgb.append(_sample_patch(x2 - uu * bw, y1 + tt * bh))
    # Top (y1): outward is -y, inward is +y
    sides_rgb.append(_sample_patch(x1 + tt * bw, y1 + uu * bh))
    # Bottom (y2): outward is +y, inward is -y
    sides_rgb.append(_sample_patch(x1 + tt * bw, y2 - uu * bh))

    side_feats = np.empty((4, 34), dtype=np.float64)
    u_norm = np.linspace(-span, +span, n_normal)
    for s_idx, strip in enumerate(sides_rgb):
        # strip shape: (n_tangent, n_normal, 3)
        luma = 0.299 * strip[..., 0] + 0.587 * strip[..., 1] + 0.114 * strip[..., 2]
        diff = np.linalg.norm(strip - bg_rgb[None, None, :], axis=-1)
        luma_rel = (luma - bg_luma) / (bg_luma + 0.08)
        grad_u = np.diff(luma, axis=1, prepend=luma[:, :1])
        grad_abs = np.abs(grad_u)

        p_diff = diff.mean(axis=0)
        p_grad = grad_abs.mean(axis=0)
        p_sgrad = grad_u.mean(axis=0)
        p_luma = luma_rel.mean(axis=0)

        # Apply shared BipolarOS 1D step-edge rising convolution (outside=low -> inside=high!)
        rise_fg = _conv1d_bipolar(os_inst, "conv1d.rise", p_diff, 4)
        rise_pos = np.maximum(rise_fg, 0.0) ** 2
        edge_u = float((u_norm * rise_pos).sum() / (rise_pos.sum() + 1e-8))
        # Peak gradient location along normal axis
        g_w = p_grad ** 2 + 1e-8
        grad_u_peak = float((u_norm * g_w).sum() / g_w.sum())

        # Outside vs inside balance
        out_half = slice(0, n_normal // 2)
        in_half = slice(n_normal // 2, n_normal)
        def _bin4(v: np.ndarray) -> np.ndarray:
            return v.reshape(4, -1).mean(axis=1)

        side_feats[s_idx] = np.concatenate([
            np.array([
                edge_u,
                grad_u_peak,
                float(p_diff[in_half].mean() - p_diff[out_half].mean()),
                float(p_luma[in_half].mean() - p_luma[out_half].mean()),
                float(p_grad[in_half].mean() - p_grad[out_half].mean()),
                float(p_diff.max()),
                float(p_luma.min()),
                float(np.argmax(rise_fg) / max(n_normal - 1, 1) - 0.5),
                float(np.argmax(p_grad) / max(n_normal - 1, 1) - 0.5),
                float(np.log1p((bw if s_idx < 2 else bh) / 24.0)),
            ]),
            _bin4(p_diff),
            _bin4(p_grad),
            _bin4(p_luma),
            _bin4(rise_fg),
            _bin4(p_sgrad),
            _bin4(diff.max(axis=0)),
        ])
    return side_feats


def _side_targets_from_boxes(prop_box: Sequence[float], gt_box: Sequence[float]) -> np.ndarray:
    """Target normalizzati outward->inward per i 4 lati (L, R, T, B)."""
    pw = max(2.0, float(prop_box[2]) - float(prop_box[0]))
    ph = max(2.0, float(prop_box[3]) - float(prop_box[1]))
    dL = (float(gt_box[0]) - float(prop_box[0])) / pw   # + = move right (shrink L)
    dR = (float(prop_box[2]) - float(gt_box[2])) / pw   # + = move left  (shrink R)
    dT = (float(gt_box[1]) - float(prop_box[1])) / ph   # + = move down  (shrink T)
    dB = (float(prop_box[3]) - float(gt_box[3])) / ph   # + = move up    (shrink B)
    return np.clip(np.asarray([dL, dR, dT, dB], dtype=np.float64), -0.65, 0.65)


def _apply_side_deltas(
    box: Sequence[float],
    d_sides: Sequence[float],
    img_w: int,
    img_h: int,
    strength: float = 0.85,
) -> tuple[float, float, float, float]:
    pw = max(2.0, float(box[2]) - float(box[0]))
    ph = max(2.0, float(box[3]) - float(box[1]))
    x1 = float(box[0]) + strength * float(np.clip(d_sides[0], -0.55, 0.55)) * pw
    x2 = float(box[2]) - strength * float(np.clip(d_sides[1], -0.55, 0.55)) * pw
    y1 = float(box[1]) + strength * float(np.clip(d_sides[2], -0.55, 0.55)) * ph
    y2 = float(box[3]) - strength * float(np.clip(d_sides[3], -0.55, 0.55)) * ph
    # Enforce minimum valid box size
    if x2 < x1 + 4.0:
        mx = 0.5 * (x1 + x2)
        x1, x2 = mx - 2.0, mx + 2.0
    if y2 < y1 + 4.0:
        my = 0.5 * (y1 + y2)
        y1, y2 = my - 2.0, my + 2.0
    x1 = float(np.clip(x1, 0.0, img_w - 4.0))
    y1 = float(np.clip(y1, 0.0, img_h - 4.0))
    x2 = float(np.clip(x2, x1 + 4.0, float(img_w)))
    y2 = float(np.clip(y2, y1 + 4.0, float(img_h)))
    return (x1, y1, x2, y2)


# ---------------------------------------------------------------------------
# 5. Helper: Regressore BipolarOS Scalare / Vettoriale
# ---------------------------------------------------------------------------

def _exec_bipolar_vec(os_inst: BipolarOS, instr_name: str, Q: np.ndarray, out_dim: int, t_eff: float) -> np.ndarray:
    out = np.zeros((len(Q), out_dim), dtype=np.float64)
    for i in range(len(Q)):
        r = os_inst.execute(instr_name, minus=Q[i].tolist(), temperature=float(t_eff), mode="exact")
        out[i] = np.asarray(r["plus"], dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# 6. Suite Principale di Esperimenti
# ---------------------------------------------------------------------------

def _summarize_all_subsets(
    name: str,
    pred_boxes: list[tuple[float, float, float, float]],
    gt_boxes: list[tuple[float, float, float, float]],
    is_shadow: np.ndarray,
) -> dict:
    sh_idx = np.flatnonzero(is_shadow)
    ns_idx = np.flatnonzero(~is_shadow)
    return {
        "method": name,
        "all": exp05._eval_boxes_metrics(pred_boxes, gt_boxes, name),
        "shadow": exp05._eval_boxes_metrics([pred_boxes[i] for i in sh_idx], [gt_boxes[i] for i in sh_idx], name),
        "shift_scale": exp05._eval_boxes_metrics([pred_boxes[i] for i in ns_idx], [gt_boxes[i] for i in ns_idx], name),
    }


def _extract_bundle(
    os_conv: BipolarOS,
    recs: list[dict],
    hm_mu: np.ndarray,
    hm_sd: np.ndarray,
    context_scale_sep: float = 1.55,
    context_scale_hm: float = 1.65,
    span_side: float = 0.42,
) -> dict:
    cues = np.asarray([exp05._compute_border_shadow_cues(r["frame"], r["prop_box"]) for r in recs], dtype=np.float64)
    sep = np.asarray([
        extract_conv_sep_features(os_conv, r["frame"], r["prop_box"], context_scale=context_scale_sep)
        for r in recs
    ], dtype=np.float64)
    hm_list, hm_deltas = [], []
    for r in recs:
        hf, hd = extract_conv_heatmap_features(
            os_conv, r["frame"], r["prop_box"], hm_mu, hm_sd, context_scale=context_scale_hm
        )
        hm_list.append(hf)
        hm_deltas.append(hd)
    sides = np.asarray([
        extract_canonical_4side_strips(os_conv, r["frame"], r["prop_box"], span=span_side)
        for r in recs
    ], dtype=np.float64)
    return {
        "cues": cues,
        "sep": sep,
        "hm": np.asarray(hm_list, dtype=np.float64),
        "hm_direct": np.asarray(hm_deltas, dtype=np.float64),
        "sides": sides,  # (N, 4, D_side)
    }


def run_suite() -> dict:
    t0 = time.perf_counter()
    print("=== [Exp 06] Convoluzione Nativa Syn²Pre per Bounding Box Refinement (SDD Unseen) ===", flush=True)
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    tr_recs = exp05._collect_perturbed_proposals(entries_map, TRAIN_SCENES, frames_per_video=8, max_per_frame=10, seed=42)
    te_recs = exp05._collect_perturbed_proposals(entries_map, TEST_SCENES, frames_per_video=6, max_per_frame=10, seed=123)
    print(f"  Dataset identico a Exp 05: Train={len(tr_recs)}, Test unseen={len(te_recs)}", flush=True)

    Y_tr = np.asarray([r["target"] for r in tr_recs], dtype=np.float64)
    Y_sides_tr = np.asarray([_side_targets_from_boxes(r["prop_box"], r["gt_box"]) for r in tr_recs], dtype=np.float64)
    gt_te = [r["gt_box"] for r in te_recs]
    raw_te = [r["prop_box"] for r in te_recs]
    is_shadow_te = np.asarray([r["is_shadow"] for r in te_recs], dtype=bool)
    tr_scenes = np.asarray([r["video_key"] for r in tr_recs])

    # Single native BipolarOS hosting ALL convolutional filters & regressors!
    os_syn = BipolarOS()
    _build_conv_bank(os_syn)
    hm_mu, hm_sd = _fit_conv_heatmap_instruction(os_syn, tr_recs, context_scale=1.65, grid_n=7, max_per_class=120, seed=42)

    print("  Estrazione feature convoluzionali (BipolarOS.execute live)...", flush=True)
    tr_b = _extract_bundle(os_syn, tr_recs, hm_mu, hm_sd)
    te_b = _extract_bundle(os_syn, te_recs, hm_mu, hm_sd)
    conv_ticks = int(os_syn.core.ticks)
    print(f"  Tick BipolarOS per convoluzioni (2D + 1D + Heatmap 7x7): {conv_ticks:,}", flush=True)

    # Standardize each feature sphere strictly on TRAIN
    Ztr_cue, Zte_cue, mu_cue, sd_cue = exp05.standardize_fit(tr_b["cues"], te_b["cues"])
    Ztr_sep, Zte_sep, mu_sep, sd_sep = exp05.standardize_fit(tr_b["sep"], te_b["sep"])
    Ztr_hm, Zte_hm, mu_hm, sd_hm = exp05.standardize_fit(tr_b["hm"], te_b["hm"])

    Str_cue, Ste_cue = _l2_normalize_rows(Ztr_cue), _l2_normalize_rows(Zte_cue)
    Str_sep, Ste_sep = _l2_normalize_rows(Ztr_sep), _l2_normalize_rows(Zte_sep)
    Str_hm, Ste_hm = _l2_normalize_rows(Ztr_hm), _l2_normalize_rows(Zte_hm)

    # Side-voter standardization (4x more witnesses!)
    D_side = tr_b["sides"].shape[2]
    S_tr_flat = tr_b["sides"].reshape(-1, D_side)
    S_te_flat = te_b["sides"].reshape(-1, D_side)
    Ztr_side_f, Zte_side_f, mu_side, sd_side = exp05.standardize_fit(S_tr_flat, S_te_flat)
    Str_side_f = _l2_normalize_rows(Ztr_side_f)
    Ste_side_f = _l2_normalize_rows(Zte_side_f)
    y_side_f = Y_sides_tr.reshape(-1, 1)

    syms = [f"b_{i}" for i in range(len(tr_recs))]
    syms_side = [f"s_{i}" for i in range(len(Str_side_f))]

    # Baseline (Exp 05 best): 24 border/shadow cues on unit sphere
    os_syn.install(Instruction("reg_exp05_cues24", Str_cue, Y_tr, syms))
    pred_cues24 = _exec_bipolar_vec(os_syn, "reg_exp05_cues24", Ste_cue, 4, t_eff=0.05)
    boxes_cues24 = [exp05.apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.85) for r, d in zip(te_recs, pred_cues24)]

    # 1. Conv-Sep (2D Sobel/DoG + 1D step-edge conv profiles)
    os_syn.install(Instruction("reg_conv_sep", Str_sep, Y_tr, syms))
    pred_sep = _exec_bipolar_vec(os_syn, "reg_conv_sep", Ste_sep, 4, t_eff=0.05)
    boxes_sep = [exp05.apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.85) for r, d in zip(te_recs, pred_sep)]

    # 2a. Conv-Heatmap Direct Geometric Decode (pure translation-equivariant)
    boxes_hm_dir = [exp05.apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.65) for r, d in zip(te_recs, te_b["hm_direct"])]

    # 2b. Conv-Heatmap Learned Regressor (BipolarOS on pooled object/shadow maps)
    os_syn.install(Instruction("reg_conv_hm", Str_hm, Y_tr, syms))
    pred_hm = _exec_bipolar_vec(os_syn, "reg_conv_hm", Ste_hm, 4, t_eff=0.05)
    boxes_hm_reg = [exp05.apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.85) for r, d in zip(te_recs, pred_hm)]

    # 3. Conv-Side (Weight-Shared 4-Side Bilateral Edge Voter, 4x data!)
    os_syn.install(Instruction("reg_conv_side", Str_side_f, y_side_f, syms_side))
    pred_side_te = _exec_bipolar_vec(os_syn, "reg_conv_side", Ste_side_f, 1, t_eff=0.045).reshape(-1, 4)
    boxes_side = [_apply_side_deltas(r["prop_box"], d, r["W"], r["H"], strength=0.85) for r, d in zip(te_recs, pred_side_te)]

    # 3b. Conv-Side + Cues24 (global shadow awareness + local shared edge voting!)
    # Convert side predictions to (dx, dy, dlogw, dlogh)
    pred_side_d_te = np.asarray([exp05.compute_box_target(r["prop_box"], b) for r, b in zip(te_recs, boxes_side)])
    pred_side_d_tr_oof = np.zeros_like(Y_tr)
    # Out-of-fold by scene on TRAIN so no leakage for Stage-2 cascade!
    for sc in sorted(set(tr_scenes.tolist())):
        tr_m = tr_scenes != sc
        va_m = tr_scenes == sc
        tr_idx = np.flatnonzero(tr_m)
        va_idx = np.flatnonzero(va_m)
        side_idx_tr = np.concatenate([np.arange(i * 4, (i + 1) * 4) for i in tr_idx])
        side_idx_va = np.concatenate([np.arange(i * 4, (i + 1) * 4) for i in va_idx])
        os_oof = BipolarOS()
        os_oof.install(Instruction("oof_side", Str_side_f[side_idx_tr], y_side_f[side_idx_tr], [f"o_{k}" for k in range(len(side_idx_tr))]))
        pd_va = _exec_bipolar_vec(os_oof, "oof_side", Str_side_f[side_idx_va], 1, t_eff=0.045).reshape(-1, 4)
        for loc_i, orig_i in enumerate(va_idx):
            b_oof = _apply_side_deltas(tr_recs[orig_i]["prop_box"], pd_va[loc_i], tr_recs[orig_i]["W"], tr_recs[orig_i]["H"], strength=0.85)
            pred_side_d_tr_oof[orig_i] = exp05.compute_box_target(tr_recs[orig_i]["prop_box"], b_oof)

    # 4. Conv-Fusion Multi-Sphere (Cues24 + Conv-Sep + Conv-Heatmap + Conv-Side)
    # Note: weight Cues24 and Conv-Side higher since they carry strong edge/shadow geometry
    w_cue, w_sep, w_hm, w_sid = 0.48, 0.36, 0.32, 0.73  # sum of squares ≈ 1.0
    # Wait: normalize exact L2 weights
    ws = np.array([0.45, 0.35, 0.30, 0.55])
    ws = ws / np.linalg.norm(ws)
    M_fus_tr = np.hstack([ws[0] * Str_cue, ws[1] * Str_sep, ws[2] * Str_hm, ws[3] * _l2_normalize_rows(pred_side_d_tr_oof)])
    M_fus_te = np.hstack([ws[0] * Ste_cue, ws[1] * Ste_sep, ws[2] * Ste_hm, ws[3] * _l2_normalize_rows(pred_side_d_te)])
    os_syn.install(Instruction("reg_conv_fusion", M_fus_tr, Y_tr, syms))
    pred_fus = _exec_bipolar_vec(os_syn, "reg_conv_fusion", M_fus_te, 4, t_eff=0.05)
    boxes_fus = [exp05.apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.85) for r, d in zip(te_recs, pred_fus)]

    # 4b. Pure 3-Sphere Conv-Only + Cues24 (no side-delta leakage risk, ultra clean!)
    w3 = 1.0 / np.sqrt(3.0)
    M_3s_tr = np.hstack([w3 * Str_cue, w3 * Str_sep, w3 * Str_hm])
    M_3s_te = np.hstack([w3 * Ste_cue, w3 * Ste_sep, w3 * Ste_hm])
    os_syn.install(Instruction("reg_conv_3sphere", M_3s_tr, Y_tr, syms))
    pred_3s = _exec_bipolar_vec(os_syn, "reg_conv_3sphere", M_3s_te, 4, t_eff=0.05)
    boxes_3s = [exp05.apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.85) for r, d in zip(te_recs, pred_3s)]

    # 4c. Hybrid Blend via BipolarOS Consensus (Cues24 + Conv-Side + Conv-3Sphere)
    # Use a 2nd-level tiny linear consensus in BipolarOS? Even simpler: equal-weight consensus of 3 diverse specialists!
    boxes_consensus = []
    for r, d_c, d_s, d_3 in zip(te_recs, pred_cues24, pred_side_d_te, pred_3s):
        d_avg = 0.35 * d_c + 0.35 * d_s + 0.30 * d_3
        boxes_consensus.append(exp05.apply_box_delta(r["prop_box"], d_avg, r["W"], r["H"], strength=0.88))

    # 5. Two-Stage Residual Cascade (Out-of-Fold Stage 1 -> Stage 2 trained on REAL residuals!)
    print("  Addestramento Cascata 2-Stadi Out-of-Fold (zero distribution shift)...", flush=True)
    # Build OOF Stage-1 boxes using the 3-Sphere Conv+Cues model
    boxes_s1_tr_oof = [None] * len(tr_recs)
    for sc in sorted(set(tr_scenes.tolist())):
        tr_idx = np.flatnonzero(tr_scenes != sc)
        va_idx = np.flatnonzero(tr_scenes == sc)
        os_oof = BipolarOS()
        os_oof.install(Instruction("oof_s1", M_3s_tr[tr_idx], Y_tr[tr_idx], [f"s1_{k}" for k in range(len(tr_idx))]))
        pd_va = _exec_bipolar_vec(os_oof, "oof_s1", M_3s_tr[va_idx], 4, t_eff=0.05)
        for loc_i, orig_i in enumerate(va_idx):
            boxes_s1_tr_oof[orig_i] = exp05.apply_box_delta(
                tr_recs[orig_i]["prop_box"], pd_va[loc_i], tr_recs[orig_i]["W"], tr_recs[orig_i]["H"], strength=0.80
            )

    # Re-crop Stage 2 around Stage-1 boxes at TIGHTER scale!
    s2_tr_recs = [{**r, "prop_box": b1} for r, b1 in zip(tr_recs, boxes_s1_tr_oof)]
    s2_te_recs = [{**r, "prop_box": b1} for r, b1 in zip(te_recs, boxes_3s)]
    Y_s2_tr = np.asarray([exp05.compute_box_target(r["prop_box"], r["gt_box"]) for r in s2_tr_recs], dtype=np.float64)
    Y_s2_side_tr = np.asarray([_side_targets_from_boxes(r["prop_box"], r["gt_box"]) for r in s2_tr_recs], dtype=np.float64)

    # Extract tighter convolutional side strips + cues for Stage 2
    cues_s2_tr = np.asarray([exp05._compute_border_shadow_cues(r["frame"], r["prop_box"]) for r in s2_tr_recs], dtype=np.float64)
    cues_s2_te = np.asarray([exp05._compute_border_shadow_cues(r["frame"], r["prop_box"]) for r in s2_te_recs], dtype=np.float64)
    sides_s2_tr = np.asarray([extract_canonical_4side_strips(os_syn, r["frame"], r["prop_box"], span=0.28) for r in s2_tr_recs], dtype=np.float64)
    sides_s2_te = np.asarray([extract_canonical_4side_strips(os_syn, r["frame"], r["prop_box"], span=0.28) for r in s2_te_recs], dtype=np.float64)

    Ztr_c2, Zte_c2, _, _ = exp05.standardize_fit(cues_s2_tr, cues_s2_te)
    Ztr_sd2, Zte_sd2, _, _ = exp05.standardize_fit(sides_s2_tr.reshape(-1, D_side), sides_s2_te.reshape(-1, D_side))
    Str_sd2, Ste_sd2 = _l2_normalize_rows(Ztr_sd2), _l2_normalize_rows(Zte_sd2)

    os_syn.install(Instruction("reg_s2_cues", _l2_normalize_rows(Ztr_c2), Y_s2_tr, syms))
    pd_s2_c = _exec_bipolar_vec(os_syn, "reg_s2_cues", _l2_normalize_rows(Zte_c2), 4, t_eff=0.05)

    os_syn.install(Instruction("reg_s2_side", Str_sd2, Y_s2_side_tr.reshape(-1, 1), syms_side))
    pd_s2_s = _exec_bipolar_vec(os_syn, "reg_s2_side", Ste_sd2, 1, t_eff=0.045).reshape(-1, 4)

    boxes_s2_cues = [exp05.apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.70) for r, d in zip(s2_te_recs, pd_s2_c)]
    boxes_s2_side = [_apply_side_deltas(r["prop_box"], d, r["W"], r["H"], strength=0.70) for r, d in zip(s2_te_recs, pd_s2_s)]

    # Summaries
    all_summaries = [
        _summarize_all_subsets("0. Proposta Grezza (Nessun Raff.)", raw_te, gt_te, is_shadow_te),
        _summarize_all_subsets("1. Baseline Exp05 (24 Cue Bordi)", boxes_cues24, gt_te, is_shadow_te),
        _summarize_all_subsets("2. Conv-Sep (2D Sobel/DoG + 1D Edge)", boxes_sep, gt_te, is_shadow_te),
        _summarize_all_subsets("3. Conv-Heatmap Diretta (7×7 Equiv.)", boxes_hm_dir, gt_te, is_shadow_te),
        _summarize_all_subsets("4. Conv-Heatmap Regressore (7×7)", boxes_hm_reg, gt_te, is_shadow_te),
        _summarize_all_subsets("5. Conv-Side (4-Lati Condivisi, 4×)", boxes_side, gt_te, is_shadow_te),
        _summarize_all_subsets("6. Conv 3-Sfere (Cue+Sep+Heatmap)", boxes_3s, gt_te, is_shadow_te),
        _summarize_all_subsets("7. Conv Fusion (3-Sfere+Side)", boxes_fus, gt_te, is_shadow_te),
        _summarize_all_subsets("8. Consenso (Cue+Side+3-Sfere)", boxes_consensus, gt_te, is_shadow_te),
        _summarize_all_subsets("9. Cascata 2-Stadi OOF (Cue Residui)", boxes_s2_cues, gt_te, is_shadow_te),
        _summarize_all_subsets("10. Cascata 2-Stadi OOF (Side Residui)", boxes_s2_side, gt_te, is_shadow_te),
    ]

    print("\n--- RIEPILOGO SU TUTTE LE PROPOSTE UNSEEN (n=179) ---", flush=True)
    for s in all_summaries:
        a = s["all"]
        sh = s["shadow"]
        ns = s["shift_scale"]
        print(
            f"  {s['method']:38s} | ALL IoU={a['mean_iou']:.4f} (≥.5:{a['iou_ge_50']*100:5.1f}%, ≥.7:{a['iou_ge_70']*100:4.1f}%, err={a['mean_center_err_px']:5.2f}px) "
            f"| SH={sh['mean_iou']:.4f} | SS={ns['mean_iou']:.4f}",
            flush=True,
        )

    # Generate comparison figure
    fig_p = EXP_DIR / "figures" / "fig_conv_bbox_comparison.png"
    _plot_comparison(all_summaries, fig_p)

    forbidden = verify_no_neural_libraries()
    assert forbidden == [], f"Librerie neurali rilevate: {forbidden}"

    out = {
        "experiment": "06_conv_bbox_refinement",
        "n_train": len(tr_recs),
        "n_test": len(te_recs),
        "n_test_shadow": int(is_shadow_te.sum()),
        "n_test_shift_scale": int((~is_shadow_te).sum()),
        "conv_bipolar_ticks": conv_ticks,
        "total_bipolar_ticks": int(os_syn.core.ticks),
        "results": all_summaries,
        "figure_path": str(fig_p),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "forbidden_neural_modules": forbidden,
    }
    res_p = EXP_DIR / "results" / "conv_bbox_results.json"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[COMPLETATO in {out['elapsed_sec']}s] Tick totali={out['total_bipolar_ticks']:,} -> {res_p}", flush=True)
    return out


def _plot_comparison(summaries: list[dict], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [
        "Grezzo", "Exp05\nCue24", "Conv\nSep", "Conv\nHM Dir", "Conv\nHM Reg",
        "Conv\n4-Lati", "Conv\n3-Sf.", "Conv\nFusion", "Consenso\n3 Spec.", "Cascata\nS2 Cue", "Cascata\nS2 Side",
    ]
    x = np.arange(len(summaries))
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.5), dpi=150)

    # Panel 1: Mean IoU on ALL / SHADOW / SHIFT+SCALE
    ax0 = axes[0]
    w = 0.27
    b_all = ax0.bar(x - w, [s["all"]["mean_iou"] * 100 for s in summaries], w, color="#2563eb", label="Tutte (n=179)")
    ax0.bar(x, [s["shadow"]["mean_iou"] * 100 for s in summaries], w, color="#9333ea", label="Code d'Ombra (n=85)")
    ax0.bar(x + w, [s["shift_scale"]["mean_iou"] * 100 for s in summaries], w, color="#0d9488", label="Shift+Scala (n=94)")
    for b in b_all:
        h = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", fontsize=6.2, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=7.0)
    ax0.set_ylim(0, 88)
    ax0.set_ylabel("Mean IoU (%)")
    ax0.set_title("A. Mean IoU per Sottoinsieme (Scene Unseen)")
    ax0.legend(fontsize=7.5)
    ax0.grid(axis="y", alpha=0.3)

    # Panel 2: IoU >= 0.50 & IoU >= 0.70 (All proposals)
    ax1 = axes[1]
    w2 = 0.36
    b50 = ax1.bar(x - w2 / 2, [s["all"]["iou_ge_50"] * 100 for s in summaries], w2, color="#16a34a", label="IoU ≥ 0.50 (%)")
    b70 = ax1.bar(x + w2 / 2, [s["all"]["iou_ge_70"] * 100 for s in summaries], w2, color="#f59e0b", label="IoU ≥ 0.70 (%)")
    for b in b50:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", fontsize=6.0, fontweight="bold")
    for b in b70:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", fontsize=6.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.0)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Percentuale Box (%)")
    ax1.set_title("B. Qualità di Localizzazione (IoU ≥ 0.50 e ≥ 0.70)")
    ax1.legend(fontsize=7.5)
    ax1.grid(axis="y", alpha=0.3)

    # Panel 3: Mean Center Error (px)
    ax2 = axes[2]
    colors_c = ["#94a3b8", "#a855f7", "#0284c7", "#06b6d4", "#0891b2", "#16a34a", "#2563eb", "#1d4ed8", "#15803d", "#ea580c", "#dc2626"]
    bc = ax2.bar(x, [s["all"]["mean_center_err_px"] for s in summaries], color=colors_c)
    for b in bc:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.25, f"{h:.1f}", ha="center", fontsize=6.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.0)
    ax2.set_ylim(0, 16)
    ax2.set_ylabel("Errore Medio Centro (px) — più basso è meglio")
    ax2.set_title("C. Errore Medio sul Centro (px)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


if __name__ == "__main__":
    run_suite()
