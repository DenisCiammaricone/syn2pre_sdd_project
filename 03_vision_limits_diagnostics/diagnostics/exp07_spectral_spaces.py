"""Experiment 7: Transforming Images into Spectral / Harmonic Spaces for Syn²Pre.

Tests whether mapping images out of pixel space into analytical frequency/scale-orientation
spaces (analogous to the Fourier / Mel-Cepstral transform for audio — 100% non-neural!)
unlocks invariance and discrimination for Syn²Pre's Euclidean witness kernel:

Transforms compared (all fed into the exact same native ``BipolarOS`` ``Instruction``):
  1. ``raw_pixels``              : Raw RGB pixels (baseline)
  2. ``dct2_cepstral``           : 2D Discrete Cosine Transform low-frequency coefficients (JPEG-like)
  3. ``fourier_mellin_harmonic`` : 2D Windowed Log-FFT + Radial Octave Bands × Angular Circular Harmonics
                                   + L2 Unit-Sphere normalization (exact translation + 360° rotation invariance)
  4. ``zernike_moments``         : Centroid-aligned Orthogonal Zernike Polynomials on the unit disk (|Z_{n,m}|)
                                   + L2 Unit-Sphere normalization
  5. ``wavelet_scattering_2d``   : Mallat 2D Directional Morlet Wavelet Log-Scattering (Orders 0, 1 & 2
                                   relative-angle interactions |θ2 - θ1|) + Unsupervised PCA Whitening + Unit Sphere
  6. ``scattering_fisher_sphere``: 2D Wavelet Log-Scattering + Closed-Form Classical Fisher Eigen-Subspace
                                   (1936 generalized Rayleigh quotient, zero neural nets) + Unit Sphere

Evaluated on BOTH:
  A. Invariance Stress Suite (translations +6px/+8px, rotations 45°/90°, scale 0.75x, grass/shadow bg, hue/tint)
  B. Real Unseen SDD Scenes (``little/video0``, ``nexus/video5``, ``quad/video2``) — BOTH **pure image only
     (ZERO box-size shortcut!)** and **with box geometry**.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from PIL import Image

from .data_loader import (
    ROOT_DIR,
    auroc_binary,
    fit_and_eval_syn2pre_table,
    load_or_build_real_sdd_crops,
    resize_rgb_u8,
    verify_no_neural_libraries,
)
from .exp02_invariance import CLASSES_4, _render_object_canvas
from src.color_preprocess import apply_color_perturbation, preprocess_frame


# ---------------------------------------------------------------------------
# Helpers: Unit-Sphere Normalization, Unsupervised Whitening & Classical Fisher
# ---------------------------------------------------------------------------

def _l2_normalize_rows(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, eps)


def _fit_pca_whiten_sphere(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    n_components: int = 48,
    reg: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised PCA + damped whitening + L2 unit-sphere projection.

    On the unit sphere ||z||_2 = 1, Syn²Pre's Euclidean energy ||z - w||_2^2 = 2(1 - z·w)
    becomes exact cosine distance — immune to high-D norm blow-up and contrast scaling!
    """
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-5, X_tr.std(axis=0), 1.0)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd

    _, S, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    k = min(int(n_components), Vt.shape[0], Z_tr.shape[1])
    eig = (S[:k] ** 2) / max(len(Z_tr) - 1, 1)
    # Soft damped whitening so noisy tail components don't explode
    scale = 1.0 / np.sqrt(eig + reg * float(np.median(eig) + 1e-6))
    W = Vt[:k].T * scale[None, :]
    return _l2_normalize_rows(Z_tr @ W), _l2_normalize_rows(Z_te @ W)


def _fit_fisher_sphere(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    reg: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form classical Fisher Linear Discriminant subspace (1936) + Unit Sphere.

    100% analytical linear algebra (SVD / eigendecomposition of S_W^{-1} S_B), zero neural nets!
    Aligns coordinates with the exact Mahalanobis directions where isotropic Syn²Pre works best.
    """
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-5, X_tr.std(axis=0), 1.0)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd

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
        # Class-balanced between-class scatter so rare classes aren't ignored
        S_B += (1.0 / len(classes)) * (dm @ dm.T)
        centered = Zc - mc[None, :]
        S_W += (1.0 / len(classes)) * ((centered.T @ centered) / max(len(Zc), 1))

    S_W_reg = (1.0 - reg) * S_W + reg * (np.trace(S_W) / max(D, 1)) * np.eye(D)
    # Solve symmetric generalized eigenproblem via Cholesky whitening of S_W_reg
    L = np.linalg.cholesky(S_W_reg + 1e-6 * np.eye(D))
    L_inv = np.linalg.inv(L)
    M = L_inv @ S_B @ L_inv.T
    eigvals, eigvecs = np.linalg.eigh(0.5 * (M + M.T))
    order = np.argsort(eigvals)[::-1]
    k = min(max(len(classes) - 1, 2), D)
    W = L_inv.T @ eigvecs[:, order[:k]]
    return _l2_normalize_rows(Z_tr @ W), _l2_normalize_rows(Z_te @ W)


# ---------------------------------------------------------------------------
# Transform 1: 2D DCT Low-Frequency Spectral Space (JPEG-like)
# ---------------------------------------------------------------------------

def _build_dct_basis(N: int, K: int) -> np.ndarray:
    n = np.arange(N, dtype=np.float64)
    k = np.arange(K, dtype=np.float64)[:, None]
    B = np.cos(np.pi * (2.0 * n[None, :] + 1.0) * k / (2.0 * N))
    B[0] *= np.sqrt(1.0 / N)
    B[1:] *= np.sqrt(2.0 / N)
    return B  # (K, N)


_DCT_B32_6 = _build_dct_basis(32, 6)


def extract_dct2_space(crops_u8: np.ndarray) -> np.ndarray:
    """2D DCT low-frequency (6x6x3 = 108 dims) on canonical color-invariant channels."""
    B = _DCT_B32_6
    out = np.empty((len(crops_u8), 6 * 6 * 3), dtype=np.float64)
    for i, c in enumerate(crops_u8):
        can = preprocess_frame(resize_rgb_u8(c, 32), method="canonical_struct").astype(np.float64) / 255.0 - 0.5
        coeffs = []
        for ch in range(3):
            C2 = B @ can[..., ch] @ B.T
            coeffs.append(C2.ravel())
        out[i] = np.concatenate(coeffs)
    return _l2_normalize_rows(out)


# ---------------------------------------------------------------------------
# Transform 2: 2D Windowed Fourier–Mellin Radial-Angular Harmonic Space
# ---------------------------------------------------------------------------

def _precompute_fourier_harmonic_grid(N: int = 32, n_rings: int = 6, max_m: int = 4):
    yy, xx = np.indices((N, N), dtype=np.float64)
    cy = cx = (N - 1) / 2.0
    r_sp = np.hypot(xx - cx, yy - cy) / (N / 2.0)
    # Soft radial Hann window: suppresses outer background border & FFT wrap-around leakage!
    hann_2d = np.where(r_sp <= 1.0, 0.5 * (1.0 + np.cos(np.pi * r_sp)), 0.0)

    # Shifted frequency coordinates (u, v) centered at (N//2, N//2)
    fy = np.fft.fftshift(np.fft.fftfreq(N)) * N
    fx = np.fft.fftshift(np.fft.fftfreq(N)) * N
    uu, vv = np.meshgrid(fx, fy)
    rf = np.hypot(uu, vv)
    phi = np.arctan2(vv, uu)

    # Log-spaced radial octave frequency bands (like Mel bands in audio!)
    edges = np.geomspace(1.0, N / 2.0 + 0.1, n_rings + 1)
    ring_masks = [(rf >= edges[k]) & (rf < edges[k + 1]) for k in range(n_rings)]
    exp_harm = [np.exp(-1j * m * phi) for m in range(max_m + 1)]
    dc_mask = rf < 1.0
    return hann_2d, dc_mask, ring_masks, exp_harm


_FM_GRID_32 = _precompute_fourier_harmonic_grid(32, n_rings=6, max_m=4)


def extract_fourier_mellin_space(crops_u8: np.ndarray) -> np.ndarray:
    """2D Log-Fourier Radial Octave × Circular Angular Harmonics (translation + 360° rotation invariant)."""
    hann_2d, dc_mask, ring_masks, exp_harm = _FM_GRID_32
    n_per_ch = 1 + len(ring_masks) * len(exp_harm)  # 1 + 6*5 = 31 -> *3 = 93 dims
    out = np.empty((len(crops_u8), 3 * n_per_ch), dtype=np.float64)

    for i, c in enumerate(crops_u8):
        can = preprocess_frame(resize_rgb_u8(c, 32), method="canonical_struct").astype(np.float64) / 255.0
        feats = []
        for ch in range(3):
            sig = (can[..., ch] - can[..., ch].mean()) * hann_2d
            F = np.fft.fftshift(np.fft.fft2(sig))
            mag_log = np.log1p(np.abs(F))
            feats.append(float(mag_log[dc_mask].mean()))
            for rmask in ring_masks:
                vals = mag_log[rmask]
                if vals.size == 0:
                    feats.extend([0.0] * len(exp_harm))
                    continue
                for eh in exp_harm:
                    # |mean(mag_log * e^{-i m phi})| is 100% invariant to 2D rotation phi -> phi + theta0!
                    feats.append(float(np.abs(np.mean(vals * eh[rmask]))))
        out[i] = feats
    return _l2_normalize_rows(out)


# ---------------------------------------------------------------------------
# Transform 3: Centroid-Aligned Orthogonal Zernike Moments on the Unit Disk
# ---------------------------------------------------------------------------

def _zernike_radial(n: int, m: int, r: np.ndarray) -> np.ndarray:
    from math import factorial

    out = np.zeros_like(r, dtype=np.float64)
    for k in range((n - m) // 2 + 1):
        num = ((-1) ** k) * factorial(n - k)
        den = factorial(k) * factorial((n + m) // 2 - k) * factorial((n - m) // 2 - k)
        out += (num / den) * (r ** (n - 2 * k))
    return out


def _build_zernike_pairs(max_n: int = 8) -> list[tuple[int, int]]:
    pairs = []
    for n in range(max_n + 1):
        for m in range(n % 2, n + 1, 2):
            pairs.append((n, m))
    return pairs


_ZERNIKE_PAIRS = _build_zernike_pairs(8)  # 25 orthogonal (n, m) basis modes -> *3 = 75 dims


def extract_zernike_space(crops_u8: np.ndarray) -> np.ndarray:
    """Centroid-aligned Orthogonal Zernike Magnitudes |Z_{n,m}| (translation + rotation invariant)."""
    N = 32
    yy, xx = np.indices((N, N), dtype=np.float64)
    out = np.empty((len(crops_u8), 3 * len(_ZERNIKE_PAIRS)), dtype=np.float64)

    for i, c in enumerate(crops_u8):
        can = preprocess_frame(resize_rgb_u8(c, 32), method="canonical_struct").astype(np.float64) / 255.0
        # Estimate energy centroid from edge + local-contrast channels (Ch1 + Ch2) with central prior
        r0 = np.hypot(xx - 15.5, yy - 15.5) / 16.0
        prior = np.where(r0 <= 1.0, 0.5 * (1.0 + np.cos(np.pi * r0)), 0.0)
        energy = (0.5 * can[..., 1] + 0.5 * can[..., 2]) * prior
        esum = float(energy.sum())
        if esum > 1e-4:
            cx = float(np.clip((xx * energy).sum() / esum, 8.0, 23.0))
            cy = float(np.clip((yy * energy).sum() / esum, 8.0, 23.0))
        else:
            cx, cy = 15.5, 15.5

        dx = (xx - cx) / 14.5
        dy = (yy - cy) / 14.5
        r = np.hypot(dx, dy)
        disk = r <= 1.0
        r_d = r[disk]
        th_d = np.arctan2(dy[disk], dx[disk])

        # Evaluate orthogonal Zernike basis centered at (cx, cy)
        basis = []
        for n, m in _ZERNIKE_PAIRS:
            rad = _zernike_radial(n, m, r_d)
            basis.append(np.sqrt((n + 1) / np.pi) * rad * np.exp(-1j * m * th_d))

        feats = []
        area_norm = 1.0 / max(int(disk.sum()), 1)
        for ch in range(3):
            vals = can[..., ch][disk] - float(can[..., ch][disk].mean())
            for bvec in basis:
                feats.append(float(np.abs(np.dot(vals, bvec)) * area_norm))
        out[i] = feats
    return _l2_normalize_rows(out)


# ---------------------------------------------------------------------------
# Transform 4: Mallat 2D Wavelet Log-Scattering Transform (Orders 0, 1 & 2!)
# ---------------------------------------------------------------------------

def _build_morlet_filter_bank_fft(N: int = 32, J: int = 3, L: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Build 2D analytic Morlet wavelets in Fourier domain (J scales × L orientations) + low-pass phi_J."""
    fy = np.fft.fftfreq(N) * 2.0 * np.pi
    fx = np.fft.fftfreq(N) * 2.0 * np.pi
    wx, wy = np.meshgrid(fx, fy)

    psis = np.zeros((J, L, N, N), dtype=np.float64)
    xi0 = 0.72 * np.pi
    sigma0 = 0.68
    slant = 0.65  # directional selectivity (anisotropic Gabor/Morlet)

    for j in range(J):
        scale = 2.0 ** j
        sx = wx * scale
        sy = wy * scale
        s2 = sx * sx + sy * sy
        for ell in range(L):
            theta = ell * np.pi / L
            ct, st = np.cos(theta), np.sin(theta)
            # Rotate frequency coordinates along wavelet orientation theta
            u_par = ct * sx + st * sy
            u_perp = -st * sx + ct * sy
            g_shift = np.exp(-0.5 * ((u_par - xi0) ** 2 + (u_perp / slant) ** 2) / (sigma0 ** 2))
            g_dc = np.exp(-0.5 * (u_par ** 2 + (u_perp / slant) ** 2) / (sigma0 ** 2))
            beta = np.exp(-0.5 * (xi0 ** 2) / (sigma0 ** 2))
            # Zero-DC admissible Morlet wavelet in frequency domain!
            psis[j, ell] = np.maximum(0.0, g_shift - beta * g_dc)

    # Low-pass father wavelet phi_J
    scale_J = 2.0 ** J
    phi_J = np.exp(-0.5 * ((wx * scale_J) ** 2 + (wy * scale_J) ** 2) / (sigma0 ** 2))
    return psis, phi_J


_SCAT_PSIS_32, _SCAT_PHI_32 = _build_morlet_filter_bank_fft(32, J=3, L=6)


def extract_wavelet_scattering_2d(crops_u8: np.ndarray) -> np.ndarray:
    """2D Rotation- & Translation-Invariant Wavelet Log-Scattering (Orders 0, 1, 2).

    Captures multi-scale edges AND 2nd-order cross-scale shape interactions
    (parallel vs orthogonal corners/curves via relative orientation |θ2 - θ1|)
    with Lipschitz deformation stability — 100% analytical, zero neural weights!
    """
    psis = _SCAT_PSIS_32  # (J=3, L=6, 32, 32)
    J, L, N, _ = psis.shape
    yy, xx = np.indices((N, N), dtype=np.float64)
    r_norm = np.hypot(xx - 15.5, yy - 15.5) / 16.0
    # Two radial pooling windows (inner object core vs outer surround ring) -> translation-stable!
    w_core = np.exp(-0.5 * (r_norm / 0.48) ** 2)
    w_core /= w_core.sum()
    w_ring = np.where((r_norm >= 0.45) & (r_norm <= 0.98), 1.0, 0.0)
    w_ring /= max(w_ring.sum(), 1.0)
    hann_pad = np.where(r_norm <= 1.0, 0.5 * (1.0 + np.cos(np.pi * r_norm)), 0.0)

    ang_idx = np.arange(L, dtype=np.float64)
    e_m2 = np.exp(-1j * 2.0 * (ang_idx * np.pi / L))  # orientation elongation harmonic (Car/Biker vs Ped)
    e_m4 = np.exp(-1j * 4.0 * (ang_idx * np.pi / L))  # orientation rectangularity harmonic

    rows = []
    for c in crops_u8:
        can = preprocess_frame(resize_rgb_u8(c, 32), method="canonical_struct").astype(np.float64) / 255.0
        feat_c = []
        for ch in range(3):
            img = can[..., ch]
            # Order 0: core mean, core-vs-ring contrast, core std
            s0_core = float((img * w_core).sum())
            s0_ring = float((img * w_ring).sum())
            s0_std = float(np.sqrt(np.maximum(0.0, ((img - s0_core) ** 2 * w_core).sum())))
            feat_c.extend([s0_core, s0_core - s0_ring, s0_std])

            # Windowed FFT for clean boundary-free wavelet convolutions
            sig = (img - s0_ring) * hann_pad
            F_sig = np.fft.fft2(sig)

            # Order 1: U1[j, ell] = |sig * psi_{j, ell}|
            U1 = np.abs(np.fft.ifft2(F_sig[None, None, :, :] * psis))  # (J, L, N, N)
            S1_core = (U1 * w_core[None, None, :, :]).sum(axis=(2, 3))  # (J, L)
            S1_ring = (U1 * w_ring[None, None, :, :]).sum(axis=(2, 3))  # (J, L)

            for j1 in range(J):
                v_c = np.log1p(S1_core[j1] * 12.0)
                v_r = np.log1p(S1_ring[j1] * 12.0)
                # Rotation-invariant orientation harmonics across theta_1: m=0 (mean), m=2 (elongation), m=4 (boxiness)
                feat_c.append(float(v_c.mean()))
                feat_c.append(float(v_c.mean() - v_r.mean()))
                feat_c.append(float(np.abs(np.mean(v_c * e_m2))))
                feat_c.append(float(np.abs(np.mean(v_c * e_m4))))

            # Order 2: Cross-scale interactions U2[j1, l1, j2, l2] = ||I * psi_{j1,l1}| * psi_{j2,l2}| for j2 > j1
            for j1 in range(J):
                F_U1 = np.fft.fft2(U1[j1])  # (L, N, N)
                for j2 in range(j1 + 1, J):
                    # Broadcast (L1, 1, N, N) * (1, L2, N, N) -> (L1, L2, N, N)
                    U2 = np.abs(np.fft.ifft2(F_U1[:, None, :, :] * psis[j2][None, :, :, :]))
                    S2_core = np.log1p((U2 * w_core[None, None, :, :]).sum(axis=(2, 3)) * 20.0)  # (L, L)
                    # Group by relative angle delta_l = (l2 - l1) % L -> 100% invariant to global rotation!
                    for d_ell in range(L // 2 + 1):  # 0 (parallel), 1 (30°), 2 (60°), 3 (90° orthogonal!)
                        vals = []
                        for l1 in range(L):
                            vals.append(S2_core[l1, (l1 + d_ell) % L])
                            if 0 < d_ell < L // 2:
                                vals.append(S2_core[l1, (l1 - d_ell) % L])
                        feat_c.append(float(np.mean(vals)))
        rows.append(feat_c)
    return np.asarray(rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# Run Both Benchmarks (A: Invariance Stress Test, B: Real Unseen SDD Scenes)
# ---------------------------------------------------------------------------

def _run_invariance_comparison() -> dict:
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

    test_sets = {}
    for name, kw in specs:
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
        test_sets[name] = (np.asarray(imgs, dtype=np.uint8), np.asarray(ys, dtype=int))

    # Extract training representations once
    Xtr_raw = np.asarray([resize_rgb_u8(c, 24).ravel() / 255.0 for c in tr_arr], dtype=np.float64)
    Xtr_dct = extract_dct2_space(tr_arr)
    Xtr_fm = extract_fourier_mellin_space(tr_arr)
    Xtr_zer = extract_zernike_space(tr_arr)
    Xtr_scat_raw = extract_wavelet_scattering_2d(tr_arr)

    results = {m: {} for m in ("Pixel Grezzi", "DCT-2D (JPEG)", "Fourier-Mellin 2D", "Momenti Zernike", "Wavelet Scattering 2D", "Scattering + Fisher")}
    for pname, (te_arr, y_te) in test_sets.items():
        Xte_raw = np.asarray([resize_rgb_u8(c, 24).ravel() / 255.0 for c in te_arr], dtype=np.float64)
        Xte_dct = extract_dct2_space(te_arr)
        Xte_fm = extract_fourier_mellin_space(te_arr)
        Xte_zer = extract_zernike_space(te_arr)
        Xte_scat_raw = extract_wavelet_scattering_2d(te_arr)

        Xtr_sw, Xte_sw = _fit_pca_whiten_sphere(Xtr_scat_raw, Xte_scat_raw, n_components=40)
        Xtr_sf, Xte_sf = _fit_fisher_sphere(Xtr_scat_raw, y_tr, Xte_scat_raw, reg=0.20)

        pairs = [
            ("Pixel Grezzi", Xtr_raw, Xte_raw, True, 0.8),
            ("DCT-2D (JPEG)", Xtr_dct, Xte_dct, False, 0.08),
            ("Fourier-Mellin 2D", Xtr_fm, Xte_fm, True, 0.8),
            ("Momenti Zernike", Xtr_zer, Xte_zer, True, 0.8),
            ("Wavelet Scattering 2D", Xtr_sw, Xte_sw, False, 0.10),
            ("Scattering + Fisher", Xtr_sf, Xte_sf, False, 0.08),
        ]
        for mname, Atr, Ate, std_flag, temp in pairs:
            ev = fit_and_eval_syn2pre_table(Atr, y_tr, Ate, y_te, max_witnesses=120, temperature=temp, standardize=std_flag, seed=42)
            acc = float(np.mean(np.argmax(ev["probs"], axis=1) == y_te))
            results[mname][pname] = round(acc, 4)

    for mname, d in results.items():
        mean_pert = float(np.mean([v for k, v in d.items() if k != "Originale"]))
        d["Media_Perturbazioni"] = round(mean_pert, 4)
        print(
            f"[Exp07 Stress] {mname:22s} | Orig={d['Originale']*100:5.1f}% | +6px={d['Trasl. +6px']*100:5.1f}% "
            f"| Rot90={d['Rotaz. 90°']*100:5.1f}% | Erba={d['Sfondo Erba']*100:5.1f}% | Ombra={d['Sfondo Ombra']*100:5.1f}% "
            f"| MEDIA PERT={mean_pert*100:5.1f}%",
            flush=True,
        )
    return results


def _compute_box_geom(boxes: np.ndarray, orig_hws: np.ndarray) -> np.ndarray:
    out = []
    for box, hw in zip(boxes, orig_hws):
        bw = max(1.0, float(box[2] - box[0]))
        bh = max(1.0, float(box[3] - box[1]))
        diag = max(1.0, float(np.hypot(hw[1], hw[0])))
        sn = 2360.0 / diag
        wn, hn = bw * sn, bh * sn
        mn, mx = min(wn, hn), max(wn, hn)
        out.append([np.log1p(mn), np.log1p(mx), np.log1p(wn * hn), min(mx / max(mn, 1.0), 6.0)])
    return np.asarray(out, dtype=np.float64)


def _run_real_sdd_comparison() -> list[dict]:
    tr, te = load_or_build_real_sdd_crops()
    y_tr, y_te = tr["labels"], te["labels"]
    tr_c, te_c = tr["crops_64"], te["crops_64"]

    Xtr_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in tr_c], dtype=np.float64)
    Xte_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in te_c], dtype=np.float64)

    Xtr_dct = extract_dct2_space(tr_c)
    Xte_dct = extract_dct2_space(te_c)

    Xtr_fm = extract_fourier_mellin_space(tr_c)
    Xte_fm = extract_fourier_mellin_space(te_c)

    Xtr_zer = extract_zernike_space(tr_c)
    Xte_zer = extract_zernike_space(te_c)

    Xtr_scat = extract_wavelet_scattering_2d(tr_c)
    Xte_scat = extract_wavelet_scattering_2d(te_c)

    Xtr_sw, Xte_sw = _fit_pca_whiten_sphere(Xtr_scat, Xte_scat, n_components=48)
    Xtr_sf, Xte_sf = _fit_fisher_sphere(Xtr_scat, y_tr, Xte_scat, reg=0.25)

    # Also test combining Wavelet Scattering + Box Geometry (physical scale + invariant shape!)
    G_tr = _compute_box_geom(tr["boxes"], tr["orig_hws"])
    G_te = _compute_box_geom(te["boxes"], te["orig_hws"])
    Xtr_scat_g = np.hstack([Xtr_scat, G_tr])
    Xte_scat_g = np.hstack([Xte_scat, G_te])
    Xtr_sw_g, Xte_sw_g = _fit_pca_whiten_sphere(Xtr_scat_g, Xte_scat_g, n_components=52)
    Xtr_sf_g, Xte_sf_g = _fit_fisher_sphere(Xtr_scat_g, y_tr, Xte_scat_g, reg=0.25)

    # Geometry-only reference from Exp03
    configs = [
        ("1. Pixel Grezzi 16×16 (SOLO immagine)", "no_geom", Xtr_raw, Xte_raw, True, 1.0),
        ("2. DCT-2D Spettrale (SOLO immagine)", "no_geom", Xtr_dct, Xte_dct, False, 0.10),
        ("3. Fourier–Mellin 2D (SOLO immagine)", "no_geom", Xtr_fm, Xte_fm, True, 1.0),
        ("4. Momenti di Zernike (SOLO immagine)", "no_geom", Xtr_zer, Xte_zer, True, 1.0),
        ("5. Wavelet Scattering 2D + Sfera (SOLO immagine)", "no_geom", Xtr_sw, Xte_sw, False, 0.12),
        ("6. Wavelet Scattering + Fisher + Sfera (SOLO immagine)", "no_geom", Xtr_sf, Xte_sf, False, 0.08),
        ("7. Rif. SOLO Taglia Box (4 numeri, ZERO pixel)", "geom", G_tr, G_te, True, 1.0),
        ("8. Wavelet Scattering + Taglia Box (PCA + Sfera)", "geom", Xtr_sw_g, Xte_sw_g, False, 0.12),
        ("9. Wavelet Scattering + Taglia Box (Fisher + Sfera)", "geom", Xtr_sf_g, Xte_sf_g, False, 0.08),
    ]

    rows = []
    for label, regime, Atr, Ate, std_f, temp in configs:
        ev = fit_and_eval_syn2pre_table(Atr, y_tr, Ate, y_te, max_witnesses=800, temperature=temp, standardize=std_f, seed=42)
        ev.pop("probs"); ev.pop("energies")
        row = {"label": label, "regime": regime, **ev}
        rows.append(row)
        print(
            f"[Exp07 RealSDD] {label:54s} | Obj-AUROC={ev['obj_auroc']*100:5.1f}% (F1={ev['obj_f1']*100:5.1f}%) "
            f"| 6-Cls={ev['cls_acc']*100:5.1f}% | MacroF1={ev['cls_macro_f1']*100:5.1f}%",
            flush=True,
        )
    return rows


def _plot_exp07(stress: dict, real_rows: list[dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=150)

    # Panel A: Mean Accuracy across All 9 Perturbations (Translation/Rotation/Scale/Background/Color)
    m_names = list(stress.keys())
    orig_v = [stress[m]["Originale"] * 100 for m in m_names]
    pert_v = [stress[m]["Media_Perturbazioni"] * 100 for m in m_names]
    x = np.arange(len(m_names))
    w = 0.36
    ax = axes[0]
    ax.bar(x - w / 2, orig_v, w, color="#95a5a6", label="Immagine Originale (%)")
    b_p = ax.bar(x + w / 2, pert_v, w, color=["#e74c3c", "#f39c12", "#3498db", "#9b59b6", "#16a085", "#27ae60"], label="Media su 9 Perturbazioni (%)")
    for b in b_p:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([m.replace(" ", "\n") for m in m_names], fontsize=7.5)
    ax.set_ylabel("Accuratezza Syn²Pre (%)"); ax.set_ylim(0, 112)
    ax.set_title("A. Robustezza a Traslazioni, Rotazioni, Sfondi e Colori")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="y", alpha=0.3)

    # Panel B: Real Unseen SDD — PURE IMAGE ONLY (ZERO box-size shortcut!)
    pure_img = [r for r in real_rows if r["regime"] == "no_geom"]
    xp = np.arange(len(pure_img))
    short_p = ["Pixel\n16×16", "DCT-2D\n(JPEG)", "Fourier\nMellin 2D", "Momenti\nZernike", "Wavelet\nScattering", "Scattering\n+ Fisher"]
    ax2 = axes[1]
    b1 = ax2.bar(xp - 0.18, [r["obj_auroc"] * 100 for r in pure_img], 0.35, color="#2980b9", label="Oggetto vs Sfondo AUROC (%)")
    b2 = ax2.bar(xp + 0.18, [r["cls_acc"] * 100 for r in pure_img], 0.35, color="#e67e22", label="Accuratezza 6 Classi (%)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(xp); ax2.set_xticklabels(short_p, fontsize=8)
    ax2.set_ylabel("Score su Scene SDD Mai Viste (%)"); ax2.set_ylim(0, 105)
    ax2.set_title("B. SDD Reale Unseen — SOLO Immagine (ZERO Taglia Box!)")
    ax2.legend(fontsize=8, loc="upper left"); ax2.grid(axis="y", alpha=0.3)

    # Panel C: Full Comparison with Box Scale (Beating the Blindfolded Shortcut!)
    sel_idx = [0, 6, 7, 8]
    comp = [real_rows[i] for i in sel_idx]
    xc = np.arange(len(comp))
    short_c = ["Pixel Grezzi\n16×16", "SOLO Taglia Box\n(ZERO Pixel)", "Scattering+Box\n(PCA Sfera)", "Scattering+Box\n(Fisher Sfera)"]
    ax3 = axes[2]
    c1 = ax3.bar(xc - 0.18, [r["obj_auroc"] * 100 for r in comp], 0.35, color="#16a085", label="Oggetto vs Sfondo AUROC (%)")
    c2 = ax3.bar(xc + 0.18, [r["cls_acc"] * 100 for r in comp], 0.35, color="#8e44ad", label="Accuratezza 6 Classi (%)")
    for bars in (c1, c2):
        for b in bars:
            h = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=7.8, fontweight="bold")
    ax3.set_xticks(xc); ax3.set_xticklabels(short_c, fontsize=8)
    ax3.set_ylabel("Score su Scene SDD Mai Viste (%)"); ax3.set_ylim(0, 105)
    ax3.set_title("C. SDD Reale Unseen — Superare la Scorciatoia con Scattering")
    ax3.legend(fontsize=8, loc="upper left"); ax3.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_experiment() -> dict:
    t0 = time.perf_counter()
    print("=== [Exp07-A] Invariance Stress Test Across Spectral / Harmonic Spaces ===", flush=True)
    stress = _run_invariance_comparison()

    print("\n=== [Exp07-B] Real Unseen SDD Crops (Pure Image vs With Box Scale) ===", flush=True)
    real_rows = _run_real_sdd_comparison()

    fig_p = ROOT_DIR / "figures" / "fig07_spectral_harmonic_spaces.png"
    _plot_exp07(stress, real_rows, fig_p)
    assert verify_no_neural_libraries() == [], "Forbidden neural modules loaded!"

    out = {
        "experiment": "07_spectral_harmonic_spaces",
        "invariance_stress": stress,
        "real_sdd_unseen": real_rows,
        "figure": str(fig_p),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "forbidden_neural_modules": [],
    }
    res_p = ROOT_DIR / "results" / "exp07_spectral_spaces.json"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Exp07 DONE] Elapsed {out['elapsed_sec']}s -> {fig_p}", flush=True)
    return out


if __name__ == "__main__":
    run_experiment()
