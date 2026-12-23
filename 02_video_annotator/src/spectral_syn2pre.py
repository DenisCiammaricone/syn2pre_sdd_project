"""Spectral & Harmonic Space Pure-Syn²Pre Object Recognition & Video Annotator.

Maps candidate image regions out of raw pixel space into analytical frequency /
scale-orientation spaces (analogous to Fourier & Mel-Cepstral transforms in audio),
projected onto the L2 unit sphere so native ``BipolarOS`` Euclidean witness energy
``||z - w||_2^2 = 2(1 - z·w)`` acts as exact angular similarity without neural nets.

Supported spectral spaces:
  1. ``fourier_mellin``     : Windowed 2D Log-FFT Radial Octave × Circular Angular Harmonics
                              (unsupervised PCA-whitened unit sphere)
  2. ``wavelet_scattering`` : Mallat 2D Directional Morlet Wavelet Log-Scattering (Orders 0, 1, 2)
                              (unsupervised PCA-whitened unit sphere)
  3. ``harmonic_fisher``    : Joint Fourier–Mellin + 2D Wavelet Scattering + physical scale/motion
                              projected via closed-form classical Fisher eigen-subspace (1936) onto
                              the unit sphere inside native ``BipolarOS`` (best method!).
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from PIL import Image

from .abruptness import compute_abruptness_scores, filter_annotations_by_alpha
from .chunk_scanner import ChunkScanConfig, build_chunk_grid, compute_native_sharp_maps, _extract_sharp_candidates_in_chunk
from .color_preprocess import apply_color_perturbation, preprocess_frame
from .sdd_format import (
    ALL_DETECTOR_CLASSES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DETECTOR_CLASS_TO_IDX,
    AnnotationRow,
    SDDVideoEntry,
    bbox_iou,
    build_track_motion_map,
    group_by_frame,
    read_annotations,
    write_annotations,
)
from .sharp_change import (
    SharpChangeProposalEngine,
    SharpChangeResult,
    compute_box_physical_cues,
    default_sharp_lag,
    scale_box_to_work,
)
from .syn2pre_bridge import BipolarOS, Instruction, audit_snapshot, verify_no_neural_libraries
from .syn2pre_models import Syn2PreSDDModel, apply_box_refinement, compute_box_regression_target
from .tracker import Detection, Syn2PreTracker
from .uncertainty import TrackUncertainty, _norm_entropy
from .video_io import VideoReader, VideoWriter, render_annotated_frame


SPECTRAL_MODES: tuple[str, ...] = (
    "fourier_mellin",
    "wavelet_scattering",
    "harmonic_fisher",
    "quad_sphere_shadow",
)


# ---------------------------------------------------------------------------
# Fast Vectorized 32x32x3 Fourier–Mellin & 2D Wavelet Scattering Extractors
# ---------------------------------------------------------------------------

def _precompute_grids_32():
    N = 32
    yy, xx = np.indices((N, N), dtype=np.float64)
    r_sp = np.hypot(xx - 15.5, yy - 15.5) / 16.0
    hann_2d = np.where(r_sp <= 1.0, 0.5 * (1.0 + np.cos(np.pi * r_sp)), 0.0)
    w_core = np.exp(-0.5 * (r_sp / 0.48) ** 2)
    w_core /= w_core.sum()
    w_ring = np.where((r_sp >= 0.45) & (r_sp <= 0.98), 1.0, 0.0)
    w_ring /= max(w_ring.sum(), 1.0)

    # Shifted 2D frequency grid for Fourier-Mellin radial octaves × angular harmonics
    fy = np.fft.fftshift(np.fft.fftfreq(N)) * N
    fx = np.fft.fftshift(np.fft.fftfreq(N)) * N
    uu, vv = np.meshgrid(fx, fy)
    rf = np.hypot(uu, vv)
    phi = np.arctan2(vv, uu)
    edges = np.geomspace(1.0, N / 2.0 + 0.1, 7)  # 6 octave rings
    ring_masks = [(rf >= edges[k]) & (rf < edges[k + 1]) for k in range(6)]
    exp_harm = [np.exp(-1j * m * phi) for m in range(5)]  # m = 0..4
    dc_mask = rf < 1.0

    # 2D Directional Morlet Wavelet bank in unshifted FFT coordinates (J=3 scales, L=6 orientations)
    w_fy = np.fft.fftfreq(N) * 2.0 * np.pi
    w_fx = np.fft.fftfreq(N) * 2.0 * np.pi
    wx, wy = np.meshgrid(w_fx, w_fy)
    J, L = 3, 6
    psis = np.zeros((J, L, N, N), dtype=np.float64)
    xi0 = 0.72 * np.pi
    sigma0 = 0.68
    slant = 0.65
    for j in range(J):
        sc = 2.0 ** j
        sx, sy = wx * sc, wy * sc
        for ell in range(L):
            th = ell * np.pi / L
            ct, st = np.cos(th), np.sin(th)
            u_par = ct * sx + st * sy
            u_perp = -st * sx + ct * sy
            g_sh = np.exp(-0.5 * ((u_par - xi0) ** 2 + (u_perp / slant) ** 2) / (sigma0 ** 2))
            g_dc = np.exp(-0.5 * (u_par ** 2 + (u_perp / slant) ** 2) / (sigma0 ** 2))
            beta = np.exp(-0.5 * (xi0 ** 2) / (sigma0 ** 2))
            psis[j, ell] = np.maximum(0.0, g_sh - beta * g_dc)

    ang_idx = np.arange(L, dtype=np.float64)
    e_m2 = np.exp(-1j * 2.0 * (ang_idx * np.pi / L))
    e_m4 = np.exp(-1j * 4.0 * (ang_idx * np.pi / L))

    return {
        "hann_2d": hann_2d,
        "w_core": w_core,
        "w_ring": w_ring,
        "dc_mask": dc_mask,
        "ring_masks": ring_masks,
        "exp_harm": exp_harm,
        "psis": psis,
        "e_m2": e_m2,
        "e_m4": e_m4,
    }


_G32 = _precompute_grids_32()


def _extract_context_patch_32(canonical_frame_u8: np.ndarray, box: Sequence[float], context_scale: float = 1.45) -> np.ndarray:
    """Extract a 32x32x3 float64 patch in [0, 1] centered on ``box`` with mild surround margin."""
    H, W = canonical_frame_u8.shape[:2]
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    bw = max(6.0, float(box[2]) - float(box[0])) * context_scale
    bh = max(6.0, float(box[3]) - float(box[1])) * context_scale

    x1 = int(np.clip(np.floor(cx - 0.5 * bw), 0, W - 2))
    y1 = int(np.clip(np.floor(cy - 0.5 * bh), 0, H - 2))
    x2 = int(np.clip(np.ceil(cx + 0.5 * bw), x1 + 2, W))
    y2 = int(np.clip(np.ceil(cy + 0.5 * bh), y1 + 2, H))

    sub = canonical_frame_u8[y1:y2, x1:x2]
    im = Image.fromarray(sub).resize((32, 32), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64) * (1.0 / 255.0)


def compute_fourier_mellin_descriptor(patch32: np.ndarray) -> np.ndarray:
    """Vectorized 93-dim 2D Fourier–Mellin descriptor on a (32, 32, 3) float64 patch."""
    hann = _G32["hann_2d"]
    dc_m = _G32["dc_mask"]
    rings = _G32["ring_masks"]
    harms = _G32["exp_harm"]

    # Shape (3, 32, 32)
    chs = np.moveaxis(patch32, -1, 0)
    sig = (chs - chs.mean(axis=(1, 2), keepdims=True)) * hann[None, :, :]
    F = np.fft.fftshift(np.fft.fft2(sig, axes=(-2, -1)), axes=(-2, -1))
    mag = np.log1p(np.abs(F))

    feats: list[float] = []
    for c in range(3):
        mc = mag[c]
        feats.append(float(mc[dc_m].mean()))
        for rm in rings:
            vals = mc[rm]
            for eh in harms:
                feats.append(float(np.abs(np.mean(vals * eh[rm]))))
    return np.asarray(feats, dtype=np.float64)


def compute_wavelet_scattering_descriptor(patch32: np.ndarray) -> np.ndarray:
    """Vectorized 81-dim 2D Mallat Wavelet Log-Scattering (Orders 0, 1, 2) on (32, 32, 3)."""
    hann = _G32["hann_2d"]
    w_core = _G32["w_core"]
    w_ring = _G32["w_ring"]
    psis = _G32["psis"]  # (3, 6, 32, 32)
    e_m2 = _G32["e_m2"]
    e_m4 = _G32["e_m4"]
    J, L = psis.shape[:2]

    chs = np.moveaxis(patch32, -1, 0)  # (3, 32, 32)
    s0_core = (chs * w_core[None, :, :]).sum(axis=(1, 2))
    s0_ring = (chs * w_ring[None, :, :]).sum(axis=(1, 2))
    s0_std = np.sqrt(np.maximum(0.0, ((chs - s0_core[:, None, None]) ** 2 * w_core[None, :, :]).sum(axis=(1, 2))))

    sig = (chs - s0_ring[:, None, None]) * hann[None, :, :]
    F_sig = np.fft.fft2(sig, axes=(-2, -1))  # (3, 32, 32)

    # Order 1 across all 3 channels simultaneously: (3, J, L, 32, 32)
    U1 = np.abs(np.fft.ifft2(F_sig[:, None, None, :, :] * psis[None, :, :, :, :], axes=(-2, -1)))
    S1_c = np.log1p((U1 * w_core[None, None, None, :, :]).sum(axis=(-2, -1)) * 12.0)  # (3, J, L)
    S1_r = np.log1p((U1 * w_ring[None, None, None, :, :]).sum(axis=(-2, -1)) * 12.0)  # (3, J, L)

    feats: list[float] = []
    for c in range(3):
        feats.extend([float(s0_core[c]), float(s0_core[c] - s0_ring[c]), float(s0_std[c])])
        for j1 in range(J):
            vc = S1_c[c, j1]
            vr = S1_r[c, j1]
            feats.append(float(vc.mean()))
            feats.append(float(vc.mean() - vr.mean()))
            feats.append(float(np.abs(np.mean(vc * e_m2))))
            feats.append(float(np.abs(np.mean(vc * e_m4))))

        # Order 2 cross-scale relative-angle interactions (j1 < j2)
        for j1 in range(J):
            F_u1 = np.fft.fft2(U1[c, j1], axes=(-2, -1))  # (L, 32, 32)
            for j2 in range(j1 + 1, J):
                U2 = np.abs(np.fft.ifft2(F_u1[:, None, :, :] * psis[j2][None, :, :, :], axes=(-2, -1)))
                S2_c = np.log1p((U2 * w_core[None, None, :, :]).sum(axis=(-2, -1)) * 20.0)  # (L, L)
                for d_ell in range(L // 2 + 1):
                    vals = [S2_c[l1, (l1 + d_ell) % L] for l1 in range(L)]
                    if 0 < d_ell < L // 2:
                        vals.extend(S2_c[l1, (l1 - d_ell) % L] for l1 in range(L))
                    feats.append(float(np.mean(vals)))
    return np.asarray(feats, dtype=np.float64)


def compute_hog_descriptor(patch32: np.ndarray, cells: int = 4, n_bins: int = 8) -> np.ndarray:
    """Pure-NumPy unsigned HOG descriptor (4x4 cells x 8 bins = 128 dims) on (32, 32, 3)."""
    gray = 0.299 * patch32[..., 0] + 0.587 * patch32[..., 1] + 0.114 * patch32[..., 2]
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bin_idx = np.clip((ang / np.pi * n_bins).astype(int), 0, n_bins - 1)
    cell_sz = 32 // cells
    vec = np.zeros((cells, cells, n_bins), dtype=np.float64)
    for cy in range(cells):
        for cx in range(cells):
            m_c = mag[cy * cell_sz : (cy + 1) * cell_sz, cx * cell_sz : (cx + 1) * cell_sz]
            b_c = bin_idx[cy * cell_sz : (cy + 1) * cell_sz, cx * cell_sz : (cx + 1) * cell_sz]
            for b in range(n_bins):
                vec[cy, cx, b] = float(m_c[b_c == b].sum())
    flat = vec.ravel()
    return flat / max(float(np.linalg.norm(flat)), 1e-8)


def compute_image16_descriptor(patch32: np.ndarray) -> np.ndarray:
    """Flattened 16x16x3 (768-dim) descriptor in [0, 1] from a (32, 32, 3) float64 patch."""
    p_u8 = np.clip(patch32 * 255.0, 0, 255).astype(np.uint8)
    im16 = Image.fromarray(p_u8).resize((16, 16), Image.BILINEAR)
    return (np.asarray(im16, dtype=np.float64) * (1.0 / 255.0)).ravel()


def compute_border_shadow_cues(frame_u8: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """24-dim border asymmetry, energy center-of-mass & shadow-tail cues inside ``box`` (zero neural)."""
    H, W = frame_u8.shape[:2]
    x1 = int(np.clip(np.floor(box[0]), 0, W - 2))
    y1 = int(np.clip(np.floor(box[1]), 0, H - 2))
    x2 = int(np.clip(np.ceil(box[2]), x1 + 2, W))
    y2 = int(np.clip(np.ceil(box[3]), y1 + 2, H))

    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = max(6.0, float(x2 - x1)), max(6.0, float(y2 - y1))
    ox1 = int(np.clip(np.floor(cx - 0.72 * bw), 0, W - 2))
    oy1 = int(np.clip(np.floor(cy - 0.72 * bh), 0, H - 2))
    ox2 = int(np.clip(np.ceil(cx + 0.72 * bw), ox1 + 2, W))
    oy2 = int(np.clip(np.ceil(cy + 0.72 * bh), oy1 + 2, H))

    patch_in = np.asarray(
        Image.fromarray(frame_u8[y1:y2, x1:x2]).resize((24, 24), Image.BILINEAR),
        dtype=np.float64,
    ) * (1.0 / 255.0)
    outer = frame_u8[oy1:oy2, ox1:ox2].astype(np.float64) * (1.0 / 255.0)
    bg_rgb = np.median(outer.reshape(-1, 3), axis=0)
    bg_luma = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]) + 1e-4

    luma = 0.299 * patch_in[..., 0] + 0.587 * patch_in[..., 1] + 0.114 * patch_in[..., 2]
    diff_bg = np.linalg.norm(patch_in - bg_rgb[None, None, :], axis=-1)
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    grad = np.hypot(gx, gy)

    yy, xx = np.indices((24, 24), dtype=np.float64)
    nx = (xx - 11.5) / 12.0
    ny = (yy - 11.5) / 12.0
    w_edge = grad + 0.15 * diff_bg + 1e-5
    com_x = float((nx * w_edge).sum() / w_edge.sum())
    com_y = float((ny * w_edge).sum() / w_edge.sum())
    spread_x = float(np.sqrt(((nx - com_x) ** 2 * w_edge).sum() / w_edge.sum()))
    spread_y = float(np.sqrt(((ny - com_y) ** 2 * w_edge).sum() / w_edge.sum()))

    strips = [
        (slice(None), slice(0, 6)),
        (slice(None), slice(18, 24)),
        (slice(0, 6), slice(None)),
        (slice(18, 24), slice(None)),
    ]
    feats = [com_x, com_y, spread_x, spread_y]
    se_l, sl_l, sd_l = [], [], []
    for sy, sx in strips:
        se = float(grad[sy, sx].mean())
        sl = float(luma[sy, sx].mean() / bg_luma)
        sd = float(diff_bg[sy, sx].mean())
        se_l.append(se)
        sl_l.append(sl)
        sd_l.append(sd)
        feats.extend([se, sl, sd])

    feats.extend([
        se_l[1] - se_l[0],
        se_l[3] - se_l[2],
        sl_l[1] - sl_l[0],
        sl_l[3] - sl_l[2],
        sd_l[1] - sd_l[0],
        sd_l[3] - sd_l[2],
        float(np.log1p(bw / 24.0)),
        float(np.log1p(bh / 24.0)),
    ])
    return np.asarray(feats, dtype=np.float64)


def compute_object_spectrum_preview(rgb_frame_u8: np.ndarray, box: Sequence[float]) -> dict:
    """Compute live visualizable 2D Log-FFT spectrum & Scattering profile for the Web Inspector!"""
    can = preprocess_frame(rgb_frame_u8, method="canonical_struct")
    patch32 = _extract_context_patch_32(can, box, context_scale=1.45)
    hann = _G32["hann_2d"]

    # Combined structural wave (edge + contrast + intensity)
    wave = (0.30 * patch32[..., 0] + 0.35 * patch32[..., 1] + 0.35 * patch32[..., 2])
    sig = (wave - wave.mean()) * hann
    F2 = np.fft.fftshift(np.fft.fft2(sig))
    mag = np.log1p(np.abs(F2))
    mag_u8 = np.clip(mag / max(float(mag.max()), 1e-6) * 255.0, 0, 255).astype(np.uint8)

    # Radial octave profile (6 bands) & angular orientation energy (6 angles: 0°..150°)
    rings = _G32["ring_masks"]
    radial_profile = [round(float(mag[rm].mean()), 4) if rm.any() else 0.0 for rm in rings]

    psis = _G32["psis"]
    w_core = _G32["w_core"]
    F_u = np.fft.fft2(sig)
    U1 = np.abs(np.fft.ifft2(F_u[None, None, :, :] * psis, axes=(-2, -1)))
    S1 = np.log1p((U1 * w_core[None, None, :, :]).sum(axis=(-2, -1)) * 12.0)  # (3, 6)
    orient_profile = [round(float(S1[:, ell].mean()), 4) for ell in range(6)]
    scale_profile = [round(float(S1[j, :].mean()), 4) for j in range(3)]

    return {
        "fft2_grid_32": mag_u8.tolist(),
        "radial_bands": radial_profile,
        "orientation_energy_deg": {"0": orient_profile[0], "30": orient_profile[1], "60": orient_profile[2], "90": orient_profile[3], "120": orient_profile[4], "150": orient_profile[5]},
        "wavelet_scales": {"fine_j0": scale_profile[0], "mid_j1": scale_profile[1], "coarse_j2": scale_profile[2]},
    }


def _box_geom_and_cues(
    box: Sequence[float],
    ref_diag: float,
    motion_features: Sequence[float | None] | None,
    physical_cues: Sequence[float | None] | None,
) -> np.ndarray:
    """8-dim auxiliary physical scale + motion/coherence vector (never NaN)."""
    w = max(1.0, float(box[2]) - float(box[0]))
    h = max(1.0, float(box[3]) - float(box[1]))
    sn = 2360.0 / max(float(ref_diag), 1.0)
    wn, hn = w * sn, h * sn
    mn, mx = min(wn, hn), max(wn, hn)
    geom = [np.log1p(mn), np.log1p(mx), np.log1p(wn * hn), min(mx / max(mn, 1.0), 6.0)]

    if motion_features is None:
        mot = [0.35, 0.35]
    else:
        m0 = 0.35 if motion_features[0] is None or np.isnan(motion_features[0]) else float(motion_features[0])
        m1 = 0.35 if motion_features[1] is None or np.isnan(motion_features[1]) else float(motion_features[1])
        mot = [m0, m1]

    if physical_cues is None:
        phy = [0.65, 0.85]
    else:
        c0 = 0.65 if physical_cues[0] is None or np.isnan(physical_cues[0]) else float(physical_cues[0])
        c3 = 0.85 if len(physical_cues) < 4 or physical_cues[3] is None or np.isnan(physical_cues[3]) else float(physical_cues[3])
        phy = [c0, c3]

    return np.asarray(geom + mot + phy, dtype=np.float64)


# ---------------------------------------------------------------------------
# Linear Subspace Projector (Unsupervised PCA-Whiten Sphere OR Closed-Form Fisher Sphere)
# ---------------------------------------------------------------------------

@dataclass
class SpectralProjector:
    """Projects raw spectral descriptors onto the L2 unit sphere for Syn²Pre."""

    mode: str
    mean: np.ndarray
    std: np.ndarray
    proj_matrix: np.ndarray   # (D_in, D_out)

    @classmethod
    def fit_pca_sphere(cls, X: np.ndarray, *, mode: str, n_components: int = 48, reg: float = 0.08) -> "SpectralProjector":
        mu = X.mean(axis=0)
        sd = np.where(X.std(axis=0) > 1e-5, X.std(axis=0), 1.0)
        Z = (X - mu) / sd
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        k = min(int(n_components), Vt.shape[0], Z.shape[1])
        eig = (S[:k] ** 2) / max(len(Z) - 1, 1)
        scale = 1.0 / np.sqrt(eig + reg * float(np.median(eig) + 1e-6))
        W = Vt[:k].T * scale[None, :]
        return cls(mode=mode, mean=mu, std=sd, proj_matrix=W)

    @classmethod
    def fit_fisher_sphere(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        *,
        mode: str = "harmonic_fisher",
        extra_pca_dims: int = 0,
        reg: float = 0.24,
    ) -> "SpectralProjector":
        """Closed-form classical Fisher discriminant subspace preserving S_W^{-1} whitening."""
        mu = X.mean(axis=0)
        sd = np.where(X.std(axis=0) > 1e-5, X.std(axis=0), 1.0)
        Z = (X - mu) / sd
        classes = sorted(set(y.tolist()))
        D = Z.shape[1]
        mean_all = Z.mean(axis=0)

        S_B = np.zeros((D, D), dtype=np.float64)
        S_W = np.zeros((D, D), dtype=np.float64)
        for c in classes:
            Zc = Z[y == c]
            if len(Zc) == 0:
                continue
            mc = Zc.mean(axis=0)
            dm = (mc - mean_all)[:, None]
            S_B += (1.0 / max(len(classes), 1)) * (dm @ dm.T)
            diff = Zc - mc[None, :]
            S_W += (1.0 / max(len(classes), 1)) * ((diff.T @ diff) / max(len(Zc), 1))

        tr_scale = float(np.trace(S_W)) / max(D, 1)
        S_W_reg = (1.0 - reg) * S_W + reg * max(tr_scale, 1e-4) * np.eye(D)

        L = np.linalg.cholesky(S_W_reg + 1e-6 * np.eye(D))
        L_inv = np.linalg.inv(L)
        M = L_inv @ S_B @ L_inv.T
        eigvals, eigvecs = np.linalg.eigh(0.5 * (M + M.T))
        order = np.argsort(eigvals)[::-1]
        k_f = min(max(len(classes) - 1, 2), D)
        top_eigs = np.maximum(eigvals[order[:k_f]], 1e-3)
        # Weight whitened Fisher axes gently by fourth-root of Rayleigh quotient so top axes lead without collapsing to 1D
        eig_weights = (top_eigs / max(float(top_eigs[0]), 1e-3)) ** 0.25
        W_fisher = (L_inv.T @ eigvecs[:, order[:k_f]]) * eig_weights[None, :]

        if extra_pca_dims > 0 and k_f < D:
            _, S_p, Vt_p = np.linalg.svd(Z, full_matrices=False)
            k_p = min(extra_pca_dims, Vt_p.shape[0])
            eig_p = (S_p[:k_p] ** 2) / max(len(Z) - 1, 1)
            W_pca = (Vt_p[:k_p].T / np.sqrt(eig_p + 0.15 * float(np.median(eig_p) + 1e-6))[None, :]) * 0.15
            W = np.hstack([W_fisher, W_pca])
        else:
            W = W_fisher
        return cls(mode=mode, mean=mu, std=sd, proj_matrix=W)

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        Z = ((arr - self.mean[None, :]) / self.std[None, :]) @ self.proj_matrix
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        Z_sph = Z / np.maximum(norms, 1e-8)
        return Z_sph[0] if single else Z_sph

    def dump(self) -> dict:
        return {
            "mode": self.mode,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "proj_matrix": self.proj_matrix.tolist(),
        }

    @classmethod
    def load(cls, d: dict) -> "SpectralProjector":
        return cls(
            mode=str(d["mode"]),
            mean=np.asarray(d["mean"], dtype=np.float64),
            std=np.asarray(d["std"], dtype=np.float64),
            proj_matrix=np.asarray(d["proj_matrix"], dtype=np.float64),
        )


@dataclass
class QuadSphereProjector:
    """Four analytical blocks projected onto the L2 unit sphere with balanced energy (1/4 each).

    Combines ``[Image16_Sphere, FM_Fisher_Sphere, WS_Fisher_Sphere, HOG_Fisher_Sphere]``
    plus an optional dedicated ``Shadow-Tail`` 24-cue unit-sphere standardizer.
    """

    img_mean: np.ndarray
    img_std: np.ndarray
    fm_proj: SpectralProjector
    ws_proj: SpectralProjector
    hog_proj: SpectralProjector
    shadow_mean: np.ndarray
    shadow_std: np.ndarray
    # Block weights (default equal 0.5 -> 0.25 energy each)
    weights: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5)

    @staticmethod
    def _l2(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        n = np.linalg.norm(arr, axis=1, keepdims=True)
        out = arr / np.maximum(n, 1e-8)
        return out[0] if single else out

    def transform_quad(self, img16: np.ndarray, fm: np.ndarray, ws: np.ndarray, hog: np.ndarray) -> np.ndarray:
        single = np.asarray(fm).ndim == 1
        im_arr = np.asarray(img16, dtype=np.float64)
        if single:
            im_arr = im_arr[None, :]
        z_img = self._l2((im_arr - self.img_mean[None, :]) / self.img_std[None, :])
        z_fm = np.atleast_2d(self.fm_proj.transform(fm))
        z_ws = np.atleast_2d(self.ws_proj.transform(ws))
        z_hog = np.atleast_2d(self.hog_proj.transform(hog))
        w0, w1, w2, w3 = self.weights
        out = np.hstack([w0 * z_img, w1 * z_fm, w2 * z_ws, w3 * z_hog])
        return out[0] if single else out

    def transform_shadow(self, cues24: np.ndarray) -> np.ndarray:
        arr = np.asarray(cues24, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        z = self._l2((arr - self.shadow_mean[None, :]) / self.shadow_std[None, :])
        return z[0] if single else z

    def dump(self) -> dict:
        return {
            "img_mean": self.img_mean.tolist(),
            "img_std": self.img_std.tolist(),
            "fm_proj": self.fm_proj.dump(),
            "ws_proj": self.ws_proj.dump(),
            "hog_proj": self.hog_proj.dump(),
            "shadow_mean": self.shadow_mean.tolist(),
            "shadow_std": self.shadow_std.tolist(),
            "weights": list(self.weights),
        }

    @classmethod
    def load(cls, d: dict) -> "QuadSphereProjector":
        return cls(
            img_mean=np.asarray(d["img_mean"], dtype=np.float64),
            img_std=np.asarray(d["img_std"], dtype=np.float64),
            fm_proj=SpectralProjector.load(d["fm_proj"]),
            ws_proj=SpectralProjector.load(d["ws_proj"]),
            hog_proj=SpectralProjector.load(d["hog_proj"]),
            shadow_mean=np.asarray(d["shadow_mean"], dtype=np.float64),
            shadow_std=np.asarray(d["shadow_std"], dtype=np.float64),
            weights=tuple(float(v) for v in d.get("weights", (0.5, 0.5, 0.5, 0.5))),
        )


# ---------------------------------------------------------------------------
# Pure-Syn²Pre Spectral SDD Model (100% Native BipolarOS)
# ---------------------------------------------------------------------------

class SpectralSyn2PreModel:
    """Pure-Syn²Pre detector + box refiner + kinematic tracker operating in 2D Spectral Space."""

    SPECTRAL_OBJ_INSTR = "spectral_obj_gate"
    SPECTRAL_CLS_INSTR = "spectral_cls_detector"
    SPECTRAL_POS_INSTR = "spectral_pos_manifold"
    SPECTRAL_SHADOW_INSTR = "spectral_shadow_refiner"

    def __init__(
        self,
        *,
        spectral_mode: str = "harmonic_fisher",
        temperature: float = 0.08,
        ref_diag: float = 2360.0,
    ) -> None:
        if spectral_mode not in SPECTRAL_MODES:
            raise ValueError(f"Unknown spectral_mode {spectral_mode!r}")
        self.spectral_mode = spectral_mode
        self.temperature = float(temperature)
        self.ref_diag = float(ref_diag)
        self.projector: SpectralProjector | None = None
        self.cls_projector: SpectralProjector | None = None
        self.quad_obj_projector: QuadSphereProjector | None = None
        self.quad_cls_projector: QuadSphereProjector | None = None
        self.t_obj: float = 0.04
        self.t_cls: float = 0.04
        self.t_shadow: float = 0.05
        # Embed a standard Syn2PreSDDModel solely for its native BipolarOS, Core.choose NMS, and kinematic_tracker!
        self.base = Syn2PreSDDModel(kernel_mode="compat", input_domain="rgb")
        self.base.ref_diag = self.ref_diag
        self.os: BipolarOS = self.base.os
        self.metadata: dict = {
            "spectral_mode": spectral_mode,
            "temperature": self.temperature,
            "preprocess_method": "canonical_struct",
        }

    def encode_raw_spectral(
        self,
        canonical_frame_u8: np.ndarray,
        box: Sequence[float],
        *,
        motion_features: Sequence[float | None] | None = None,
        physical_cues: Sequence[float | None] | None = None,
    ) -> np.ndarray:
        """Extract raw analytical spectral descriptor for ``box`` on a ``canonical_struct`` frame."""
        patch32 = _extract_context_patch_32(canonical_frame_u8, box, context_scale=1.45)
        aux = _box_geom_and_cues(box, self.ref_diag, motion_features, physical_cues)
        if self.spectral_mode == "fourier_mellin":
            fm = compute_fourier_mellin_descriptor(patch32)
            return np.concatenate([fm, aux])
        if self.spectral_mode == "wavelet_scattering":
            ws = compute_wavelet_scattering_descriptor(patch32)
            return np.concatenate([ws, aux])
        # harmonic_fisher / quad_sphere_shadow fallback: joint FM + WS + aux
        fm = compute_fourier_mellin_descriptor(patch32)
        ws = compute_wavelet_scattering_descriptor(patch32)
        return np.concatenate([fm, ws, aux])

    def educate_quad_sphere_shadow(
        self,
        *,
        img16_raw: np.ndarray,
        fm_raw: np.ndarray,
        ws_raw: np.ndarray,
        hog_raw: np.ndarray,
        shadow_cues_raw: np.ndarray,
        y_cls: np.ndarray,
        box_targets: np.ndarray,
        kinematic_rows: Sequence[AnnotationRow],
        fps: float = 30.0,
        max_witnesses: int = 720,
        bg_prior_mult: float = 1.22,
        seed: int = 42,
    ) -> dict:
        """Educate Quad-Sphere object gate + FM/WS/Img/HOG class detector + dedicated Shadow-Tail Regressor."""
        assert self.spectral_mode == "quad_sphere_shadow"
        rng = np.random.default_rng(seed)
        y = np.asarray(y_cls, dtype=int)
        IMG = np.asarray(img16_raw, dtype=np.float64)
        FM = np.asarray(fm_raw, dtype=np.float64)
        WS = np.asarray(ws_raw, dtype=np.float64)
        HOG = np.asarray(hog_raw, dtype=np.float64)
        SH = np.asarray(shadow_cues_raw, dtype=np.float64)
        reg_t = np.asarray(box_targets, dtype=np.float64)

        img_mu = IMG.mean(axis=0)
        img_sd = np.where(IMG.std(axis=0) > 1e-4, IMG.std(axis=0), 1.0)
        sh_mu = SH.mean(axis=0)
        sh_sd = np.where(SH.std(axis=0) > 1e-5, SH.std(axis=0), 1.0)

        # 1) Quad-Sphere Object-vs-Background Gate (equal 1/4 energy each: Img + FM/F + WS/F + HOG/F)
        fm_obj_p = SpectralProjector.fit_fisher_sphere(FM, y, mode="quad_fm_obj", extra_pca_dims=0, reg=0.25)
        ws_obj_p = SpectralProjector.fit_fisher_sphere(WS, y, mode="quad_ws_obj", extra_pca_dims=0, reg=0.25)
        hog_obj_p = SpectralProjector.fit_fisher_sphere(HOG, y, mode="quad_hog_obj", extra_pca_dims=0, reg=0.25)
        self.quad_obj_projector = QuadSphereProjector(
            img_mean=img_mu, img_std=img_sd,
            fm_proj=fm_obj_p, ws_proj=ws_obj_p, hog_proj=hog_obj_p,
            shadow_mean=sh_mu, shadow_std=sh_sd,
            weights=(0.5, 0.5, 0.5, 0.5),
        )
        Z_obj = self.quad_obj_projector.transform_quad(IMG, FM, WS, HOG)

        Y_obj = np.zeros((len(Z_obj), 2), dtype=np.float64)
        Y_obj[y == 0, 0] = 1.0
        Y_obj[y > 0, 1] = 1.0

        cap_obj = min(int(max_witnesses), 720)
        bg_budget = max(32, int(cap_obj * 0.48))
        pos_total_budget = max(32, cap_obj - bg_budget)
        bg_idxs = np.flatnonzero(y == 0)
        sel_bg = rng.choice(bg_idxs, size=bg_budget, replace=False) if len(bg_idxs) > bg_budget else bg_idxs
        pos_classes = sorted(c for c in set(y.tolist()) if c > 0)
        per_pos = max(12, pos_total_budget // max(len(pos_classes), 1))
        sel_pos_list = []
        for c in pos_classes:
            ci = np.flatnonzero(y == c)
            sel_pos_list.append(rng.choice(ci, size=per_pos, replace=False) if len(ci) > per_pos else ci)
        sel_pos = np.concatenate(sel_pos_list) if sel_pos_list else np.zeros((0,), dtype=int)

        M_obj_minus = np.vstack([Z_obj[sel_bg], Z_obj[sel_pos]])
        M_obj_plus = np.vstack([Y_obj[sel_bg], Y_obj[sel_pos]])
        M_obj_mass = np.concatenate([
            np.full(len(sel_bg), float(bg_prior_mult) / max(len(sel_bg), 1), dtype=np.float64),
            np.full(len(sel_pos), 1.0 / max(len(sel_pos), 1), dtype=np.float64),
        ])
        self.t_obj = 0.017
        self.os.install(
            Instruction(
                name=self.SPECTRAL_OBJ_INSTR,
                minus=M_obj_minus,
                plus=M_obj_plus,
                symbols=[f"bg_{i}" for i in range(len(sel_bg))] + [f"obj_{i}" for i in range(len(sel_pos))],
                mass=M_obj_mass,
                provenance={"role": "quad_sphere_obj_gate", "t_obj": self.t_obj},
            )
        )

        # 2) Dedicated 6-Class Classifier on positive objects (balanced Dual-Sphere FM/F + WS/F + mild Img/HOG!)
        pos_mask = y > 0
        y_pos = y[pos_mask] - 1
        IMG_p, FM_p, WS_p, HOG_p = IMG[pos_mask], FM[pos_mask], WS[pos_mask], HOG[pos_mask]
        fm_cls_p = SpectralProjector.fit_fisher_sphere(FM_p, y_pos, mode="quad_fm_cls", extra_pca_dims=0, reg=0.25)
        ws_cls_p = SpectralProjector.fit_fisher_sphere(WS_p, y_pos, mode="quad_ws_cls", extra_pca_dims=0, reg=0.25)
        hog_cls_p = SpectralProjector.fit_fisher_sphere(HOG_p, y_pos, mode="quad_hog_cls", extra_pca_dims=0, reg=0.25)
        c_img = float(np.sqrt(0.15))
        c_fm = float(np.sqrt(0.38))
        c_ws = float(np.sqrt(0.37))
        c_hog = float(np.sqrt(0.10))
        self.quad_cls_projector = QuadSphereProjector(
            img_mean=IMG_p.mean(axis=0),
            img_std=np.where(IMG_p.std(axis=0) > 1e-4, IMG_p.std(axis=0), 1.0),
            fm_proj=fm_cls_p, ws_proj=ws_cls_p, hog_proj=hog_cls_p,
            shadow_mean=sh_mu, shadow_std=sh_sd,
            weights=(c_img, c_fm, c_ws, c_hog),
        )
        Z_cls = self.quad_cls_projector.transform_quad(IMG_p, FM_p, WS_p, HOG_p)
        n_c6 = len(CLASS_NAMES)
        Y_cls = np.zeros((len(Z_cls), n_c6), dtype=np.float64)
        Y_cls[np.arange(len(Z_cls)), y_pos] = 1.0
        present_c6 = sorted(set(y_pos.tolist()))
        raw_c_counts = [int(np.sum(y_pos == c0)) for c0 in present_c6]
        med_cnt = float(np.median(raw_c_counts)) if raw_c_counts else 1.0
        cls_budget_each = max(16, min(int(max_witnesses), 660) // max(len(present_c6), 1))

        kept_Zc, kept_Yc, kept_mc, kept_sc = [], [], [], []
        cls_counts: dict[str, int] = {"Background": int(len(sel_bg))}
        for c0 in present_c6:
            ci = np.flatnonzero(y_pos == c0)
            pick = rng.choice(ci, size=cls_budget_each, replace=False) if len(ci) > cls_budget_each else ci
            t_mass = float(np.clip((len(ci) / max(med_cnt, 1.0)) ** 0.35, 0.45, 1.65))
            kept_Zc.append(Z_cls[pick])
            kept_Yc.append(Y_cls[pick])
            kept_mc.append(np.full(len(pick), t_mass / max(len(pick), 1), dtype=np.float64))
            kept_sc.extend([f"{CLASS_NAMES[c0]}_{i}" for i in range(len(pick))])
            cls_counts[CLASS_NAMES[c0]] = int(len(pick))

        self.t_cls = 0.015
        self.os.install(
            Instruction(
                name=self.SPECTRAL_CLS_INSTR,
                minus=np.vstack(kept_Zc),
                plus=np.vstack(kept_Yc),
                symbols=kept_sc,
                mass=np.concatenate(kept_mc),
                provenance={"role": "quad_sphere_6class", "counts": cls_counts},
            )
        )

        # 3) Dedicated Shadow-Tail Box Regressor (24 border/luma/CoM cues on L2 unit sphere!)
        sh_pos_idx = np.flatnonzero(y > 0)
        # Prioritize proposals with non-zero regression target (real perturbed boxes / shadow tails)
        nz_idx = np.flatnonzero((y > 0) & (np.linalg.norm(reg_t, axis=1) > 1e-4))
        z_idx = np.flatnonzero((y > 0) & (np.linalg.norm(reg_t, axis=1) <= 1e-4))
        if len(nz_idx) >= 24:
            keep_z = rng.choice(z_idx, size=min(len(z_idx), max(32, len(nz_idx) // 3)), replace=False) if len(z_idx) else np.zeros((0,), dtype=int)
            sh_sel = np.concatenate([nz_idx, keep_z])
        else:
            sh_sel = sh_pos_idx
        if len(sh_sel) > 600:
            sh_sel = rng.choice(sh_sel, size=600, replace=False)

        Z_sh = self.quad_obj_projector.transform_shadow(SH[sh_sel])
        self.t_shadow = 0.05
        self.os.install(
            Instruction(
                name=self.SPECTRAL_SHADOW_INSTR,
                minus=Z_sh,
                plus=reg_t[sh_sel],
                symbols=[f"sh_{i}" for i in range(len(sh_sel))],
                provenance={"role": "shadow_tail_box_regressor", "t_shadow": self.t_shadow, "n_nonzero": int(len(nz_idx))},
            )
        )

        # 4) Positive-only spherical witness manifold for calibrated angular OOD energy
        Z_pos = Z_obj[y > 0]
        if len(Z_pos) > 280:
            Z_pos = Z_pos[rng.choice(len(Z_pos), size=280, replace=False)]
        self.os.install(
            Instruction(
                name=self.SPECTRAL_POS_INSTR,
                minus=Z_pos,
                plus=np.ones((len(Z_pos), 1), dtype=np.float64),
                symbols=[f"spos_{i}" for i in range(len(Z_pos))],
            )
        )
        d2 = np.maximum(0.0, 2.0 - 2.0 * (Z_pos @ Z_pos.T))
        d2_m = np.where(d2 > 1e-9, d2, np.inf)
        nn_e = np.min(d2_m, axis=1)
        fin = nn_e[np.isfinite(nn_e)]
        e_p90 = float(np.percentile(fin, 90)) if len(fin) else 0.45
        e_p95 = float(np.percentile(fin, 95)) if len(fin) else 0.65

        kin_info = self.base.educate_kinematic(kinematic_rows, fps=fps, max_witnesses=900, seed=seed)
        self.metadata.update({
            "witnesses": int(len(M_obj_minus) + sum(cls_counts[k] for k in CLASS_NAMES if k in cls_counts) + len(sh_sel)),
            "obj_witnesses": int(len(M_obj_minus)),
            "shadow_witnesses": int(len(sh_sel)),
            "projected_dim": int(M_obj_minus.shape[1]),
            "cls_projected_dim": int(Z_cls.shape[1]),
            "t_obj": round(self.t_obj, 5),
            "t_cls": round(self.t_cls, 5),
            "t_shadow": round(self.t_shadow, 5),
            "class_counts": cls_counts,
            "pos_energy_p90": round(e_p90, 4),
            "pos_energy_p95": round(e_p95, 4),
        })
        return {
            "spectral_mode": self.spectral_mode,
            "witnesses": self.metadata["witnesses"],
            "shadow_witnesses": int(len(sh_sel)),
            "projected_dim": int(M_obj_minus.shape[1]),
            "cls_projected_dim": int(Z_cls.shape[1]),
            "class_counts": cls_counts,
            "pos_energy_p95": round(e_p95, 4),
            "kinematic": kin_info,
        }

    def educate(
        self,
        X_raw: np.ndarray,
        y_cls: np.ndarray,
        box_targets: np.ndarray,
        kinematic_rows: Sequence[AnnotationRow],
        *,
        fps: float = 30.0,
        max_witnesses: int = 720,
        bg_prior_mult: float = 1.22,
        seed: int = 42,
    ) -> dict:
        rng = np.random.default_rng(seed)
        X = np.asarray(X_raw, dtype=np.float64)
        y = np.asarray(y_cls, dtype=int)
        reg_t = np.asarray(box_targets, dtype=np.float64)

        # 1) Object-vs-Background + Box Refinement spherical subspace & BipolarOS Instruction
        if self.spectral_mode == "harmonic_fisher":
            self.projector = SpectralProjector.fit_fisher_sphere(X, y, mode=self.spectral_mode, extra_pca_dims=0, reg=0.24)
        else:
            self.projector = SpectralProjector.fit_pca_sphere(X, mode=self.spectral_mode, n_components=36, reg=0.08)

        Z = self.projector.transform(X)
        Y_obj = np.zeros((len(Z), 6), dtype=np.float64)
        Y_obj[y == 0, 0] = 1.0
        Y_obj[y > 0, 1] = 1.0
        Y_obj[:, 2:6] = reg_t

        cap_obj = min(int(max_witnesses), 720)
        bg_budget = max(32, int(cap_obj * 0.48))
        pos_total_budget = max(32, cap_obj - bg_budget)

        bg_idxs = np.flatnonzero(y == 0)
        sel_bg = rng.choice(bg_idxs, size=bg_budget, replace=False) if len(bg_idxs) > bg_budget else bg_idxs

        pos_classes = sorted(c for c in set(y.tolist()) if c > 0)
        per_pos = max(12, pos_total_budget // max(len(pos_classes), 1))
        sel_pos_list = []
        for c in pos_classes:
            c_idxs = np.flatnonzero(y == c)
            pick = rng.choice(c_idxs, size=per_pos, replace=False) if len(c_idxs) > per_pos else c_idxs
            sel_pos_list.append(pick)
        sel_pos = np.concatenate(sel_pos_list) if sel_pos_list else np.zeros((0,), dtype=int)

        M_obj_minus = np.vstack([Z[sel_bg], Z[sel_pos]])
        M_obj_plus = np.vstack([Y_obj[sel_bg], Y_obj[sel_pos]])
        m_bg = np.full(len(sel_bg), float(bg_prior_mult) / max(len(sel_bg), 1), dtype=np.float64)
        m_pos = np.full(len(sel_pos), 1.0 / max(len(sel_pos), 1), dtype=np.float64)
        M_obj_mass = np.concatenate([m_bg, m_pos])
        sym_obj = [f"bg_{i}" for i in range(len(sel_bg))] + [f"obj_{i}" for i in range(len(sel_pos))]

        D_obj = max(int(M_obj_minus.shape[1]), 1)
        self.t_obj = max(0.015, self.temperature * (D_obj / 40.0))

        self.os.install(
            Instruction(
                name=self.SPECTRAL_OBJ_INSTR,
                minus=M_obj_minus,
                plus=M_obj_plus,
                symbols=sym_obj,
                mass=M_obj_mass,
                provenance={"role": "spectral_obj_gate", "mode": self.spectral_mode, "t_obj": self.t_obj},
            )
        )

        # 2) Dedicated 6-Class Object Classifier strictly on positive objects (y > 0)
        X_pos = X[y > 0]
        y_pos = y[y > 0] - 1  # 0..5 in CLASS_NAMES
        if self.spectral_mode == "harmonic_fisher" and len(set(y_pos.tolist())) >= 2:
            self.cls_projector = SpectralProjector.fit_fisher_sphere(
                X_pos, y_pos, mode="harmonic_fisher_cls", extra_pca_dims=0, reg=0.24
            )
        else:
            self.cls_projector = SpectralProjector.fit_pca_sphere(
                X_pos, mode=f"{self.spectral_mode}_cls", n_components=32, reg=0.08
            )

        Z_cls = self.cls_projector.transform(X_pos)
        n_c6 = len(CLASS_NAMES)
        Y_cls = np.zeros((len(Z_cls), n_c6), dtype=np.float64)
        Y_cls[np.arange(len(Z_cls)), y_pos] = 1.0

        present_c6 = sorted(set(y_pos.tolist()))
        raw_c_counts = [int(np.sum(y_pos == c0)) for c0 in present_c6]
        med_cnt = float(np.median(raw_c_counts)) if raw_c_counts else 1.0
        cls_budget_each = max(16, min(int(max_witnesses), 660) // max(len(present_c6), 1))

        kept_Zc, kept_Yc, kept_mc, kept_sc = [], [], [], []
        cls_counts: dict[str, int] = {"Background": int(len(sel_bg))}
        for c0 in present_c6:
            c_idxs = np.flatnonzero(y_pos == c0)
            cname = CLASS_NAMES[c0]
            pick = rng.choice(c_idxs, size=cls_budget_each, replace=False) if len(c_idxs) > cls_budget_each else c_idxs
            # Damped empirical prior: rare classes are boosted gently without 12x outlier hijacking
            t_mass = float(np.clip((len(c_idxs) / max(med_cnt, 1.0)) ** 0.35, 0.45, 1.65))
            kept_Zc.append(Z_cls[pick])
            kept_Yc.append(Y_cls[pick])
            kept_mc.append(np.full(len(pick), t_mass / max(len(pick), 1), dtype=np.float64))
            kept_sc.extend([f"{cname}_{i}" for i in range(len(pick))])
            cls_counts[cname] = int(len(pick))

        M_cls_minus = np.vstack(kept_Zc)
        M_cls_plus = np.vstack(kept_Yc)
        M_cls_mass = np.concatenate(kept_mc)
        D_cls = max(int(M_cls_minus.shape[1]), 1)
        self.t_cls = max(0.015, self.temperature * (D_cls / 40.0))

        self.os.install(
            Instruction(
                name=self.SPECTRAL_CLS_INSTR,
                minus=M_cls_minus,
                plus=M_cls_plus,
                symbols=kept_sc,
                mass=M_cls_mass,
                provenance={"role": "spectral_6class_detector", "mode": self.spectral_mode, "counts": cls_counts},
            )
        )

        # 3) Positive-only spherical witness manifold for calibrated angular OOD energy!
        Z_pos = Z[y > 0]
        if len(Z_pos) > 280:
            Z_pos = Z_pos[rng.choice(len(Z_pos), size=280, replace=False)]
        self.os.install(
            Instruction(
                name=self.SPECTRAL_POS_INSTR,
                minus=Z_pos,
                plus=np.ones((len(Z_pos), 1), dtype=np.float64),
                symbols=[f"spos_{i}" for i in range(len(Z_pos))],
            )
        )
        d2 = np.maximum(0.0, 2.0 - 2.0 * (Z_pos @ Z_pos.T))
        d2_m = np.where(d2 > 1e-9, d2, np.inf)
        nn_e = np.min(d2_m, axis=1)
        fin = nn_e[np.isfinite(nn_e)]
        e_p90 = float(np.percentile(fin, 90)) if len(fin) else 0.45
        e_p95 = float(np.percentile(fin, 95)) if len(fin) else 0.65

        kin_info = self.base.educate_kinematic(kinematic_rows, fps=fps, max_witnesses=900, seed=seed)
        self.metadata.update(
            {
                "witnesses": int(len(M_obj_minus) + len(M_cls_minus)),
                "obj_witnesses": int(len(M_obj_minus)),
                "cls_witnesses": int(len(M_cls_minus)),
                "projected_dim": int(D_obj),
                "cls_projected_dim": int(D_cls),
                "t_obj": round(self.t_obj, 5),
                "t_cls": round(self.t_cls, 5),
                "class_counts": cls_counts,
                "pos_energy_p90": round(e_p90, 4),
                "pos_energy_p95": round(e_p95, 4),
            }
        )
        return {
            "spectral_mode": self.spectral_mode,
            "witnesses": int(len(M_obj_minus) + len(M_cls_minus)),
            "projected_dim": int(D_obj),
            "cls_projected_dim": int(D_cls),
            "class_counts": cls_counts,
            "pos_energy_p95": round(e_p95, 4),
            "kinematic": kin_info,
        }

    def score_box(
        self,
        canonical_frame_u8: np.ndarray,
        box: Sequence[float],
        *,
        motion_features: Sequence[float | None] | None = None,
        physical_cues: Sequence[float | None] | None = None,
        refine_box: bool = True,
        min_p_for_cls: float = 0.0,
    ) -> dict:
        """Score, classify, refine, and quantify spherical OOD uncertainty via live BipolarOS."""
        H, W = canonical_frame_u8.shape[:2]

        # Dedicated Quad-Sphere + Shadow-Tail Regressor path
        if self.spectral_mode == "quad_sphere_shadow":
            assert self.quad_obj_projector is not None and self.quad_cls_projector is not None
            patch32 = _extract_context_patch_32(canonical_frame_u8, box, context_scale=1.45)
            img16 = compute_image16_descriptor(patch32)
            fm = compute_fourier_mellin_descriptor(patch32)
            ws = compute_wavelet_scattering_descriptor(patch32)
            hog = compute_hog_descriptor(patch32)

            z_obj = self.quad_obj_projector.transform_quad(img16, fm, ws, hog).tolist()
            res_obj = self.os.execute(self.SPECTRAL_OBJ_INSTR, minus=z_obj, temperature=self.t_obj, mode="exact")
            p_pair = np.clip(np.asarray(res_obj["plus"], dtype=np.float64)[:2], 0.0, 1.0)
            ps = float(p_pair.sum())
            if ps > 1e-12:
                p_pair /= ps
            p_obj = float(p_pair[1])

            if min_p_for_cls > 0.0 and p_obj < min_p_for_cls:
                uni = np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES), dtype=np.float64)
                return {
                    "p_object": p_obj,
                    "class_probs": uni,
                    "label": CLASS_NAMES[0],
                    "refined_box": (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    "energy": float(res_obj["energy"]),
                    "ood_ratio": 1.0,
                    "class_entropy": 1.0,
                }

            # Dedicated Shadow-Tail Box Refiner (24 border/luma/CoM cues on L2 unit sphere!)
            if refine_box and p_obj >= 0.25 and self.SPECTRAL_SHADOW_INSTR in self.os.instructions:
                sh_cues = compute_border_shadow_cues(canonical_frame_u8, box)
                z_sh = self.quad_obj_projector.transform_shadow(sh_cues).tolist()
                res_sh = self.os.execute(self.SPECTRAL_SHADOW_INSTR, minus=z_sh, temperature=self.t_shadow, mode="exact")
                delta = np.asarray(res_sh["plus"], dtype=np.float64)
                rbox = apply_box_refinement(box, delta, img_w=W, img_h=H, strength=0.85)
            else:
                rbox = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))

            z_cls = self.quad_cls_projector.transform_quad(img16, fm, ws, hog).tolist()
            res_cls = self.os.execute(self.SPECTRAL_CLS_INSTR, minus=z_cls, temperature=self.t_cls, mode="exact")
            cls_raw = np.clip(np.asarray(res_cls["plus"], dtype=np.float64), 0.0, 1.0)
            cs = float(cls_raw.sum())
            cls_probs = cls_raw / cs if cs > 1e-12 else np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))
            best_c = int(np.argmax(cls_probs))
            res_pos = self.os.execute(self.SPECTRAL_POS_INSTR, minus=z_obj, temperature=self.t_obj, mode="exact")
            pos_e = float(res_pos["energy"])
            ref_p95 = max(float(self.metadata.get("pos_energy_p95", 0.55)), 1e-3)
            return {
                "p_object": p_obj,
                "class_probs": cls_probs,
                "label": CLASS_NAMES[best_c],
                "refined_box": rbox,
                "energy": pos_e,
                "ood_ratio": pos_e / ref_p95,
                "class_entropy": _norm_entropy(cls_probs),
            }

        assert self.projector is not None and self.cls_projector is not None
        raw_s = self.encode_raw_spectral(
            canonical_frame_u8, box, motion_features=motion_features, physical_cues=physical_cues
        )
        z_obj = self.projector.transform(raw_s).tolist()

        res_obj = self.os.execute(self.SPECTRAL_OBJ_INSTR, minus=z_obj, temperature=self.t_obj, mode="exact")
        plus_obj = np.asarray(res_obj["plus"], dtype=np.float64)
        p_pair = np.clip(plus_obj[:2], 0.0, 1.0)
        ps = float(p_pair.sum())
        if ps > 1e-12:
            p_pair /= ps
        p_obj = float(p_pair[1])

        # Fast background short-circuit during dense video scanning
        if min_p_for_cls > 0.0 and p_obj < min_p_for_cls:
            uni = np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES), dtype=np.float64)
            return {
                "p_object": p_obj,
                "class_probs": uni,
                "label": CLASS_NAMES[0],
                "refined_box": (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                "energy": float(res_obj["energy"]),
                "ood_ratio": 1.0,
                "class_entropy": 1.0,
            }

        if refine_box and p_obj >= 0.25:
            delta = plus_obj[2:6] / max(p_obj, 0.25)
            rbox = apply_box_refinement(box, delta, img_w=W, img_h=H, strength=0.80)
        else:
            rbox = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))

        z_cls = self.cls_projector.transform(raw_s).tolist()
        res_cls = self.os.execute(self.SPECTRAL_CLS_INSTR, minus=z_cls, temperature=self.t_cls, mode="exact")
        cls_raw = np.clip(np.asarray(res_cls["plus"], dtype=np.float64), 0.0, 1.0)
        cs = float(cls_raw.sum())
        cls_probs = cls_raw / cs if cs > 1e-12 else np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))
        best_c = int(np.argmax(cls_probs))
        label = CLASS_NAMES[best_c]

        res_pos = self.os.execute(self.SPECTRAL_POS_INSTR, minus=z_obj, temperature=self.t_obj, mode="exact")
        pos_e = float(res_pos["energy"])
        ref_p95 = max(float(self.metadata.get("pos_energy_p95", 0.55)), 1e-3)

        return {
            "p_object": p_obj,
            "class_probs": cls_probs,
            "label": label,
            "refined_box": rbox,
            "energy": pos_e,
            "ood_ratio": pos_e / ref_p95,
            "class_entropy": _norm_entropy(cls_probs),
        }

    def save(self, path: str | Path) -> Path:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if self.spectral_mode == "quad_sphere_shadow":
            assert self.quad_obj_projector is not None and self.quad_cls_projector is not None
            payload = {
                "format": "spectral_syn2pre_v3",
                "spectral_mode": self.spectral_mode,
                "temperature": self.temperature,
                "t_obj": self.t_obj,
                "t_cls": self.t_cls,
                "t_shadow": self.t_shadow,
                "ref_diag": self.ref_diag,
                "metadata": self.metadata,
                "quad_obj_projector": self.quad_obj_projector.dump(),
                "quad_cls_projector": self.quad_cls_projector.dump(),
                "kinematic_scaler": None if self.base.kinematic_scaler is None else self.base.kinematic_scaler.dump(),
                "instructions": {k: v.dump() for k, v in self.os.instructions.items()},
                "audit": audit_snapshot(self.os),
            }
            out_p.write_text(json.dumps(payload), encoding="utf-8")
            return out_p

        assert self.projector is not None and self.cls_projector is not None
        payload = {
            "format": "spectral_syn2pre_v2",
            "spectral_mode": self.spectral_mode,
            "temperature": self.temperature,
            "t_obj": self.t_obj,
            "t_cls": self.t_cls,
            "ref_diag": self.ref_diag,
            "metadata": self.metadata,
            "projector": self.projector.dump(),
            "cls_projector": self.cls_projector.dump(),
            "kinematic_scaler": None if self.base.kinematic_scaler is None else self.base.kinematic_scaler.dump(),
            "instructions": {k: v.dump() for k, v in self.os.instructions.items()},
            "audit": audit_snapshot(self.os),
        }
        out_p.write_text(json.dumps(payload), encoding="utf-8")
        return out_p

    @classmethod
    def load(cls, path: str | Path) -> "SpectralSyn2PreModel":
        from .visual_features import FeatureStandardizer

        d = json.loads(Path(path).read_text(encoding="utf-8"))
        m = cls(
            spectral_mode=d["spectral_mode"],
            temperature=float(d.get("temperature", 0.08)),
            ref_diag=float(d.get("ref_diag", 2360.0)),
        )
        m.metadata = dict(d.get("metadata", {}))
        if d.get("spectral_mode") == "quad_sphere_shadow":
            m.quad_obj_projector = QuadSphereProjector.load(d["quad_obj_projector"])
            m.quad_cls_projector = QuadSphereProjector.load(d["quad_cls_projector"])
            m.t_shadow = float(d.get("t_shadow", m.metadata.get("t_shadow", 0.05)))
        else:
            m.projector = SpectralProjector.load(d["projector"])
            m.cls_projector = SpectralProjector.load(d.get("cls_projector", d["projector"]))
        m.t_obj = float(d.get("t_obj", m.metadata.get("t_obj", 0.04)))
        m.t_cls = float(d.get("t_cls", m.metadata.get("t_cls", 0.04)))
        if d.get("kinematic_scaler") is not None:
            m.base.kinematic_scaler = FeatureStandardizer.load(d["kinematic_scaler"])
        m.os.instructions.clear()
        for _, idict in d.get("instructions", {}).items():
            m.os.install(Instruction.load(idict))
        return m


# ---------------------------------------------------------------------------
# Parallel Extraction & Education of All 3 Spectral Models on Real SDD
# ---------------------------------------------------------------------------

def _extract_spectral_video_worker(task: dict) -> dict:
    """Worker extracting raw Fourier–Mellin + Wavelet Scattering + aux descriptors for one video."""
    vpath = Path(task["video_path"])
    apath = Path(task["annotations_path"])
    frames_per_vid = int(task["frames_per_video"])
    ref_diag = float(task["ref_diag"])
    seed = int(task["seed"])
    rng = np.random.default_rng(seed)

    rows = read_annotations(apath, keep_lost=False)
    by_f = group_by_frame(rows, include_lost=False)
    with VideoReader(vpath) as reader:
        W, H = reader.meta.width, reader.meta.height
        fps = float(reader.meta.fps or 30.0)
        total_v = int(reader.meta.frame_count)
        lag = default_sharp_lag(fps)
        avail = sorted(f for f in by_f if 0 <= f < total_v)
        if not avail:
            return {"fm": [], "ws": [], "aux": [], "cls": [], "reg": []}
        pick_idx = np.linspace(0, len(avail) - 1, min(frames_per_vid, len(avail)), dtype=int)
        picked = [avail[i] for i in sorted(set(pick_idx.tolist()))]

        sharp_eng = SharpChangeProposalEngine(
            work_max_dim=720, max_proposals=45, suppress_shadows=True, trim_shadow_tails=True, compute_flow=True
        )
        # Fit flicker mask on up to 8 triplets
        triplets = []
        for ff in picked[:: max(1, len(picked) // 8)][:8]:
            fp_i = max(0, ff - lag) if ff >= lag else min(total_v - 1, ff + lag)
            fn_i = min(total_v - 1, ff + lag) if ff + lag < total_v else max(0, ff - 2 * lag)
            fm_f, fc_f, fp_f = reader.read_frame(fp_i), reader.read_frame(ff), reader.read_frame(fn_i)
            if fm_f is not None and fc_f is not None and fp_f is not None:
                triplets.append((fm_f, fc_f, fp_f))
        if len(triplets) >= 4:
            sharp_eng.fit_flicker_mask(triplets)

        fm_list, ws_list, hog_list, img_list, sh_list, aux_list, cls_list, reg_list = [], [], [], [], [], [], [], []
        scale_pool = [(24, 24), (34, 46), (48, 64), (76, 48), (120, 58)]
        ref_sc = float(np.hypot(W, H)) / 1000.0

        def _add_box(can_u8: np.ndarray, box: Sequence[float], mfeat, cues, cidx: int, reg_vec: np.ndarray) -> None:
            p32 = _extract_context_patch_32(can_u8, box, context_scale=1.45)
            fm_list.append(compute_fourier_mellin_descriptor(p32))
            ws_list.append(compute_wavelet_scattering_descriptor(p32))
            hog_list.append(compute_hog_descriptor(p32))
            img_list.append(compute_image16_descriptor(p32))
            sh_list.append(compute_border_shadow_cues(can_u8, box))
            aux_list.append(_box_geom_and_cues(box, ref_diag, mfeat, cues))
            cls_list.append(cidx)
            reg_list.append(reg_vec)

        for fidx in picked:
            fp_i = max(0, fidx - lag) if fidx >= lag else min(total_v - 1, fidx + lag)
            fn_i = min(total_v - 1, fidx + lag) if fidx + lag < total_v else max(0, fidx - 2 * lag)
            fm_f, fc_f, fp_f = reader.read_frame(fp_i), reader.read_frame(fidx), reader.read_frame(fn_i)
            if fm_f is None or fc_f is None or fp_f is None:
                continue

            can_c = preprocess_frame(fc_f, method="canonical_struct")
            props, sres = sharp_eng.propose(fm_f, fc_f, fp_f)
            gts = [r for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
            if len(gts) > 18:
                sel_g = rng.choice(len(gts), size=18, replace=False)
                gts = [gts[i] for i in sel_g]
            gt_b = [r.box for r in gts]

            # 1) Matched real sharp proposals -> teaches box refinement + proposal distribution
            for mp in props:
                best_gi, best_sc = -1, 0.0
                mcx, mcy = 0.5 * (mp.box[0] + mp.box[2]), 0.5 * (mp.box[1] + mp.box[3])
                for gi, r in enumerate(gts):
                    ov = bbox_iou(mp.box, r.box)
                    cin = (r.xmin <= mcx <= r.xmax) and (r.ymin <= mcy <= r.ymax)
                    sc = ov + (0.15 if cin else 0.0)
                    if (ov >= 0.22 or cin) and sc > best_sc:
                        best_sc, best_gi = sc, gi
                if best_gi >= 0:
                    r = gts[best_gi]
                    wb = scale_box_to_work(mp.box, sres.scale, sres.tensor_u8.shape[:2])
                    cues = compute_box_physical_cues(sres, wb)
                    _add_box(can_c, mp.box, mp.motion_features, cues, DETECTOR_CLASS_TO_IDX[r.label], compute_box_regression_target(mp.box, r.box))

            # 2) Exact GT boxes
            for r in gts:
                wb = scale_box_to_work(r.box, sres.scale, sres.tensor_u8.shape[:2])
                patch_fg = sres.fg_norm[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])]
                me = float(patch_fg.mean()) if patch_fg.size else 0.35
                ff = float((patch_fg >= 0.25).mean()) if patch_fg.size else 0.35
                cues = compute_box_physical_cues(sres, wb)
                _add_box(can_c, r.box, (me, ff, 0.0), cues, DETECTOR_CLASS_TO_IDX[r.label], np.zeros(4, dtype=np.float64))

            # 3) Hard motion negatives (swaying foliage, shadows, roofs!)
            hard_n = 0
            for mp in props:
                if hard_n >= 8:
                    break
                if any(bbox_iou(mp.box, gb) > 0.12 for gb in gt_b):
                    continue
                wb = scale_box_to_work(mp.box, sres.scale, sres.tensor_u8.shape[:2])
                cues = compute_box_physical_cues(sres, wb)
                _add_box(can_c, mp.box, mp.motion_features, cues, 0, np.zeros(4, dtype=np.float64))
                hard_n += 1

            # 4) Random background negatives
            rand_n = 0
            att = 0
            while rand_n < 5 and att < 35:
                att += 1
                bw0, bh0 = scale_pool[int(rng.integers(0, len(scale_pool)))]
                bw, bh = max(12, int(round(bw0 * ref_sc))), max(12, int(round(bh0 * ref_sc)))
                if bw >= W - 4 or bh >= H - 4:
                    continue
                x1, y1 = float(rng.integers(0, W - bw)), float(rng.integers(0, H - bh))
                rb = (x1, y1, x1 + bw, y1 + bh)
                if any(bbox_iou(rb, gb) > 0.10 for gb in gt_b):
                    continue
                wb = scale_box_to_work(rb, sres.scale, sres.tensor_u8.shape[:2])
                patch_fg = sres.fg_norm[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])]
                me = float(patch_fg.mean()) if patch_fg.size else 0.0
                ff = float((patch_fg >= 0.25).mean()) if patch_fg.size else 0.0
                cues = compute_box_physical_cues(sres, wb)
                _add_box(can_c, rb, (me, ff, 0.0), cues, 0, np.zeros(4, dtype=np.float64))
                rand_n += 1

    return {
        "fm": np.asarray(fm_list, dtype=np.float32) if fm_list else np.zeros((0, 93), dtype=np.float32),
        "ws": np.asarray(ws_list, dtype=np.float32) if ws_list else np.zeros((0, 81), dtype=np.float32),
        "hog": np.asarray(hog_list, dtype=np.float32) if hog_list else np.zeros((0, 128), dtype=np.float32),
        "img16": np.asarray(img_list, dtype=np.float32) if img_list else np.zeros((0, 768), dtype=np.float32),
        "shadow": np.asarray(sh_list, dtype=np.float32) if sh_list else np.zeros((0, 24), dtype=np.float32),
        "aux": np.asarray(aux_list, dtype=np.float32) if aux_list else np.zeros((0, 8), dtype=np.float32),
        "cls": np.asarray(cls_list, dtype=np.int16) if cls_list else np.zeros((0,), dtype=np.int16),
        "reg": np.asarray(reg_list, dtype=np.float32) if reg_list else np.zeros((0, 4), dtype=np.float32),
    }


def educate_spectral_suite_parallel(
    entries: Sequence[SDDVideoEntry],
    *,
    frames_per_video: int = 18,
    n_workers: int = 8,
    max_witnesses: int = 720,
    cache_npz: str | Path | None = None,
    seed: int = 42,
) -> tuple[dict[str, SpectralSyn2PreModel], dict]:
    """Extract spectral features once in parallel and educate all 3 spectral Syn²Pre models."""
    t0 = time.perf_counter()
    valid = [e for e in entries if e.annotations_path is not None and e.annotations_path.is_file()]
    diags, fps_l, all_gt = [], [], []
    for e in valid:
        all_gt.extend(read_annotations(e.annotations_path, keep_lost=False))
        with VideoReader(e.video_path) as r:
            diags.append(float(np.hypot(r.meta.width, r.meta.height)))
            fps_l.append(float(r.meta.fps or 30.0))
    ref_diag = float(np.median(diags)) if diags else 2360.0
    med_fps = float(np.median(fps_l)) if fps_l else 30.0

    cpath = Path(cache_npz) if cache_npz else None
    HOG = IMG = SH = None
    if cpath is not None and cpath.is_file():
        npz = np.load(cpath, allow_pickle=False)
        FM = npz["fm"].astype(np.float64)
        WS = npz["ws"].astype(np.float64)
        AUX = npz["aux"].astype(np.float64)
        Y_C = npz["cls"].astype(int)
        Y_R = npz["reg"].astype(np.float64)
        if "hog" in npz.files:
            HOG = npz["hog"].astype(np.float64)
            IMG = npz["img16"].astype(np.float64)
            SH = npz["shadow"].astype(np.float64)
        ext_sec = time.perf_counter() - t0
        print(f"[Spectral Edu] Loaded cached {len(Y_C):,} spectral samples from {cpath.name} in {ext_sec:.2f}s", flush=True)
    else:
        tasks = [
            {
                "video_path": str(e.video_path),
                "annotations_path": str(e.annotations_path),
                "frames_per_video": frames_per_video,
                "ref_diag": ref_diag,
                "seed": seed + i * 31,
            }
            for i, e in enumerate(valid)
        ]
        nw = max(1, min(int(n_workers), os.cpu_count() or 1, len(tasks)))
        if nw > 1:
            with ProcessPoolExecutor(max_workers=nw) as pool:
                res_list = list(pool.map(_extract_spectral_video_worker, tasks))
        else:
            res_list = [_extract_spectral_video_worker(t) for t in tasks]

        FM = np.vstack([r["fm"] for r in res_list if len(r["cls"]) > 0]).astype(np.float64)
        WS = np.vstack([r["ws"] for r in res_list if len(r["cls"]) > 0]).astype(np.float64)
        HOG = np.vstack([r["hog"] for r in res_list if len(r["cls"]) > 0]).astype(np.float64)
        IMG = np.vstack([r["img16"] for r in res_list if len(r["cls"]) > 0]).astype(np.float64)
        SH = np.vstack([r["shadow"] for r in res_list if len(r["cls"]) > 0]).astype(np.float64)
        AUX = np.vstack([r["aux"] for r in res_list if len(r["cls"]) > 0]).astype(np.float64)
        Y_C = np.concatenate([r["cls"] for r in res_list if len(r["cls"]) > 0]).astype(int)
        Y_R = np.vstack([r["reg"] for r in res_list if len(r["cls"]) > 0]).astype(np.float64)

        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cpath,
                fm=FM.astype(np.float32),
                ws=WS.astype(np.float32),
                hog=HOG.astype(np.float32),
                img16=IMG.astype(np.float32),
                shadow=SH.astype(np.float32),
                aux=AUX.astype(np.float32),
                cls=Y_C.astype(np.int16),
                reg=Y_R.astype(np.float32),
            )
        ext_sec = time.perf_counter() - t0
        print(f"[Spectral Edu] Extracted {len(Y_C):,} samples across {len(valid)} videos in {ext_sec:.1f}s (workers={nw})", flush=True)

    models: dict[str, SpectralSyn2PreModel] = {}
    summaries: dict[str, dict] = {}
    specs = [
        ("fourier_mellin", np.hstack([FM, AUX]), 0.08, 1.22),
        ("wavelet_scattering", np.hstack([WS, AUX]), 0.08, 1.22),
        ("harmonic_fisher", np.hstack([FM, WS, AUX]), 0.08, 1.22),
    ]
    for smode, X_in, temp, bg_m in specs:
        m = SpectralSyn2PreModel(spectral_mode=smode, temperature=temp, ref_diag=ref_diag)
        s = m.educate(
            X_in, Y_C, Y_R, all_gt, fps=med_fps, max_witnesses=max_witnesses, bg_prior_mult=bg_m, seed=seed
        )
        models[smode] = m
        summaries[smode] = s
        print(
            f"  -> Educated `{smode}`: W={s['witnesses']} (dim_obj={s['projected_dim']}, dim_cls={s['cls_projected_dim']})",
            flush=True,
        )

    if HOG is not None and IMG is not None and SH is not None:
        mq = SpectralSyn2PreModel(spectral_mode="quad_sphere_shadow", temperature=0.08, ref_diag=ref_diag)
        sq = mq.educate_quad_sphere_shadow(
            img16_raw=IMG, fm_raw=FM, ws_raw=WS, hog_raw=HOG, shadow_cues_raw=SH,
            y_cls=Y_C, box_targets=Y_R, kinematic_rows=all_gt,
            fps=med_fps, max_witnesses=max_witnesses, bg_prior_mult=1.22, seed=seed,
        )
        models["quad_sphere_shadow"] = mq
        summaries["quad_sphere_shadow"] = sq
        print(
            f"  -> Educated `quad_sphere_shadow`: W={sq['witnesses']} (dim_obj={sq['projected_dim']}, dim_cls={sq['cls_projected_dim']}, shadow_W={sq['shadow_witnesses']})",
            flush=True,
        )

    return models, {
        "videos_used": [e.key for e in valid],
        "n_samples": int(len(Y_C)),
        "extract_sec": round(ext_sec, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
        "models": summaries,
    }


# ---------------------------------------------------------------------------
# End-to-End Video Annotation Using SpectralSyn2PreModel (Whole-Frame & Chunked!)
# ---------------------------------------------------------------------------

@dataclass
class SpectralAnnotateConfig:
    """Configuration for generating SDD annotations.txt with a SpectralSyn2PreModel."""

    proposal_mode: str = "sharp_whole"     # "sharp_whole" | "chunk_sharp"
    chunk_size: int = 128                  # used when proposal_mode == "chunk_sharp"
    overlap_frac: float = 0.25
    frame_stride: int = 5
    start_frame: int = 0
    max_frames: int | None = 35
    sharp_lag: int | None = None
    test_color_perturbation: str = "none"
    obj_thresh: float = 0.48
    ood_max_ratio: float = 2.10
    nms_iou: float = 0.38
    min_hits: int = 4
    max_occlusion_steps: int = 2
    match_max_dist_px: float = 48.0
    strict_confirm: bool = True
    max_occ_frac: float = 0.25
    abruptness_alpha: float = 0.25
    render_video: bool = False
    draw_gt_overlay: bool = True


def _neighbor_indices(fidx: int, lag: int, total_frames: int) -> tuple[int, int]:
    last = max(0, total_frames - 1) if total_frames > 0 else fidx + 2 * lag
    if fidx >= lag and fidx + lag <= last:
        return fidx - lag, fidx + lag
    if fidx < lag:
        return min(last, fidx + lag), min(last, fidx + 2 * lag)
    return max(0, fidx - 2 * lag), max(0, fidx - lag)


def annotate_video_spectral(
    model: SpectralSyn2PreModel,
    video_source: str | Path,
    output_dir: str | Path,
    *,
    config: SpectralAnnotateConfig | None = None,
    gt_annotations_path: str | Path | None = None,
    video_output_name: str = "annotated_spectral.mp4",
) -> dict:
    """Compute SDD ``annotations.txt`` + spherical Syn²Pre ``uncertainty_syn2pre.json``."""
    cfg = config or SpectralAnnotateConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_out = out_dir / "annotations.txt"
    ticks_before = int(model.os.core.ticks)
    t0 = time.perf_counter()

    gt_by_f = {}
    if gt_annotations_path and Path(gt_annotations_path).is_file():
        gt_by_f = group_by_frame(read_annotations(gt_annotations_path, keep_lost=False))

    with VideoReader(video_source) as reader:
        W, H, fps = reader.meta.width, reader.meta.height, float(reader.meta.fps or 30.0)
        total_v = int(reader.meta.frame_count)
        lag = cfg.sharp_lag if cfg.sharp_lag is not None else default_sharp_lag(fps)

        if cfg.max_frames is not None:
            target_frames = [
                cfg.start_frame + k * cfg.frame_stride
                for k in range(cfg.max_frames)
                if total_v <= 0 or (cfg.start_frame + k * cfg.frame_stride) < total_v
            ]
        else:
            end_f = max(cfg.start_frame, total_v - 1) if total_v > 0 else cfg.start_frame + 300
            target_frames = list(range(cfg.start_frame, end_f + 1, cfg.frame_stride))

        sharp_eng = SharpChangeProposalEngine(
            work_max_dim=800,
            align=True,
            min_threshold=13.0,
            p99_mult=1.65,
            suppress_shadows=False,
            trim_shadow_tails=True,
            compute_flow=True,
            max_flicker_duty=0.45,
            max_proposals=38,
        )
        chunks = (
            build_chunk_grid(H, W, cfg.chunk_size, overlap_frac=cfg.overlap_frac)
            if cfg.proposal_mode == "chunk_sharp"
            else []
        )

        # Fit persistent flicker mask for sharp_whole
        if cfg.proposal_mode == "sharp_whole" and len(target_frames) >= 6:
            fl_idx = [target_frames[i] for i in np.linspace(0, len(target_frames) - 1, min(14, len(target_frames)), dtype=int)]
            triplets = []
            for ff in fl_idx:
                fp_i, fn_i = _neighbor_indices(ff, lag, total_v)
                fm_f, fc_f, fp_f = reader.read_frame(fp_i), reader.read_frame(ff), reader.read_frame(fn_i)
                if fm_f is not None and fc_f is not None and fp_f is not None:
                    if cfg.test_color_perturbation != "none":
                        fm_f = apply_color_perturbation(fm_f, cfg.test_color_perturbation)
                        fc_f = apply_color_perturbation(fc_f, cfg.test_color_perturbation)
                        fp_f = apply_color_perturbation(fp_f, cfg.test_color_perturbation)
                    triplets.append((fm_f, fc_f, fp_f))
            if len(triplets) >= 4:
                sharp_eng.fit_flicker_mask(triplets)

        tracker = Syn2PreTracker(
            model.base,
            img_w=W,
            img_h=H,
            fps=fps,
            frame_stride=cfg.frame_stride,
            max_occlusion_steps=cfg.max_occlusion_steps,
            min_hits=cfg.min_hits,
            match_max_dist_px=cfg.match_max_dist_px,
        )

        # Sequential ring buffer over needed frames
        needed_pairs = {f: _neighbor_indices(f, lag, total_v) for f in target_frames}
        min_r = min(min(f, p[0], p[1]) for f, p in needed_pairs.items()) if target_frames else 0
        max_r = max(max(f, p[0], p[1]) for f, p in needed_pairs.items()) if target_frames else 0
        needed_set: set[int] = set()
        last_use: dict[int, int] = {}
        for f, (fp_i, fn_i) in needed_pairs.items():
            for req in (f, fp_i, fn_i):
                needed_set.add(req)
                if req not in last_use or f > last_use[req]:
                    last_use[req] = f

        buf: dict[int, np.ndarray] = {}
        next_ptr = 0
        processed_frames: list[int] = []
        total_props = 0
        total_dets = 0
        # Store per-frame detection spectral uncertainty snapshots to attach to tracks at the end!
        frame_det_unc: dict[int, list[tuple[tuple[float, float, float, float], float, float, float]]] = {}

        for f_cur, fr_raw in reader.iter_frames(start_frame=min_r, max_frames=(max_r - min_r + 1), step=1):
            if f_cur in needed_set:
                buf[f_cur] = (
                    apply_color_perturbation(fr_raw, cfg.test_color_perturbation)
                    if cfg.test_color_perturbation != "none"
                    else fr_raw
                )
            while next_ptr < len(target_frames):
                tf = target_frames[next_ptr]
                fp_i, fn_i = needed_pairs[tf]
                if tf not in buf or fp_i not in buf or fn_i not in buf:
                    break

                fm_f, fc_f, fp_f = buf[fp_i], buf[tf], buf[fn_i]
                can_c = preprocess_frame(fc_f, method="canonical_struct")
                cand_list: list[tuple[tuple[float, float, float, float], tuple | None, tuple]] = []

                if cfg.proposal_mode == "sharp_whole":
                    props, sres = sharp_eng.propose(fm_f, fc_f, fp_f)
                    for mp in props:
                        wb = scale_box_to_work(mp.box, sres.scale, sres.tensor_u8.shape[:2])
                        cues = compute_box_physical_cues(sres, wb)
                        cand_list.append((mp.box, mp.motion_features, cues))
                else:
                    # Native-resolution chunk_sharp proposals with cross-chunk border stitching + overlap dedup
                    can_p = preprocess_frame(fm_f, method="canonical_struct")
                    can_n = preprocess_frame(fp_f, method="canonical_struct")
                    _, sharp_map, _ = compute_native_sharp_maps(can_p, can_c, can_n, align=True)
                    scored_ch = []
                    for ch in chunks:
                        pk = float(sharp_map[ch.y0 : ch.y1, ch.x0 : ch.x1].max())
                        if pk >= 14.0:
                            scored_ch.append((pk, ch))
                    scored_ch.sort(key=lambda t: t[0], reverse=True)

                    raw_ch_cands: list[dict] = []
                    for _, ch in scored_ch[:220]:
                        sh_halo = sharp_map[ch.hy0 : ch.hy1, ch.hx0 : ch.hx1]
                        lx0, ly0 = ch.x0 - ch.hx0, ch.y0 - ch.hy0
                        cw, ch_h = ch.x1 - ch.x0, ch.y1 - ch.y0
                        cands_ch = _extract_sharp_candidates_in_chunk(
                            sh_halo,
                            lx0=lx0,
                            ly0=ly0,
                            cw=cw,
                            ch=ch_h,
                            min_thresh=14.0,
                            local_mad_mult=5.4,
                            max_cands=3,
                        )
                        for hbox, mf, sal in cands_ch:
                            gbox = (
                                float(ch.hx0 + hbox[0]),
                                float(ch.hy0 + hbox[1]),
                                float(ch.hx0 + hbox[2]),
                                float(ch.hx0 * 0 + ch.hy0 + hbox[3]),
                            )
                            raw_ch_cands.append(
                                {
                                    "box": gbox,
                                    "mf": mf,
                                    "sal": float(sal),
                                    "cid": ch.chunk_id,
                                    "tl": (hbox[0] - lx0) <= 3,
                                    "tt": (hbox[1] - ly0) <= 3,
                                    "tr": (lx0 + cw - hbox[2]) <= 3,
                                    "tb": (ly0 + ch_h - hbox[3]) <= 3,
                                }
                            )

                    # Graph-merge split border fragments & overlapping duplicate chunk proposals before spectral FFT
                    n_rc = len(raw_ch_cands)
                    used_rc = [False] * n_rc
                    order_rc = sorted(range(n_rc), key=lambda i: raw_ch_cands[i]["sal"], reverse=True)
                    for idx_a in order_rc:
                        if used_rc[idx_a]:
                            continue
                        used_rc[idx_a] = True
                        grp = [raw_ch_cands[idx_a]]
                        queue = [raw_ch_cands[idx_a]]
                        while queue:
                            ca = queue.pop()
                            ax1, ay1, ax2, ay2 = ca["box"]
                            aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
                            for idx_b in order_rc:
                                if used_rc[idx_b]:
                                    continue
                                cb = raw_ch_cands[idx_b]
                                if ca["cid"] == cb["cid"]:
                                    continue
                                bx1, by1, bx2, by2 = cb["box"]
                                if bbox_iou(ca["box"], cb["box"]) >= 0.52:
                                    used_rc[idx_b] = True
                                    grp.append(cb)
                                    queue.append(cb)
                                    continue
                                bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
                                ov_x = max(0.0, min(ax2, bx2) - max(ax1, bx1)) / max(1.0, min(aw, bw))
                                ov_y = max(0.0, min(ay2, by2) - max(ay1, by1)) / max(1.0, min(ah, bh))
                                abut = (
                                    (ca["tr"] and cb["tl"] and abs(bx1 - ax2) <= 6.0 and ov_y >= 0.32)
                                    or (cb["tr"] and ca["tl"] and abs(ax1 - bx2) <= 6.0 and ov_y >= 0.32)
                                    or (ca["tb"] and cb["tt"] and abs(by1 - ay2) <= 6.0 and ov_x >= 0.32)
                                    or (cb["tb"] and ca["tt"] and abs(ay1 - by2) <= 6.0 and ov_x >= 0.32)
                                )
                                if abut:
                                    nx1, ny1 = min(ax1, bx1), min(ay1, by1)
                                    nx2, ny2 = max(ax2, bx2), max(ay2, by2)
                                    if (nx2 - nx1) <= 280.0 and (ny2 - ny1) <= 280.0:
                                        used_rc[idx_b] = True
                                        grp.append(cb)
                                        queue.append(cb)

                        if len(grp) == 1:
                            g0 = grp[0]
                            s0 = g0["sal"]
                            cand_list.append((g0["box"], g0["mf"], (0.72, float(np.log1p(s0 * 8.0)), min(1.0, s0), 1.0)))
                        else:
                            # If any border-abutment occurred, take full bounding union; else salience-weighted average
                            any_border = any(g["tl"] or g["tt"] or g["tr"] or g["tb"] for g in grp)
                            if any_border:
                                ux1 = min(g["box"][0] for g in grp)
                                uy1 = min(g["box"][1] for g in grp)
                                ux2 = max(g["box"][2] for g in grp)
                                uy2 = max(g["box"][3] for g in grp)
                                mbox = (ux1, uy1, ux2, uy2)
                            else:
                                ws = np.array([max(g["sal"], 1e-3) for g in grp], dtype=np.float64)
                                ws /= ws.sum()
                                bxs = np.array([g["box"] for g in grp], dtype=np.float64)
                                mb = (bxs * ws[:, None]).sum(axis=0)
                                mbox = (float(mb[0]), float(mb[1]), float(mb[2]), float(mb[3]))
                            best_g = max(grp, key=lambda g: g["sal"])
                            s_m = best_g["sal"]
                            cand_list.append((mbox, best_g["mf"], (0.74, float(np.log1p(s_m * 8.0)), min(1.0, s_m), 1.0)))

                total_props += len(cand_list)
                raw_dets: list[Detection] = []
                raw_unc_meta: list[tuple[tuple[float, float, float, float], float, float, float]] = []

                for cbox, mf, cues in cand_list:
                    sc = model.score_box(
                        can_c,
                        cbox,
                        motion_features=mf,
                        physical_cues=cues,
                        refine_box=True,
                        min_p_for_cls=cfg.obj_thresh,
                    )
                    if sc["p_object"] < cfg.obj_thresh or sc["ood_ratio"] > cfg.ood_max_ratio:
                        continue
                    raw_dets.append(
                        Detection(
                            box=sc["refined_box"],
                            p_object=sc["p_object"],
                            class_probs=sc["class_probs"],
                            label=sc["label"],
                            source="sharp_diff",
                            chroma_contrast=float(cues[2]) if len(cues) >= 3 else 0.5,
                            flow_coherence=float(cues[0]) if len(cues) >= 1 else 0.65,
                        )
                    )
                    raw_unc_meta.append((sc["refined_box"], sc["p_object"], sc["class_entropy"], sc["energy"]))

                if raw_dets:
                    keep_i = model.base.nms_syn2pre(
                        [d.box for d in raw_dets], [d.p_object for d in raw_dets], iou_threshold=cfg.nms_iou
                    )
                    dets = [raw_dets[i] for i in keep_i]
                    frame_det_unc[tf] = [raw_unc_meta[i] for i in keep_i]
                else:
                    dets = []

                tracker.update(tf, dets, frame_rgb=None)
                processed_frames.append(tf)
                total_dets += len(dets)

                for old_k in [k for k in list(buf.keys()) if last_use.get(k, -1) <= tf]:
                    buf.pop(old_k, None)
                next_ptr += 1

        pred_rows = tracker.finalize(
            interpolate_skipped_frames=True,
            drop_motion_only_flicker=True,
            strict_confirm=cfg.strict_confirm,
            max_occ_frac=cfg.max_occ_frac,
            dedup_shadow_clones=(cfg.proposal_mode == "sharp_whole"),
        )
        if cfg.abruptness_alpha > 0.0 and pred_rows:
            ab_s = compute_abruptness_scores(pred_rows)
            pred_rows, _ = filter_annotations_by_alpha(pred_rows, ab_s, cfg.abruptness_alpha, mode="track")

        write_annotations(ann_out, pred_rows)
        inf_sec = time.perf_counter() - t0

        # Save exact spherical Syn²Pre uncertainty cache for instant Web Viewer loading!
        _save_spectral_track_uncertainties(ann_out.parent / "uncertainty_syn2pre.json", pred_rows, frame_det_unc, model)

        # Optional HD video render
        vid_out_actual = None
        if cfg.render_video and processed_frames:
            pred_by_f = group_by_frame(pred_rows, include_lost=False)
            pred_mot = build_track_motion_map(pred_rows)
            trails: dict[int, list[tuple[float, float]]] = {}
            rs, re = processed_frames[0], processed_frames[-1]
            with VideoWriter(out_dir / video_output_name, W, H, fps=fps) as writer:
                for fidx, fr_raw in reader.iter_frames(start_frame=rs, max_frames=(re - rs + 1), step=1):
                    vis_f = (
                        apply_color_perturbation(fr_raw, cfg.test_color_perturbation)
                        if cfg.test_color_perturbation != "none"
                        else fr_raw
                    )
                    f_rows = pred_by_f.get(fidx, [])
                    for r in f_rows:
                        if r.lost == 0:
                            trails.setdefault(r.track_id, []).append((r.cx, r.cy))
                    hud = [
                        f"Syn2Pre Spectral ({model.spectral_mode}) | prop={cfg.proposal_mode}",
                        f"Frame {fidx} | Active: {len(f_rows)} | Ticks: {model.os.core.ticks - ticks_before:,}",
                    ]
                    writer.write(
                        render_annotated_frame(
                            vis_f,
                            f_rows,
                            frame_idx=fidx,
                            trails=trails,
                            track_motion=pred_mot,
                            gt_rows=gt_by_f.get(fidx) if cfg.draw_gt_overlay else None,
                            hud_lines=hud,
                        )
                    )
                vid_out_actual = writer.close()

    n_proc = max(1, len(processed_frames))
    ticks_delta = int(model.os.core.ticks) - ticks_before
    pred_mot = build_track_motion_map(pred_rows)
    return {
        "video_source": str(video_source),
        "spectral_mode": model.spectral_mode,
        "scan_mode": f"spectral_{model.spectral_mode}",
        "proposal_mode": cfg.proposal_mode,
        "chunk_sizes": [cfg.chunk_size] if cfg.proposal_mode == "chunk_sharp" else [],
        "overlap_frac": cfg.overlap_frac,
        "preprocess_method": f"spectral:{model.spectral_mode}",
        "test_color_perturbation": cfg.test_color_perturbation,
        "parallel_backend": "vectorized_fft",
        "n_workers": 1,
        "input_domain": "spectral_sphere",
        "kernel_mode": "compat",
        "annotations_path": str(ann_out),
        "annotated_video_path": None if vid_out_actual is None else str(vid_out_actual),
        "frames_processed": len(processed_frames),
        "frame_range": [processed_frames[0], processed_frames[-1]] if processed_frames else [],
        "total_proposals": total_props,
        "total_final_dets": total_dets,
        "annotation_rows": len(pred_rows),
        "tracks_total": len(pred_mot),
        "tracks_moving": sum(1 for v in pred_mot.values() if v == "moving"),
        "tracks_stationary": sum(1 for v in pred_mot.values() if v == "stationary"),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "inference_elapsed_sec": round(inf_sec, 3),
        "ms_per_processed_frame": round(1000.0 * inf_sec / n_proc, 2),
        "syn2pre_ticks_run": ticks_delta,
        "syn2pre_audit": audit_snapshot(model.os),
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }


def _save_spectral_track_uncertainties(
    out_json: Path,
    rows: Sequence[AnnotationRow],
    frame_det_unc: dict[int, list[tuple[tuple[float, float, float, float], float, float, float]]],
    model: SpectralSyn2PreModel,
) -> None:
    from .sdd_format import group_by_track

    tracks = group_by_track(rows, include_lost=False)
    ab_map = compute_abruptness_scores(rows)
    ref_p95 = max(float(model.metadata.get("pos_energy_p95", 0.55)), 1e-3)
    out_tracks = {}

    for tid, trows in tracks.items():
        n_vis = len(trows)
        occ_f = float(sum(1 for r in trows if r.occluded == 1) / max(n_vis, 1))
        b_val = float(ab_map[tid].abruptness) if tid in ab_map else 0.0
        frag = float(np.exp(-n_vis / 12.0))
        u_temp = float(np.clip(0.45 * b_val + 0.30 * occ_f + 0.25 * frag, 0.0, 1.0))

        matched_p, matched_h, matched_e = [], [], []
        for r in trows:
            cands = frame_det_unc.get(r.frame)
            if not cands:
                continue
            best = max(cands, key=lambda c: bbox_iou(r.box, c[0]))
            if bbox_iou(r.box, best[0]) >= 0.20:
                matched_p.append(best[1])
                matched_h.append(best[2])
                matched_e.append(best[3])

        p_obj = float(np.mean(matched_p)) if matched_p else 0.65
        ent = float(np.mean(matched_h)) if matched_h else 0.45
        en = float(np.mean(matched_e)) if matched_e else ref_p95 * 0.65

        u_epi = float(np.clip(1.0 - np.exp(-max(en, 0.0) / ref_p95), 0.0, 1.0))
        u_ale = float(np.clip(0.60 * (1.0 - p_obj) + 0.40 * ent, 0.0, 1.0))
        u_syn = float(np.clip(0.50 * u_epi + 0.50 * u_ale, 0.0, 1.0))
        u_comb = float(np.clip(0.65 * u_syn + 0.35 * u_temp, 0.0, 1.0))

        tu = TrackUncertainty(
            track_id=tid,
            p_object=p_obj,
            class_entropy=ent,
            ood_energy=en,
            u_epistemic=u_epi,
            u_aleatoric=u_ale,
            u_syn2pre=u_syn,
            u_temporal=u_temp,
            u_combined=u_comb,
            abruptness_b=b_val,
            occ_frac=occ_f,
            n_visible=n_vis,
            has_syn2pre=True,
        )
        out_tracks[str(tid)] = tu.to_dict()

    out_json.write_text(
        json.dumps({"n_rows": len(rows), "has_syn2pre": True, "tracks": out_tracks}, indent=2),
        encoding="utf-8",
    )


__all__ = [
    "SPECTRAL_MODES",
    "SpectralProjector",
    "QuadSphereProjector",
    "SpectralSyn2PreModel",
    "SpectralAnnotateConfig",
    "compute_fourier_mellin_descriptor",
    "compute_wavelet_scattering_descriptor",
    "compute_hog_descriptor",
    "compute_image16_descriptor",
    "compute_border_shadow_cues",
    "compute_object_spectrum_preview",
    "educate_spectral_suite_parallel",
    "annotate_video_spectral",
]
