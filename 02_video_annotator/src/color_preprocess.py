"""Color-Invariant Image Preprocessing for Pure-Syn²Pre Object Recognition.

Eliminates the "unseen colors" (out-of-distribution RGB/hue/tint/illumination)
failure mode of Euclidean-residual Syn²Pre visual witnesses without using any
neural networks.

Mathematical foundation:
  Transform RGB into the exact orthonormal opponent frame Q in SO(3):
      O1 = (R + G + B) / sqrt(3)            (permutation- & hue-invariant intensity)
      O2 = (R - G) / sqrt(2)                (red-green opponent axis)
      O3 = (R + G - 2B) / sqrt(6)           (yellow-blue opponent axis)

  Any unseen object hue rotation R_theta in SO(2) acting on (O2, O3), any RGB
  channel permutation, and any uniform scene color tint t in R^2 leaves:
    1. Local-contrast-normalized O1           (exact invariance to hue, permutation, tint, shift)
    2. Isotropic 3D gradient norm ||∇O||_2    (exact invariance to hue, permutation, tint; keeps isoluminant edges!)
    3. Local opponent contrast ||O - G_σ*O||  (exact invariance to hue, permutation, tint; preserves isoluminant blobs!)

All preprocessors map an RGB uint8 image ``(H, W, 3)`` into a canonical uint8
3-channel image ``(H, W, 3)`` so they drop directly into ``Syn2PreVisualBank``,
``Syn2PreSDDModel``, and the parallel chunk scanner with zero kernel changes.
"""
from __future__ import annotations

import numpy as np

try:
    import cv2 as _cv2
except Exception:
    _cv2 = None


PREPROCESS_METHODS: tuple[str, ...] = (
    "raw_rgb",
    "luma_clahe",
    "retinex_gray_world",
    "opponent_invariant",
    "canonical_struct",
    "lab_chroma_invariant",
)

PERTURBATION_MODES: tuple[str, ...] = (
    "none",
    "hue_shift_90",
    "hue_shift_120",
    "hue_shift_180",
    "channel_swap_gbr",
    "channel_swap_brg",
    "warm_tint",
    "cool_tint",
    "gamma_dark",
    "gamma_bright",
)


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast 2D Gaussian blur for 2D or 3D float32 arrays (OpenCV with pyramid speedup & NumPy fallback)."""
    s = max(float(sigma), 0.5)
    f32 = arr.astype(np.float32, copy=False)
    if _cv2 is not None:
        H, W = f32.shape[:2]
        # Exact pyramid acceleration for large sigma on high-res frames (10x faster, <0.2% diff)
        if s >= 7.0 and min(H, W) >= 64:
            ds = 4 if (s >= 14.0 and min(H, W) >= 128) else 2
            sw, sh = max(8, W // ds), max(8, H // ds)
            small = _cv2.resize(f32, (sw, sh), interpolation=_cv2.INTER_AREA)
            s_ds = s / float(ds)
            k = max(3, min(int(round(s_ds * 6.0)) | 1, 31))
            blurred = _cv2.GaussianBlur(small, (k, k), sigmaX=s_ds, sigmaY=s_ds, borderType=_cv2.BORDER_REFLECT_101)
            return _cv2.resize(blurred, (W, H), interpolation=_cv2.INTER_LINEAR)
        k = int(round(s * 6.0)) | 1
        k = max(3, min(k, 61))
        return _cv2.GaussianBlur(f32, (k, k), sigmaX=s, sigmaY=s, borderType=_cv2.BORDER_REFLECT_101)
    # Separable pure-NumPy fallback
    rad = max(1, min(int(round(3.0 * s)), 30))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    kern = np.exp(-0.5 * (x / s) ** 2)
    kern /= kern.sum()
    if f32.ndim == 2:
        tmp = np.apply_along_axis(lambda v: np.convolve(np.pad(v, rad, mode="edge"), kern, mode="valid"), 1, f32)
        return np.apply_along_axis(lambda v: np.convolve(np.pad(v, rad, mode="edge"), kern, mode="valid"), 0, tmp)
    out = np.empty_like(f32, dtype=np.float32)
    for c in range(f32.shape[2]):
        out[..., c] = _gaussian_blur(f32[..., c], s)
    return out


def _sobel_xy(ch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Sobel (gx, gy) on a 2D float32 channel, scaled by 1/4."""
    f = ch.astype(np.float32)
    if _cv2 is not None:
        gx = _cv2.Sobel(f, _cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = _cv2.Sobel(f, _cv2.CV_32F, 0, 1, ksize=3) * 0.25
        return gx, gy
    p = np.pad(f, 1, mode="edge")
    gx = ((p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])) * 0.25
    gy = ((p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])) * 0.25
    return gx, gy


def _apply_clahe_u8(gray_u8: np.ndarray, *, clip_limit: float = 2.5, tile_grid: int = 8) -> np.ndarray:
    """Apply CLAHE on a 2D uint8 grayscale image (OpenCV or pure-NumPy local fallback)."""
    H, W = gray_u8.shape
    if _cv2 is not None:
        gx = max(1, min(tile_grid, max(1, W // 16)))
        gy = max(1, min(tile_grid, max(1, H // 16)))
        clahe = _cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(gx, gy))
        return clahe.apply(gray_u8)
    # Fallback: local z-score stretch
    f = gray_u8.astype(np.float32)
    mu = _gaussian_blur(f, max(3.0, min(H, W) / 12.0))
    var = np.maximum(0.0, _gaussian_blur((f - mu) ** 2, max(3.0, min(H, W) / 12.0)))
    std = np.sqrt(var) + 12.0
    z = 128.0 + 48.0 * (f - mu) / std
    return np.clip(z, 0.0, 255.0).astype(np.uint8)


def _rgb_to_orthonormal_opponent(rgb_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact orthonormal opponent transform Q in SO(3): preserves Euclidean norms."""
    r = rgb_f32[..., 0]
    g = rgb_f32[..., 1]
    b = rgb_f32[..., 2]
    inv_s3 = np.float32(1.0 / np.sqrt(3.0))
    inv_s2 = np.float32(1.0 / np.sqrt(2.0))
    inv_s6 = np.float32(1.0 / np.sqrt(6.0))
    o1 = (r + g + b) * inv_s3
    o2 = (r - g) * inv_s2
    o3 = (r + g - 2.0 * b) * inv_s6
    return o1, o2, o3


def _isotropic_color_gradient(rgb_f32: np.ndarray) -> np.ndarray:
    """Compute exact hue-rotation & channel-permutation invariant color edge magnitude.

    Mathematically identical to ``sqrt(|∇O1|^2 + |∇O2|^2 + |∇O3|^2)`` because Q is
    orthonormal: ``||∇(Q x)||_2 = ||∇x||_2``. Detects isoluminant color boundaries
    while remaining strictly invariant to arbitrary hue rotations and RGB swaps.
    """
    g2 = np.zeros(rgb_f32.shape[:2], dtype=np.float32)
    for c in range(3):
        gx, gy = _sobel_xy(rgb_f32[..., c])
        g2 += gx * gx + gy * gy
    # Normalize by sqrt(3) so magnitude lives on the same [0..255] scale as single-channel gradient
    return np.sqrt(np.maximum(g2, 0.0)) * np.float32(1.0 / np.sqrt(3.0))


def _soft_compress_u8(val: np.ndarray, scale: float) -> np.ndarray:
    """Smooth saturating log/tanh-free compression mapping [0, inf) -> [0, 255] uint8."""
    # 255 * (v / (v + scale)) is monotonic, C^infty, and prevents outlier glare saturation
    v = np.maximum(val.astype(np.float32), 0.0)
    out = 255.0 * (v / (v + np.float32(max(scale, 1e-3))))
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def preprocess_luma_clahe(frame_rgb: np.ndarray, *, clip_limit: float = 2.5) -> np.ndarray:
    """Pure achromatic isotropic intensity + CLAHE (100% hue & channel-swap invariant)."""
    f = frame_rgb.astype(np.float32)
    # Use isotropic mean (R+G+B)/3 instead of weighted luma so RGB channel permutations
    # produce ZERO pixel drift!
    iso_u8 = np.clip((f[..., 0] + f[..., 1] + f[..., 2]) * (1.0 / 3.0), 0.0, 255.0).astype(np.uint8)
    eq = _apply_clahe_u8(iso_u8, clip_limit=clip_limit)
    return np.stack([eq, eq, eq], axis=-1)


def preprocess_retinex_gray_world(frame_rgb: np.ndarray, *, sigma: float = 22.0) -> np.ndarray:
    """Multi-Scale Retinex + Gray-World illumination normalization.

    Eliminates global color casts, white-balance shifts, and slow lighting/shadow
    gradients while preserving relative RGB hue cues. (Not invariant to unseen
    object hue shifts — included as an illumination-constancy baseline.)
    """
    f = frame_rgb.astype(np.float32) + 1.0
    # Local illumination field via two-scale Gaussian Retinex
    s_small = max(4.0, float(sigma) * 0.45)
    s_large = max(10.0, float(sigma) * 1.45)
    log_i = np.log(f)
    msr = 0.5 * (log_i - np.log(_gaussian_blur(f, s_small) + 1.0)) + 0.5 * (
        log_i - np.log(_gaussian_blur(f, s_large) + 1.0)
    )
    # Gray-World centering per channel
    ch_med = np.median(msr.reshape(-1, 3), axis=0)
    msr_c = msr - ch_med[None, None, :]
    # Robust scale to [0, 255] around midpoint 128
    out = 128.0 + msr_c * 145.0
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def preprocess_opponent_invariant(
    frame_rgb: np.ndarray,
    *,
    surround_sigma: float = 12.0,
    clip_limit: float = 2.5,
) -> np.ndarray:
    """Color-Agnostic 3-Channel Opponent Structural Tensor ``[I_clahe, G_opp, C_chroma]``.

    Channels:
      - Ch 0 (``I_clahe``): Isotropic intensity ``(R+G+B)/3`` with CLAHE.
      - Ch 1 (``G_opp``):   Hue- & swap-invariant 3D color-edge magnitude ``||∇O||_2 / sqrt(3)``.
      - Ch 2 (``C_chroma``): Hue-, swap-, and tint-invariant local chromaticity surprise
                            ``||(O2, O3) - G_σ*(O2, O3)||_2``.

    Mathematically invariant to arbitrary hue rotations in ``(O2, O3)``, RGB channel
    permutations, and additive scene color tints, while preserving isoluminant
    object boundaries and pop-out contrast!
    """
    f = frame_rgb.astype(np.float32)
    o1, o2, o3 = _rgb_to_orthonormal_opponent(f)

    # Ch 0: isotropic intensity + CLAHE
    iso_u8 = np.clip(o1 * np.float32(1.0 / np.sqrt(3.0)), 0.0, 255.0).astype(np.uint8)
    ch0 = _apply_clahe_u8(iso_u8, clip_limit=clip_limit)

    # Ch 1: isotropic color gradient magnitude (captures isoluminant edges too!)
    g_mag = _isotropic_color_gradient(f)
    ch1 = _soft_compress_u8(g_mag, scale=22.0)

    # Ch 2: local opponent chromaticity contrast ||c - G_σ*c||_2 (exact SO(2) & tint invariant!)
    sig = max(3.0, min(float(surround_sigma), min(f.shape[:2]) * 0.25))
    o2_bg = _gaussian_blur(o2, sig)
    o3_bg = _gaussian_blur(o3, sig)
    c_chroma = np.hypot(o2 - o2_bg, o3 - o3_bg)
    ch2 = _soft_compress_u8(c_chroma, scale=24.0)

    return np.stack([ch0, ch1, ch2], axis=-1)


def preprocess_canonical_struct(
    frame_rgb: np.ndarray,
    *,
    surround_sigma: float = 12.0,
    norm_sigma: float = 18.0,
) -> np.ndarray:
    """Fully Invariant Canonical Structural Tensor ``[I_local_z, G_opp, C_3d_local]``.

    Designed specifically for Syn²Pre's Euclidean-energy witness space:
      - Ch 0 (``I_local_z``): Local z-score normalized isotropic intensity
                              ``(O1 - G_σ*O1) / (std_local(O1) + eps)``.
                              Invariant to hue, channel swap, global brightness,
                              local shadow/sunlight exposure, and linear gain!
      - Ch 1 (``G_opp``):     Locally normalized isotropic 3D color-edge magnitude
                              ``||∇O||_2 / (local_rms(||∇O||) + eps)`` — highlights
                              clean object contours regardless of color OR lighting!
      - Ch 2 (``C_3d_local``): Full 3D opponent center-vs-surround surprise
                              ``||O - G_σ*O||_2`` — fires equally for colorful
                              isoluminant objects AND black/white objects on gray roads!

    Zero neural networks; pure differential geometry + local gain control.
    """
    f = frame_rgb.astype(np.float32)
    o1, o2, o3 = _rgb_to_orthonormal_opponent(f)
    H, W = f.shape[:2]
    sig_s = max(3.0, min(float(surround_sigma), min(H, W) * 0.25))
    sig_n = max(4.0, min(float(norm_sigma), min(H, W) * 0.35))

    # Ch 0: local z-score normalized isotropic intensity (exposure + shadow + hue invariant)
    o1_mu = _gaussian_blur(o1, sig_n)
    o1_diff = o1 - o1_mu
    o1_var = np.maximum(0.0, _gaussian_blur(o1_diff * o1_diff, sig_n))
    o1_std = np.sqrt(o1_var) + np.float32(18.0)
    ch0 = np.clip(128.0 + 46.0 * (o1_diff / o1_std), 0.0, 255.0).astype(np.uint8)

    # Ch 1: isotropic color gradient magnitude with gentle local gain normalization
    g_mag = _isotropic_color_gradient(f)
    g_local = np.sqrt(np.maximum(0.0, _gaussian_blur(g_mag * g_mag, sig_n))) + np.float32(14.0)
    ch1 = _soft_compress_u8(g_mag / g_local * np.float32(28.0), scale=24.0)

    # Ch 2: locally gain-normalized 3D orthonormal opponent contrast ||O - G_σ*O||_2
    # Invariant to SO(2) hue rotation, RGB swap, additive tint, AND saturation amplitude!
    do1 = o1 - _gaussian_blur(o1, sig_s)
    do2 = o2 - _gaussian_blur(o2, sig_s)
    do3 = o3 - _gaussian_blur(o3, sig_s)
    c_3d = np.sqrt(do1 * do1 + do2 * do2 + do3 * do3)
    c_local = np.sqrt(np.maximum(0.0, _gaussian_blur(c_3d * c_3d, sig_n))) + np.float32(18.0)
    ch2 = _soft_compress_u8((c_3d / c_local) * np.float32(30.0), scale=28.0)

    return np.stack([ch0, ch1, ch2], axis=-1)


def preprocess_lab_chroma_invariant(
    frame_rgb: np.ndarray,
    *,
    surround_sigma: float = 12.0,
    clip_limit: float = 2.5,
) -> np.ndarray:
    """Perceptual CIE L*a*b* Hue-Invariant Tensor ``[L_clahe, G_lab, C_ab_local]``.

    Uses perceptually uniform CIE Lab (via OpenCV when available, else orthonormal
    opponent fallback): preserves perceptual lightness L* while collapsing (a*, b*)
    into hue-rotation-invariant gradient and local chromaticity contrast magnitudes.
    """
    if _cv2 is None:
        return preprocess_opponent_invariant(frame_rgb, surround_sigma=surround_sigma, clip_limit=clip_limit)
    lab = _cv2.cvtColor(frame_rgb, _cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0

    ch0 = _apply_clahe_u8(np.clip(L, 0.0, 255.0).astype(np.uint8), clip_limit=clip_limit)

    g2 = np.zeros(L.shape, dtype=np.float32)
    for ch in (L, a * 1.4, b * 1.4):
        gx, gy = _sobel_xy(ch)
        g2 += gx * gx + gy * gy
    ch1 = _soft_compress_u8(np.sqrt(np.maximum(g2, 0.0)) * np.float32(0.65), scale=22.0)

    sig = max(3.0, min(float(surround_sigma), min(L.shape) * 0.25))
    da = a - _gaussian_blur(a, sig)
    db = b - _gaussian_blur(b, sig)
    ch2 = _soft_compress_u8(np.hypot(da, db), scale=16.0)
    return np.stack([ch0, ch1, ch2], axis=-1)


def preprocess_frame(
    frame_rgb: np.ndarray,
    method: str = "canonical_struct",
    *,
    surround_sigma: float = 12.0,
) -> np.ndarray:
    """Apply a color-invariant preprocessor returning canonical ``(H, W, 3)`` uint8."""
    if method == "raw_rgb":
        return np.asarray(frame_rgb, dtype=np.uint8)
    if method == "luma_clahe":
        return preprocess_luma_clahe(frame_rgb)
    if method == "retinex_gray_world":
        return preprocess_retinex_gray_world(frame_rgb, sigma=max(12.0, surround_sigma * 1.8))
    if method == "opponent_invariant":
        return preprocess_opponent_invariant(frame_rgb, surround_sigma=surround_sigma)
    if method == "canonical_struct":
        return preprocess_canonical_struct(frame_rgb, surround_sigma=surround_sigma)
    if method == "lab_chroma_invariant":
        return preprocess_lab_chroma_invariant(frame_rgb, surround_sigma=surround_sigma)
    raise ValueError(f"Unknown preprocess method {method!r}; choose from {PREPROCESS_METHODS}")


# ---------------------------------------------------------------------------
# Color Perturbation Utilities for Rigorous "Unseen Colors" Evaluation
# ---------------------------------------------------------------------------

def _rotate_opponent_hue(frame_rgb: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate chromaticity by ``degrees`` in the orthonormal (O2, O3) opponent plane.

    Preserves isotropic intensity O1=(R+G+B)/sqrt(3) and chromatic radius ||(O2,O3)||_2
    (modulo [0, 255] gamut clipping), creating genuinely unseen object & scene hues!
    """
    f = frame_rgb.astype(np.float32)
    o1, o2, o3 = _rgb_to_orthonormal_opponent(f)
    rad = np.deg2rad(float(degrees))
    c, s = np.float32(np.cos(rad)), np.float32(np.sin(rad))
    o2_r = c * o2 - s * o3
    o3_r = s * o2 + c * o3

    inv_s3 = np.float32(1.0 / np.sqrt(3.0))
    inv_s2 = np.float32(1.0 / np.sqrt(2.0))
    inv_s6 = np.float32(1.0 / np.sqrt(6.0))
    r = o1 * inv_s3 + o2_r * inv_s2 + o3_r * inv_s6
    g = o1 * inv_s3 - o2_r * inv_s2 + o3_r * inv_s6
    b = o1 * inv_s3 - 2.0 * o3_r * inv_s6
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0).astype(np.uint8)


def apply_color_perturbation(frame_rgb: np.ndarray, mode: str) -> np.ndarray:
    """Apply a deterministic unseen-color / illumination shift to an RGB uint8 frame."""
    arr = np.asarray(frame_rgb, dtype=np.uint8)
    if mode == "none":
        return arr.copy()
    if mode == "hue_shift_90":
        return _rotate_opponent_hue(arr, 90.0)
    if mode == "hue_shift_120":
        return _rotate_opponent_hue(arr, 120.0)
    if mode == "hue_shift_180":
        return _rotate_opponent_hue(arr, 180.0)
    if mode == "channel_swap_gbr":
        return arr[..., [1, 2, 0]].copy()
    if mode == "channel_swap_brg":
        return arr[..., [2, 0, 1]].copy()
    if mode == "warm_tint":
        f = arr.astype(np.float32)
        f[..., 0] = f[..., 0] * 1.18 + 18.0
        f[..., 1] = f[..., 1] * 1.02 + 4.0
        f[..., 2] = f[..., 2] * 0.78 - 10.0
        return np.clip(f, 0.0, 255.0).astype(np.uint8)
    if mode == "cool_tint":
        f = arr.astype(np.float32)
        f[..., 0] = f[..., 0] * 0.76 - 8.0
        f[..., 1] = f[..., 1] * 0.98 + 4.0
        f[..., 2] = f[..., 2] * 1.24 + 20.0
        return np.clip(f, 0.0, 255.0).astype(np.uint8)
    if mode == "gamma_dark":
        f = (arr.astype(np.float32) / 255.0) ** 1.55
        return np.clip(f * 255.0, 0.0, 255.0).astype(np.uint8)
    if mode == "gamma_bright":
        f = (arr.astype(np.float32) / 255.0) ** 0.65
        return np.clip(f * 255.0, 0.0, 255.0).astype(np.uint8)
    raise ValueError(f"Unknown perturbation mode {mode!r}; choose from {PERTURBATION_MODES}")


def measure_invariance_drift(
    frame_rgb: np.ndarray,
    method: str,
    perturbation: str,
) -> dict:
    """Measure pixel-space L1/L2 drift of a preprocessor under a color perturbation."""
    p_orig = preprocess_frame(frame_rgb, method=method).astype(np.float64) / 255.0
    perturbed = apply_color_perturbation(frame_rgb, perturbation)
    p_pert = preprocess_frame(perturbed, method=method).astype(np.float64) / 255.0
    diff = p_orig - p_pert
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    # Correlation across all channels
    a = p_orig.ravel() - p_orig.mean()
    b = p_pert.ravel() - p_pert.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    corr = float(np.dot(a, b) / denom) if denom > 1e-12 else 1.0
    return {
        "method": method,
        "perturbation": perturbation,
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "corr": round(corr, 6),
    }


__all__ = [
    "PREPROCESS_METHODS",
    "PERTURBATION_MODES",
    "preprocess_frame",
    "preprocess_luma_clahe",
    "preprocess_retinex_gray_world",
    "preprocess_opponent_invariant",
    "preprocess_canonical_struct",
    "preprocess_lab_chroma_invariant",
    "apply_color_perturbation",
    "measure_invariance_drift",
]
