"""Sharp Inter-Frame Change Tensor, Optical-Flow Coherence, Flicker Mask & Shadow Suppression.

100% Non-Neural physics-based sensory front-end for Syn²Pre:
1. Subpixel-aligned 3-frame symmetric Sharp-Change Tensor ``[S_rgb, S_edge, S_coh]``
   between ``(frame[t - Δ], frame[t], frame[t + Δ])`` with alignment border masking.
2. Soft chromaticity cast-shadow attenuation (darkened copies of local symmetric
   background with identical RGB chromaticity and low internal gradient energy).
3. Automatic **Persistent Flicker Mask** built from sampled video triplets: masks
   zones that oscillate repeatedly in place (wind-blown palm trees, leafy canopies,
   rooftop parallax edges) while leaving roads and sidewalks untouched.
4. **Local Optical-Flow Directional Coherence** (classic Farneback flow, zero neural):
   rigid moving objects have high vector coherence (``0.75-1.0``), while swaying
   foliage and compression flicker have chaotic opposing vectors (``< 0.45``).
5. Per-proposal high-precision physical cues ``gate_features`` fed directly into
   Syn²Pre's dedicated binary ``objectness_gate`` Instruction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .proposals import (
    Proposal,
    _binary_dilate,
    _binary_erode,
    _connected_components,
    _downsample_frame,
    _shift_image_2d,
    estimate_translational_shift,
    extract_motion_features_from_map,
)

try:
    from scipy import ndimage as _scipy_ndimage
except Exception:
    _scipy_ndimage = None


@dataclass(slots=True)
class SharpChangeResult:
    """Computed 3-frame sharp-change representation at working resolution."""

    tensor_u8: np.ndarray            # (H_w, W_w, 3) uint8 [S_rgb, S_edge, S_coh] for Syn²Pre
    sharp_map: np.ndarray            # (H_w, W_w) float32 combined scalar sharp change
    fg_norm: np.ndarray              # (H_w, W_w) float32 normalized [0, 1] sharp intensity
    threshold: float                 # adaptive sharp threshold used
    scale: float                     # work_res / orig_res
    orig_hw: tuple[int, int]
    chroma_diff_map: np.ndarray | None = None    # (H_w, W_w) float32 chromaticity + texture change vs local bg
    flow_xy: np.ndarray | None = None            # (H_f, W_f, 2) float32 optical flow at half working res
    flow_scale: float = 0.5                      # flow_res / work_res
    flicker_duty: np.ndarray | None = None       # (H_w, W_w) float32 persistent flicker duty cycle [0, 1]
    shadow_mask: np.ndarray | None = None        # (H_w, W_w) bool outdoor cast-shadow pixel mask
    body_energy_map: np.ndarray | None = None    # (H_w, W_w) float32 non-shadow body evidence score
    luma_ratio_map: np.ndarray | None = None     # (H_w, W_w) float32 local ic/bg luminance ratio


def _align_to_reference(
    img_u8: np.ndarray,
    ref_gray_f32: np.ndarray,
    *,
    max_shift: float = 15.0,
) -> tuple[np.ndarray, float, float]:
    """Subpixel translational alignment mapping ``img_u8`` onto ``ref_gray_f32``."""
    try:
        import cv2

        g = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(ref_gray_f32, g)
        if not (np.isfinite(dx) and np.isfinite(dy)) or abs(dx) > max_shift or abs(dy) > max_shift:
            return img_u8, 0.0, 0.0
        if abs(dx) < 0.05 and abs(dy) < 0.05:
            return img_u8, 0.0, 0.0
        M = np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
        warped = cv2.warpAffine(
            img_u8, M, (img_u8.shape[1], img_u8.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return warped, abs(float(dx)), abs(float(dy))
    except Exception:
        g = img_u8.mean(axis=2).astype(np.float32)
        dy, dx = estimate_translational_shift(g, ref_gray_f32, max_shift=int(max_shift))
        return _shift_image_2d(img_u8, -dy, -dx), abs(float(dx)), abs(float(dy))


def _blur3(img_f32: np.ndarray) -> np.ndarray:
    try:
        import cv2

        return cv2.GaussianBlur(img_f32, (3, 3), 0.0)
    except Exception:
        p = np.pad(img_f32, ((1, 1), (1, 1), (0, 0)), mode="edge")
        return (
            p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:]
            + 2.0 * p[1:-1, :-2] + 4.0 * p[1:-1, 1:-1] + 2.0 * p[1:-1, 2:]
            + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
        ).astype(np.float32) / 16.0


def _grad_mag_diff(a_f32: np.ndarray, b_f32: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude of luminance difference ``(a - b)``."""
    da = 0.299 * a_f32[..., 0] + 0.587 * a_f32[..., 1] + 0.114 * a_f32[..., 2]
    db = 0.299 * b_f32[..., 0] + 0.587 * b_f32[..., 1] + 0.114 * b_f32[..., 2]
    diff = (da - db).astype(np.float32)
    try:
        import cv2

        gx = cv2.Sobel(diff, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(diff, cv2.CV_32F, 0, 1, ksize=3)
        return (np.hypot(gx, gy) * 0.25).astype(np.float32)
    except Exception:
        p = np.pad(diff, 1, mode="edge")
        gx = (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
        gy = (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
        return (np.hypot(gx, gy) * 0.25).astype(np.float32)


def _compute_sat_diff_and_grad(
    ic_f32: np.ndarray,
    bg_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute HSV saturation shift vs local bg and internal luminance gradient of ``ic``."""
    try:
        import cv2

        ic_u = np.clip(ic_f32, 0.0, 255.0).astype(np.uint8)
        bg_u = np.clip(bg_f32, 0.0, 255.0).astype(np.uint8)
        hsv_c = cv2.cvtColor(ic_u, cv2.COLOR_RGB2HSV)
        hsv_bg = cv2.cvtColor(bg_u, cv2.COLOR_RGB2HSV)
        sat_diff = (np.abs(hsv_c[..., 1].astype(np.float32) - hsv_bg[..., 1].astype(np.float32)) / 255.0).astype(np.float32)
        gc = cv2.cvtColor(ic_u, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gc, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gc, cv2.CV_32F, 0, 1, ksize=3)
        grad_c = (np.hypot(gx, gy) * 0.25).astype(np.float32)
        return sat_diff, grad_c
    except Exception:
        cmax_c = np.max(ic_f32, axis=2)
        cmin_c = np.min(ic_f32, axis=2)
        sat_c = np.where(cmax_c > 1e-3, (cmax_c - cmin_c) / np.maximum(cmax_c, 1e-3), 0.0)
        cmax_b = np.max(bg_f32, axis=2)
        cmin_b = np.min(bg_f32, axis=2)
        sat_b = np.where(cmax_b > 1e-3, (cmax_b - cmin_b) / np.maximum(cmax_b, 1e-3), 0.0)
        sat_diff = np.abs(sat_c - sat_b).astype(np.float32)
        gc = (0.299 * ic_f32[..., 0] + 0.587 * ic_f32[..., 1] + 0.114 * ic_f32[..., 2]).astype(np.float32)
        p = np.pad(gc, 1, mode="edge")
        gx = (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
        gy = (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
        grad_c = (np.hypot(gx, gy) * 0.25).astype(np.float32)
        return sat_diff, grad_c


def _shadow_offset_vector(
    comp_mask: np.ndarray,
    shadow_px: np.ndarray,
    body_energy: np.ndarray,
    luma_r: np.ndarray,
    *,
    min_body_luma_p85: float = 0.92,
) -> tuple[float, float] | None:
    """Return ``(dx, dy)`` from body centroid to attached shadow centroid if physically valid."""
    H, W = comp_mask.shape
    total_act = int(comp_mask.sum())
    if total_act < 14 or max(H, W) < 10:
        return None
    shad_m = comp_mask & shadow_px
    body_m = comp_mask & (~shadow_px)
    if int(shad_m.sum()) < max(5, int(0.22 * total_act)) or int(body_m.sum()) < max(5, int(0.18 * total_act)):
        return None
    if float(np.percentile(luma_r[body_m], 85)) < min_body_luma_p85:
        return None
    yy, xx = np.indices((H, W), dtype=np.float32)
    bw_w = np.where(body_m, np.maximum(body_energy, 0.05), 0.0)
    bw_sum = float(bw_w.sum()) + 1e-6
    bx = float((xx * bw_w).sum()) / bw_sum
    by = float((yy * bw_w).sum()) / bw_sum
    sx = float(xx[shad_m].mean())
    sy = float(yy[shad_m].mean())
    dx_s = sx - bx
    dy_s = sy - by
    if float(np.hypot(dx_s, dy_s)) < max(1.8, 0.14 * max(H, W)):
        return None
    return (dx_s, dy_s)


def peel_shadow_tail_directional(
    comp_mask: np.ndarray,
    shadow_px: np.ndarray,
    body_energy: np.ndarray,
    luma_r: np.ndarray,
    *,
    consensus_sun_dir: tuple[float, float] | None = None,
    row_shadow_frac: float = 0.72,
    min_keep_dim: int = 5,
    min_core_energy_ratio: float = 1.25,
    min_body_luma_p85: float = 0.92,
) -> tuple[int, int, int, int, bool]:
    """Peel an attached cast-shadow tail strictly from the shadow-facing side(s) of a blob.

    Returns ``(y1, y2, x1, x2, trimmed)`` in local component coordinates.
    Guarded by three physical safety invariants so shadow-free dark pedestrians are untouched:
      1. Sunlit-body invariant: non-shadow core must have ``p85(luma_ratio) >= min_body_luma_p85``.
      2. Directional offset: shadow centroid must be spatially separated from body centroid
         (and agree with ``consensus_sun_dir`` when a frame has a coherent solar shadow direction).
      3. Strict core dominance: kept core must retain ``>= 18%`` of active pixels with
         ``>= min_core_energy_ratio`` times higher body evidence than the trimmed tail.
    """
    H, W = comp_mask.shape
    y1, y2, x1, x2 = 0, H, 0, W
    vec = _shadow_offset_vector(
        comp_mask,
        shadow_px,
        body_energy,
        luma_r,
        min_body_luma_p85=min_body_luma_p85,
    )
    if vec is None:
        return y1, y2, x1, x2, False

    dx_s, dy_s = vec
    v_norm = float(np.hypot(dx_s, dy_s)) + 1e-6
    if consensus_sun_dir is not None:
        ux, uy = consensus_sun_dir
        cos_align = (dx_s * ux + dy_s * uy) / v_norm
        if cos_align < 0.35:
            return y1, y2, x1, x2, False

    peel_top = dy_s < -0.5
    peel_bot = dy_s > 0.5
    peel_left = dx_s < -0.5
    peel_right = dx_s > 0.5

    def _is_shadow_line(m_line: np.ndarray, s_line: np.ndarray) -> bool:
        n = int(m_line.sum())
        if n == 0:
            return True
        return float(s_line[m_line].mean()) >= row_shadow_frac

    for _ in range(3):
        if peel_top:
            while (y2 - y1) > min_keep_dim and _is_shadow_line(comp_mask[y1, x1:x2], shadow_px[y1, x1:x2]):
                y1 += 1
        if peel_bot:
            while (y2 - y1) > min_keep_dim and _is_shadow_line(comp_mask[y2 - 1, x1:x2], shadow_px[y2 - 1, x1:x2]):
                y2 -= 1
        if peel_left:
            while (x2 - x1) > min_keep_dim and _is_shadow_line(comp_mask[y1:y2, x1], shadow_px[y1:y2, x1]):
                x1 += 1
        if peel_right:
            while (x2 - x1) > min_keep_dim and _is_shadow_line(comp_mask[y1:y2, x2 - 1], shadow_px[y1:y2, x2 - 1]):
                x2 -= 1

    if y1 == 0 and y2 == H and x1 == 0 and x2 == W:
        return 0, H, 0, W, False

    total_act = int(comp_mask.sum())
    core_mask = comp_mask[y1:y2, x1:x2]
    if int(core_mask.sum()) < max(6, int(0.18 * total_act)):
        return 0, H, 0, W, False

    tail_mask = comp_mask.copy()
    tail_mask[y1:y2, x1:x2] = False
    if int(tail_mask.sum()) < 4:
        return 0, H, 0, W, False

    e_core = float(body_energy[y1:y2, x1:x2][core_mask].mean())
    e_tail = float(body_energy[tail_mask].mean()) + 1e-6
    if e_core < min_core_energy_ratio * e_tail:
        return 0, H, 0, W, False

    return y1, y2, x1, x2, True


def _compute_optical_flow(prev_u8: np.ndarray, curr_u8: np.ndarray, flow_scale: float = 0.5) -> np.ndarray | None:
    """Classic non-neural Farneback optical flow at downsampled resolution (~4ms/frame)."""
    try:
        import cv2

        h, w = curr_u8.shape[:2]
        fw = max(32, int(round(w * flow_scale)))
        fh = max(32, int(round(h * flow_scale)))
        g0 = cv2.cvtColor(cv2.resize(prev_u8, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(cv2.resize(curr_u8, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            g0, g1, None,
            pyr_scale=0.5, levels=2, winsize=11,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
        )
        return flow.astype(np.float32)
    except Exception:
        return None


def default_sharp_lag(fps: float) -> int:
    """Choose optimal temporal lag Δ (~0.40s: 12 frames at 30fps, 6 at 15fps)."""
    return max(2, int(round(max(fps, 5.0) * 0.40)))


def estimate_flicker_duty_map(
    triplets: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    work_max_dim: int = 800,
    align: bool = True,
    active_thresh: float = 14.0,
) -> np.ndarray | None:
    """Build automatic scene-specific Persistent Flicker Duty-Cycle Map ``[0, 1]``.

    Pixels that repeatedly trigger sharp changes across >=30% of sampled frames
    (wind-blown palm fronds, swaying tree canopies, rooftop parallax) receive high
    duty-cycle values, while roads/sidewalks where objects pass briefly stay near 0.
    """
    if len(triplets) < 4:
        return None
    accum: np.ndarray | None = None
    count = 0
    for fm, fc, fp in triplets:
        res = compute_sharp_change_tensor(
            fm, fc, fp,
            work_max_dim=work_max_dim,
            align=align,
            suppress_shadows=False,
            compute_flow=False,
        )
        active = (res.sharp_map >= max(active_thresh, res.threshold * 0.65)).astype(np.float32)
        if accum is None:
            accum = active
        elif active.shape == accum.shape:
            accum += active
        count += 1
    if accum is None or count == 0:
        return None
    duty = accum / float(count)
    # Slightly dilate high-flicker zones (3x3 max filter) to cover canopy edges cleanly
    try:
        import cv2

        duty = cv2.dilate(duty, np.ones((5, 5), np.uint8), iterations=1)
        duty = cv2.GaussianBlur(duty, (5, 5), 0.0)
    except Exception:
        pass
    return np.clip(duty, 0.0, 1.0).astype(np.float32)


def compute_box_physical_cues(
    res: SharpChangeResult,
    box_work: Sequence[float],
) -> tuple[float, float, float, float]:
    """Compute 4 high-precision physical anti-FP cues for a box in working coordinates:

    Returns ``(flow_coherence, log_flow_speed, chroma_contrast, flicker_quietness)``:
    - ``flow_coherence`` in ``[0, 1]``: directional agreement of optical flow vectors
      inside the box (rigid moving objects ~0.75-1.0; swaying leaves/noise ~0.15-0.45).
    - ``log_flow_speed``: ``log1p(mean_active_flow_mag)`` in pixels.
    - ``chroma_contrast``: mean chromaticity/non-shadow color distortion vs local bg
      (real clothes/cars high; gray cast shadows on pavement near 0).
    - ``flicker_quietness`` in ``[0, 1]``: ``1 - mean(flicker_duty)`` (near 1 on roads/
      sidewalks, low on wind-blown palm trees/canopies).
    """
    H_w, W_w = res.sharp_map.shape
    x1 = int(np.clip(np.floor(box_work[0]), 0, W_w - 1))
    y1 = int(np.clip(np.floor(box_work[1]), 0, H_w - 1))
    x2 = int(np.clip(np.ceil(box_work[2]), x1 + 1, W_w))
    y2 = int(np.clip(np.ceil(box_work[3]), y1 + 1, H_w))

    # 1 & 2. Optical flow directional coherence & magnitude
    flow_coh = 0.65
    log_flow_spd = 0.5
    if res.flow_xy is not None:
        fh, fw = res.flow_xy.shape[:2]
        fs = res.flow_scale
        fx1 = int(np.clip(np.floor(x1 * fs), 0, fw - 1))
        fy1 = int(np.clip(np.floor(y1 * fs), 0, fh - 1))
        fx2 = int(np.clip(np.ceil(x2 * fs), fx1 + 1, fw))
        fy2 = int(np.clip(np.ceil(y2 * fs), fy1 + 1, fh))
        sub_f = res.flow_xy[fy1:fy2, fx1:fx2]
        mag = np.hypot(sub_f[..., 0], sub_f[..., 1])
        # Focus on the moving foreground pixels inside the box (top 35% flow magnitudes)
        if mag.size > 0:
            mag_thr = max(0.25, float(np.percentile(mag, 65)))
            act = mag >= mag_thr
            if act.any():
                ux = sub_f[..., 0][act]
                uy = sub_f[..., 1][act]
                sum_vec = float(np.hypot(ux.sum(), uy.sum()))
                sum_mag = float(mag[act].sum()) + 1e-6
                flow_coh = float(np.clip(sum_vec / sum_mag, 0.0, 1.0))
                log_flow_spd = float(np.log1p(float(mag[act].mean())))
            else:
                flow_coh = 0.0
                log_flow_spd = 0.0

    # 3. Chromatic / non-shadow contrast vs local symmetric background
    chroma_c = 0.5
    if res.chroma_diff_map is not None:
        sub_c = res.chroma_diff_map[y1:y2, x1:x2]
        if sub_c.size > 0:
            chroma_c = float(np.percentile(sub_c, 85))

    # 4. Flicker quietness (1 = clean road/sidewalk, 0 = constantly flickering palm tree)
    quietness = 1.0
    if res.flicker_duty is not None:
        sub_fl = res.flicker_duty[y1:y2, x1:x2]
        if sub_fl.size > 0:
            quietness = float(np.clip(1.0 - float(sub_fl.mean()), 0.0, 1.0))

    return (flow_coh, log_flow_spd, chroma_c, quietness)


def compute_sharp_change_tensor(
    frame_prev: np.ndarray,
    frame_curr: np.ndarray,
    frame_next: np.ndarray,
    *,
    work_max_dim: int = 800,
    align: bool = True,
    min_threshold: float = 13.0,
    p99_mult: float = 1.65,
    suppress_shadows: bool = True,
    compute_flow: bool = True,
    flicker_duty: np.ndarray | None = None,
    flicker_suppress_thresh: float = 0.32,
) -> SharpChangeResult:
    """Build the 3-channel Sharp-Change Tensor ``[S_rgb, S_edge, S_coh]`` + physical cues."""
    H_orig, W_orig = frame_curr.shape[:2]
    ic_f0, scale = _downsample_frame(frame_curr, work_max_dim)
    im_f0, _ = _downsample_frame(frame_prev, work_max_dim)
    ip_f0, _ = _downsample_frame(frame_next, work_max_dim)

    ic_u8 = np.clip(ic_f0, 0, 255).astype(np.uint8)
    im_u8 = np.clip(im_f0, 0, 255).astype(np.uint8)
    ip_u8 = np.clip(ip_f0, 0, 255).astype(np.uint8)

    pad_x = 0
    pad_y = 0
    if align:
        ref_gray = (0.299 * ic_f0[..., 0] + 0.587 * ic_f0[..., 1] + 0.114 * ic_f0[..., 2]).astype(np.float32)
        im_u8, dx1, dy1 = _align_to_reference(im_u8, ref_gray)
        ip_u8, dx2, dy2 = _align_to_reference(ip_u8, ref_gray)
        pad_x = int(np.ceil(max(dx1, dx2))) + 2 if max(dx1, dx2) > 0.1 else 0
        pad_y = int(np.ceil(max(dy1, dy2))) + 2 if max(dy1, dy2) > 0.1 else 0

    ic = _blur3(ic_u8.astype(np.float32))
    im = _blur3(im_u8.astype(np.float32))
    ip = _blur3(ip_u8.astype(np.float32))

    # Channel 0: 3-frame symmetric RGB sharp change (zero ghosting!)
    d_prev = np.sqrt(np.sum((ic - im) ** 2, axis=2)).astype(np.float32)
    d_next = np.sqrt(np.sum((ip - ic) ** 2, axis=2)).astype(np.float32)
    s_rgb = np.minimum(d_prev, d_next)

    # Channel 1: 3-frame symmetric Sobel-edge sharp change (immune to smooth shadows/lighting)
    de_prev = _grad_mag_diff(ic, im)
    de_next = _grad_mag_diff(ip, ic)
    s_edge = np.minimum(de_prev, de_next)

    # Local symmetric background chromaticity distortion (real object vs cast shadow)
    bg_loc = 0.5 * (im + ip)
    bg_n = np.linalg.norm(bg_loc, axis=2) + 1e-6
    ic_n = np.linalg.norm(ic, axis=2) + 1e-6
    luma_ratio = (ic_n / bg_n).astype(np.float32)
    cos_sim = np.clip(np.sum(ic * bg_loc, axis=2) / (ic_n * bg_n), -1.0, 1.0)
    one_m_cos = np.maximum(0.0, 1.0 - cos_sim).astype(np.float32)
    # Chromaticity angular distortion (0 for pure shadow, high for distinct object color) + bright lift
    chroma_ang = np.sqrt(np.maximum(0.0, 1.0 - cos_sim * cos_sim))
    bright_lift = np.maximum(0.0, luma_ratio - 1.05)
    dark_core = np.maximum(0.0, 0.50 - luma_ratio)
    chroma_diff_map = (chroma_ang * 6.0 + bright_lift * 1.4 + dark_core * 1.8).astype(np.float32)

    # Physical outdoor cast-shadow mask + body-evidence map for directional shadow-tail trimming
    sat_diff, grad_curr = _compute_sat_diff_and_grad(ic, bg_loc)
    r_ratio = (ic[..., 0] + 4.0) / (bg_loc[..., 0] + 4.0)
    g_ratio = (ic[..., 1] + 4.0) / (bg_loc[..., 1] + 4.0)
    b_ratio = (ic[..., 2] + 4.0) / (bg_loc[..., 2] + 4.0)
    darker_all = (r_ratio < 0.92) & (g_ratio < 0.92) & (b_ratio < 0.95) & (luma_ratio > 0.18) & (luma_ratio < 0.88)
    achrom_shadow = (one_m_cos < 0.0008) & (sat_diff < 0.075)
    # Outdoor cast shadows receive blue-sky ambient fill (B drops less than R)
    blue_sky_shadow = (b_ratio >= r_ratio - 0.02) & (one_m_cos < 0.0025) & (sat_diff < 0.14)
    shadow_mask = (darker_all & (achrom_shadow | blue_sky_shadow)).astype(bool)
    body_energy_map = (
        np.sqrt(one_m_cos) * 18.0
        + sat_diff * 4.0
        + np.maximum(0.0, luma_ratio - 0.96) * 2.8
        + (grad_curr / 80.0) * 0.55
        + (~shadow_mask).astype(np.float32) * 0.45
    ).astype(np.float32)

    if suppress_shadows:
        # Soft cast shadow on smooth pavement: darkened copy with identical RGB direction & weak edges
        is_shadow = (luma_ratio > 0.52) & (luma_ratio < 0.96) & (cos_sim > 0.992) & (s_edge < 15.0)
        s_rgb = np.where(is_shadow, s_rgb * 0.22, s_rgb)
        s_edge = np.where(is_shadow, s_edge * 0.30, s_edge)

    # Channel 2: Temporal coherence-weighted sharp change
    d_max = np.maximum(d_prev, d_next)
    coherence = s_rgb / (d_max + 8.0)
    s_coh = s_rgb * coherence

    # Zero out alignment border strips so replicated edges never trigger fake detections
    if pad_y > 0 and pad_y * 2 < s_rgb.shape[0]:
        for arr in (s_rgb, s_edge, s_coh, chroma_diff_map, body_energy_map):
            arr[:pad_y, :] = 0.0
            arr[-pad_y:, :] = 0.0
        shadow_mask[:pad_y, :] = False
        shadow_mask[-pad_y:, :] = False
    if pad_x > 0 and pad_x * 2 < s_rgb.shape[1]:
        for arr in (s_rgb, s_edge, s_coh, chroma_diff_map, body_energy_map):
            arr[:, :pad_x] = 0.0
            arr[:, -pad_x:] = 0.0
        shadow_mask[:, :pad_x] = False
        shadow_mask[:, -pad_x:] = False

    sharp_map = (0.68 * s_rgb + 0.32 * s_edge).astype(np.float32)

    # Apply scene-specific persistent flicker suppression (silences wind-blown palm trees & roof edges!)
    if flicker_duty is not None and flicker_duty.shape == sharp_map.shape:
        # Smooth attenuation above flicker_suppress_thresh
        excess = np.clip((flicker_duty - flicker_suppress_thresh) / max(1.0 - flicker_suppress_thresh, 0.1), 0.0, 1.0)
        atten = 1.0 - 0.85 * excess
        sharp_map = (sharp_map * atten).astype(np.float32)
        s_rgb = (s_rgb * atten).astype(np.float32)
        s_edge = (s_edge * atten).astype(np.float32)
        s_coh = (s_coh * atten).astype(np.float32)

    # Scene-adaptive sharp peak threshold
    p99 = float(np.percentile(sharp_map, 99.0))
    med = float(np.median(sharp_map))
    mad = float(np.median(np.abs(sharp_map - med))) + 1e-6
    p85 = float(np.percentile(sharp_map, 85.0))
    if p85 < 6.0 and p99 > 65.0:
        thresh = max(min_threshold, med + 8.0 * 1.4826 * mad, p85 * 2.5)
    else:
        thresh = max(min_threshold, med + 7.5 * 1.4826 * mad, p99 * p99_mult)

    fg_norm = np.clip(sharp_map / max(thresh * 2.2, 1.0), 0.0, 1.0).astype(np.float32)

    # Absolute physical scaling into uint8 RGB-compatible tensor
    c0 = np.clip(s_rgb * (255.0 / 135.0), 0.0, 255.0).astype(np.uint8)
    c1 = np.clip(s_edge * (255.0 / 90.0), 0.0, 255.0).astype(np.uint8)
    c2 = np.clip(s_coh * (255.0 / 115.0), 0.0, 255.0).astype(np.uint8)
    tensor_u8 = np.stack([c0, c1, c2], axis=2)

    flow_scale = 0.5
    flow_xy = _compute_optical_flow(im_u8, ic_u8, flow_scale=flow_scale) if compute_flow else None

    return SharpChangeResult(
        tensor_u8=tensor_u8,
        sharp_map=sharp_map,
        fg_norm=fg_norm,
        threshold=float(thresh),
        scale=float(scale),
        orig_hw=(H_orig, W_orig),
        chroma_diff_map=chroma_diff_map,
        flow_xy=flow_xy,
        flow_scale=flow_scale,
        flicker_duty=flicker_duty,
        shadow_mask=shadow_mask,
        body_energy_map=body_energy_map,
        luma_ratio_map=luma_ratio,
    )


def scale_box_to_work(
    box_orig: Sequence[float],
    scale: float,
    work_hw: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Map an original-resolution bounding box into working sharp-tensor coordinates."""
    H_w, W_w = work_hw
    x1 = float(np.clip(box_orig[0] * scale, 0.0, max(0.0, W_w - 2.0)))
    y1 = float(np.clip(box_orig[1] * scale, 0.0, max(0.0, H_w - 2.0)))
    x2 = float(np.clip(box_orig[2] * scale, x1 + 2.0, float(W_w)))
    y2 = float(np.clip(box_orig[3] * scale, y1 + 2.0, float(H_w)))
    return (x1, y1, x2, y2)


class SharpChangeProposalEngine:
    """Extracts crisp, low-noise moving object proposals directly from 3-frame sharp change."""

    def __init__(
        self,
        *,
        work_max_dim: int = 800,
        align: bool = True,
        min_threshold: float = 13.0,
        p99_mult: float = 1.65,
        suppress_shadows: bool = True,
        trim_shadow_tails: bool = False,
        compute_flow: bool = True,
        min_flow_coherence: float = 0.0,
        min_chroma_contrast: float = 0.0,
        max_flicker_duty: float = 1.0,
        min_box_px: int = 10,
        max_box_frac: float = 0.28,
        morph_close_radius: int = 2,
        pad_px: float = 3.5,
        pad_frac: float = 0.32,
        max_proposals: int = 35,
        min_peak_ratio: float = 1.25,
    ) -> None:
        self.work_max_dim = int(work_max_dim)
        self.align = bool(align)
        self.min_threshold = float(min_threshold)
        self.p99_mult = float(p99_mult)
        self.suppress_shadows = bool(suppress_shadows)
        self.trim_shadow_tails = bool(trim_shadow_tails)
        self.compute_flow = bool(compute_flow)
        self.min_flow_coherence = float(min_flow_coherence)
        self.min_chroma_contrast = float(min_chroma_contrast)
        self.max_flicker_duty = float(max_flicker_duty)
        self.min_box_px = int(min_box_px)
        self.max_box_frac = float(max_box_frac)
        self.morph_close_radius = int(morph_close_radius)
        self.pad_px = float(pad_px)
        self.pad_frac = float(pad_frac)
        self.max_proposals = int(max_proposals)
        self.min_peak_ratio = float(min_peak_ratio)
        self.flicker_duty: np.ndarray | None = None

    def fit_flicker_mask(
        self,
        triplets: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> np.ndarray | None:
        self.flicker_duty = estimate_flicker_duty_map(
            triplets,
            work_max_dim=self.work_max_dim,
            align=self.align,
            active_thresh=max(self.min_threshold, 14.0),
        )
        return self.flicker_duty

    def compute(
        self,
        frame_prev: np.ndarray,
        frame_curr: np.ndarray,
        frame_next: np.ndarray,
    ) -> SharpChangeResult:
        return compute_sharp_change_tensor(
            frame_prev,
            frame_curr,
            frame_next,
            work_max_dim=self.work_max_dim,
            align=self.align,
            min_threshold=self.min_threshold,
            p99_mult=self.p99_mult,
            suppress_shadows=self.suppress_shadows,
            compute_flow=self.compute_flow,
            flicker_duty=self.flicker_duty,
        )

    def propose_from_result(self, res: SharpChangeResult) -> list[Proposal]:
        """Extract sharp-change candidate bounding boxes (in original pixel coordinates)."""
        H_orig, W_orig = res.orig_hw
        sharp = res.sharp_map
        fg_norm = res.fg_norm
        scale = res.scale
        inv_scale = 1.0 / max(scale, 1e-9)
        H_w, W_w = sharp.shape

        mask = sharp >= res.threshold
        if self.morph_close_radius > 0:
            mask = _binary_erode(_binary_dilate(mask, self.morph_close_radius), self.morph_close_radius)

        labels, n_comp = _connected_components(mask)
        if n_comp == 0:
            return []

        min_dim_w = max(2.5, self.min_box_px * scale)
        min_area_w = max(6.0, 0.45 * min_dim_w * min_dim_w)
        max_w_w = W_w * self.max_box_frac
        max_h_w = H_w * self.max_box_frac
        min_peak = res.threshold * self.min_peak_ratio

        proposals: list[Proposal] = []
        if _scipy_ndimage is not None:
            slices = _scipy_ndimage.find_objects(labels)
            comps = [
                (cid, sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)
                for cid, sl in enumerate(slices, start=1) if sl is not None
            ]
        else:
            comps = []
            for cid in range(1, n_comp + 1):
                ys, xs = np.nonzero(labels == cid)
                if len(ys) > 0:
                    comps.append((cid, int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1))

        # Optional Pass 1: estimate frame-level solar shadow consensus vector for directional trimming
        can_trim = (
            self.trim_shadow_tails
            and res.shadow_mask is not None
            and res.body_energy_map is not None
            and res.luma_ratio_map is not None
        )
        consensus_sun_dir: tuple[float, float] | None = None
        if can_trim and len(comps) >= 3:
            assert res.shadow_mask is not None and res.body_energy_map is not None and res.luma_ratio_map is not None
            unit_vecs: list[tuple[float, float]] = []
            for cid, y1w, y2w, x1w, x2w in comps:
                if (x2w - x1w) > max_w_w or (y2w - y1w) > max_h_w:
                    continue
                cm = labels[y1w:y2w, x1w:x2w] == cid
                v = _shadow_offset_vector(
                    cm,
                    res.shadow_mask[y1w:y2w, x1w:x2w],
                    res.body_energy_map[y1w:y2w, x1w:x2w],
                    res.luma_ratio_map[y1w:y2w, x1w:x2w],
                )
                if v is not None:
                    vn = float(np.hypot(v[0], v[1])) + 1e-6
                    unit_vecs.append((v[0] / vn, v[1] / vn))
            if len(unit_vecs) >= 3:
                sx_sum = sum(u[0] for u in unit_vecs)
                sy_sum = sum(u[1] for u in unit_vecs)
                coh = float(np.hypot(sx_sum, sy_sum)) / float(len(unit_vecs))
                if coh >= 0.45:
                    n_s = float(np.hypot(sx_sum, sy_sum)) + 1e-6
                    consensus_sun_dir = (sx_sum / n_s, sy_sum / n_s)

        for cid, y1w, y2w, x1w, x2w in comps:
            bw, bh = x2w - x1w, y2w - y1w
            if bw < min_dim_w and bh < min_dim_w:
                continue
            if bw * bh < min_area_w:
                continue
            if bw > max_w_w or bh > max_h_w:
                continue
            inner = sharp[y1w:y2w, x1w:x2w]
            peak = float(inner.max())
            if peak < min_peak:
                continue

            # Directional Cast-Shadow Tail Trimming: peel attached sunlit shadow tail before cues & padding
            if can_trim:
                assert res.shadow_mask is not None and res.body_energy_map is not None and res.luma_ratio_map is not None
                cm = labels[y1w:y2w, x1w:x2w] == cid
                ty1, ty2, tx1, tx2, trimmed = peel_shadow_tail_directional(
                    cm,
                    res.shadow_mask[y1w:y2w, x1w:x2w],
                    res.body_energy_map[y1w:y2w, x1w:x2w],
                    res.luma_ratio_map[y1w:y2w, x1w:x2w],
                    consensus_sun_dir=consensus_sun_dir,
                )
                if trimmed:
                    y1w, y2w = y1w + ty1, y1w + ty2
                    x1w, x2w = x1w + tx1, x1w + tx2
                    bw, bh = x2w - x1w, y2w - y1w
                    inner = sharp[y1w:y2w, x1w:x2w]
                    peak = float(inner.max())
                    if peak < min_peak:
                        continue

            # High-precision physical anti-FP gates (optical flow coherence, chroma, flicker quietness)
            flow_coh, log_spd, chroma_c, quietness = compute_box_physical_cues(res, (x1w, y1w, x2w, y2w))
            if self.min_flow_coherence > 0.0 and flow_coh < self.min_flow_coherence:
                continue
            if self.min_chroma_contrast > 0.0 and chroma_c < self.min_chroma_contrast:
                continue
            if self.max_flicker_duty < 1.0 and (1.0 - quietness) > self.max_flicker_duty:
                continue

            mfeats = extract_motion_features_from_map(fg_norm, (x1w, y1w, x2w, y2w))
            iso_bonus = max(0.0, mfeats[2])
            saliency = float(
                0.35 * (peak / max(res.threshold, 1.0))
                + 0.25 * mfeats[0]
                + 0.15 * iso_bonus
                + 0.15 * flow_coh
                + 0.10 * quietness
            )

            px = min(10.0, max(self.pad_px, self.pad_frac * bw))
            py = min(10.0, max(self.pad_px, self.pad_frac * bh))
            x1 = max(0.0, (x1w - px) * inv_scale)
            y1 = max(0.0, (y1w - py) * inv_scale)
            x2 = min(float(W_orig), (x2w + px) * inv_scale)
            y2 = min(float(H_orig), (y2w + py) * inv_scale)

            proposals.append(
                Proposal(
                    box=(x1, y1, x2, y2),
                    source="sharp_diff",
                    saliency=saliency,
                    motion_features=mfeats,
                )
            )

        proposals.sort(key=lambda p: p.saliency, reverse=True)
        if self.max_proposals > 0 and len(proposals) > self.max_proposals:
            proposals = proposals[: self.max_proposals]
        return proposals

    def propose(
        self,
        frame_prev: np.ndarray,
        frame_curr: np.ndarray,
        frame_next: np.ndarray,
    ) -> tuple[list[Proposal], SharpChangeResult]:
        res = self.compute(frame_prev, frame_curr, frame_next)
        return self.propose_from_result(res), res
