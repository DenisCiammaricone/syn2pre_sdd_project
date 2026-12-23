"""Sensory Region Proposal Engines (100% Non-Neural, Pure NumPy/PIL/Optional SciPy).

Supports three experimental modes to study moving vs stationary objects:
1. ``motion``:
   Temporal median background estimation (+ optional FFT translational drone
   stabilization) + foreground residual blobs. Very fast & high precision on
   moving objects; misses permanently stationary objects.
2. ``single_frame``:
   Pure single-frame multi-scale center-surround saliency (via O(H*W) integral
   images) + optional dense sliding grid. Zero temporal cues — detects BOTH
   stationary objects (parked cars, standing pedestrians) AND moving objects.
3. ``hybrid``:
   Runs ``motion`` proposals on every processed frame plus periodic
   ``single_frame`` static-object discovery on uncovered regions, fusing both
   so moving and stationary objects are detected cleanly and efficiently.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image

from .sdd_format import bbox_iou

try:
    from scipy import ndimage as _scipy_ndimage
except Exception:
    _scipy_ndimage = None


@dataclass(slots=True)
class Proposal:
    """Candidate bounding box produced by a sensory proposal engine."""

    box: tuple[float, float, float, float]
    source: str                                      # "motion" or "single_frame"
    saliency: float
    motion_features: tuple[float, float, float] | None = None


def _downsample_frame(frame_rgb: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    """Resize RGB frame so ``max(H, W) <= max_dim``; returns ``(resized_float, scale)``."""
    H, W = frame_rgb.shape[:2]
    m = max(H, W)
    if m <= max_dim:
        return frame_rgb.astype(np.float32), 1.0
    scale = max_dim / float(m)
    nw = max(16, int(round(W * scale)))
    nh = max(16, int(round(H * scale)))
    im = Image.fromarray(frame_rgb).resize((nw, nh), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32), scale


def estimate_translational_shift(
    frame_gray: np.ndarray,
    ref_gray: np.ndarray,
    *,
    max_shift: int = 10,
) -> tuple[int, int]:
    """Estimate small drone hovering jitter ``(dy, dx)`` via fast vectorized 2D FFT phase correlation."""
    # Downsample by 2x if large to keep FFT under ~2ms on CPU
    step = 2 if max(frame_gray.shape) > 320 else 1
    f = frame_gray[::step, ::step].astype(np.float64)
    r = ref_gray[::step, ::step].astype(np.float64)
    f = f - f.mean()
    r = r - r.mean()
    F = np.fft.rfft2(f)
    R = np.fft.rfft2(r)
    cross = F * np.conj(R)
    corr = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-9), s=f.shape)
    H, W = corr.shape
    ms = max(1, max_shift // step)
    ys = np.arange(-ms, ms + 1)
    xs = np.arange(-ms, ms + 1)
    sub = corr[np.ix_(ys % H, xs % W)]
    bi, bj = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return int(ys[bi] * step), int(xs[bj] * step)


def _shift_image_2d(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift an image by ``(dy, dx)`` with edge clamping."""
    if dy == 0 and dx == 0:
        return img
    out = np.roll(img, shift=(dy, dx), axis=(0, 1))
    if dy > 0:
        out[:dy, :] = img[0:1, :]
    elif dy < 0:
        out[dy:, :] = img[-1:, :]
    if dx > 0:
        out[:, :dx] = out[:, dx : dx + 1]
    elif dx < 0:
        out[:, dx:] = out[:, dx - 1 : dx]
    return out


def _binary_dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return mask
    if _scipy_ndimage is not None:
        struct = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
        return _scipy_ndimage.binary_dilation(mask, structure=struct)
    H, W = mask.shape
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out |= padded[dy : dy + H, dx : dx + W]
    return out


def _binary_erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return mask
    if _scipy_ndimage is not None:
        struct = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
        return _scipy_ndimage.binary_erosion(mask, structure=struct)
    H, W = mask.shape
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    out = np.ones_like(mask, dtype=bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out &= padded[dy : dy + H, dx : dx + W]
    return out


def _connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 8-connected components in a boolean mask (SciPy if installed, else pure NumPy BFS)."""
    if _scipy_ndimage is not None:
        struct = np.ones((3, 3), dtype=int)
        labels, n = _scipy_ndimage.label(mask, structure=struct)
        return labels, int(n)
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=np.int32)
    cur = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0] != 0:
            continue
        cur += 1
        stack = [(y0, x0)]
        labels[y0, x0] = cur
        while stack:
            y, x = stack.pop()
            for ny in range(max(0, y - 1), min(H, y + 2)):
                for nx in range(max(0, x - 1), min(W, x + 2)):
                    if mask[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = cur
                        stack.append((ny, nx))
    return labels, cur


def extract_motion_features_from_map(
    fg_norm: np.ndarray,
    box_work: Sequence[float],
    *,
    fg_thresh: float = 0.25,
) -> tuple[float, float, float]:
    """Extract the 3 motion/foreground coordinates for a box on a normalized ``[0,1]`` fg map."""
    H, W = fg_norm.shape
    x1 = int(np.clip(np.floor(box_work[0]), 0, W - 1))
    y1 = int(np.clip(np.floor(box_work[1]), 0, H - 1))
    x2 = int(np.clip(np.ceil(box_work[2]), x1 + 1, W))
    y2 = int(np.clip(np.ceil(box_work[3]), y1 + 1, H))

    inner = fg_norm[y1:y2, x1:x2]
    motion_energy = float(inner.mean())
    fg_fill_ratio = float((inner >= fg_thresh).mean())

    # Compare against surrounding context ring
    bw = max(x2 - x1, 2)
    bh = max(y2 - y1, 2)
    rx1 = max(0, x1 - bw // 2)
    ry1 = max(0, y1 - bh // 2)
    rx2 = min(W, x2 + bw // 2)
    ry2 = min(H, y2 + bh // 2)
    outer = fg_norm[ry1:ry2, rx1:rx2]
    outer_sum = float(outer.sum()) - float(inner.sum())
    outer_cnt = max(1, outer.size - inner.size)
    ring_energy = outer_sum / outer_cnt
    motion_vs_surround = float(motion_energy - ring_energy)
    return (motion_energy, fg_fill_ratio, motion_vs_surround)


class MotionProposalEngine:
    """Temporal median background subtraction + soft shadow suppression + blob proposer."""

    def __init__(
        self,
        *,
        work_max_dim: int = 800,
        diff_threshold: float = 18.0,
        min_box_px: int = 10,
        max_box_frac: float = 0.28,
        stabilize: bool = True,
        suppress_shadows: bool = True,
        morph_close_radius: int = 2,
        morph_open_radius: int = 0,
        pad_px: float = 3.5,
        pad_frac: float = 0.32,
        max_proposals: int = 50,
        min_peak_fg: float = 0.48,
    ) -> None:
        self.work_max_dim = int(work_max_dim)
        self.diff_threshold = float(diff_threshold)
        self.min_box_px = int(min_box_px)
        self.max_box_frac = float(max_box_frac)
        self.stabilize = bool(stabilize)
        self.suppress_shadows = bool(suppress_shadows)
        self.morph_close_radius = int(morph_close_radius)
        self.morph_open_radius = int(morph_open_radius)
        self.pad_px = float(pad_px)
        self.pad_frac = float(pad_frac)
        self.max_proposals = int(max_proposals)
        self.min_peak_fg = float(min_peak_fg)

        self.bg_work: np.ndarray | None = None
        self.bg_blur: np.ndarray | None = None
        self.bg_gray: np.ndarray | None = None
        self.scale: float = 1.0
        self.orig_hw: tuple[int, int] = (0, 0)

    @staticmethod
    def _smooth3(img: np.ndarray) -> np.ndarray:
        """Lightweight 3x3 binomial blur to suppress H.264/leaf pixel noise."""
        try:
            import cv2

            return cv2.GaussianBlur(img, (3, 3), 0.0)
        except Exception:
            p = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
            out = (
                p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:]
                + 2.0 * p[1:-1, :-2] + 4.0 * p[1:-1, 1:-1] + 2.0 * p[1:-1, 2:]
                + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
            ) / 16.0
            return out.astype(np.float32)

    def fit_background(self, sample_frames: Sequence[np.ndarray]) -> np.ndarray:
        """Compute robust temporal median background at working resolution."""
        if not sample_frames:
            raise ValueError("Need at least one frame to fit background")
        self.orig_hw = sample_frames[0].shape[:2]
        resized = []
        scale = 1.0
        for f in sample_frames:
            rf, scale = _downsample_frame(f, self.work_max_dim)
            resized.append(rf)
        self.scale = scale
        stack = np.stack(resized, axis=0)
        if self.stabilize and len(stack) >= 3:
            ref_idx = len(stack) // 2
            ref_gray = stack[ref_idx].mean(axis=2)
            aligned = []
            for k in range(len(stack)):
                if k == ref_idx:
                    aligned.append(stack[k])
                else:
                    dy, dx = estimate_translational_shift(stack[k].mean(axis=2), ref_gray, max_shift=8)
                    aligned.append(_shift_image_2d(stack[k], -dy, -dx))
            stack = np.stack(aligned, axis=0)
        self.bg_work = np.median(stack, axis=0).astype(np.float32)
        self.bg_blur = self._smooth3(self.bg_work)
        self.bg_gray = self.bg_work.mean(axis=2)
        return self.bg_work

    def compute_foreground_map(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute normalized ``[0, 1]`` foreground residual map and shadow-suppressed fg mask."""
        if self.bg_work is None or self.bg_blur is None or self.bg_gray is None:
            raise RuntimeError("Call fit_background() before compute_foreground_map()")
        work, scale = _downsample_frame(frame_rgb, self.work_max_dim)
        work_blur = self._smooth3(work)
        bg = self.bg_blur
        if self.stabilize:
            dy, dx = estimate_translational_shift(work.mean(axis=2), self.bg_gray, max_shift=8)
            if abs(dy) <= 8 and abs(dx) <= 8 and (dy != 0 or dx != 0):
                bg = _shift_image_2d(self.bg_blur, dy, dx)

        # L2 RGB difference per pixel (range ~ 0..441)
        diff = np.sqrt(np.sum((work_blur - bg) ** 2, axis=2))
        # Scene-adaptive floor: p85 stays strictly inside static background even when large vehicles cover >5% of pixels
        med = float(np.median(diff))
        mad = float(np.median(np.abs(diff - med))) + 1e-6
        p85 = float(np.percentile(diff, 85))
        thresh = max(self.diff_threshold, med + 6.0 * 1.4826 * mad, p85 * 1.85)

        fg_norm = np.clip(diff / max(thresh * 2.5, 1.0), 0.0, 1.0)
        mask = diff >= thresh

        # Pure-physics soft cast-shadow suppression: darkened background with identical RGB chromaticity
        if self.suppress_shadows:
            bg_n = np.linalg.norm(bg, axis=2) + 1e-6
            fr_n = np.linalg.norm(work_blur, axis=2) + 1e-6
            ratio = fr_n / bg_n
            cos_sim = np.sum(work_blur * bg, axis=2) / (fr_n * bg_n)
            is_shadow = (ratio > 0.55) & (ratio < 0.96) & (cos_sim > 0.993)
            mask = mask & (~is_shadow)

        if self.morph_open_radius > 0:
            mask = _binary_dilate(_binary_erode(mask, self.morph_open_radius), self.morph_open_radius)
        if self.morph_close_radius > 0:
            mask = _binary_erode(_binary_dilate(mask, self.morph_close_radius), self.morph_close_radius)
        return fg_norm, mask, scale

    def propose(self, frame_rgb: np.ndarray) -> tuple[list[Proposal], np.ndarray]:
        """Extract moving candidate boxes and return ``(proposals, fg_norm_work)``."""
        H_orig, W_orig = frame_rgb.shape[:2]
        fg_norm, mask, scale = self.compute_foreground_map(frame_rgb)
        H_w, W_w = mask.shape
        labels, n_comp = _connected_components(mask)
        if n_comp == 0:
            return [], fg_norm

        inv_scale = 1.0 / max(scale, 1e-9)
        min_dim_w = max(3.0, self.min_box_px * scale)
        min_area_w = max(8.0, 0.55 * min_dim_w * min_dim_w)
        max_w_w = W_w * self.max_box_frac
        max_h_w = H_w * self.max_box_frac
        proposals: list[Proposal] = []

        if _scipy_ndimage is not None:
            slices = _scipy_ndimage.find_objects(labels)
            for comp_id, sl in enumerate(slices, start=1):
                if sl is None:
                    continue
                ys, xs = sl
                y1w, y2w = ys.start, ys.stop
                x1w, x2w = xs.start, xs.stop
                bw, bh = x2w - x1w, y2w - y1w
                if bw < min_dim_w and bh < min_dim_w:
                    continue
                if bw * bh < min_area_w:
                    continue
                if bw > max_w_w or bh > max_h_w:
                    continue
                peak_fg = float(fg_norm[y1w:y2w, x1w:x2w].max())
                if peak_fg < self.min_peak_fg:
                    continue
                px = min(10.0, max(self.pad_px, self.pad_frac * bw))
                py = min(10.0, max(self.pad_px, self.pad_frac * bh))
                x1 = max(0.0, (x1w - px) * inv_scale)
                y1 = max(0.0, (y1w - py) * inv_scale)
                x2 = min(float(W_orig), (x2w + px) * inv_scale)
                y2 = min(float(H_orig), (y2w + py) * inv_scale)
                mfeats = extract_motion_features_from_map(fg_norm, (x1w, y1w, x2w, y2w))
                proposals.append(
                    Proposal(
                        box=(x1, y1, x2, y2),
                        source="motion",
                        saliency=float(0.50 * peak_fg + 0.35 * mfeats[0] + 0.15 * mfeats[1]),
                        motion_features=mfeats,
                    )
                )
        else:
            for comp_id in range(1, n_comp + 1):
                ys, xs = np.nonzero(labels == comp_id)
                if len(ys) == 0:
                    continue
                y1w, y2w = int(ys.min()), int(ys.max()) + 1
                x1w, x2w = int(xs.min()), int(xs.max()) + 1
                bw, bh = x2w - x1w, y2w - y1w
                if bw < min_dim_w and bh < min_dim_w:
                    continue
                if bw * bh < min_area_w:
                    continue
                if bw > max_w_w or bh > max_h_w:
                    continue
                peak_fg = float(fg_norm[y1w:y2w, x1w:x2w].max())
                if peak_fg < self.min_peak_fg:
                    continue
                px = min(10.0, max(self.pad_px, self.pad_frac * bw))
                py = min(10.0, max(self.pad_px, self.pad_frac * bh))
                x1 = max(0.0, (x1w - px) * inv_scale)
                y1 = max(0.0, (y1w - py) * inv_scale)
                x2 = min(float(W_orig), (x2w + px) * inv_scale)
                y2 = min(float(H_orig), (y2w + py) * inv_scale)
                mfeats = extract_motion_features_from_map(fg_norm, (x1w, y1w, x2w, y2w))
                proposals.append(
                    Proposal(
                        box=(x1, y1, x2, y2),
                        source="motion",
                        saliency=float(0.50 * peak_fg + 0.35 * mfeats[0] + 0.15 * mfeats[1]),
                        motion_features=mfeats,
                    )
                )

        proposals.sort(key=lambda p: p.saliency, reverse=True)
        if self.max_proposals > 0 and len(proposals) > self.max_proposals:
            proposals = proposals[: self.max_proposals]
        return proposals, fg_norm


# ---------------------------------------------------------------------------
# Pure Single-Frame Multi-Scale Integral-Image Saliency Proposer
# ---------------------------------------------------------------------------

def _integral_image(arr: np.ndarray) -> np.ndarray:
    """2D summed-area table with zero-padded top row and left column."""
    if arr.ndim == 2:
        out = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
        out[1:, 1:] = np.cumsum(np.cumsum(arr.astype(np.float64), axis=0), axis=1)
        return out
    out = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1, arr.shape[2]), dtype=np.float64)
    out[1:, 1:, :] = np.cumsum(np.cumsum(arr.astype(np.float64), axis=0), axis=1)
    return out


def _box_sum_grid(
    ii: np.ndarray,
    y1: np.ndarray,
    x1: np.ndarray,
    y2: np.ndarray,
    x2: np.ndarray,
) -> np.ndarray:
    """Vectorized box sums on integral image ``ii`` for grid coordinates."""
    return ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]


# Canonical SDD object box templates relative to min(H, W) * 1.4
# Covers real SDD aerial scales from tiny Pedestrians (~28x28) to Buses (~140x70)
DEFAULT_STATIC_TEMPLATES_FRAC: tuple[tuple[float, float], ...] = (
    (0.020, 0.020),  # Tiny Pedestrian (e.g. quad 30x29)
    (0.030, 0.030),  # Standard Pedestrian / Skater (e.g. bookstore 37x39)
    (0.026, 0.048),  # Tall Pedestrian / Biker with shadow (e.g. little/nexus/gates)
    (0.048, 0.026),  # Wide Biker / Pedestrian
    (0.045, 0.045),  # Biker / Cart square
    (0.068, 0.045),  # Cart / compact Car (horizontal)
    (0.045, 0.068),  # Cart / compact Car (vertical)
    (0.105, 0.060),  # Car (horizontal)
    (0.060, 0.105),  # Car (vertical)
    (0.160, 0.075),  # Bus (horizontal)
    (0.075, 0.160),  # Bus (vertical)
)


class SingleFrameProposalEngine:
    """Zero-temporal multi-scale center-surround saliency proposer for static & moving objects.

    Operates strictly on ONE single frame:
    - Computes multi-scale center-vs-surround RGB contrast & internal texture
      variance in O(H*W) using integral images.
    - Selects top-K locally maximal candidate boxes across SDD object scales
      (Pedestrian -> Biker -> Cart -> Car -> Bus), OR produces an exhaustive
      strided sliding-window grid when ``dense_grid=True``.
    - Leaves ``motion_features=None`` so Syn²Pre natively marginalizes motion
      coordinates out during inference!
    """

    def __init__(
        self,
        *,
        work_max_dim: int = 400,
        max_proposals: int = 90,
        min_saliency: float = 0.08,
        templates_frac: Sequence[tuple[float, float]] = DEFAULT_STATIC_TEMPLATES_FRAC,
        stride_frac: float = 0.45,
        pre_nms_iou: float = 0.55,
        dense_grid: bool = False,
    ) -> None:
        self.work_max_dim = int(work_max_dim)
        self.max_proposals = int(max_proposals)
        self.min_saliency = float(min_saliency)
        self.templates_frac = tuple(templates_frac)
        self.stride_frac = float(stride_frac)
        self.pre_nms_iou = float(pre_nms_iou)
        self.dense_grid = bool(dense_grid)

    def propose(self, frame_rgb: np.ndarray) -> list[Proposal]:
        H_orig, W_orig = frame_rgb.shape[:2]
        work, scale = _downsample_frame(frame_rgb, self.work_max_dim)
        H, W = work.shape[:2]
        inv_scale = 1.0 / max(scale, 1e-9)

        rgb01 = work / 255.0
        luma = 0.299 * rgb01[..., 0] + 0.587 * rgb01[..., 1] + 0.114 * rgb01[..., 2]
        ii_rgb = _integral_image(rgb01)
        ii_luma = _integral_image(luma)
        ii_luma2 = _integral_image(luma * luma)

        ref_side = float(min(H, W))
        per_scale_cands: list[list[tuple[float, tuple[float, float, float, float]]]] = []

        for wf, hf in self.templates_frac:
            bw = max(6, int(round(wf * ref_side * 1.4)))
            bh = max(6, int(round(hf * ref_side * 1.4)))
            if bw >= W - 2 or bh >= H - 2:
                continue
            sx = max(3, int(round(bw * self.stride_frac)))
            sy = max(3, int(round(bh * self.stride_frac)))

            xs = np.arange(0, W - bw + 1, sx, dtype=int)
            ys = np.arange(0, H - bh + 1, sy, dtype=int)
            if len(xs) == 0 or len(ys) == 0:
                continue
            gy, gx = np.meshgrid(ys, xs, indexing="ij")
            y1 = gy.ravel()
            x1 = gx.ravel()
            y2 = y1 + bh
            x2 = x1 + bw

            # Inner box stats
            area_in = float(bw * bh)
            in_rgb = _box_sum_grid(ii_rgb, y1, x1, y2, x2) / area_in
            in_luma = _box_sum_grid(ii_luma, y1, x1, y2, x2) / area_in
            in_luma2 = _box_sum_grid(ii_luma2, y1, x1, y2, x2) / area_in
            in_std = np.sqrt(np.maximum(0.0, in_luma2 - in_luma * in_luma))

            # Context ring stats (outer box expanded by 0.5*bw, 0.5*bh)
            pad_x = max(3, bw // 2)
            pad_y = max(3, bh // 2)
            oy1 = np.maximum(0, y1 - pad_y)
            ox1 = np.maximum(0, x1 - pad_x)
            oy2 = np.minimum(H, y2 + pad_y)
            ox2 = np.minimum(W, x2 + pad_x)
            area_out = (oy2 - oy1) * (ox2 - ox1)
            area_ring = np.maximum(1.0, area_out - area_in)

            out_rgb_sum = _box_sum_grid(ii_rgb, oy1, ox1, oy2, ox2)
            ring_rgb = (out_rgb_sum - in_rgb * area_in) / area_ring[:, None]

            # Ring luminance std via integral images: suppresses building edges/clutter,
            # elevates isolated objects sitting on homogeneous road/sidewalk/grass!
            out_l_sum = _box_sum_grid(ii_luma, oy1, ox1, oy2, ox2)
            out_l2_sum = _box_sum_grid(ii_luma2, oy1, ox1, oy2, ox2)
            ring_l = (out_l_sum - in_luma * area_in) / area_ring
            ring_l2 = (out_l2_sum - in_luma2 * area_in) / area_ring
            ring_std = np.sqrt(np.maximum(0.0, ring_l2 - ring_l * ring_l))

            rgb_dist = np.linalg.norm(in_rgb - ring_rgb, axis=1)
            saliency = (rgb_dist + 0.15 * in_std) / (0.06 + 1.5 * ring_std)

            if self.dense_grid:
                keep_idx = np.arange(len(saliency))
            else:
                keep_idx = np.flatnonzero(saliency >= self.min_saliency)
                if len(keep_idx) > 30:
                    top_local = np.argpartition(saliency[keep_idx], -30)[-30:]
                    keep_idx = keep_idx[top_local]

            scale_list: list[tuple[float, tuple[float, float, float, float]]] = []
            for idx in keep_idx:
                sc = float(saliency[idx])
                box_orig = (
                    float(x1[idx] * inv_scale),
                    float(y1[idx] * inv_scale),
                    float(min(W_orig, x2[idx] * inv_scale)),
                    float(min(H_orig, y2[idx] * inv_scale)),
                )
                scale_list.append((sc, box_orig))
            scale_list.sort(key=lambda t: t[0], reverse=True)
            if scale_list:
                per_scale_cands.append(scale_list)

        # Round-robin across scales so every SDD object scale (Pedestrian -> Cart -> Car -> Bus)
        # gets balanced representation before spatial pre-NMS!
        interleaved: list[tuple[float, tuple[float, float, float, float]]] = []
        max_len = max((len(lst) for lst in per_scale_cands), default=0)
        for rank in range(max_len):
            for lst in per_scale_cands:
                if rank < len(lst):
                    interleaved.append(lst[rank])

        selected: list[Proposal] = []
        limit = len(interleaved) if self.dense_grid else self.max_proposals
        for sc, box in interleaved:
            if len(selected) >= limit:
                break
            if not self.dense_grid:
                if any(bbox_iou(box, prev.box) >= self.pre_nms_iou for prev in selected):
                    continue
            selected.append(
                Proposal(
                    box=box,
                    source="single_frame",
                    saliency=sc,
                    motion_features=None,
                )
            )
        return selected


class HybridProposalEngine:
    """Combines fast moving-object proposals with periodic static single-frame discovery."""

    def __init__(
        self,
        motion_engine: MotionProposalEngine,
        static_engine: SingleFrameProposalEngine,
        *,
        static_scan_interval: int = 8,
        overlap_suppress_iou: float = 0.30,
    ) -> None:
        self.motion_engine = motion_engine
        self.static_engine = static_engine
        self.static_scan_interval = max(1, int(static_scan_interval))
        self.overlap_suppress_iou = float(overlap_suppress_iou)

    def propose(
        self,
        frame_rgb: np.ndarray,
        *,
        step_index: int,
        existing_static_boxes: Sequence[tuple[float, float, float, float]] = (),
        active_moving_boxes: Sequence[tuple[float, float, float, float]] = (),
    ) -> tuple[list[Proposal], np.ndarray]:
        """Return fused ``(moving_proposals + uncovered_static_proposals, fg_norm)``."""
        mot_props, fg_norm = self.motion_engine.propose(frame_rgb)
        fused = list(mot_props)
        moving_guard = [mp.box for mp in mot_props] + list(active_moving_boxes)

        # Always re-verify known stationary track locations (cheap targeted check, no iterative drift!)
        for sbox in existing_static_boxes:
            if not any(bbox_iou(sbox, mb) >= self.overlap_suppress_iou for mb in moving_guard):
                fused.append(
                    Proposal(
                        box=sbox,
                        source="static_track",
                        saliency=0.5,
                        motion_features=None,
                    )
                )

        # Run full single-frame static discovery on step 0 and every static_scan_interval steps
        if step_index % self.static_scan_interval == 0:
            stat_props = self.static_engine.propose(frame_rgb)
            for sp in stat_props:
                if any(bbox_iou(sp.box, mb) >= 0.15 for mb in moving_guard):
                    continue
                if any(bbox_iou(sp.box, fp.box) >= self.overlap_suppress_iou for fp in fused):
                    continue
                fused.append(sp)

        return fused, fg_norm
