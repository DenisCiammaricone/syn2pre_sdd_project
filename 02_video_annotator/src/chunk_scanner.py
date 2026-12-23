"""Parallel Chunk-Based Pure-Syn²Pre Object Recognition & Smart SDD Reconstruction.

Splits high-resolution video frames into smaller overlapping chunks (e.g. 32x32,
64x64, 96x96, 128x128, 256x256, or multi-scale pyramids) at 100% native pixel
resolution so each chunk operates under local noise/contrast statistics without
disturbances from distant foliage, lighting gradients, or downsampling loss.

Key components (100% Pure ``synpre``, Zero Neural Networks):
1. ``build_chunk_grid``:
   Exact full-coverage overlapping tile partition with context halos so edge
   pixels are never lost and surround-ring features stay valid.
2. Parallel chunk scanning (``ProcessPoolExecutor`` persistent worker pool with
   ``ThreadPoolExecutor`` and ``sequential`` fallbacks):
   Each worker runs its own live ``BipolarOS`` instance loaded once per video and
   returns exact ``Core.ticks`` and ``Core.audit`` deltas for strict verification.
3. Smart cross-chunk reconstruction (``reconstruct_frame_detections``):
   - Maps local chunk detections back to original video coordinates.
   - Graph-based **border-fragment stitching** merges objects split across
     adjacent small chunks (e.g. a Car or tall Pedestrian spanning multiple 32x32
     or 64x64 chunks), followed by **global Syn²Pre re-verification & box
     refinement** on the stitched full-object box!
   - **Interior-quality-weighted Box Fusion (WBF)** + native **Syn²Pre
     ``Core.choose`` NMS** deduplicates overlapping tile views while preferring
     well-centered non-clipped detections.
4. Full video pipeline (``annotate_video_chunked``) + preprocessed education
   (``educate_preprocessed_sdd``):
   Integrates color-invariant preprocessing (``color_preprocess.py``) and
   ``Syn2PreTracker`` to emit exact 10-column SDD ``annotations.txt`` in original
   video coordinates.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .abruptness import compute_abruptness_scores, filter_annotations_by_alpha
from .color_preprocess import apply_color_perturbation, preprocess_frame
from .proposals import _binary_dilate, _binary_erode, _connected_components
from .sdd_format import (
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
from .sharp_change import _align_to_reference, _blur3, _grad_mag_diff, default_sharp_lag
from .syn2pre_bridge import Instruction, audit_snapshot, verify_no_neural_libraries
from .syn2pre_models import FeatureStandardizer, Syn2PreSDDModel, compute_box_regression_target
from .tracker import Detection, Syn2PreTracker
from .video_io import VideoReader, VideoWriter, render_annotated_frame
from .visual_features import extract_crop_and_surround

try:
    from scipy import ndimage as _scipy_ndimage
except Exception:
    _scipy_ndimage = None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class ChunkSpec:
    """Geometry of one overlapping image chunk and its context halo."""

    chunk_id: int
    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int
    hx0: int
    hy0: int
    hx1: int
    hy1: int
    chunk_size: int


@dataclass(slots=True)
class ChunkDetection:
    """Detection emitted by a single chunk before cross-chunk reconstruction."""

    box: tuple[float, float, float, float]           # Global original-video coords (x1, y1, x2, y2)
    p_object: float
    class_probs: np.ndarray                          # (6,)
    label: str
    energy: float
    source: str                                      # "chunk_sharp" | "chunk_static"
    chunk_id: int
    chunk_size: int
    chunk_box: tuple[int, int, int, int]             # (x0, y0, x1, y1)
    touches_left: bool
    touches_top: bool
    touches_right: bool
    touches_bottom: bool
    n_stitched: int = 1

    @property
    def n_borders_touched(self) -> int:
        return int(self.touches_left) + int(self.touches_top) + int(self.touches_right) + int(self.touches_bottom)

    @property
    def interior_weight(self) -> float:
        # Strongly prefer detections fully inside a chunk over edge-clipped fragments
        return float(self.p_object * (0.80 ** self.n_borders_touched))


@dataclass
class ChunkScanConfig:
    """Configuration for parallel chunked Syn²Pre object recognition."""

    chunk_sizes: tuple[int, ...] = (64,)             # e.g. (32,), (64,), (96,), (128,), (256,), or (64, 128)
    overlap_frac: float = 0.25                       # 25% overlap between adjacent chunks
    scan_mode: str = "chunk_sharp"                   # "chunk_sharp" | "chunk_static" | "chunk_hybrid"
    preprocess_method: str = "raw_rgb"               # see color_preprocess.PREPROCESS_METHODS
    test_color_perturbation: str = "none"            # optional unseen-color stress test on input frames
    n_workers: int = 4                               # 1 -> sequential; >1 -> parallel workers
    parallel_backend: str = "process"                # "process" | "thread" | "sequential"
    frame_stride: int = 5
    start_frame: int = 0
    max_frames: int | None = None
    sharp_lag: int | None = None                     # None -> auto (~0.40s)
    stabilize_camera: bool = True
    # Local chunk activity & noise gating
    min_sharp_thresh: float = 15.0                   # floor for local sharp change in a chunk
    local_mad_mult: float = 5.5                      # local noise rejection multiplier
    min_static_saliency: float = 0.14                # local center-vs-surround threshold in chunk_static
    max_cands_per_chunk: int = 3
    max_active_chunks_per_frame: int = 240           # cap top-salient active chunks for bounded latency
    # Syn²Pre acceptance & reconstruction thresholds
    obj_thresh: float = 0.48
    static_obj_thresh: float = 0.62
    stitched_obj_thresh: float = 0.44
    use_binary_gate: bool = False
    gate_thresh: float = 0.45
    ood_energy_mult: float = 1.85
    enable_stitching: bool = True
    stitch_border_gap_px: float = 6.0
    stitch_min_ortho_overlap: float = 0.32
    max_stitched_dim_px: float = 240.0
    nms_iou: float = 0.38
    wbf_iou: float = 0.45
    static_scan_interval: int = 6                    # used in chunk_hybrid mode
    # Tracker & output settings
    min_hits: int = 2
    max_occlusion_steps: int = 4
    match_max_dist_px: float = 55.0
    strict_confirm: bool = False
    max_occ_frac: float = 0.60
    abruptness_alpha: float = 0.0
    interpolate_skipped: bool = True
    render_video: bool = False
    draw_gt_overlay: bool = False
    draw_chunk_grid: bool = False


# ---------------------------------------------------------------------------
# Model serialization helpers (for fast persistent multiprocessing workers)
# ---------------------------------------------------------------------------

def serialize_model_payload(model: Syn2PreSDDModel) -> dict:
    """Serialize an in-memory ``Syn2PreSDDModel`` into a plain picklable dict."""
    return {
        "metadata": dict(model.metadata),
        "ref_diag": model.ref_diag,
        "visual_scaler": None if model.visual_scaler is None else model.visual_scaler.dump(),
        "kinematic_scaler": None if model.kinematic_scaler is None else model.kinematic_scaler.dump(),
        "gate_scaler": None if model.gate_scaler is None else model.gate_scaler.dump(),
        "instructions": {name: instr.dump() for name, instr in model.os.instructions.items()},
    }


def deserialize_model_payload(payload: dict) -> Syn2PreSDDModel:
    """Reconstruct a live ``Syn2PreSDDModel`` inside a worker process or thread."""
    meta = payload.get("metadata", {})
    model = Syn2PreSDDModel(
        kernel_mode=meta.get("kernel_mode", "compat"),
        input_domain=meta.get("input_domain", "rgb"),
        visual_t0=meta.get("visual_t0", 1.2),
        kinematic_t0=meta.get("kinematic_t0", 1.0),
        gate_t0=meta.get("gate_t0", 1.1),
        n_learned_filters=meta.get("n_learned_filters", 8),
        enable_box_refinement=meta.get("enable_box_refinement", True),
    )
    model.metadata = dict(meta)
    model.ref_diag = payload.get("ref_diag")
    if payload.get("visual_scaler") is not None:
        model.visual_scaler = FeatureStandardizer.load(payload["visual_scaler"])
    if payload.get("kinematic_scaler") is not None:
        model.kinematic_scaler = FeatureStandardizer.load(payload["kinematic_scaler"])
    if payload.get("gate_scaler") is not None:
        model.gate_scaler = FeatureStandardizer.load(payload["gate_scaler"])
    model.os.instructions.clear()
    for _, idict in payload.get("instructions", {}).items():
        model.os.install(Instruction.load(idict))
    return model


# ---------------------------------------------------------------------------
# Chunk Grid Builder
# ---------------------------------------------------------------------------

def build_chunk_grid(
    H: int,
    W: int,
    chunk_size: int,
    *,
    overlap_frac: float = 0.25,
    halo_px: int | None = None,
    id_offset: int = 0,
) -> list[ChunkSpec]:
    """Build an exact full-coverage overlapping chunk grid covering ``(H, W)``."""
    cs = max(16, int(chunk_size))
    ov = float(np.clip(overlap_frac, 0.0, 0.75))
    stride = max(8, int(round(cs * (1.0 - ov))))
    halo = max(10, min(32, cs // 2)) if halo_px is None else max(4, int(halo_px))

    def _axis_starts(length: int, tile: int, step: int) -> list[int]:
        if length <= tile:
            return [0]
        starts = list(range(0, length - tile + 1, step))
        if starts[-1] + tile < length:
            starts.append(length - tile)
        return starts

    ys = _axis_starts(H, cs, stride)
    xs = _axis_starts(W, cs, stride)

    chunks: list[ChunkSpec] = []
    cid = id_offset
    for r, y0 in enumerate(ys):
        y1 = min(H, y0 + cs)
        hy0 = max(0, y0 - halo)
        hy1 = min(H, y1 + halo)
        for c, x0 in enumerate(xs):
            x1 = min(W, x0 + cs)
            hx0 = max(0, x0 - halo)
            hx1 = min(W, x1 + halo)
            chunks.append(
                ChunkSpec(
                    chunk_id=cid,
                    row=r,
                    col=c,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    hx0=hx0,
                    hy0=hy0,
                    hx1=hx1,
                    hy1=hy1,
                    chunk_size=cs,
                )
            )
            cid += 1
    return chunks


# ---------------------------------------------------------------------------
# Fast Native-Resolution Aligned 3-Frame Sharp Tensor (Pointwise)
# ---------------------------------------------------------------------------

def compute_native_sharp_maps(
    frame_prev: np.ndarray,
    frame_curr: np.ndarray,
    frame_next: np.ndarray,
    *,
    align: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute native-resolution 3-frame sharp-change tensor ``[S_rgb, S_edge, S_coh]``.

    Returns ``(tensor_u8, sharp_map_f32, valid_border_mask)`` at 100% native
    ``(H, W)`` pixel resolution (zero downsampling loss for tiny SDD objects!).
    """
    H, W = frame_curr.shape[:2]
    fp, fc, fn = frame_prev, frame_curr, frame_next
    border = 0
    if align:
        # Estimate sub-pixel translational jitter on a fast downsampled gray view, then warp full frame
        ds = 2 if max(H, W) >= 900 else 1
        try:
            import cv2

            ref_g = cv2.cvtColor(fc[::ds, ::ds], cv2.COLOR_RGB2GRAY).astype(np.float32)
            g_p = cv2.cvtColor(fp[::ds, ::ds], cv2.COLOR_RGB2GRAY).astype(np.float32)
            g_n = cv2.cvtColor(fn[::ds, ::ds], cv2.COLOR_RGB2GRAY).astype(np.float32)
            (dx1, dy1), _ = cv2.phaseCorrelate(ref_g, g_p)
            (dx2, dy2), _ = cv2.phaseCorrelate(ref_g, g_n)
            dx1, dy1 = float(dx1 * ds), float(dy1 * ds)
            dx2, dy2 = float(dx2 * ds), float(dy2 * ds)
            max_s = 20.0
            if np.isfinite(dx1) and np.isfinite(dy1) and abs(dx1) <= max_s and abs(dy1) <= max_s:
                if abs(dx1) >= 0.1 or abs(dy1) >= 0.1:
                    M1 = np.float32([[1.0, 0.0, -dx1], [0.0, 1.0, -dy1]])
                    fp = cv2.warpAffine(fp, M1, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    border = max(border, int(np.ceil(max(abs(dx1), abs(dy1)))) + 2)
            if np.isfinite(dx2) and np.isfinite(dy2) and abs(dx2) <= max_s and abs(dy2) <= max_s:
                if abs(dx2) >= 0.1 or abs(dy2) >= 0.1:
                    M2 = np.float32([[1.0, 0.0, -dx2], [0.0, 1.0, -dy2]])
                    fn = cv2.warpAffine(fn, M2, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    border = max(border, int(np.ceil(max(abs(dx2), abs(dy2)))) + 2)
        except Exception:
            ref_g = fc.mean(axis=2).astype(np.float32)
            fp, sx1, sy1 = _align_to_reference(fp, ref_g, max_shift=14.0)
            fn, sx2, sy2 = _align_to_reference(fn, ref_g, max_shift=14.0)
            border = max(border, int(np.ceil(max(sx1, sy1, sx2, sy2))) + 2)

    ip = _blur3(fp.astype(np.float32))
    ic = _blur3(fc.astype(np.float32))
    in_ = _blur3(fn.astype(np.float32))

    # Symmetric 3-frame RGB difference (eliminates ghost trails from t-Δ and t+Δ)
    dm_rgb = np.sqrt(np.sum((ic - ip) ** 2, axis=2))
    dp_rgb = np.sqrt(np.sum((ic - in_) ** 2, axis=2))
    s_rgb = np.minimum(dm_rgb, dp_rgb)

    # Symmetric edge gradient difference
    gm = _grad_mag_diff(ic, ip)
    gp = _grad_mag_diff(ic, in_)
    s_edge = np.minimum(gm, gp)

    # Temporal sign-coherence channel
    coh = np.minimum(dm_rgb, dp_rgb) / (np.maximum(dm_rgb, dp_rgb) + np.float32(6.0))
    sharp_map = (s_rgb + np.float32(0.85) * s_edge) * (np.float32(0.45) + np.float32(0.55) * coh)

    valid = np.ones((H, W), dtype=bool)
    if border > 0 and border * 2 < min(H, W):
        valid[:border, :] = False
        valid[-border:, :] = False
        valid[:, :border] = False
        valid[:, -border:] = False
        sharp_map = np.where(valid, sharp_map, 0.0)

    c0 = np.clip(s_rgb * 2.2, 0.0, 255.0).astype(np.uint8)
    c1 = np.clip(s_edge * 3.5, 0.0, 255.0).astype(np.uint8)
    c2 = np.clip(coh * s_rgb * 2.5, 0.0, 255.0).astype(np.uint8)
    tensor_u8 = np.stack([c0, c1, c2], axis=-1)
    return tensor_u8, sharp_map.astype(np.float32), valid


# ---------------------------------------------------------------------------
# Per-Chunk Candidate Extraction & Live Syn²Pre Scoring (Worker-Safe!)
# ---------------------------------------------------------------------------

def _extract_sharp_candidates_in_chunk(
    sharp_halo: np.ndarray,
    *,
    lx0: int,
    ly0: int,
    cw: int,
    ch: int,
    min_thresh: float,
    local_mad_mult: float,
    max_cands: int,
) -> list[tuple[tuple[int, int, int, int], tuple[float, float, float], float]]:
    """Find local moving object boxes strictly using chunk+halo noise statistics.

    Returns list of ``((bx1, by1, bx2, by2) in halo coords, motion_features, saliency)``.
    """
    inner = sharp_halo[ly0 : ly0 + ch, lx0 : lx0 + cw]
    peak = float(inner.max())
    if peak < min_thresh:
        return []

    # Local noise floor anchored on low quantile (p25) of halo so an object filling >50%
    # of a small 32x32 chunk NEVER suppresses itself, while noisy foliage halos still
    # raise their own local threshold without polluting other chunks!
    p25 = float(np.percentile(sharp_halo, 25))
    p50 = float(np.median(sharp_halo))
    base_noise = min(p25, p50)
    low_vals = sharp_halo[sharp_halo <= p50 + 1e-3]
    loc_mad = float(np.median(np.abs(low_vals - base_noise))) + 0.5 if low_vals.size else 1.0
    loc_thresh = max(float(min_thresh), base_noise + float(local_mad_mult) * 1.4826 * loc_mad)
    if peak < loc_thresh:
        return []

    mask = inner >= loc_thresh
    # Light 1px close to bridge split pixels on small objects
    if int(mask.sum()) >= 4:
        mask = _binary_erode(_binary_dilate(mask, 1), 1)
    labels, n_comp = _connected_components(mask)
    if n_comp == 0:
        return []

    fg_norm_halo = np.clip(sharp_halo / max(loc_thresh * 2.4, 1.0), 0.0, 1.0)
    min_dim = 5 if min(cw, ch) <= 48 else 8
    min_area = 18 if min(cw, ch) <= 48 else 36

    cands: list[tuple[float, tuple[int, int, int, int], tuple[float, float, float]]] = []
    slices = _scipy_ndimage.find_objects(labels) if _scipy_ndimage is not None else None
    for cid in range(1, n_comp + 1):
        if slices is not None:
            sl = slices[cid - 1]
            if sl is None:
                continue
            y1i, y2i = sl[0].start, sl[0].stop
            x1i, x2i = sl[1].start, sl[1].stop
        else:
            ys, xs = np.nonzero(labels == cid)
            if len(ys) == 0:
                continue
            y1i, y2i = int(ys.min()), int(ys.max()) + 1
            x1i, x2i = int(xs.min()), int(xs.max()) + 1

        bw, bh = x2i - x1i, y2i - y1i
        if bw < min_dim and bh < min_dim:
            continue
        if bw * bh < min_area:
            continue

        # Gentle padding within chunk bounds
        pad = 2 if min(cw, ch) <= 48 else 3
        bx1 = max(0, x1i - pad)
        by1 = max(0, y1i - pad)
        bx2 = min(cw, x2i + pad)
        by2 = min(ch, y2i + pad)

        # Convert to halo coordinates
        hx1, hy1, hx2, hy2 = lx0 + bx1, ly0 + by1, lx0 + bx2, ly0 + by2
        patch_fg = fg_norm_halo[hy1:hy2, hx1:hx2]
        m_energy = float(patch_fg.mean())
        fg_fill = float((patch_fg >= 0.25).mean())

        # Surround ring in halo
        hh, hw = fg_norm_halo.shape
        rx1 = max(0, hx1 - max(4, (hx2 - hx1) // 2))
        ry1 = max(0, hy1 - max(4, (hy2 - hy1) // 2))
        rx2 = min(hw, hx2 + max(4, (hx2 - hx1) // 2))
        ry2 = min(hh, hy2 + max(4, (hy2 - hy1) // 2))
        outer = fg_norm_halo[ry1:ry2, rx1:rx2]
        ring_sum = float(outer.sum()) - float(patch_fg.sum())
        ring_cnt = max(1, outer.size - patch_fg.size)
        m_vs_surr = float(m_energy - ring_sum / ring_cnt)

        pk_fg = float(patch_fg.max())
        sal = 0.50 * pk_fg + 0.35 * m_energy + 0.15 * fg_fill
        cands.append((sal, (hx1, hy1, hx2, hy2), (m_energy, fg_fill, m_vs_surr)))

    cands.sort(key=lambda t: t[0], reverse=True)
    return [(box, mf, sal) for sal, box, mf in cands[:max_cands]]


def _extract_static_candidates_in_chunk(
    proc_halo: np.ndarray,
    *,
    lx0: int,
    ly0: int,
    cw: int,
    ch: int,
    min_saliency: float,
    max_cands: int,
) -> list[tuple[tuple[int, int, int, int], None, float]]:
    """Zero-temporal local center-vs-surround candidate extraction inside one chunk."""
    f = proc_halo.astype(np.float32) / 255.0
    # Local surround background estimate from the halo outer border
    hh, hw = f.shape[:2]
    border_mask = np.ones((hh, hw), dtype=bool)
    border_mask[ly0 : ly0 + ch, lx0 : lx0 + cw] = False
    bg_pixels = f[border_mask] if border_mask.any() else f.reshape(-1, 3)
    bg_med = np.median(bg_pixels, axis=0)
    bg_mad = float(np.median(np.linalg.norm(bg_pixels - bg_med[None, :], axis=1))) + 0.04

    inner = f[ly0 : ly0 + ch, lx0 : lx0 + cw]
    dist_map = np.linalg.norm(inner - bg_med[None, None, :], axis=2)
    sal_map = dist_map / (0.08 + 1.4 * bg_mad)
    peak_sal = float(sal_map.max())
    if peak_sal < min_saliency:
        return []

    # Adaptive local threshold within the chunk
    thresh = max(float(min_saliency), float(np.percentile(sal_map, 72)) * 1.15)
    mask = sal_map >= thresh
    if int(mask.sum()) < 16:
        return []
    mask = _binary_erode(_binary_dilate(mask, 1), 1)
    labels, n_comp = _connected_components(mask)
    if n_comp == 0:
        return []

    min_dim = 8 if min(cw, ch) <= 48 else 12
    cands: list[tuple[float, tuple[int, int, int, int]]] = []
    slices = _scipy_ndimage.find_objects(labels) if _scipy_ndimage is not None else None
    for cid in range(1, n_comp + 1):
        if slices is not None:
            sl = slices[cid - 1]
            if sl is None:
                continue
            y1i, y2i = sl[0].start, sl[0].stop
            x1i, x2i = sl[1].start, sl[1].stop
        else:
            ys, xs = np.nonzero(labels == cid)
            if len(ys) == 0:
                continue
            y1i, y2i = int(ys.min()), int(ys.max()) + 1
            x1i, x2i = int(xs.min()), int(xs.max()) + 1

        bw, bh = x2i - x1i, y2i - y1i
        if bw < min_dim or bh < min_dim:
            continue
        pad = 2 if min(cw, ch) <= 48 else 4
        bx1 = max(0, x1i - pad)
        by1 = max(0, y1i - pad)
        bx2 = min(cw, x2i + pad)
        by2 = min(ch, y2i + pad)
        sc = float(sal_map[by1:by2, bx1:bx2].mean())
        cands.append((sc, (lx0 + bx1, ly0 + by1, lx0 + bx2, ly0 + by2)))

    cands.sort(key=lambda t: t[0], reverse=True)
    return [(box, None, sc) for sc, box in cands[:max_cands]]


# Persistent per-worker model state (populated once per ProcessPoolExecutor worker)
_WORKER_MODEL: Syn2PreSDDModel | None = None


def _init_chunk_worker(model_payload: dict) -> None:
    """Initialize a persistent worker process with its own live ``Syn2PreSDDModel``."""
    global _WORKER_MODEL
    _WORKER_MODEL = deserialize_model_payload(model_payload)


def _score_chunk_task(model: Syn2PreSDDModel, task: dict) -> tuple[list[dict], int]:
    """Run local candidate extraction + live Syn²Pre scoring on a single chunk task."""
    x0, y0, x1, y1 = task["chunk_box"]
    hx0, hy0 = task["halo_origin"]
    cw, ch = x1 - x0, y1 - y0
    lx0, ly0 = x0 - hx0, y0 - hy0
    mode = task["mode"]
    orig_hw = task["orig_hw"]
    cs = task["chunk_size"]

    if mode == "chunk_sharp":
        cands = _extract_sharp_candidates_in_chunk(
            task["sharp_halo"],
            lx0=lx0,
            ly0=ly0,
            cw=cw,
            ch=ch,
            min_thresh=task["min_sharp_thresh"],
            local_mad_mult=task["local_mad_mult"],
            max_cands=task["max_cands"],
        )
        obj_thresh = float(task["obj_thresh"])
        src_img = task["tensor_halo"] if model.input_domain == "sharp_diff" else task["proc_halo"]
    else:
        cands = _extract_static_candidates_in_chunk(
            task["proc_halo"],
            lx0=lx0,
            ly0=ly0,
            cw=cw,
            ch=ch,
            min_saliency=task["min_static_saliency"],
            max_cands=task["max_cands"],
        )
        obj_thresh = float(task["static_obj_thresh"])
        src_img = task["proc_halo"]

    if not cands:
        return [], 0

    dets: list[dict] = []
    use_gate = bool(task["use_binary_gate"]) and model.has_objectness_gate()
    gate_thresh = float(task["gate_thresh"])
    ood_mult = float(task["ood_energy_mult"])
    border_tol = 2

    for hbox, mfeat, sal in cands:
        # Global original-video coordinates
        gx1 = float(hx0 + hbox[0])
        gy1 = float(hy0 + hbox[1])
        gx2 = float(hx0 + hbox[2])
        gy2 = float(hy0 + hbox[3])
        gbox = (gx1, gy1, gx2, gy2)

        # Border-touch flags relative to the chunk interior [lx0..lx0+cw, ly0..ly0+ch]
        t_left = (hbox[0] - lx0) <= border_tol
        t_top = (hbox[1] - ly0) <= border_tol
        t_right = (lx0 + cw - hbox[2]) <= border_tol
        t_bottom = (ly0 + ch - hbox[3]) <= border_tol
        is_clipped = t_left or t_top or t_right or t_bottom

        # Do not let box refinement expand clipped fragments wildly before cross-chunk stitching
        pred, raw_feat = model.score_box(
            src_img,
            gbox,
            motion_features=mfeat,
            refine_box=False if is_clipped else None,
            crop_source_rgb=src_img,
            crop_box_override=hbox,
            orig_hw=orig_hw,
            return_raw_feat=True,
        )

        eff_p = pred.p_object
        if use_gate:
            # Lightweight local physical cues when binary gate is active
            cues = (0.72, float(np.log1p(sal * 8.0)), min(1.0, sal), 1.0)
            p_gate, _, e_ratio = model.score_objectness_gate(raw_feat, cues)
            if p_gate < gate_thresh or e_ratio > ood_mult:
                continue
            eff_p = min(pred.p_object, p_gate)

        # Slightly relax acceptance on border-clipped fragments so cross-chunk stitching
        # can assemble multi-chunk objects (cars/tall bikers in 32x32 chunks) and then
        # globally re-verify the complete assembled box via Syn²Pre!
        eff_thresh = obj_thresh * 0.78 if (is_clipped and task["enable_stitching"]) else obj_thresh
        if eff_p >= eff_thresh:
            dets.append(
                {
                    "box": pred.refined_box,
                    "p_object": float(eff_p),
                    "class_probs": pred.class_probs.tolist(),
                    "label": pred.label,
                    "energy": float(pred.energy),
                    "source": mode,
                    "chunk_id": int(task["chunk_id"]),
                    "chunk_size": int(cs),
                    "chunk_box": (int(x0), int(y0), int(x1), int(y1)),
                    "touches_left": bool(t_left),
                    "touches_top": bool(t_top),
                    "touches_right": bool(t_right),
                    "touches_bottom": bool(t_bottom),
                }
            )
    return dets, len(cands)


def _scan_chunk_batch_process_worker(batch_tasks: list[dict]) -> dict:
    """Top-level picklable batch worker executed inside ``ProcessPoolExecutor``."""
    assert _WORKER_MODEL is not None, "Worker model not initialized"
    ticks_before = int(_WORKER_MODEL.os.core.ticks)
    audit_before = dict(_WORKER_MODEL.os.core.audit)

    all_dets: list[dict] = []
    n_props = 0
    for task in batch_tasks:
        dets, nc = _score_chunk_task(_WORKER_MODEL, task)
        all_dets.extend(dets)
        n_props += nc

    ticks_delta = int(_WORKER_MODEL.os.core.ticks) - ticks_before
    audit_delta = {
        k: int(v) - int(audit_before.get(k, 0))
        for k, v in _WORKER_MODEL.os.core.audit.items()
        if int(v) - int(audit_before.get(k, 0)) > 0
    }
    return {
        "detections": all_dets,
        "proposals": n_props,
        "ticks_delta": ticks_delta,
        "audit_delta": audit_delta,
    }


def _scan_chunk_batch_thread_worker(model_payload: dict, batch_tasks: list[dict]) -> dict:
    """Thread-safe batch worker using an isolated ``BipolarOS`` instance per batch."""
    local_model = deserialize_model_payload(model_payload)
    ticks_before = int(local_model.os.core.ticks)
    audit_before = dict(local_model.os.core.audit)

    all_dets: list[dict] = []
    n_props = 0
    for task in batch_tasks:
        dets, nc = _score_chunk_task(local_model, task)
        all_dets.extend(dets)
        n_props += nc

    ticks_delta = int(local_model.os.core.ticks) - ticks_before
    audit_delta = {
        k: int(v) - int(audit_before.get(k, 0))
        for k, v in local_model.os.core.audit.items()
        if int(v) - int(audit_before.get(k, 0)) > 0
    }
    return {
        "detections": all_dets,
        "proposals": n_props,
        "ticks_delta": ticks_delta,
        "audit_delta": audit_delta,
    }


def _dict_to_chunk_det(d: dict) -> ChunkDetection:
    return ChunkDetection(
        box=(float(d["box"][0]), float(d["box"][1]), float(d["box"][2]), float(d["box"][3])),
        p_object=float(d["p_object"]),
        class_probs=np.asarray(d["class_probs"], dtype=np.float64),
        label=str(d["label"]),
        energy=float(d["energy"]),
        source=str(d["source"]),
        chunk_id=int(d["chunk_id"]),
        chunk_size=int(d["chunk_size"]),
        chunk_box=tuple(int(v) for v in d["chunk_box"]),
        touches_left=bool(d["touches_left"]),
        touches_top=bool(d["touches_top"]),
        touches_right=bool(d["touches_right"]),
        touches_bottom=bool(d["touches_bottom"]),
    )


# ---------------------------------------------------------------------------
# Smart Cross-Chunk Reconstruction (Border Stitching + Global Syn²Pre Re-Verify + WBF/NMS)
# ---------------------------------------------------------------------------

def _fragments_should_stitch(
    a: ChunkDetection,
    b: ChunkDetection,
    *,
    border_gap_px: float = 6.0,
    min_ortho_overlap: float = 0.32,
) -> bool:
    """Return True iff two detections from different chunks are split fragments of one object."""
    if a.chunk_id == b.chunk_id:
        return False

    ax1, ay1, ax2, ay2 = a.box
    bx1, by1, bx2, by2 = b.box
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)

    inter_x = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_y = max(0.0, min(ay2, by2) - max(ay1, by1))
    ov_x = inter_x / max(1.0, min(aw, bw))
    ov_y = inter_y / max(1.0, min(ah, bh))

    # Case 1: Horizontal border abutment (A touches right & B touches left, or vice versa)
    gap_lr = abs(bx1 - ax2)
    if a.touches_right and b.touches_left and gap_lr <= border_gap_px and ov_y >= min_ortho_overlap:
        return True
    gap_rl = abs(ax1 - bx2)
    if b.touches_right and a.touches_left and gap_rl <= border_gap_px and ov_y >= min_ortho_overlap:
        return True

    # Case 2: Vertical border abutment (A touches bottom & B touches top, or vice versa)
    gap_tb = abs(by1 - ay2)
    if a.touches_bottom and b.touches_top and gap_tb <= border_gap_px and ov_x >= min_ortho_overlap:
        return True
    gap_bt = abs(ay1 - by2)
    if b.touches_bottom and a.touches_top and gap_bt <= border_gap_px and ov_x >= min_ortho_overlap:
        return True

    # Case 3: Overlapping adjacent chunks where at least one detection is clipped at a chunk border
    if (a.n_borders_touched > 0 or b.n_borders_touched > 0) and inter_x > 0.0 and inter_y > 0.0:
        inter_area = inter_x * inter_y
        min_area = max(1.0, min(aw * ah, bw * bh))
        if inter_area / min_area >= 0.35:
            return True

    return False


def reconstruct_frame_detections(
    model: Syn2PreSDDModel,
    chunk_dets: Sequence[ChunkDetection],
    *,
    global_img_rgb: np.ndarray,
    sharp_tensor_u8: np.ndarray | None = None,
    sharp_map_f32: np.ndarray | None = None,
    enable_stitching: bool = True,
    stitch_border_gap_px: float = 6.0,
    stitch_min_ortho_overlap: float = 0.32,
    max_stitched_dim_px: float = 240.0,
    stitched_obj_thresh: float = 0.44,
    obj_thresh: float = 0.48,
    nms_iou: float = 0.38,
    wbf_iou: float = 0.45,
) -> tuple[list[Detection], dict]:
    """Smartly reconstruct full-frame detections in original video coordinates.

    Pipeline:
      1. Build cross-chunk border-fragment adjacency graph & merge split parts
         of multi-chunk objects (critical for 32x32 / 64x64 chunks!).
      2. Re-score & refine every stitched multi-fragment box ONCE globally via
         live ``Syn2Pre.score_box`` at true full-object scale.
      3. Rank remaining candidates by interior-centering quality weight and run
         native Syn²Pre ``Core.choose`` NMS + Confidence-Weighted Box Fusion.
    """
    if not chunk_dets:
        return [], {"raw_chunk_dets": 0, "stitched_groups": 0, "final_dets": 0}

    H, W = global_img_rgb.shape[:2]
    dets_list = list(chunk_dets)
    stitched_groups = 0
    post_stitch: list[ChunkDetection] = []

    if enable_stitching and len(dets_list) >= 2:
        n = len(dets_list)
        adj: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if _fragments_should_stitch(
                    dets_list[i],
                    dets_list[j],
                    border_gap_px=stitch_border_gap_px,
                    min_ortho_overlap=stitch_min_ortho_overlap,
                ):
                    adj[i].append(j)
                    adj[j].append(i)

        visited = [False] * n
        score_src = sharp_tensor_u8 if (model.input_domain == "sharp_diff" and sharp_tensor_u8 is not None) else global_img_rgb

        for i in range(n):
            if visited[i]:
                continue
            comp: list[int] = []
            stack = [i]
            visited[i] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append(v)

            if len(comp) == 1:
                d0 = dets_list[comp[0]]
                # Reject weak border-only fragments that never stitched into anything
                if d0.n_borders_touched == 0 or d0.p_object >= obj_thresh:
                    post_stitch.append(d0)
                continue

            # Multi-fragment component: build union box and check realistic SDD bounds
            frags = [dets_list[k] for k in comp]
            ux1 = min(f.box[0] for f in frags)
            uy1 = min(f.box[1] for f in frags)
            ux2 = max(f.box[2] for f in frags)
            uy2 = max(f.box[3] for f in frags)
            uw, uh = ux2 - ux1, uy2 - uy1

            if uw <= max_stitched_dim_px and uh <= max_stitched_dim_px:
                # Re-verify unified stitched box LIVE via Syn²Pre at true full-object scale!
                mfeat = None
                if sharp_map_f32 is not None and frags[0].source == "chunk_sharp":
                    ix1, iy1 = int(np.clip(np.floor(ux1), 0, W - 1)), int(np.clip(np.floor(uy1), 0, H - 1))
                    ix2, iy2 = int(np.clip(np.ceil(ux2), ix1 + 1, W)), int(np.clip(np.ceil(uy2), iy1 + 1, H))
                    patch = sharp_map_f32[iy1:iy2, ix1:ix2]
                    fg_n = np.clip(patch / 38.0, 0.0, 1.0)
                    me = float(fg_n.mean()) if fg_n.size else 0.0
                    ff = float((fg_n >= 0.25).mean()) if fg_n.size else 0.0
                    mfeat = (me, ff, me * 0.5)

                ubox = (float(ux1), float(uy1), float(ux2), float(uy2))
                pred = model.score_box(
                    score_src,
                    ubox,
                    motion_features=mfeat,
                    refine_box=True,
                    orig_hw=(H, W),
                )
                if pred.p_object >= stitched_obj_thresh:
                    stitched_groups += 1
                    # Fuse global re-verified posterior with fragment posterior
                    frag_p = np.mean([f.class_probs * max(f.p_object, 0.2) for f in frags], axis=0)
                    frag_p = frag_p / max(float(frag_p.sum()), 1e-12)
                    fused_cls = 0.72 * pred.class_probs + 0.28 * frag_p
                    fused_cls /= max(float(fused_cls.sum()), 1e-12)
                    best_lbl = CLASS_NAMES[int(np.argmax(fused_cls))]
                    post_stitch.append(
                        ChunkDetection(
                            box=pred.refined_box,
                            p_object=float(pred.p_object),
                            class_probs=fused_cls,
                            label=best_lbl,
                            energy=float(pred.energy),
                            source=frags[0].source,
                            chunk_id=-1,
                            chunk_size=max(f.chunk_size for f in frags),
                            chunk_box=(int(ux1), int(uy1), int(ux2), int(uy2)),
                            touches_left=False,
                            touches_top=False,
                            touches_right=False,
                            touches_bottom=False,
                            n_stitched=len(frags),
                        )
                    )
                    continue

            # Fallback if union was too huge or rejected: keep strong individual fragments
            for f in frags:
                if f.p_object >= obj_thresh:
                    post_stitch.append(f)
    else:
        post_stitch = [d for d in dets_list if d.p_object >= obj_thresh]

    if not post_stitch:
        return [], {
            "raw_chunk_dets": len(dets_list),
            "stitched_groups": stitched_groups,
            "final_dets": 0,
        }

    # Native Syn²Pre Core.choose NMS ranked by interior-centering quality weight
    boxes = [d.box for d in post_stitch]
    weights = [d.interior_weight for d in post_stitch]
    keep_idx = model.nms_syn2pre(boxes, weights, iou_threshold=nms_iou)

    # Confidence-Weighted Box Fusion (WBF) for suppressed high-overlap duplicates
    final_dets: list[Detection] = []
    for wi in keep_idx:
        win = post_stitch[wi]
        cluster = [win]
        for j, cand in enumerate(post_stitch):
            if j == wi:
                continue
            if bbox_iou(win.box, cand.box) >= wbf_iou:
                cluster.append(cand)

        if len(cluster) == 1:
            fused_box = win.box
            fused_probs = win.class_probs
            fused_p = win.p_object
        else:
            ws = np.array([max(c.interior_weight, 1e-4) for c in cluster], dtype=np.float64)
            ws /= ws.sum()
            b_arr = np.array([c.box for c in cluster], dtype=np.float64)
            fb = (b_arr * ws[:, None]).sum(axis=0)
            fused_box = (
                float(np.clip(fb[0], 0.0, W - 2.0)),
                float(np.clip(fb[1], 0.0, H - 2.0)),
                float(np.clip(fb[2], fb[0] + 2.0, W)),
                float(np.clip(fb[3], fb[1] + 2.0, H)),
            )
            p_arr = np.array([c.class_probs for c in cluster], dtype=np.float64)
            fused_probs = (p_arr * ws[:, None]).sum(axis=0)
            fused_probs /= max(float(fused_probs.sum()), 1e-12)
            fused_p = float(max(c.p_object for c in cluster))

        lbl = CLASS_NAMES[int(np.argmax(fused_probs))]
        src_mapped = "sharp_diff" if win.source == "chunk_sharp" else "single_frame"
        final_dets.append(
            Detection(
                box=fused_box,
                p_object=fused_p,
                class_probs=fused_probs,
                label=lbl,
                source=src_mapped,
            )
        )

    return final_dets, {
        "raw_chunk_dets": len(dets_list),
        "stitched_groups": stitched_groups,
        "post_stitch_dets": len(post_stitch),
        "final_dets": len(final_dets),
    }


# ---------------------------------------------------------------------------
# Single-Frame Parallel Chunk Scanner
# ---------------------------------------------------------------------------

def _select_active_chunk_tasks(
    chunks: Sequence[ChunkSpec],
    *,
    proc_frame: np.ndarray,
    sharp_tensor_u8: np.ndarray | None,
    sharp_map_f32: np.ndarray | None,
    mode: str,
    cfg: ChunkScanConfig,
    need_tensor_halo: bool,
) -> list[dict]:
    """Fast vectorized pre-filter selecting non-empty chunks to dispatch to workers."""
    H, W = proc_frame.shape[:2]
    scored: list[tuple[float, ChunkSpec]] = []

    if mode == "chunk_sharp":
        assert sharp_map_f32 is not None
        for ch in chunks:
            sub = sharp_map_f32[ch.y0 : ch.y1, ch.x0 : ch.x1]
            pk = float(sub.max())
            if pk >= cfg.min_sharp_thresh:
                scored.append((pk, ch))
    else:
        # Fast local variance/contrast pre-filter for single-frame chunk scanning
        f_gray = proc_frame.mean(axis=2, dtype=np.float32) * (1.0 / 255.0)
        for ch in chunks:
            inner = f_gray[ch.y0 : ch.y1, ch.x0 : ch.x1]
            halo = f_gray[ch.hy0 : ch.hy1, ch.hx0 : ch.hx1]
            # Difference between inner peak contrast & halo median + internal texture
            h_med = float(np.median(halo))
            pk_diff = float(np.max(np.abs(inner - h_med)))
            in_std = float(inner.std())
            sal_est = pk_diff + 0.4 * in_std
            if sal_est >= cfg.min_static_saliency * 0.65:
                scored.append((sal_est, ch))

    if not scored:
        return []

    scored.sort(key=lambda t: t[0], reverse=True)
    if cfg.max_active_chunks_per_frame > 0 and len(scored) > cfg.max_active_chunks_per_frame:
        scored = scored[: cfg.max_active_chunks_per_frame]

    tasks: list[dict] = []
    for _, ch in scored:
        t: dict = {
            "chunk_id": ch.chunk_id,
            "chunk_size": ch.chunk_size,
            "chunk_box": (ch.x0, ch.y0, ch.x1, ch.y1),
            "halo_origin": (ch.hx0, ch.hy0),
            "orig_hw": (H, W),
            "mode": mode,
            "min_sharp_thresh": cfg.min_sharp_thresh,
            "local_mad_mult": cfg.local_mad_mult,
            "min_static_saliency": cfg.min_static_saliency,
            "max_cands": cfg.max_cands_per_chunk,
            "obj_thresh": cfg.obj_thresh,
            "static_obj_thresh": cfg.static_obj_thresh,
            "use_binary_gate": cfg.use_binary_gate,
            "gate_thresh": cfg.gate_thresh,
            "ood_energy_mult": cfg.ood_energy_mult,
            "enable_stitching": cfg.enable_stitching,
        }
        if mode == "chunk_sharp":
            assert sharp_map_f32 is not None
            t["sharp_halo"] = sharp_map_f32[ch.hy0 : ch.hy1, ch.hx0 : ch.hx1].copy()
            if need_tensor_halo:
                assert sharp_tensor_u8 is not None
                t["tensor_halo"] = sharp_tensor_u8[ch.hy0 : ch.hy1, ch.hx0 : ch.hx1].copy()
            else:
                t["proc_halo"] = proc_frame[ch.hy0 : ch.hy1, ch.hx0 : ch.hx1].copy()
        else:
            t["proc_halo"] = proc_frame[ch.hy0 : ch.hy1, ch.hx0 : ch.hx1].copy()
        tasks.append(t)
    return tasks


def scan_frame_chunks(
    model: Syn2PreSDDModel,
    proc_frame: np.ndarray,
    chunks: Sequence[ChunkSpec],
    *,
    cfg: ChunkScanConfig,
    mode: str,
    sharp_tensor_u8: np.ndarray | None = None,
    sharp_map_f32: np.ndarray | None = None,
    executor: ProcessPoolExecutor | ThreadPoolExecutor | None = None,
    model_payload: dict | None = None,
) -> tuple[list[ChunkDetection], int, int, dict[str, int], int]:
    """Scan all active chunks of one frame in parallel (or sequential) via live Syn²Pre.

    Returns ``(chunk_detections, n_active_chunks, n_proposals, audit_delta, ticks_delta)``.
    """
    need_tensor_halo = (model.input_domain == "sharp_diff") and (mode == "chunk_sharp")
    tasks = _select_active_chunk_tasks(
        chunks,
        proc_frame=proc_frame,
        sharp_tensor_u8=sharp_tensor_u8,
        sharp_map_f32=sharp_map_f32,
        mode=mode,
        cfg=cfg,
        need_tensor_halo=need_tensor_halo,
    )
    if not tasks:
        return [], 0, 0, {}, 0

    n_active = len(tasks)
    use_parallel = executor is not None and cfg.n_workers > 1 and n_active >= 4

    if not use_parallel:
        ticks_before = int(model.os.core.ticks)
        audit_before = dict(model.os.core.audit)
        dets_dicts: list[dict] = []
        n_props = 0
        for t in tasks:
            dlist, nc = _score_chunk_task(model, t)
            dets_dicts.extend(dlist)
            n_props += nc
        ticks_delta = int(model.os.core.ticks) - ticks_before
        audit_delta = {
            k: int(v) - int(audit_before.get(k, 0))
            for k, v in model.os.core.audit.items()
            if int(v) - int(audit_before.get(k, 0)) > 0
        }
        return [_dict_to_chunk_det(d) for d in dets_dicts], n_active, n_props, audit_delta, ticks_delta

    # Split active chunks into balanced batches across workers to minimize IPC overhead
    n_batches = min(n_active, max(cfg.n_workers * 2, cfg.n_workers))
    batches: list[list[dict]] = [tasks[i::n_batches] for i in range(n_batches)]

    if isinstance(executor, ProcessPoolExecutor):
        results = list(executor.map(_scan_chunk_batch_process_worker, batches))
    else:
        assert model_payload is not None
        futs = [executor.submit(_scan_chunk_batch_thread_worker, model_payload, b) for b in batches]
        results = [f.result() for f in futs]

    dets_all: list[ChunkDetection] = []
    n_props_tot = 0
    ticks_tot = 0
    audit_tot: dict[str, int] = {}
    for res in results:
        for d in res["detections"]:
            dets_all.append(_dict_to_chunk_det(d))
        n_props_tot += int(res["proposals"])
        ticks_tot += int(res["ticks_delta"])
        for k, v in res["audit_delta"].items():
            audit_tot[k] = audit_tot.get(k, 0) + int(v)

    # Credit parallel worker Syn²Pre ticks back into coordinator Core audit for exact accounting
    model.os.core.ticks += ticks_tot
    for k, v in audit_tot.items():
        model.os.core.audit[k] = model.os.core.audit.get(k, 0) + v

    return dets_all, n_active, n_props_tot, audit_tot, ticks_tot


# ---------------------------------------------------------------------------
# Color-Invariant Model Education Helper
# ---------------------------------------------------------------------------

def educate_preprocessed_sdd(
    entries: Sequence[SDDVideoEntry],
    *,
    preprocess_method: str = "canonical_struct",
    kernel_mode: str = "compat",
    visual_t0: float = 1.2,
    kinematic_t0: float = 1.0,
    n_learned_filters: int = 8,
    max_visual_witnesses: int = 1000,
    max_kinematic_witnesses: int = 900,
    frames_per_video: int = 16,
    jitter_per_positive: int = 1,
    negatives_per_frame: int = 18,
    seed: int = 42,
) -> tuple[Syn2PreSDDModel, dict]:
    """Educate a pure-Syn²Pre RGB-appearance model on color-invariant preprocessed frames.

    Every positive (GT + jittered) and negative (hard salient + random background)
    crop is encoded from ``preprocess_frame(frame_rgb, method=preprocess_method)``.
    Because the visual bank and detector witnesses live in the color-invariant
    canonical space, unseen object hues, RGB swaps, and scene color casts no longer
    cause OOD Euclidean-residual failures in Syn²Pre!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    model = Syn2PreSDDModel(
        kernel_mode=kernel_mode,
        input_domain="rgb",
        visual_t0=visual_t0,
        kinematic_t0=kinematic_t0,
        n_learned_filters=n_learned_filters,
        enable_box_refinement=True,
    )
    model.metadata["preprocess_method"] = preprocess_method

    valid_entries = [e for e in entries if e.annotations_path is not None and e.annotations_path.exists()]
    if not valid_entries:
        raise ValueError("No valid SDD entries provided for preprocessed education")

    bank_crops: list[np.ndarray] = []
    all_gt_rows: list[AnnotationRow] = []
    cached_frames: list[tuple[np.ndarray, list[AnnotationRow], np.ndarray | None]] = []
    ref_diags: list[float] = []
    fps_list: list[float] = []

    for entry in valid_entries:
        assert entry.annotations_path is not None
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        all_gt_rows.extend(rows)
        by_frame = group_by_frame(rows, include_lost=False)
        if not by_frame:
            continue

        with VideoReader(entry.video_path) as reader:
            W, H = reader.meta.width, reader.meta.height
            ref_diags.append(float(np.hypot(W, H)))
            fps_list.append(reader.meta.fps)
            lag = default_sharp_lag(reader.meta.fps)
            avail = sorted(by_frame.keys())
            if reader.meta.frame_count > 0:
                avail = [f for f in avail if 0 <= f < reader.meta.frame_count]
            if not avail:
                continue
            pick_n = min(len(avail), frames_per_video)
            pick_idx = np.linspace(0, len(avail) - 1, pick_n, dtype=int)
            picked = [avail[i] for i in sorted(set(pick_idx.tolist()))]

            for fidx in picked:
                fr = reader.read_frame(fidx)
                if fr is None:
                    continue
                proc = preprocess_frame(fr, method=preprocess_method)
                gt_list = [r for r in by_frame[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
                # Also compute native sharp map for motion features when neighbor frames exist
                total_v = reader.meta.frame_count
                fp_i = max(0, fidx - lag)
                fn_i = min(total_v - 1, fidx + lag) if total_v > 0 else fidx + lag
                sharp_map = None
                if fp_i != fidx and fn_i != fidx:
                    fm = reader.read_frame(fp_i)
                    fp = reader.read_frame(fn_i)
                    if fm is not None and fp is not None:
                        _, sharp_map, _ = compute_native_sharp_maps(fm, fr, fp, align=True)
                cached_frames.append((proc, gt_list, sharp_map))
                for r in gt_list[:6]:
                    c01, _, _ = extract_crop_and_surround(proc, r.box, crop_size=8)
                    bank_crops.append(c01)

    if not cached_frames:
        raise RuntimeError("Failed to read any frames for preprocessed education")

    model.ref_diag = float(np.median(ref_diags))
    model.visual_bank.educate_patch_bank(bank_crops, seed=seed)

    feats_list: list[np.ndarray] = []
    cls_list: list[int] = []
    reg_list: list[np.ndarray] = []
    n_pos = 0
    n_neg = 0

    def _mfeat_from_sharp(smap: np.ndarray | None, box: Sequence[float]) -> tuple[float, float, float] | None:
        if smap is None:
            return None
        Hs, Ws = smap.shape
        x1 = int(np.clip(np.floor(box[0]), 0, Ws - 1))
        y1 = int(np.clip(np.floor(box[1]), 0, Hs - 1))
        x2 = int(np.clip(np.ceil(box[2]), x1 + 1, Ws))
        y2 = int(np.clip(np.ceil(box[3]), y1 + 1, Hs))
        patch = np.clip(smap[y1:y2, x1:x2] / 38.0, 0.0, 1.0)
        me = float(patch.mean())
        ff = float((patch >= 0.25).mean())
        bw, bh = max(2, x2 - x1), max(2, y2 - y1)
        rx1, ry1 = max(0, x1 - bw // 2), max(0, y1 - bh // 2)
        rx2, ry2 = min(Ws, x2 + bw // 2), min(Hs, y2 + bh // 2)
        outer = np.clip(smap[ry1:ry2, rx1:rx2] / 38.0, 0.0, 1.0)
        r_sum = float(outer.sum()) - float(patch.sum())
        r_cnt = max(1, outer.size - patch.size)
        return (me, ff, float(me - r_sum / r_cnt))

    for proc, gt_list, sharp_map in cached_frames:
        H, W = proc.shape[:2]
        gt_boxes = [r.box for r in gt_list]
        for r in gt_list:
            cidx = DETECTOR_CLASS_TO_IDX[r.label]
            mf = _mfeat_from_sharp(sharp_map, r.box)
            fv = model.visual_bank.encode_crop(proc, r.box, motion_features=mf, frame_ref_diag=model.ref_diag)
            feats_list.append(fv)
            cls_list.append(cidx)
            reg_list.append(np.zeros(4, dtype=np.float64))
            n_pos += 1

            for _ in range(jitter_per_positive):
                cx, cy = r.cx, r.cy
                bw, bh = float(r.width), float(r.height)
                ncx = cx + float(rng.uniform(-0.14, 0.14)) * bw
                ncy = cy + float(rng.uniform(-0.14, 0.14)) * bh
                nw = max(6.0, bw * float(np.exp(rng.uniform(-0.14, 0.14))))
                nh = max(6.0, bh * float(np.exp(rng.uniform(-0.14, 0.14))))
                jbox = (
                    float(np.clip(ncx - 0.5 * nw, 0.0, W - 2.0)),
                    float(np.clip(ncy - 0.5 * nh, 0.0, H - 2.0)),
                    float(np.clip(ncx + 0.5 * nw, 2.0, W)),
                    float(np.clip(ncy + 0.5 * nh, 2.0, H)),
                )
                if jbox[2] <= jbox[0] + 2 or jbox[3] <= jbox[1] + 2 or bbox_iou(jbox, r.box) < 0.45:
                    continue
                jmf = _mfeat_from_sharp(sharp_map, jbox)
                fv_j = model.visual_bank.encode_crop(proc, jbox, motion_features=jmf, frame_ref_diag=model.ref_diag)
                feats_list.append(fv_j)
                cls_list.append(cidx)
                reg_list.append(compute_box_regression_target(jbox, r.box))
                n_pos += 1

        # Hard-negative background samples across chunk-relevant scales (including 32x32 and 64x64)
        scale_pool = [(24, 24), (32, 32), (48, 48), (64, 64), (96, 56), (128, 64)]
        added = 0
        attempts = 0
        while added < negatives_per_frame and attempts < negatives_per_frame * 8:
            attempts += 1
            bw0, bh0 = scale_pool[int(rng.integers(0, len(scale_pool)))]
            if bw0 >= W - 2 or bh0 >= H - 2:
                continue
            x1 = float(rng.integers(0, W - bw0))
            y1 = float(rng.integers(0, H - bh0))
            rbox = (x1, y1, x1 + bw0, y1 + bh0)
            if any(bbox_iou(rbox, gb) > 0.10 for gb in gt_boxes):
                continue
            rmf = _mfeat_from_sharp(sharp_map, rbox)
            fv_n = model.visual_bank.encode_crop(proc, rbox, motion_features=rmf, frame_ref_diag=model.ref_diag)
            feats_list.append(fv_n)
            cls_list.append(0)
            reg_list.append(np.zeros(4, dtype=np.float64))
            added += 1
            n_neg += 1

    vis_info = model.educate_visual(
        np.asarray(feats_list, dtype=np.float64),
        np.asarray(cls_list, dtype=int),
        np.asarray(reg_list, dtype=np.float64),
        max_witnesses=max_visual_witnesses,
        seed=seed,
    )
    kin_info = model.educate_kinematic(
        all_gt_rows,
        fps=float(np.median(fps_list)) if fps_list else 30.0,
        max_witnesses=max_kinematic_witnesses,
        seed=seed,
    )
    elapsed = time.perf_counter() - t0
    summary = {
        "videos_used": [e.key for e in valid_entries],
        "preprocess_method": preprocess_method,
        "kernel_mode": kernel_mode,
        "n_pos_samples": n_pos,
        "n_neg_samples": n_neg,
        "visual_instruction": vis_info,
        "kinematic_instruction": kin_info,
        "elapsed_sec": round(elapsed, 3),
        "syn2pre_audit": audit_snapshot(model.os),
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }
    return model, summary


# ---------------------------------------------------------------------------
# End-to-End Chunked Video Annotation -> Original-Coords SDD annotations.txt
# ---------------------------------------------------------------------------

def _neighbor_indices(fidx: int, lag: int, total_frames: int) -> tuple[int, int]:
    last = max(0, total_frames - 1) if total_frames > 0 else fidx + 2 * lag
    if fidx >= lag and fidx + lag <= last:
        return fidx - lag, fidx + lag
    if fidx < lag:
        return min(last, fidx + lag), min(last, fidx + 2 * lag)
    return max(0, fidx - 2 * lag), max(0, fidx - lag)


def _draw_chunk_grid_overlay(frame_rgb: np.ndarray, chunks: Sequence[ChunkSpec]) -> np.ndarray:
    """Draw subtle semi-transparent chunk boundaries for visual inspection."""
    out = frame_rgb.copy()
    for ch in chunks:
        out[ch.y0 : ch.y0 + 1, ch.x0 : ch.x1] = (out[ch.y0 : ch.y0 + 1, ch.x0 : ch.x1].astype(np.int32) * 3 + 220) // 4
        out[ch.y0 : ch.y1, ch.x0 : ch.x0 + 1] = (out[ch.y0 : ch.y1, ch.x0 : ch.x0 + 1].astype(np.int32) * 3 + 220) // 4
    return out


def annotate_video_chunked(
    model: Syn2PreSDDModel,
    video_source: str | Path,
    output_dir: str | Path,
    *,
    config: ChunkScanConfig | None = None,
    gt_annotations_path: str | Path | None = None,
    video_output_name: str = "annotated_chunked.mp4",
) -> dict:
    """Run parallel chunked Syn²Pre recognition and smartly reconstruct SDD ``annotations.txt``."""
    cfg = config or ChunkScanConfig()
    if cfg.scan_mode not in ("chunk_sharp", "chunk_static", "chunk_hybrid"):
        raise ValueError(f"Unsupported scan_mode: {cfg.scan_mode!r}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_out_path = out_dir / "annotations.txt"
    ticks_before = int(model.os.core.ticks)
    t_start = time.perf_counter()

    gt_by_frame: dict[int, list[AnnotationRow]] = {}
    if gt_annotations_path is not None and Path(gt_annotations_path).is_file():
        gt_by_frame = group_by_frame(read_annotations(gt_annotations_path, keep_lost=False))

    # Build persistent worker pool ONCE per video (if parallel enabled)
    actual_backend = cfg.parallel_backend
    effective_workers = max(1, min(int(cfg.n_workers), os.cpu_count() or 1))
    if effective_workers <= 1 or actual_backend == "sequential":
        actual_backend = "sequential"
        effective_workers = 1

    model_payload = serialize_model_payload(model) if effective_workers > 1 else None
    executor: ProcessPoolExecutor | ThreadPoolExecutor | None = None
    pool_startup_sec = 0.0
    if effective_workers > 1:
        tp0 = time.perf_counter()
        if actual_backend == "process":
            executor = ProcessPoolExecutor(
                max_workers=effective_workers,
                initializer=_init_chunk_worker,
                initargs=(model_payload,),
            )
        elif actual_backend == "thread":
            executor = ThreadPoolExecutor(max_workers=effective_workers)
        pool_startup_sec = time.perf_counter() - tp0

    try:
        with VideoReader(video_source) as reader:
            W, H, fps = reader.meta.width, reader.meta.height, reader.meta.fps
            lag = cfg.sharp_lag if cfg.sharp_lag is not None else default_sharp_lag(fps)
            total_v = reader.meta.frame_count

            # Build full-coverage chunk grid(s) across all requested chunk sizes
            chunks: list[ChunkSpec] = []
            for cs in cfg.chunk_sizes:
                chunks.extend(
                    build_chunk_grid(
                        H,
                        W,
                        cs,
                        overlap_frac=cfg.overlap_frac,
                        id_offset=len(chunks),
                    )
                )

            if cfg.max_frames is not None:
                target_frames = [
                    cfg.start_frame + k * cfg.frame_stride
                    for k in range(cfg.max_frames)
                    if total_v <= 0 or (cfg.start_frame + k * cfg.frame_stride) < total_v
                ]
            else:
                end_f = max(cfg.start_frame, total_v - 1) if total_v > 0 else cfg.start_frame + 300
                target_frames = list(range(cfg.start_frame, end_f + 1, cfg.frame_stride))

            tracker = Syn2PreTracker(
                model,
                img_w=W,
                img_h=H,
                fps=fps,
                frame_stride=cfg.frame_stride,
                max_occlusion_steps=cfg.max_occlusion_steps,
                min_hits=cfg.min_hits,
                match_max_dist_px=cfg.match_max_dist_px,
            )

            processed_frames: list[int] = []
            total_active_chunks = 0
            total_proposals = 0
            total_raw_chunk_dets = 0
            total_stitched_groups = 0
            total_final_dets = 0
            t_scan_start = time.perf_counter()

            def _prep_and_perturb(fr_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                pert = (
                    apply_color_perturbation(fr_raw, cfg.test_color_perturbation)
                    if cfg.test_color_perturbation != "none"
                    else fr_raw
                )
                proc = preprocess_frame(pert, method=cfg.preprocess_method)
                return pert, proc

            if cfg.scan_mode in ("chunk_sharp", "chunk_hybrid") and target_frames:
                needed_pairs = {f: _neighbor_indices(f, lag, total_v) for f in target_frames}
                min_read = min(min(f, p[0], p[1]) for f, p in needed_pairs.items())
                max_read = max(max(f, p[0], p[1]) for f, p in needed_pairs.items())
                needed_set: set[int] = set()
                last_use: dict[int, int] = {}
                for f, (fp_i, fn_i) in needed_pairs.items():
                    for req in (f, fp_i, fn_i):
                        needed_set.add(req)
                        if req not in last_use or f > last_use[req]:
                            last_use[req] = f

                buf: dict[int, np.ndarray] = {}
                next_ptr = 0

                for f_cur, fr in reader.iter_frames(
                    start_frame=min_read,
                    max_frames=(max_read - min_read + 1),
                    step=1,
                ):
                    if f_cur in needed_set:
                        buf[f_cur] = fr
                    while next_ptr < len(target_frames):
                        tf = target_frames[next_ptr]
                        fp_i, fn_i = needed_pairs[tf]
                        if tf not in buf or fp_i not in buf or fn_i not in buf:
                            break

                        pert_p, proc_p = _prep_and_perturb(buf[fp_i])
                        pert_c, proc_c = _prep_and_perturb(buf[tf])
                        pert_n, proc_n = _prep_and_perturb(buf[fn_i])

                        # Compute native sharp maps on perturbed RGB (or preprocessed if canonical)
                        sharp_in_p = proc_p if cfg.preprocess_method != "raw_rgb" else pert_p
                        sharp_in_c = proc_c if cfg.preprocess_method != "raw_rgb" else pert_c
                        sharp_in_n = proc_n if cfg.preprocess_method != "raw_rgb" else pert_n
                        tensor_u8, sharp_map, _ = compute_native_sharp_maps(
                            sharp_in_p, sharp_in_c, sharp_in_n, align=cfg.stabilize_camera
                        )

                        cdets, n_act, n_pr, _, _ = scan_frame_chunks(
                            model,
                            proc_c,
                            chunks,
                            cfg=cfg,
                            mode="chunk_sharp",
                            sharp_tensor_u8=tensor_u8,
                            sharp_map_f32=sharp_map,
                            executor=executor,
                            model_payload=model_payload,
                        )
                        total_active_chunks += n_act
                        total_proposals += n_pr

                        if cfg.scan_mode == "chunk_hybrid" and (next_ptr % max(1, cfg.static_scan_interval) == 0):
                            st_cdets, n_act_s, n_pr_s, _, _ = scan_frame_chunks(
                                model,
                                proc_c,
                                chunks,
                                cfg=cfg,
                                mode="chunk_static",
                                executor=executor,
                                model_payload=model_payload,
                            )
                            cdets.extend(st_cdets)
                            total_active_chunks += n_act_s
                            total_proposals += n_pr_s

                        dets, rec_info = reconstruct_frame_detections(
                            model,
                            cdets,
                            global_img_rgb=proc_c,
                            sharp_tensor_u8=tensor_u8,
                            sharp_map_f32=sharp_map,
                            enable_stitching=cfg.enable_stitching,
                            stitch_border_gap_px=cfg.stitch_border_gap_px,
                            stitch_min_ortho_overlap=cfg.stitch_min_ortho_overlap,
                            max_stitched_dim_px=cfg.max_stitched_dim_px,
                            stitched_obj_thresh=cfg.stitched_obj_thresh,
                            obj_thresh=cfg.obj_thresh,
                            nms_iou=cfg.nms_iou,
                            wbf_iou=cfg.wbf_iou,
                        )
                        total_raw_chunk_dets += rec_info["raw_chunk_dets"]
                        total_stitched_groups += rec_info["stitched_groups"]
                        total_final_dets += rec_info["final_dets"]

                        tracker.update(
                            tf,
                            dets,
                            frame_rgb=None if model.input_domain == "sharp_diff" else proc_c,
                        )
                        processed_frames.append(tf)

                        for old_k in [k for k in list(buf.keys()) if last_use.get(k, -1) <= tf]:
                            buf.pop(old_k, None)
                        next_ptr += 1
            else:
                # Pure single-frame chunk_static scanning (zero temporal info)
                for fidx, frame_rgb in reader.iter_frames(
                    start_frame=cfg.start_frame,
                    max_frames=cfg.max_frames,
                    step=cfg.frame_stride,
                ):
                    _, proc_c = _prep_and_perturb(frame_rgb)
                    cdets, n_act, n_pr, _, _ = scan_frame_chunks(
                        model,
                        proc_c,
                        chunks,
                        cfg=cfg,
                        mode="chunk_static",
                        executor=executor,
                        model_payload=model_payload,
                    )
                    total_active_chunks += n_act
                    total_proposals += n_pr

                    dets, rec_info = reconstruct_frame_detections(
                        model,
                        cdets,
                        global_img_rgb=proc_c,
                        enable_stitching=cfg.enable_stitching,
                        stitch_border_gap_px=cfg.stitch_border_gap_px,
                        stitch_min_ortho_overlap=cfg.stitch_min_ortho_overlap,
                        max_stitched_dim_px=cfg.max_stitched_dim_px,
                        stitched_obj_thresh=cfg.stitched_obj_thresh,
                        obj_thresh=cfg.static_obj_thresh,
                        nms_iou=cfg.nms_iou,
                        wbf_iou=cfg.wbf_iou,
                    )
                    total_raw_chunk_dets += rec_info["raw_chunk_dets"]
                    total_stitched_groups += rec_info["stitched_groups"]
                    total_final_dets += rec_info["final_dets"]

                    tracker.update(fidx, dets, frame_rgb=proc_c)
                    processed_frames.append(fidx)

            pred_rows = tracker.finalize(
                interpolate_skipped_frames=cfg.interpolate_skipped,
                drop_motion_only_flicker=(cfg.scan_mode != "chunk_static"),
                strict_confirm=cfg.strict_confirm,
                max_occ_frac=cfg.max_occ_frac,
            )
            if cfg.abruptness_alpha > 0.0 and pred_rows:
                ab_stats = compute_abruptness_scores(pred_rows)
                pred_rows, _ = filter_annotations_by_alpha(pred_rows, ab_stats, cfg.abruptness_alpha, mode="track")

            write_annotations(ann_out_path, pred_rows)
            inference_elapsed = time.perf_counter() - t_scan_start

            # Optional HD annotated video rendering
            video_out_actual: Path | None = None
            writer_backend = None
            if cfg.render_video and processed_frames:
                pred_by_frame = group_by_frame(pred_rows, include_lost=False)
                pred_motion_map = build_track_motion_map(pred_rows)
                trails: dict[int, list[tuple[float, float]]] = {}
                render_start = processed_frames[0]
                render_end = processed_frames[-1]
                render_count = render_end - render_start + 1

                with VideoWriter(out_dir / video_output_name, W, H, fps=fps) as writer:
                    writer_backend = writer.backend
                    for fidx, frame_rgb in reader.iter_frames(
                        start_frame=render_start,
                        max_frames=render_count,
                        step=1,
                    ):
                        vis_frame = (
                            apply_color_perturbation(frame_rgb, cfg.test_color_perturbation)
                            if cfg.test_color_perturbation != "none"
                            else frame_rgb
                        )
                        if cfg.draw_chunk_grid:
                            vis_frame = _draw_chunk_grid_overlay(vis_frame, chunks)
                        f_rows = pred_by_frame.get(fidx, [])
                        for r in f_rows:
                            if r.lost == 0:
                                trails.setdefault(r.track_id, []).append((r.cx, r.cy))
                        cs_str = "+".join(str(c) for c in cfg.chunk_sizes)
                        hud = [
                            f"Syn2Pre Chunked ({cs_str}px, {actual_backend}x{effective_workers}) | prep={cfg.preprocess_method}",
                            f"Frame {fidx} | Active: {len(f_rows)} | Stitched: {total_stitched_groups} | Ticks: {model.os.core.ticks - ticks_before:,}",
                        ]
                        rendered = render_annotated_frame(
                            vis_frame,
                            f_rows,
                            frame_idx=fidx,
                            trails=trails,
                            track_motion=pred_motion_map,
                            gt_rows=gt_by_frame.get(fidx) if cfg.draw_gt_overlay else None,
                            hud_lines=hud,
                        )
                        writer.write(rendered)
                    video_out_actual = writer.close()
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    elapsed = time.perf_counter() - t_start
    n_proc = max(1, len(processed_frames))
    ticks_delta = int(model.os.core.ticks) - ticks_before
    pred_motion = build_track_motion_map(pred_rows)

    return {
        "video_source": str(video_source),
        "scan_mode": cfg.scan_mode,
        "chunk_sizes": list(cfg.chunk_sizes),
        "overlap_frac": float(cfg.overlap_frac),
        "total_chunks_per_frame": len(chunks),
        "avg_active_chunks_per_frame": round(total_active_chunks / n_proc, 2),
        "preprocess_method": cfg.preprocess_method,
        "test_color_perturbation": cfg.test_color_perturbation,
        "parallel_backend": actual_backend,
        "n_workers": effective_workers,
        "pool_startup_sec": round(pool_startup_sec, 3),
        "input_domain": model.input_domain,
        "kernel_mode": model.kernel_mode,
        "annotations_path": str(ann_out_path),
        "annotated_video_path": None if video_out_actual is None else str(video_out_actual),
        "video_writer_backend": writer_backend,
        "frames_processed": len(processed_frames),
        "frame_range": [processed_frames[0], processed_frames[-1]] if processed_frames else [],
        "total_proposals": total_proposals,
        "total_raw_chunk_dets": total_raw_chunk_dets,
        "total_stitched_groups": total_stitched_groups,
        "total_final_dets": total_final_dets,
        "annotation_rows": len(pred_rows),
        "tracks_total": len(pred_motion),
        "tracks_moving": sum(1 for v in pred_motion.values() if v == "moving"),
        "tracks_stationary": sum(1 for v in pred_motion.values() if v == "stationary"),
        "elapsed_sec": round(elapsed, 3),
        "inference_elapsed_sec": round(inference_elapsed, 3),
        "ms_per_processed_frame": round(1000.0 * inference_elapsed / n_proc, 2),
        "syn2pre_ticks_run": ticks_delta,
        "syn2pre_audit": audit_snapshot(model.os),
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }


__all__ = [
    "ChunkSpec",
    "ChunkDetection",
    "ChunkScanConfig",
    "build_chunk_grid",
    "compute_native_sharp_maps",
    "scan_frame_chunks",
    "reconstruct_frame_detections",
    "educate_preprocessed_sdd",
    "annotate_video_chunked",
    "serialize_model_payload",
    "deserialize_model_payload",
]
