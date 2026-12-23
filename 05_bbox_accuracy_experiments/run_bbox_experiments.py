"""Esperimento 05: Suite di Sperimentazioni per Migliorare l'Accuratezza dei Bounding Box in Puro Syn²Pre.

Zero reti neurali (100% NumPy + Pillow + motore nativo ``BipolarOS``):
  A. Raffinamento del Bounding Box su proposte reali perturbate (shift, scala, coda d'ombra)
     estratte dai video SDD (split rigoroso: 4 scene train, 3 scene test mai viste):
       1. ``raw_proposal``                : nessuna correzione (baseline)
       2. ``concat_1step_stretch``        : 1 passo, concatenazione grezza + patch 32x32 stretch
       3. ``dualsphere_1step_stretch``    : 1 passo, Doppia Sfera (Img + Wavelet/Fisher) + patch stretch
       4. ``dualsphere_1step_letterbox``  : 1 passo, Doppia Sfera + letterbox + multi-scala (1.15x/1.45x) + cue bordi/ombra
       5. ``dualsphere_2step_iterative``  : 2 passi iterativi ri-centrando il ritaglio dopo il 1° passo
       + Regressore dedicato esclusivamente al taglio della coda d'ombra (``shadow_tail_only``).

  B. Multi-Space Unit Sphere Ablation su 863 ritagli reali SDD mai visti (ZERO scorciatoia taglia box):
       1. Solo Immagine Classica (768 dim)
       2. Solo Wavelet Scattering + Fisher + Sfera (6 dim)
       3. Dual-Sphere: Immagine + Wavelet/Fisher (1/2 + 1/2)
       4. Solo Fourier–Mellin + Fisher + Sfera (6 dim)
       5. Solo HOG + Fisher + Sfera (6 dim)
       6. Triple-Sphere: Immagine + Fourier–Mellin/Fisher + Wavelet/Fisher (1/3 + 1/3 + 1/3)
       7. Quad-Sphere: Immagine + Fourier–Mellin/Fisher + Wavelet/Fisher + HOG/Fisher (1/4 ciascuno)

  C. Feedback Cinematico ``Back-to-Box`` sulle tracce reali auto-annotate in ``01_trajectory_reasoning/auto_annotations/``:
       1. ``raw_auto``                    : box grezzi dell'annotatore automatico
       2. ``temporal_median_ema``         : smoothing temporale mediano + EMA su centro e taglia
       3. ``velocity_gated_center``       : filtro cinematico con rigetto salti bruschi d'ombra
       4. ``kinematic_class_box_prior``   : vincolo morbido verso la taglia canonica stimata sulle scene di TRAIN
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
TRAJ_DIR = PROJECT_ROOT / "01_trajectory_reasoning"
ANNOTATOR_DIR = PROJECT_ROOT / "02_video_annotator"
DIAG_DIR = PROJECT_ROOT / "03_vision_limits_diagnostics"
SDD_ROOT = PROJECT_ROOT.parent / "SDD"
WORKSPACE_ROOT = next(
    (p for p in _HERE.parents if (p / "synpre" / "core.py").is_file()),
    PROJECT_ROOT.parents[1],
)

for p in (WORKSPACE_ROOT, ANNOTATOR_DIR, DIAG_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synpre.core import Instruction  # noqa: E402
from synpre.os import BipolarOS  # noqa: E402
from src.color_preprocess import preprocess_frame  # noqa: E402
from src.sdd_format import (  # noqa: E402
    CLASS_NAMES,
    CLASS_TO_IDX,
    DETECTOR_CLASS_TO_IDX,
    bbox_iou,
    discover_sdd_videos,
    group_by_frame,
    group_by_track,
    read_annotations,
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
    _fit_fisher_sphere,
    _l2_normalize_rows,
    extract_fourier_mellin_space,
    extract_wavelet_scattering_2d,
)


# ---------------------------------------------------------------------------
# Helpers: Patch Extraction (Stretch vs Letterbox), Border/Shadow Cues, HOG
# ---------------------------------------------------------------------------

def _crop_patch(
    frame_u8: np.ndarray,
    box: Sequence[float],
    *,
    out_size: int = 32,
    context_scale: float = 1.45,
    letterbox: bool = False,
) -> np.ndarray:
    H, W = frame_u8.shape[:2]
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    bw = max(6.0, float(box[2]) - float(box[0])) * context_scale
    bh = max(6.0, float(box[3]) - float(box[1])) * context_scale

    if letterbox:
        side = max(bw, bh)
        x1 = int(np.clip(np.floor(cx - 0.5 * side), 0, W - 2))
        y1 = int(np.clip(np.floor(cy - 0.5 * side), 0, H - 2))
        x2 = int(np.clip(np.ceil(cx + 0.5 * side), x1 + 2, W))
        y2 = int(np.clip(np.ceil(cy + 0.5 * side), y1 + 2, H))
    else:
        x1 = int(np.clip(np.floor(cx - 0.5 * bw), 0, W - 2))
        y1 = int(np.clip(np.floor(cy - 0.5 * bh), 0, H - 2))
        x2 = int(np.clip(np.ceil(cx + 0.5 * bw), x1 + 2, W))
        y2 = int(np.clip(np.ceil(cy + 0.5 * bh), y1 + 2, H))

    sub = frame_u8[y1:y2, x1:x2]
    return np.asarray(Image.fromarray(sub).resize((out_size, out_size), Image.BILINEAR), dtype=np.uint8)


def _compute_border_shadow_cues(frame_u8: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """24-dim border asymmetry, center-of-mass & shadow-tail cues inside ``box`` (zero neural)."""
    H, W = frame_u8.shape[:2]
    x1 = int(np.clip(np.floor(box[0]), 0, W - 2))
    y1 = int(np.clip(np.floor(box[1]), 0, H - 2))
    x2 = int(np.clip(np.ceil(box[2]), x1 + 2, W))
    y2 = int(np.clip(np.ceil(box[3]), y1 + 2, H))

    # Expanded box (1.35x) to estimate local background luma
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = max(6.0, float(x2 - x1)), max(6.0, float(y2 - y1))
    ox1 = int(np.clip(np.floor(cx - 0.72 * bw), 0, W - 2))
    oy1 = int(np.clip(np.floor(cy - 0.72 * bh), 0, H - 2))
    ox2 = int(np.clip(np.ceil(cx + 0.72 * bw), ox1 + 2, W))
    oy2 = int(np.clip(np.ceil(cy + 0.72 * bh), oy1 + 2, H))

    patch_in = np.asarray(
        Image.fromarray(frame_u8[y1:y2, x1:x2]).resize((24, 24), Image.BILINEAR),
        dtype=np.float64,
    ) / 255.0
    outer = frame_u8[oy1:oy2, ox1:ox2].astype(np.float64) / 255.0
    bg_rgb = np.median(outer.reshape(-1, 3), axis=0)
    bg_luma = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]) + 1e-4

    luma = 0.299 * patch_in[..., 0] + 0.587 * patch_in[..., 1] + 0.114 * patch_in[..., 2]
    diff_bg = np.linalg.norm(patch_in - bg_rgb[None, None, :], axis=-1)
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    grad = np.hypot(gx, gy)

    # Energy center-of-mass offset inside box (strongly shifted away from shadow tail!)
    yy, xx = np.indices((24, 24), dtype=np.float64)
    nx = (xx - 11.5) / 12.0
    ny = (yy - 11.5) / 12.0
    w_edge = grad + 0.15 * diff_bg + 1e-5
    com_x = float((nx * w_edge).sum() / w_edge.sum())
    com_y = float((ny * w_edge).sum() / w_edge.sum())
    spread_x = float(np.sqrt(((nx - com_x) ** 2 * w_edge).sum() / w_edge.sum()))
    spread_y = float(np.sqrt(((ny - com_y) ** 2 * w_edge).sum() / w_edge.sum()))

    # 4 border strips (left, right, top, bottom): edge energy, luma ratio, chroma deviation
    strips = [
        ("L", slice(None), slice(0, 6)),
        ("R", slice(None), slice(18, 24)),
        ("T", slice(0, 6), slice(None)),
        ("B", slice(18, 24), slice(None)),
    ]
    feats = [com_x, com_y, spread_x, spread_y]
    strip_edge = []
    strip_luma = []
    strip_diff = []
    for _, sy, sx in strips:
        se = float(grad[sy, sx].mean())
        sl = float(luma[sy, sx].mean() / bg_luma)
        sd = float(diff_bg[sy, sx].mean())
        strip_edge.append(se)
        strip_luma.append(sl)
        strip_diff.append(sd)
        feats.extend([se, sl, sd])

    # Left-right & Top-bottom asymmetry (directly correlated with dx, dy, shadow tail)
    feats.extend([
        strip_edge[1] - strip_edge[0],
        strip_edge[3] - strip_edge[2],
        strip_luma[1] - strip_luma[0],
        strip_luma[3] - strip_luma[2],
        strip_diff[1] - strip_diff[0],
        strip_diff[3] - strip_diff[2],
        float(np.log1p(bw / 24.0)),
        float(np.log1p(bh / 24.0)),
    ])
    return np.asarray(feats, dtype=np.float64)


def extract_hog_space(crops_u8: np.ndarray, cells: int = 4, n_bins: int = 8) -> np.ndarray:
    """Pure-NumPy unsigned HOG descriptor (4x4 cells x 8 orientation bins = 128 dims)."""
    out = np.empty((len(crops_u8), cells * cells * n_bins), dtype=np.float64)
    cell_sz = 32 // cells
    for i, c in enumerate(crops_u8):
        im = resize_rgb_u8(c, 32).astype(np.float64) / 255.0
        gray = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
        mag = np.hypot(gx, gy)
        ang = np.mod(np.arctan2(gy, gx), np.pi)
        bin_idx = np.clip((ang / np.pi * n_bins).astype(int), 0, n_bins - 1)

        vec = np.zeros((cells, cells, n_bins), dtype=np.float64)
        for cy in range(cells):
            for cx in range(cells):
                m_c = mag[cy * cell_sz:(cy + 1) * cell_sz, cx * cell_sz:(cx + 1) * cell_sz]
                b_c = bin_idx[cy * cell_sz:(cy + 1) * cell_sz, cx * cell_sz:(cx + 1) * cell_sz]
                for b in range(n_bins):
                    vec[cy, cx, b] = float(m_c[b_c == b].sum())
        flat = vec.ravel()
        out[i] = flat / max(float(np.linalg.norm(flat)), 1e-8)
    return out


def compute_box_target(prop_box: Sequence[float], gt_box: Sequence[float]) -> np.ndarray:
    """Standard scale-normalized box regression target ``(dx, dy, dlogw, dlogh)``."""
    pw = max(2.0, float(prop_box[2]) - float(prop_box[0]))
    ph = max(2.0, float(prop_box[3]) - float(prop_box[1]))
    pcx = 0.5 * (float(prop_box[0]) + float(prop_box[2]))
    pcy = 0.5 * (float(prop_box[1]) + float(prop_box[3]))

    gw = max(2.0, float(gt_box[2]) - float(gt_box[0]))
    gh = max(2.0, float(gt_box[3]) - float(gt_box[1]))
    gcx = 0.5 * (float(gt_box[0]) + float(gt_box[2]))
    gcy = 0.5 * (float(gt_box[1]) + float(gt_box[3]))

    return np.asarray([
        np.clip((gcx - pcx) / pw, -0.8, 0.8),
        np.clip((gcy - pcy) / ph, -0.8, 0.8),
        np.clip(np.log(gw / pw), -0.8, 0.8),
        np.clip(np.log(gh / ph), -0.8, 0.8),
    ], dtype=np.float64)


def apply_box_delta(
    box: Sequence[float],
    delta: Sequence[float],
    img_w: int,
    img_h: int,
    strength: float = 0.85,
) -> tuple[float, float, float, float]:
    pw = max(2.0, float(box[2]) - float(box[0]))
    ph = max(2.0, float(box[3]) - float(box[1]))
    pcx = 0.5 * (float(box[0]) + float(box[2]))
    pcy = 0.5 * (float(box[1]) + float(box[3]))

    ncx = pcx + strength * float(np.clip(delta[0], -0.65, 0.65)) * pw
    ncy = pcy + strength * float(np.clip(delta[1], -0.65, 0.65)) * ph
    nw = pw * float(np.exp(strength * np.clip(delta[2], -0.65, 0.65)))
    nh = ph * float(np.exp(strength * np.clip(delta[3], -0.65, 0.65)))

    x1 = float(np.clip(ncx - 0.5 * nw, 0.0, img_w - 2.0))
    y1 = float(np.clip(ncy - 0.5 * nh, 0.0, img_h - 2.0))
    x2 = float(np.clip(ncx + 0.5 * nw, x1 + 2.0, float(img_w)))
    y2 = float(np.clip(ncy + 0.5 * nh, y1 + 2.0, float(img_h)))
    return (x1, y1, x2, y2)


def box_center_err(b1: Sequence[float], b2: Sequence[float]) -> float:
    c1x, c1y = 0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])
    c2x, c2y = 0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])
    return float(np.hypot(c1x - c2x, c1y - c2y))


def standardize_fit(X_tr: np.ndarray, X_te: np.ndarray | None = None):
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-5, X_tr.std(axis=0), 1.0)
    if X_te is None:
        return (X_tr - mu) / sd, mu, sd
    return (X_tr - mu) / sd, (X_te - mu) / sd, mu, sd


# ---------------------------------------------------------------------------
# Experiment A: Bounding Box Refinement & Shadow-Tail Regression on Real SDD
# ---------------------------------------------------------------------------

def _collect_perturbed_proposals(
    entries_map: dict,
    video_keys: Sequence[str],
    *,
    frames_per_video: int,
    max_per_frame: int,
    seed: int,
) -> list[dict]:
    """Collect real SDD frames & perturbed proposals (shift + scale + directional shadow tail)."""
    rng = np.random.default_rng(seed)
    records = []
    # Consistent shadow direction per video (lower-right sun angle mimicking SDD aerial videos)
    for vi, vkey in enumerate(video_keys):
        if vkey not in entries_map:
            continue
        entry = entries_map[vkey]
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        by_f = group_by_frame(rows, include_lost=False)
        shadow_ang = np.deg2rad(35.0 + 18.0 * (vi % 3))
        sdx_u, sdy_u = float(np.cos(shadow_ang)), float(np.sin(shadow_ang))

        with VideoReader(entry.video_path) as reader:
            W, H = reader.meta.width, reader.meta.height
            total_v = int(reader.meta.frame_count)
            avail = sorted(f for f in by_f if 0 <= f < total_v)
            if not avail:
                continue
            pick_idx = np.linspace(0, len(avail) - 1, min(frames_per_video, len(avail)), dtype=int)
            picked = [avail[i] for i in sorted(set(pick_idx.tolist()))]
            for fidx in picked:
                fr = reader.read_frame(fidx)
                if fr is None:
                    continue
                gts = [r for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
                if not gts:
                    continue
                if len(gts) > max_per_frame:
                    sel = rng.choice(len(gts), size=max_per_frame, replace=False)
                    gts = [gts[i] for i in sel]
                for r in gts:
                    gb = tuple(float(v) for v in r.box)
                    gw = max(6.0, gb[2] - gb[0])
                    gh = max(6.0, gb[3] - gb[1])
                    gcx = 0.5 * (gb[0] + gb[2])
                    gcy = 0.5 * (gb[1] + gb[3])

                    # 50% general shift+scale jitter, 50% directional shadow-tail elongation
                    is_shadow = bool(rng.random() < 0.50)
                    if is_shadow:
                        ext = float(rng.uniform(0.28, 0.65))
                        x1 = gb[0] + float(rng.uniform(-0.12, 0.08)) * gw
                        y1 = gb[1] + float(rng.uniform(-0.12, 0.08)) * gh
                        x2 = gb[2] + ext * sdx_u * gw + float(rng.uniform(-0.08, 0.12)) * gw
                        y2 = gb[3] + ext * sdy_u * gh + float(rng.uniform(-0.08, 0.12)) * gh
                    else:
                        sx = float(rng.uniform(0.76, 1.36))
                        sy = float(rng.uniform(0.76, 1.36))
                        dx = float(rng.uniform(-0.26, 0.26)) * gw
                        dy = float(rng.uniform(-0.26, 0.26)) * gh
                        nw, nh = gw * sx, gh * sy
                        x1 = gcx + dx - 0.5 * nw
                        y1 = gcy + dy - 0.5 * nh
                        x2 = gcx + dx + 0.5 * nw
                        y2 = gcy + dy + 0.5 * nh

                    px1 = float(np.clip(x1, 0.0, W - 4.0))
                    py1 = float(np.clip(y1, 0.0, H - 4.0))
                    px2 = float(np.clip(x2, px1 + 4.0, float(W)))
                    py2 = float(np.clip(y2, py1 + 4.0, float(H)))
                    pb = (px1, py1, px2, py2)

                    records.append({
                        "frame": fr,
                        "W": W,
                        "H": H,
                        "video_key": vkey,
                        "gt_box": gb,
                        "prop_box": pb,
                        "is_shadow": is_shadow,
                        "label": r.label,
                        "target": compute_box_target(pb, gb),
                    })
    return records


def _eval_boxes_metrics(pred_boxes: Sequence[Sequence[float]], gt_boxes: Sequence[Sequence[float]], name: str) -> dict:
    ious = np.asarray([bbox_iou(p, g) for p, g in zip(pred_boxes, gt_boxes)], dtype=np.float64)
    cerr = np.asarray([box_center_err(p, g) for p, g in zip(pred_boxes, gt_boxes)], dtype=np.float64)
    return {
        "method": name,
        "n_boxes": int(len(gt_boxes)),
        "mean_iou": round(float(ious.mean()), 4),
        "median_iou": round(float(np.median(ious)), 4),
        "iou_ge_50": round(float(np.mean(ious >= 0.50)), 4),
        "iou_ge_70": round(float(np.mean(ious >= 0.70)), 4),
        "mean_center_err_px": round(float(cerr.mean()), 2),
        "median_center_err_px": round(float(np.median(cerr)), 2),
    }


def _extract_refiner_features_for_box(
    frame_u8: np.ndarray,
    box: Sequence[float],
    *,
    letterbox: bool,
    multiscale: bool,
) -> dict:
    p_145 = _crop_patch(frame_u8, box, out_size=32, context_scale=1.45, letterbox=letterbox)
    img16 = resize_rgb_u8(p_145, 16).astype(np.float64).ravel() / 255.0
    cues = _compute_border_shadow_cues(frame_u8, box)
    if multiscale:
        p_115 = _crop_patch(frame_u8, box, out_size=32, context_scale=1.15, letterbox=letterbox)
        img16_tight = resize_rgb_u8(p_115, 16).astype(np.float64).ravel() / 255.0
        img_vec = np.concatenate([img16, img16_tight])
    else:
        img_vec = img16
    return {"patch32": p_145, "img": img_vec, "cues": cues}


def _exec_bipolar_regressor(os_inst: BipolarOS, instr_name: str, Q: np.ndarray, t_eff: float) -> np.ndarray:
    out = np.zeros((len(Q), 4), dtype=np.float64)
    for i in range(len(Q)):
        r = os_inst.execute(instr_name, minus=Q[i].tolist(), temperature=float(t_eff), mode="exact")
        out[i] = np.asarray(r["plus"], dtype=np.float64)
    return out


def run_experiment_a_bbox_refinement() -> dict:
    print("=== [Exp A] Raffinamento Bounding Box su Proposte Reali SDD (Shift + Scala + Coda d'Ombra) ===", flush=True)
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    tr_recs = _collect_perturbed_proposals(entries_map, TRAIN_SCENES, frames_per_video=8, max_per_frame=10, seed=42)
    te_recs = _collect_perturbed_proposals(entries_map, TEST_SCENES, frames_per_video=6, max_per_frame=10, seed=123)
    print(f"  Proposte estratte: Train={len(tr_recs)}, Test unseen={len(te_recs)}", flush=True)

    Y_tr = np.asarray([r["target"] for r in tr_recs], dtype=np.float64)
    gt_te = [r["gt_box"] for r in te_recs]
    raw_te = [r["prop_box"] for r in te_recs]
    is_shadow_te = np.asarray([r["is_shadow"] for r in te_recs], dtype=bool)

    # Extract STRETCH features
    tr_st = [_extract_refiner_features_for_box(r["frame"], r["prop_box"], letterbox=False, multiscale=False) for r in tr_recs]
    te_st = [_extract_refiner_features_for_box(r["frame"], r["prop_box"], letterbox=False, multiscale=False) for r in te_recs]

    Xtr_img_st, Xte_img_st, mu_img_st, sd_img_st = standardize_fit(
        np.asarray([x["img"] for x in tr_st]), np.asarray([x["img"] for x in te_st])
    )
    Xtr_cue_st, Xte_cue_st, mu_cue_st, sd_cue_st = standardize_fit(
        np.asarray([x["cues"] for x in tr_st]), np.asarray([x["cues"] for x in te_st])
    )
    Xtr_ws_st = extract_wavelet_scattering_2d(np.asarray([x["patch32"] for x in tr_st], dtype=np.uint8))
    Xte_ws_st = extract_wavelet_scattering_2d(np.asarray([x["patch32"] for x in te_st], dtype=np.uint8))
    # Fisher target labels for scattering subspace: 4 regression quadrants + shadow flag (strictly on train!)
    y_dir_tr = (
        (Y_tr[:, 0] > 0).astype(int)
        + 2 * (Y_tr[:, 1] > 0).astype(int)
        + 4 * (Y_tr[:, 2] + Y_tr[:, 3] < -0.15).astype(int)
    )
    Ztr_fs_st, Zte_fs_st = _fit_fisher_sphere(Xtr_ws_st, y_dir_tr, Xte_ws_st, reg=0.25)

    # Extract LETTERBOX + MULTISCALE features (needed for 1-step & 2-step iterative!)
    tr_lb = [_extract_refiner_features_for_box(r["frame"], r["prop_box"], letterbox=True, multiscale=True) for r in tr_recs]
    te_lb = [_extract_refiner_features_for_box(r["frame"], r["prop_box"], letterbox=True, multiscale=True) for r in te_recs]

    Xtr_img_lb, Xte_img_lb, mu_img_lb, sd_img_lb = standardize_fit(
        np.asarray([x["img"] for x in tr_lb]), np.asarray([x["img"] for x in te_lb])
    )
    Xtr_cue_lb, Xte_cue_lb, mu_cue_lb, sd_cue_lb = standardize_fit(
        np.asarray([x["cues"] for x in tr_lb]), np.asarray([x["cues"] for x in te_lb])
    )
    Xtr_ws_lb = extract_wavelet_scattering_2d(np.asarray([x["patch32"] for x in tr_lb], dtype=np.uint8))
    Xte_ws_lb = extract_wavelet_scattering_2d(np.asarray([x["patch32"] for x in te_lb], dtype=np.uint8))
    # Compute Fisher projection matrix explicitly so we can transform Step-2 re-cropped patches
    mu_ws, sd_ws = Xtr_ws_lb.mean(axis=0), np.where(Xtr_ws_lb.std(axis=0) > 1e-5, Xtr_ws_lb.std(axis=0), 1.0)
    Zws_tr = (Xtr_ws_lb - mu_ws) / sd_ws
    classes_d = sorted(set(y_dir_tr.tolist()))
    D_ws = Zws_tr.shape[1]
    mean_all = Zws_tr.mean(axis=0)
    S_B = np.zeros((D_ws, D_ws))
    S_W = np.zeros((D_ws, D_ws))
    for c in classes_d:
        Zc = Zws_tr[y_dir_tr == c]
        mc = Zc.mean(axis=0)
        dm = (mc - mean_all)[:, None]
        S_B += (1.0 / len(classes_d)) * (dm @ dm.T)
        diff = Zc - mc[None, :]
        S_W += (1.0 / len(classes_d)) * ((diff.T @ diff) / max(len(Zc), 1))
    S_W_reg = 0.75 * S_W + 0.25 * (np.trace(S_W) / max(D_ws, 1)) * np.eye(D_ws)
    L_c = np.linalg.cholesky(S_W_reg + 1e-6 * np.eye(D_ws))
    L_inv = np.linalg.inv(L_c)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (L_inv @ S_B @ L_inv.T + (L_inv @ S_B @ L_inv.T).T))
    ord_e = np.argsort(eigvals)[::-1][: max(len(classes_d) - 1, 2)]
    W_fis_lb = L_inv.T @ eigvecs[:, ord_e]

    def _proj_ws_lb(X_raw: np.ndarray) -> np.ndarray:
        return _l2_normalize_rows(((X_raw - mu_ws) / sd_ws) @ W_fis_lb)

    Ztr_fs_lb = _proj_ws_lb(Xtr_ws_lb)
    Zte_fs_lb = _proj_ws_lb(Xte_ws_lb)

    # Install all regressors inside ONE native BipolarOS
    os_reg = BipolarOS()
    syms = [f"b_{i}" for i in range(len(tr_recs))]

    # 1) Concat raw stretch (Image + cues + Fisher)
    M_concat_tr = np.hstack([Xtr_img_st, Xtr_cue_st, Ztr_fs_st])
    M_concat_te = np.hstack([Xte_img_st, Xte_cue_st, Zte_fs_st])
    os_reg.install(Instruction("reg_concat", M_concat_tr, Y_tr, syms))
    pred_d_concat = _exec_bipolar_regressor(os_reg, "reg_concat", M_concat_te, t_eff=1.0 * (M_concat_tr.shape[1] / 40.0))
    boxes_concat = [apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.80) for r, d in zip(te_recs, pred_d_concat)]

    # 2) Dual-Sphere stretch (equal 1/3 Image + 1/3 Fisher + 1/3 Border/Shadow Cues)
    w_s = 1.0 / np.sqrt(3.0)
    M_ds_st_tr = np.hstack([w_s * _l2_normalize_rows(Xtr_img_st), w_s * Ztr_fs_st, w_s * _l2_normalize_rows(Xtr_cue_st)])
    M_ds_st_te = np.hstack([w_s * _l2_normalize_rows(Xte_img_st), w_s * Zte_fs_st, w_s * _l2_normalize_rows(Xte_cue_st)])
    os_reg.install(Instruction("reg_ds_stretch", M_ds_st_tr, Y_tr, syms))
    pred_d_ds_st = _exec_bipolar_regressor(os_reg, "reg_ds_stretch", M_ds_st_te, t_eff=0.055)
    boxes_ds_st = [apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.85) for r, d in zip(te_recs, pred_d_ds_st)]

    # 3) Triple-Sphere letterbox + multiscale + border/shadow cues (1 step)
    M_lb_tr = np.hstack([w_s * _l2_normalize_rows(Xtr_img_lb), w_s * Ztr_fs_lb, w_s * _l2_normalize_rows(Xtr_cue_lb)])
    M_lb_te = np.hstack([w_s * _l2_normalize_rows(Xte_img_lb), w_s * Zte_fs_lb, w_s * _l2_normalize_rows(Xte_cue_lb)])
    os_reg.install(Instruction("reg_lb_ms", M_lb_tr, Y_tr, syms))
    pred_d_lb1 = _exec_bipolar_regressor(os_reg, "reg_lb_ms", M_lb_te, t_eff=0.055)
    boxes_lb1 = [apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.80) for r, d in zip(te_recs, pred_d_lb1)]

    # 4) 2-Step Iterative Refinement (re-crop on boxes_lb1 and run BipolarOS a second time!)
    te_lb2 = [_extract_refiner_features_for_box(r["frame"], b1, letterbox=True, multiscale=True) for r, b1 in zip(te_recs, boxes_lb1)]
    Xte_img_lb2 = (np.asarray([x["img"] for x in te_lb2]) - mu_img_lb) / sd_img_lb
    Xte_cue_lb2 = (np.asarray([x["cues"] for x in te_lb2]) - mu_cue_lb) / sd_cue_lb
    Zte_fs_lb2 = _proj_ws_lb(extract_wavelet_scattering_2d(np.asarray([x["patch32"] for x in te_lb2], dtype=np.uint8)))
    M_lb_te2 = np.hstack([w_s * _l2_normalize_rows(Xte_img_lb2), w_s * Zte_fs_lb2, w_s * _l2_normalize_rows(Xte_cue_lb2)])
    pred_d_lb2 = _exec_bipolar_regressor(os_reg, "reg_lb_ms", M_lb_te2, t_eff=0.045)
    boxes_lb2 = [apply_box_delta(b1, d, r["W"], r["H"], strength=0.65) for r, b1, d in zip(te_recs, boxes_lb1, pred_d_lb2)]

    # 5) Dedicated Shadow-Tail Regressor (only border/luma/asymmetry cues on unit sphere)
    tr_cue_only = _l2_normalize_rows(Xtr_cue_lb)
    te_cue_only = _l2_normalize_rows(Xte_cue_lb)
    os_reg.install(Instruction("reg_shadow_tail", tr_cue_only, Y_tr, syms))
    pred_d_sh = _exec_bipolar_regressor(os_reg, "reg_shadow_tail", te_cue_only, t_eff=0.05)
    boxes_sh = [apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.85) for r, d in zip(te_recs, pred_d_sh)]

    results_all = [
        _eval_boxes_metrics(raw_te, gt_te, "1. Proposta Grezza (Nessun Raffinamento)"),
        _eval_boxes_metrics(boxes_concat, gt_te, "2. Concat. Grezza 1-Step (Stretch)"),
        _eval_boxes_metrics(boxes_ds_st, gt_te, "3. Doppia Sfera + Cue Bordi 1-Step (Stretch)"),
        _eval_boxes_metrics(boxes_lb1, gt_te, "4. Sfera + Letterbox + Multi-Scala 1-Step"),
        _eval_boxes_metrics(boxes_lb2, gt_te, "5. Sfera + Letterbox + Multi-Scala 2-Step Iterativo"),
        _eval_boxes_metrics(boxes_sh, gt_te, "6. Solo Regressore Coda d'Ombra (24 cue bordi)"),
    ]

    # Shadow-only subset evaluation
    sh_idx = np.flatnonzero(is_shadow_te)
    gt_sh = [gt_te[i] for i in sh_idx]
    shadow_subset = [
        _eval_boxes_metrics([raw_te[i] for i in sh_idx], gt_sh, "Proposta Grezza (Solo Code d'Ombra)"),
        _eval_boxes_metrics([boxes_sh[i] for i in sh_idx], gt_sh, "Regressore Coda d'Ombra (24 cue)"),
        _eval_boxes_metrics([boxes_lb2[i] for i in sh_idx], gt_sh, "Sfera+Letterbox 2-Step (Solo Ombre)"),
    ]

    for row in results_all:
        print(
            f"  {row['method']:52s} | IoU={row['mean_iou']:.4f} (med {row['median_iou']:.4f}) "
            f"| IoU>=0.5={row['iou_ge_50']*100:5.1f}% | ErrCentro={row['mean_center_err_px']:5.2f} px",
            flush=True,
        )
    print(f"  [Sottoinsieme Solo Ombre, n={len(sh_idx)}]", flush=True)
    for row in shadow_subset:
        print(
            f"    {row['method']:48s} | IoU={row['mean_iou']:.4f} | IoU>=0.5={row['iou_ge_50']*100:5.1f}% | Err={row['mean_center_err_px']:5.2f} px",
            flush=True,
        )
    return {
        "n_train": len(tr_recs),
        "n_test": len(te_recs),
        "n_test_shadow": int(len(sh_idx)),
        "all_proposals": results_all,
        "shadow_subset": shadow_subset,
        "syn2pre_ticks": int(os_reg.core.ticks),
    }


# ---------------------------------------------------------------------------
# Experiment B: Multi-Space Unit Sphere Ablation (Image + FM + WS + HOG)
# ---------------------------------------------------------------------------

def _eval_cls_space(
    M_tr: np.ndarray,
    y_tr: np.ndarray,
    M_te: np.ndarray,
    y_te: np.ndarray,
    sel: np.ndarray,
    mass: np.ndarray,
    t_eff: float,
    name: str,
) -> dict:
    n_c = 7
    M_plus = np.zeros((len(sel), n_c), dtype=np.float64)
    M_plus[np.arange(len(sel)), y_tr[sel]] = 1.0
    os_inst = BipolarOS()
    os_inst.install(Instruction("clf", M_tr[sel], M_plus, [f"w_{i}" for i in range(len(sel))], mass=mass))

    probs = np.zeros((len(M_te), n_c), dtype=np.float64)
    for i in range(len(M_te)):
        r = os_inst.execute("clf", minus=M_te[i].tolist(), temperature=float(t_eff), mode="exact")
        p = np.clip(np.asarray(r["plus"], dtype=np.float64), 0.0, 1.0)
        s = float(p.sum())
        probs[i] = p / s if s > 1e-12 else np.full(n_c, 1.0 / n_c)

    y_bin = (y_te > 0).astype(int)
    p_obj = 1.0 - probs[:, 0]
    auroc = auroc_binary(y_bin, p_obj)
    pred_b = (p_obj >= 0.5).astype(int)
    tp = int(np.sum((pred_b == 1) & (y_bin == 1)))
    fp = int(np.sum((pred_b == 1) & (y_bin == 0)))
    fn = int(np.sum((pred_b == 0) & (y_bin == 1)))
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1_obj = 2 * pr * rc / max(pr + rc, 1e-12)

    obj_m = y_te > 0
    ct, cp = y_te[obj_m] - 1, np.argmax(probs[obj_m, 1:], axis=1)
    cls_acc = float(np.mean(ct == cp))
    f1s = []
    for c in sorted(set(ct.tolist())):
        ctp = int(np.sum((cp == c) & (ct == c)))
        cfp = int(np.sum((cp == c) & (ct != c)))
        cfn = int(np.sum((cp != c) & (ct == c)))
        cpr, crc = ctp / max(ctp + cfp, 1), ctp / max(ctp + cfn, 1)
        f1s.append(2 * cpr * crc / max(cpr + crc, 1e-12))

    return {
        "name": name,
        "feature_dim": int(M_tr.shape[1]),
        "obj_auroc": round(auroc, 4),
        "obj_f1": round(f1_obj, 4),
        "cls_acc": round(cls_acc, 4),
        "cls_macro_f1": round(float(np.mean(f1s)), 4),
        "t_eff": round(float(t_eff), 5),
    }


def run_experiment_b_multispace_spheres() -> dict:
    print("\n=== [Exp B] Multi-Space Unit Sphere Ablation su 863 Ritagli Reali SDD Mai Visti ===", flush=True)
    tr, te = load_or_build_real_sdd_crops(DIAG_DIR / "results" / "real_sdd_crops_64.npz")
    y_tr, y_te = tr["labels"].astype(int), te["labels"].astype(int)
    tr_c, te_c = tr["crops_64"], te["crops_64"]

    # Deterministic stratified 439 witnesses
    rng = np.random.default_rng(42)
    present = sorted(set(y_tr.tolist()))
    per_c = max(8, 800 // len(present))
    sel_list, mass_list = [], []
    for c in present:
        ci = np.flatnonzero(y_tr == c)
        pick = rng.choice(ci, size=per_c, replace=False) if len(ci) > per_c else ci
        sel_list.append(pick)
        mass_list.append(np.full(len(pick), 1.0 / len(pick)))
    sel = np.concatenate(sel_list)
    mass = np.concatenate(mass_list)

    Xtr_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in tr_c], dtype=np.float64)
    Xte_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in te_c], dtype=np.float64)
    Xtr_img_std, Xte_img_std, _, _ = standardize_fit(Xtr_raw, Xte_raw)
    Xtr_img_sph = _l2_normalize_rows(Xtr_img_std)
    Xte_img_sph = _l2_normalize_rows(Xte_img_std)

    Xtr_ws = extract_wavelet_scattering_2d(tr_c)
    Xte_ws = extract_wavelet_scattering_2d(te_c)
    Ztr_ws, Zte_ws = _fit_fisher_sphere(Xtr_ws, y_tr, Xte_ws, reg=0.25)

    Xtr_fm = extract_fourier_mellin_space(tr_c)
    Xte_fm = extract_fourier_mellin_space(te_c)
    Ztr_fm, Zte_fm = _fit_fisher_sphere(Xtr_fm, y_tr, Xte_fm, reg=0.25)

    Xtr_hog = extract_hog_space(tr_c)
    Xte_hog = extract_hog_space(te_c)
    Ztr_hog, Zte_hog = _fit_fisher_sphere(Xtr_hog, y_tr, Xte_hog, reg=0.25)

    c2 = 1.0 / np.sqrt(2.0)
    c3 = 1.0 / np.sqrt(3.0)
    c4 = 1.0 / 2.0

    configs = [
        ("1. Solo Immagine (z-score)", Xtr_img_std, Xte_img_std, 19.2),
        ("2. Solo Wavelet+Fisher+Sfera", Ztr_ws, Zte_ws, 0.012),
        ("3. Solo Fourier–Mellin+Fisher+Sfera", Ztr_fm, Zte_fm, 0.012),
        ("4. Solo HOG+Fisher+Sfera", Ztr_hog, Zte_hog, 0.012),
        ("5. Doppia Sfera (Img + WS/Fisher)", np.hstack([c2 * Xtr_img_sph, c2 * Ztr_ws]), np.hstack([c2 * Xte_img_sph, c2 * Zte_ws]), 0.0146),
        ("6. Tripla Sfera (Img + FM/F + WS/F)", np.hstack([c3 * Xtr_img_sph, c3 * Ztr_fm, c3 * Ztr_ws]), np.hstack([c3 * Xte_img_sph, c3 * Zte_fm, c3 * Zte_ws]), 0.016),
        ("7. Quadrupla Sfera (Img+FM+WS+HOG)", np.hstack([c4 * Xtr_img_sph, c4 * Ztr_fm, c4 * Ztr_ws, c4 * Ztr_hog]), np.hstack([c4 * Xte_img_sph, c4 * Zte_fm, c4 * Zte_ws, c4 * Zte_hog]), 0.017),
    ]
    rows = []
    for name, Atr, Ate, teff in configs:
        r = _eval_cls_space(Atr, y_tr, Ate, y_te, sel, mass, teff, name)
        rows.append(r)
        print(
            f"  {name:38s} | AUROC={r['obj_auroc']*100:5.1f}% | ObjF1={r['obj_f1']*100:5.1f}% "
            f"| 6-Cls={r['cls_acc']*100:5.1f}% | MacroF1={r['cls_macro_f1']*100:5.1f}%",
            flush=True,
        )
    return {"n_witnesses": int(len(sel)), "n_test": int(len(y_te)), "models": rows}


# ---------------------------------------------------------------------------
# Experiment C: Back-to-Box Kinematic Feedback on Real Auto-Annotated Tracks
# ---------------------------------------------------------------------------

def _rolling_median_ema(arr: np.ndarray, k: int = 5, alpha: float = 0.45) -> np.ndarray:
    n = len(arr)
    if n < 3:
        return arr.copy()
    half = k // 2
    med = np.empty_like(arr)
    for i in range(n):
        med[i] = np.median(arr[max(0, i - half): min(n, i + half + 1)])
    out = np.empty_like(arr)
    out[0] = med[0]
    for i in range(1, n):
        out[i] = alpha * med[i] + (1.0 - alpha) * out[i - 1]
    return out


def _velocity_gated_centers(cx: np.ndarray, cy: np.ndarray, max_step_px: float = 18.0) -> tuple[np.ndarray, np.ndarray]:
    n = len(cx)
    if n < 3:
        return cx.copy(), cy.copy()
    ox, oy = cx.copy(), cy.copy()
    vx, vy = 0.0, 0.0
    for i in range(1, n):
        px, py = ox[i - 1] + vx, oy[i - 1] + vy
        dx, dy = ox[i] - px, oy[i] - py
        dist = float(np.hypot(dx, dy))
        if dist > max_step_px:
            # Clamp shadow-induced center jump toward constant-velocity prediction
            scale = max_step_px / max(dist, 1e-6)
            ox[i] = px + dx * scale
            oy[i] = py + dy * scale
        vx = 0.65 * (ox[i] - ox[i - 1]) + 0.35 * vx
        vy = 0.65 * (oy[i] - oy[i - 1]) + 0.35 * vy
    return ox, oy


def run_experiment_c_back_to_box() -> dict:
    print("\n=== [Exp C] Feedback Cinematico Back-to-Box sulle Tracce Reali Auto-Annotate ===", flush=True)
    # 1. Learn canonical median box sizes (normalized to 2360px diag) STRICTLY from TRAIN_SCENES
    tr_cache = np.load(DIAG_DIR / "results" / "real_sdd_crops_64.npz", allow_pickle=False)
    tr_lbls = tr_cache["tr_labels"].astype(int)
    tr_boxes = tr_cache["tr_boxes"].astype(np.float64)
    tr_hws = tr_cache["tr_orig_hws"].astype(np.float64)
    class_canon_wh: dict[str, tuple[float, float]] = {}
    for c_idx, cname in enumerate(CLASS_NAMES):
        m = tr_lbls == (c_idx + 1)
        if m.sum() >= 5:
            diag = np.hypot(tr_hws[m, 1], tr_hws[m, 0])
            sn = 2360.0 / np.maximum(diag, 1.0)
            ws = (tr_boxes[m, 2] - tr_boxes[m, 0]) * sn
            hs = (tr_boxes[m, 3] - tr_boxes[m, 1]) * sn
            class_canon_wh[cname] = (float(np.median(ws)), float(np.median(hs)))
        else:
            class_canon_wh[cname] = (38.0, 44.0)

    # 2. Match real auto_annotations against SDD ground truth per frame
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    videos_eval = ("coupa/video0", "gates/video2", "little/video0", "nexus/video5")

    raw_b_all, smooth_b_all, vel_b_all, prior_b_all, gt_b_all = [], [], [], [], []
    per_video = {}

    for vkey in videos_eval:
        auto_p = TRAJ_DIR / "auto_annotations" / vkey / "annotations.txt"
        if not auto_p.is_file() or vkey not in entries_map:
            continue
        entry = entries_map[vkey]
        auto_rows = read_annotations(auto_p, keep_lost=False)
        gt_rows = read_annotations(entry.annotations_path, keep_lost=False)
        gt_by_f = group_by_frame(gt_rows, include_lost=False)

        with VideoReader(entry.video_path) as vr:
            W, H = vr.meta.width, vr.meta.height
            diag_v = float(np.hypot(W, H))

        # Apply temporal & kinematic corrections per auto track BEFORE matching
        tracks = group_by_track(auto_rows, include_lost=False)
        corr_by_f: dict[int, list[dict]] = {}
        for tid, trows in tracks.items():
            trows = sorted(trows, key=lambda r: r.frame)
            if len(trows) < 2:
                continue
            boxes = np.asarray([r.box for r in trows], dtype=np.float64)
            cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
            cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
            w = np.maximum(4.0, boxes[:, 2] - boxes[:, 0])
            h = np.maximum(4.0, boxes[:, 3] - boxes[:, 1])

            sm_cx = _rolling_median_ema(cx, k=5, alpha=0.45)
            sm_cy = _rolling_median_ema(cy, k=5, alpha=0.45)
            sm_w = _rolling_median_ema(w, k=7, alpha=0.35)
            sm_h = _rolling_median_ema(h, k=7, alpha=0.35)

            vcx, vcy = _velocity_gated_centers(cx, cy, max_step_px=14.0)
            vcx_s = _rolling_median_ema(vcx, k=5, alpha=0.45)
            vcy_s = _rolling_median_ema(vcy, k=5, alpha=0.45)

            # Pull oversized shadow-tailed boxes smoothly toward canonical train-set size for the track class
            lbl_counts: dict[str, int] = {}
            for r in trows:
                lbl_counts[r.label] = lbl_counts.get(r.label, 0) + 1
            dom_lbl = max(lbl_counts, key=lbl_counts.get)
            cw_norm, ch_norm = class_canon_wh.get(dom_lbl, (38.0, 44.0))
            cw = cw_norm * (diag_v / 2360.0)
            ch = ch_norm * (diag_v / 2360.0)
            pr_w = np.where(sm_w > 1.25 * cw, 0.45 * sm_w + 0.55 * cw, 0.75 * sm_w + 0.25 * cw)
            pr_h = np.where(sm_h > 1.25 * ch, 0.45 * sm_h + 0.55 * ch, 0.75 * sm_h + 0.25 * ch)

            for i, r in enumerate(trows):
                f = r.frame
                b_raw = tuple(float(v) for v in r.box)
                b_sm = (sm_cx[i] - 0.5 * sm_w[i], sm_cy[i] - 0.5 * sm_h[i], sm_cx[i] + 0.5 * sm_w[i], sm_cy[i] + 0.5 * sm_h[i])
                b_vel = (vcx_s[i] - 0.5 * sm_w[i], vcy_s[i] - 0.5 * sm_h[i], vcx_s[i] + 0.5 * sm_w[i], vcy_s[i] + 0.5 * sm_h[i])
                b_pri = (vcx_s[i] - 0.5 * pr_w[i], vcy_s[i] - 0.5 * pr_h[i], vcx_s[i] + 0.5 * pr_w[i], vcy_s[i] + 0.5 * pr_h[i])
                corr_by_f.setdefault(f, []).append({"raw": b_raw, "sm": b_sm, "vel": b_vel, "pri": b_pri})

        # Match auto detections to nearest GT (center dist <= 80px) to measure box accuracy change
        v_raw, v_sm, v_vel, v_pri, v_gt = [], [], [], [], []
        for f, items in corr_by_f.items():
            gts = [g for g in gt_by_f.get(f, []) if g.lost == 0 and g.occluded == 0 and g.label in CLASS_TO_IDX]
            if not gts:
                continue
            for it in items:
                best_g = min(gts, key=lambda g: box_center_err(it["raw"], g.box))
                if box_center_err(it["raw"], best_g.box) <= 80.0:
                    v_raw.append(it["raw"])
                    v_sm.append(it["sm"])
                    v_vel.append(it["vel"])
                    v_pri.append(it["pri"])
                    v_gt.append(best_g.box)
        if v_gt:
            per_video[vkey] = {
                "n_matched_boxes": len(v_gt),
                "raw": _eval_boxes_metrics(v_raw, v_gt, "raw"),
                "smooth": _eval_boxes_metrics(v_sm, v_gt, "smooth"),
                "vel_gated": _eval_boxes_metrics(v_vel, v_gt, "vel_gated"),
                "class_prior": _eval_boxes_metrics(v_pri, v_gt, "class_prior"),
            }
            raw_b_all.extend(v_raw)
            smooth_b_all.extend(v_sm)
            vel_b_all.extend(v_vel)
            prior_b_all.extend(v_pri)
            gt_b_all.extend(v_gt)

    overall = [
        _eval_boxes_metrics(raw_b_all, gt_b_all, "1. Box Grezzi Annotatore Auto"),
        _eval_boxes_metrics(smooth_b_all, gt_b_all, "2. Mediana Temporale + EMA"),
        _eval_boxes_metrics(vel_b_all, gt_b_all, "3. Filtro Velocità + Rigetto Salti Ombra"),
        _eval_boxes_metrics(prior_b_all, gt_b_all, "4. Feedback Back-to-Box (Taglia Canonica TRAIN)"),
    ]
    for row in overall:
        print(
            f"  {row['method']:48s} | IoU={row['mean_iou']:.4f} | IoU>=0.5={row['iou_ge_50']*100:5.1f}% "
            f"| ErrCentro={row['mean_center_err_px']:5.2f} px (med {row['median_center_err_px']:5.2f})",
            flush=True,
        )
    return {
        "train_canonical_wh_2360": {k: [round(v[0], 1), round(v[1], 1)] for k, v in class_canon_wh.items()},
        "overall": overall,
        "per_video": per_video,
    }


# ---------------------------------------------------------------------------
# Summary 3-Panel Figure
# ---------------------------------------------------------------------------

def plot_results(res_a: dict, res_b: dict, res_c: dict, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.4), dpi=150)

    # Panel A: Bounding Box Refinement (IoU & Center Error)
    ax0 = axes[0]
    a_rows = res_a["all_proposals"]
    labels_a = ["Grezzo", "Concat\n1-Step", "Sfera\nStretch", "Letterbox\n1-Step", "Letterbox\n2-Step", "Solo\nOmbra"]
    xa = np.arange(len(a_rows))
    bars = ax0.bar(xa, [r["mean_iou"] * 100 for r in a_rows], color=["#94a3b8", "#f59e0b", "#3b82f6", "#06b6d4", "#16a34a", "#a855f7"])
    for b, r in zip(bars, a_rows):
        h = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%\n({r['mean_center_err_px']:.1f}px)", ha="center", fontsize=6.9, fontweight="bold")
    ax0.set_xticks(xa)
    ax0.set_xticklabels(labels_a, fontsize=8)
    ax0.set_ylim(0, 92)
    ax0.set_ylabel("Mean IoU su Proposte SDD Mai Viste (%)")
    ax0.set_title("A. Raffinamento Box & Rimozione Ombra (Syn²Pre)")
    ax0.grid(axis="y", alpha=0.3)

    # Panel B: Multi-Space Unit Sphere Ablation
    ax1 = axes[1]
    b_rows = res_b["models"]
    labels_b = ["Solo\nImg", "WS+F", "FM+F", "HOG+F", "Doppia\nSfera", "Tripla\nSfera", "Quad.\nSfera"]
    xb = np.arange(len(b_rows))
    w = 0.36
    b1 = ax1.bar(xb - w / 2, [r["obj_auroc"] * 100 for r in b_rows], w, color="#2563eb", label="AUROC Ogg/Sfondo (%)")
    b2 = ax1.bar(xb + w / 2, [r["cls_acc"] * 100 for r in b_rows], w, color="#16a34a", label="Acc. 6 Classi (%)")
    for bars_g in (b1, b2):
        for b in bars_g:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", fontsize=6.7, fontweight="bold")
    ax1.set_xticks(xb)
    ax1.set_xticklabels(labels_b, fontsize=7.6)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Score su 863 Ritagli SDD Mai Visti (%)")
    ax1.set_title("B. Ablation Multi-Sfera (Immagine, FM, WS, HOG)")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)

    # Panel C: Back-to-Box Kinematic Feedback
    ax2 = axes[2]
    c_rows = res_c["overall"]
    labels_c = ["Auto\nGrezzo", "Mediana\n+ EMA", "Filtro\nVelocità", "Back-to-Box\nCanonico"]
    xc = np.arange(len(c_rows))
    c1 = ax2.bar(xc - w / 2, [r["mean_iou"] * 100 for r in c_rows], w, color="#0ea5e9", label="Mean IoU (%)")
    c2 = ax2.bar(xc + w / 2, [r["mean_center_err_px"] for r in c_rows], w, color="#e11d48", label="Errore Centro (px)")
    for b in c1:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", fontsize=7.4, fontweight="bold")
    for b in c2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}px", ha="center", fontsize=7.4, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(labels_c, fontsize=8.2)
    ax2.set_ylim(0, 58)
    ax2.set_ylabel("IoU (%) / Errore Medio Centro (px)")
    ax2.set_title("C. Feedback Cinematico Back-to-Box (Tracce Reali)")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    res_a = run_experiment_a_bbox_refinement()
    res_b = run_experiment_b_multispace_spheres()
    res_c = run_experiment_c_back_to_box()

    fig_p = EXP_DIR / "figures" / "fig_bbox_accuracy_suite.png"
    plot_results(res_a, res_b, res_c, fig_p)

    forbidden = verify_no_neural_libraries()
    assert forbidden == [], f"Librerie neurali rilevate: {forbidden}"

    out = {
        "experiment": "05_bbox_accuracy_experiments",
        "exp_a_bbox_refinement": res_a,
        "exp_b_multispace_spheres": res_b,
        "exp_c_back_to_box": res_c,
        "figure_path": str(fig_p),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "forbidden_neural_modules": forbidden,
    }
    res_p = EXP_DIR / "results" / "bbox_experiments_results.json"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[COMPLETATO in {out['elapsed_sec']}s] Risultati -> {res_p}", flush=True)


if __name__ == "__main__":
    main()
