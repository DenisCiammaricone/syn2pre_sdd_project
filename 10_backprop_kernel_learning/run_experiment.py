"""Esperimento 10: Backpropagation (100% NumPy) per Imparare i Kernel Convoluzionali Migliori su SDD.

Zero librerie neurali (zero PyTorch/TensorFlow/SciPy/sklearn):
  - Gradient check numerico (differenze finite centrali) prima del training;
  - Estrazione parallela (12 core) da 12 video di TRAIN (6/6 scene ufficiali, ZERO leakage);
  - Valutazione rigorosa su TUTTI i 6 video ufficiali di VAL (`bookstore/video3`, `coupa/video2`,
    `deathCircle/video3`, `gates/video1`, `hyang/video5`, `nexus/video7`);
  - Esportazione esatta dei kernel appresi dentro `BipolarOS` come `Instruction` a 2 testimoni
    con attivazione `tanh` esatta (`max_abs_err` verificato);
  - Test reale di annotazione video su `coupa/video2` e `gates/video1` (40 frame VAL reali da
    `conv24_calibration_cache.json`).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_NUM_THREADS", "1")

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve()
EXP_DIR = _HERE.parent
PROJ_ROOT = EXP_DIR.parent
ANN_DIR = PROJ_ROOT / "02_video_annotator"
DIAG_DIR = PROJ_ROOT / "03_vision_limits_diagnostics"
SDD_ROOT = PROJ_ROOT.parent / "SDD"
WORKSPACE_ROOT = next((p for p in _HERE.parents if (p / "synpre" / "core.py").is_file()), PROJ_ROOT.parents[1])

for p in (WORKSPACE_ROOT, ANN_DIR, DIAG_DIR, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synpre.core import Instruction  # noqa: E402
from synpre.os import BipolarOS  # noqa: E402
from src.conv_bbox_refiner import apply_box_delta, compute_border_shadow_cues, compute_box_target  # noqa: E402
from src.sdd_format import CLASS_NAMES, CLASS_TO_IDX, bbox_iou, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.video_io import VideoReader  # noqa: E402
from diagnostics.data_loader import auroc_binary  # noqa: E402

import backprop_kernels as bk  # noqa: E402


# Diverse official TRAIN subset (12 videos covering ALL 6 official train scenes, ZERO leakage!)
TRAIN_12: tuple[str, ...] = (
    "bookstore/video0", "bookstore/video4",
    "coupa/video3",
    "deathCircle/video0", "deathCircle/video2",
    "gates/video0", "gates/video8",
    "hyang/video2", "hyang/video7", "hyang/video11",
    "nexus/video1", "nexus/video8",
)

# ALL 6 official VAL videos from sdd_processed_meta.json
VAL_6: tuple[str, ...] = (
    "bookstore/video3",
    "coupa/video2",
    "deathCircle/video3",
    "gates/video1",
    "hyang/video5",
    "nexus/video7",
)

CROP_SZ = 20
CTX_SCALE_CLS = 1.40
CTX_SCALE_BOX = 1.55


# ---------------------------------------------------------------------------
# 4-Channel Scene-Invariant Local Tensor Extraction (from Full-Res Frame!)
# ---------------------------------------------------------------------------

def extract_4ch_patch(frame_u8: np.ndarray, box, *, context_scale: float = 1.45, out_size: int = 20) -> np.ndarray:
    """Return float32 (out_size, out_size, 4): [luma_centered, diff_bg, luma_rel, chroma_dist]."""
    H, W = frame_u8.shape[:2]
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    bw = max(6.0, float(box[2]) - float(box[0])) * context_scale
    bh = max(6.0, float(box[3]) - float(box[1])) * context_scale

    x1 = int(np.clip(np.floor(cx - 0.5 * bw), 0, max(0, W - 2)))
    y1 = int(np.clip(np.floor(cy - 0.5 * bh), 0, max(0, H - 2)))
    x2 = int(np.clip(np.ceil(cx + 0.5 * bw), x1 + 2, W))
    y2 = int(np.clip(np.ceil(cy + 0.5 * bh), y1 + 2, H))

    sub = frame_u8[y1:y2, x1:x2]
    rgb = np.asarray(Image.fromarray(sub).resize((out_size, out_size), Image.BILINEAR), dtype=np.float64) / 255.0

    # Local background from outer border ring
    ring = np.concatenate([rgb[0, :, :], rgb[-1, :, :], rgb[1:-1, 0, :], rgb[1:-1, -1, :]], axis=0)
    bg_rgb = np.median(ring, axis=0)
    bg_luma = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]) + 1e-4

    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    luma_centered = (luma - bg_luma) * 2.5
    diff_bg = np.linalg.norm(rgb - bg_rgb[None, None, :], axis=-1) * 2.5
    luma_rel = np.clip((luma - bg_luma) / (bg_luma + 0.08), -2.5, 2.5)

    # Color chroma distance (shadow-invariant!)
    rgb_sum = rgb.sum(axis=-1, keepdims=True) + 1e-3
    bg_sum = float(bg_rgb.sum()) + 1e-3
    chroma_dist = np.linalg.norm(rgb / rgb_sum - (bg_rgb / bg_sum)[None, None, :], axis=-1) * 4.0

    return np.stack([luma_centered, diff_bg, luma_rel, chroma_dist], axis=-1).astype(np.float32)


def _worker_extract_video(args: tuple) -> dict:
    vi, vkey, vpath, apath, frames_per_vid, max_pos_per_f, max_neg_per_f, max_box_per_f, seed = args
    rng = np.random.default_rng(seed + vi * 131)
    shadow_ang = np.deg2rad(35.0 + 18.0 * (vi % 3))
    sdx_u, sdy_u = float(np.cos(shadow_ang)), float(np.sin(shadow_ang))
    scene = vkey.split("/")[0]

    rows = read_annotations(Path(apath), keep_lost=False)
    by_f = group_by_frame(rows, include_lost=False)

    cls_X, cls_y_obj, cls_y_cls, cls_scenes = [], [], [], []
    box_X, box_cues, box_Y, box_sh, box_prop, box_gt, box_wh, box_scenes = [], [], [], [], [], [], [], []

    with VideoReader(vpath) as vr:
        W, H = vr.meta.width, vr.meta.height
        total_v = int(vr.meta.frame_count)
        avail = sorted(f for f in by_f if 0 <= f < total_v) if total_v > 0 else sorted(by_f.keys())
        if not avail:
            return {"n_cls": 0, "n_box": 0}
        pick_idx = np.linspace(0, len(avail) - 1, min(frames_per_vid, len(avail)), dtype=int)
        for fidx in [avail[i] for i in sorted(set(pick_idx.tolist()))]:
            fr = vr.read_frame(fidx)
            if fr is None:
                continue
            gts = [r for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
            if not gts:
                continue
            all_gt_boxes = [tuple(float(v) for v in r.box) for r in gts]

            # 1) Positives for Obj/BG + 6-Class classification
            gts_pos = list(gts)
            if len(gts_pos) > max_pos_per_f:
                sel = rng.choice(len(gts_pos), size=max_pos_per_f, replace=False)
                gts_pos = [gts_pos[i] for i in sel]
            size_pool = []
            for r in gts_pos:
                gb = tuple(float(v) for v in r.box)
                gw, gh = max(10.0, gb[2] - gb[0]), max(10.0, gb[3] - gb[1])
                size_pool.append((gw, gh))
                cls_X.append(extract_4ch_patch(fr, gb, context_scale=CTX_SCALE_CLS, out_size=CROP_SZ))
                cls_y_obj.append(1.0)
                cls_y_cls.append(CLASS_TO_IDX[r.label])
                cls_scenes.append(scene)

            # 2) Hard-negative background crops (matching size distribution, avoiding GT IoU > 0.05)
            n_neg = 0
            attempts = 0
            while n_neg < max_neg_per_f and attempts < max_neg_per_f * 12:
                attempts += 1
                gw, gh = size_pool[int(rng.integers(0, len(size_pool)))]
                x1 = float(rng.uniform(4.0, max(5.0, W - gw - 4.0)))
                y1 = float(rng.uniform(4.0, max(5.0, H - gh - 4.0)))
                cand = (x1, y1, x1 + gw, y1 + gh)
                if any(bbox_iou(cand, gb) > 0.05 for gb in all_gt_boxes):
                    continue
                cls_X.append(extract_4ch_patch(fr, cand, context_scale=CTX_SCALE_CLS, out_size=CROP_SZ))
                cls_y_obj.append(0.0)
                cls_y_cls.append(-1)
                cls_scenes.append(scene)
                n_neg += 1

            # 3) Perturbed boxes for BBox refinement kernel learning
            gts_box = list(gts)
            if len(gts_box) > max_box_per_f:
                sel = rng.choice(len(gts_box), size=max_box_per_f, replace=False)
                gts_box = [gts_box[i] for i in sel]
            for r in gts_box:
                gb = tuple(float(v) for v in r.box)
                gw, gh = max(6.0, gb[2] - gb[0]), max(6.0, gb[3] - gb[1])
                gcx, gcy = 0.5 * (gb[0] + gb[2]), 0.5 * (gb[1] + gb[3])
                is_sh = bool(rng.random() < 0.50)
                if is_sh:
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
                    x1, y1 = gcx + dx - 0.5 * gw * sx, gcy + dy - 0.5 * gh * sy
                    x2, y2 = gcx + dx + 0.5 * gw * sx, gcy + dy + 0.5 * gh * sy
                px1 = float(np.clip(x1, 0.0, max(0.0, W - 4.0)))
                py1 = float(np.clip(y1, 0.0, max(0.0, H - 4.0)))
                px2 = float(np.clip(x2, px1 + 4.0, float(W)))
                py2 = float(np.clip(y2, py1 + 4.0, float(H)))
                pb = (px1, py1, px2, py2)

                box_X.append(extract_4ch_patch(fr, pb, context_scale=CTX_SCALE_BOX, out_size=CROP_SZ))
                box_cues.append(compute_border_shadow_cues(fr, pb).astype(np.float32))
                box_Y.append(compute_box_target(pb, gb).astype(np.float32))
                box_sh.append(1 if is_sh else 0)
                box_prop.append(pb)
                box_gt.append(gb)
                box_wh.append((W, H))
                box_scenes.append(scene)

    return {
        "vkey": vkey,
        "n_cls": len(cls_X),
        "cls_X": np.asarray(cls_X, dtype=np.float32),
        "cls_y_obj": np.asarray(cls_y_obj, dtype=np.float32),
        "cls_y_cls": np.asarray(cls_y_cls, dtype=np.int16),
        "cls_scenes": cls_scenes,
        "n_box": len(box_X),
        "box_X": np.asarray(box_X, dtype=np.float32),
        "box_cues": np.asarray(box_cues, dtype=np.float32),
        "box_Y": np.asarray(box_Y, dtype=np.float32),
        "box_sh": np.asarray(box_sh, dtype=np.int8),
        "box_prop": np.asarray(box_prop, dtype=np.float64),
        "box_gt": np.asarray(box_gt, dtype=np.float64),
        "box_wh": np.asarray(box_wh, dtype=np.int32),
        "box_scenes": box_scenes,
    }


def _merge_parts(parts: list[dict]) -> dict:
    parts = [p for p in parts if p["n_cls"] > 0]
    return {
        "cls_X": np.concatenate([p["cls_X"] for p in parts], axis=0).astype(np.float64),
        "cls_y_obj": np.concatenate([p["cls_y_obj"] for p in parts], axis=0).astype(np.float64),
        "cls_y_cls": np.concatenate([p["cls_y_cls"] for p in parts], axis=0).astype(np.int64),
        "cls_scenes": [s for p in parts for s in p["cls_scenes"]],
        "box_X": np.concatenate([p["box_X"] for p in parts], axis=0).astype(np.float64),
        "box_cues": np.concatenate([p["box_cues"] for p in parts], axis=0).astype(np.float64),
        "box_Y": np.concatenate([p["box_Y"] for p in parts], axis=0).astype(np.float64),
        "box_sh": np.concatenate([p["box_sh"] for p in parts], axis=0).astype(bool),
        "box_prop": np.concatenate([p["box_prop"] for p in parts], axis=0),
        "box_gt": np.concatenate([p["box_gt"] for p in parts], axis=0),
        "box_wh": np.concatenate([p["box_wh"] for p in parts], axis=0),
        "box_scenes": [s for p in parts for s in p["box_scenes"]],
    }


# ---------------------------------------------------------------------------
# Metrics Helpers
# ---------------------------------------------------------------------------

def _cls_metrics(y_obj: np.ndarray, p_obj: np.ndarray, y_cls: np.ndarray, p_cls: np.ndarray, thresh: float = 0.50) -> dict:
    yb = (y_obj > 0.5).astype(int)
    pb = (p_obj >= thresh).astype(int)
    tp = int(np.sum((pb == 1) & (yb == 1)))
    fp = int(np.sum((pb == 1) & (yb == 0)))
    fn = int(np.sum((pb == 0) & (yb == 1)))
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1 = 2.0 * pr * rc / max(pr + rc, 1e-12)
    auroc = float(auroc_binary(yb, p_obj))

    om = y_cls >= 0
    ct = y_cls[om]
    cp = np.argmax(p_cls[om], axis=1)
    cls_acc = float(np.mean(ct == cp)) if len(ct) else 0.0
    present = sorted(set(ct.tolist()))
    f1s = []
    per_cls = {}
    for c in present:
        ctp = int(np.sum((cp == c) & (ct == c)))
        cfp = int(np.sum((cp == c) & (ct != c)))
        cfn = int(np.sum((cp != c) & (ct == c)))
        cpr = ctp / max(ctp + cfp, 1)
        crc = ctp / max(ctp + cfn, 1)
        cf1 = 2.0 * cpr * crc / max(cpr + crc, 1e-12)
        f1s.append(cf1)
        per_cls[CLASS_NAMES[c]] = {"n": int(np.sum(ct == c)), "recall": round(crc, 4), "precision": round(cpr, 4), "f1": round(cf1, 4)}

    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for t, p in zip(ct.tolist(), cp.tolist()):
        cm[t, p] += 1

    return {
        "n_total": int(len(y_obj)),
        "n_pos": int(yb.sum()),
        "n_neg": int((yb == 0).sum()),
        "obj_auroc": round(auroc, 4),
        "obj_precision": round(pr, 4),
        "obj_recall": round(rc, 4),
        "obj_f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
        "cls_acc": round(cls_acc, 4),
        "cls_macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class": per_cls,
        "confusion_matrix": cm.tolist(),
    }


def _box_metrics(props: np.ndarray, gts: np.ndarray, whs: np.ndarray, deltas: np.ndarray | None, strength: float = 0.90) -> dict:
    ious, errs = [], []
    for i in range(len(props)):
        pb = tuple(props[i].tolist())
        gb = tuple(gts[i].tolist())
        if deltas is not None:
            pb = apply_box_delta(pb, deltas[i], int(whs[i, 0]), int(whs[i, 1]), strength=strength)
        ious.append(bbox_iou(pb, gb))
        c1x, c1y = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
        c2x, c2y = 0.5 * (gb[0] + gb[2]), 0.5 * (gb[1] + gb[3])
        errs.append(float(np.hypot(c1x - c2x, c1y - c2y)))
    ia = np.asarray(ious, dtype=np.float64)
    ea = np.asarray(errs, dtype=np.float64)
    return {
        "n": int(len(props)),
        "mean_iou": round(float(ia.mean()), 4),
        "median_iou": round(float(np.median(ia)), 4),
        "iou_ge_50": round(float(np.mean(ia >= 0.50)), 4),
        "iou_ge_70": round(float(np.mean(ia >= 0.70)), 4),
        "mean_center_err_px": round(float(ea.mean()), 2),
    }


def _analytic_6_luma_kernels() -> np.ndarray:
    """6 classic 3×3 luminance kernels: SobelX, SobelY, DoG, Laplacian, BoxBlur, Sharpen."""
    ks = [
        np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 4.0,
        np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64) / 4.0,
        np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64) / 8.0,
        np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64) / 4.0,
        np.full((3, 3), 1.0 / 9.0, dtype=np.float64),
        np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64) / 5.0,
    ]
    return np.stack([k[:, :, None] for k in ks], axis=0)


def _analytic_sobel_dog_4ch() -> np.ndarray:
    """Broadcast SobelX, SobelY, DoG onto channel 0 (luma) + channel 1 (diff_bg) -> 6 fixed 3×3×4 kernels."""
    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 4.0
    sy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64) / 4.0
    dg = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64) / 8.0
    out = np.zeros((6, 3, 3, 4), dtype=np.float64)
    out[0, :, :, 0] = sx
    out[1, :, :, 0] = sy
    out[2, :, :, 0] = dg
    out[3, :, :, 1] = sx
    out[4, :, :, 1] = sy
    out[5, :, :, 1] = dg
    return out


# ---------------------------------------------------------------------------
# Training Loops (Mini-batch Adam + Early Tracking on VAL)
# ---------------------------------------------------------------------------

def _train_classifier(
    model: bk.BackpropConvClassifier,
    X_tr: np.ndarray, y_obj_tr: np.ndarray, y_cls_tr: np.ndarray,
    X_va: np.ndarray, y_obj_va: np.ndarray, y_cls_va: np.ndarray,
    *,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 0.015,
    seed: int = 42,
    tag: str = "model",
) -> tuple[dict, list[dict]]:
    rng = np.random.default_rng(seed)
    opt = bk.AdamState(model.params, lr=lr, weight_decay=2e-4)
    N = len(X_tr)
    pos_w = float((y_obj_tr < 0.5).sum() / max((y_obj_tr > 0.5).sum(), 1))
    history = []
    best_val_score = -1.0
    best_params = {k: v.copy() for k, v in model.params.items()}

    for ep in range(1, epochs + 1):
        perm = rng.permutation(N)
        ep_loss = 0.0
        n_b = 0
        # Cosine LR decay
        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1))))
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            loss, grads = model.loss_and_grads(X_tr[idx], y_obj_tr[idx], y_cls_tr[idx], cls_weight=0.65, pos_weight=pos_w)
            opt.step(model.params, grads, lr=cur_lr)
            ep_loss += loss
            n_b += 1

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            po_va, pc_va = model.predict(X_va)
            va_loss, _ = model.loss_and_grads(X_va, y_obj_va, y_cls_va, cls_weight=0.65, pos_weight=pos_w)
            vm = _cls_metrics(y_obj_va, po_va, y_cls_va, pc_va)
            score = vm["obj_auroc"] + 0.5 * vm["cls_acc"]
            if score > best_val_score:
                best_val_score = score
                best_params = {k: v.copy() for k, v in model.params.items()}
            history.append({
                "epoch": ep,
                "train_loss": round(ep_loss / max(n_b, 1), 4),
                "val_loss": round(va_loss, 4),
                "val_auroc": vm["obj_auroc"],
                "val_obj_f1": vm["obj_f1"],
                "val_cls_acc": vm["cls_acc"],
                "val_macro_f1": vm["cls_macro_f1"],
            })
            print(
                f"  [{tag:16s}] ep={ep:2d}/{epochs} | tr_loss={ep_loss/n_b:.3f} va_loss={va_loss:.3f} "
                f"| AUROC={vm['obj_auroc']*100:5.1f}% F1={vm['obj_f1']*100:5.1f}% 6Cls={vm['cls_acc']*100:5.1f}%",
                flush=True,
            )

    model.params = best_params
    po_va, pc_va = model.predict(X_va)
    return _cls_metrics(y_obj_va, po_va, y_cls_va, pc_va), history


def _train_bbox_reg(
    model: bk.BackpropConvBBoxRegressor,
    X_tr: np.ndarray, Y_tr: np.ndarray, E_tr: np.ndarray | None,
    X_va: np.ndarray, Y_va: np.ndarray, E_va: np.ndarray | None,
    va_data: dict,
    *,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 0.012,
    seed: int = 42,
    tag: str = "bbox",
) -> tuple[dict, np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    opt = bk.AdamState(model.params, lr=lr, weight_decay=5e-4)
    N = len(X_tr)
    best_iou = -1.0
    best_params = {k: v.copy() for k, v in model.params.items()}
    history = []

    for ep in range(1, epochs + 1):
        perm = rng.permutation(N)
        ep_loss = 0.0
        n_b = 0
        cur_lr = lr * (0.12 + 0.88 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1))))
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            ex = E_tr[idx] if E_tr is not None else None
            loss, grads = model.loss_and_grads(X_tr[idx], Y_tr[idx], X_extra=ex)
            opt.step(model.params, grads, lr=cur_lr)
            ep_loss += loss
            n_b += 1

        if ep == 1 or ep % 9 == 0 or ep == epochs:
            pred_va, _ = model.forward(X_va, X_extra=E_va)
            va_loss, _ = model.loss_and_grads(X_va, Y_va, X_extra=E_va)
            bm = _box_metrics(va_data["box_prop"], va_data["box_gt"], va_data["box_wh"], pred_va, strength=0.90)
            if bm["mean_iou"] > best_iou:
                best_iou = bm["mean_iou"]
                best_params = {k: v.copy() for k, v in model.params.items()}
            history.append({"epoch": ep, "train_loss": round(ep_loss / max(n_b, 1), 5), "val_loss": round(va_loss, 5), "val_iou": bm["mean_iou"]})
            print(
                f"  [{tag:20s}] ep={ep:2d}/{epochs} | tr={ep_loss/n_b:.4f} va={va_loss:.4f} | VAL IoU={bm['mean_iou']:.4f} (>=.5:{bm['iou_ge_50']*100:5.1f}%)",
                flush=True,
            )

    model.params = best_params
    pred_va, _ = model.forward(X_va, X_extra=E_va)
    sh = va_data["box_sh"]
    out = {
        "all": _box_metrics(va_data["box_prop"], va_data["box_gt"], va_data["box_wh"], pred_va, strength=0.90),
        "shadow": _box_metrics(va_data["box_prop"][sh], va_data["box_gt"][sh], va_data["box_wh"][sh], pred_va[sh], strength=0.90),
        "shift_scale": _box_metrics(va_data["box_prop"][~sh], va_data["box_gt"][~sh], va_data["box_wh"][~sh], pred_va[~sh], strength=0.90),
    }
    return out, pred_va, history


# ---------------------------------------------------------------------------
# Plot 4-Panel Scientific Figure
# ---------------------------------------------------------------------------

def _plot_figure(res: dict, K_luma: np.ndarray, K_4ch: np.ndarray, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8), dpi=150)

    # Panel 1: Learned 3x3 luminance kernels (top) & 4ch ch0/ch1 summary
    ax0 = axes[0, 0]
    n_k = len(K_luma)
    mosaic = np.zeros((3 * 2 + 1, 3 * n_k + (n_k - 1)), dtype=np.float64)
    k_init = _analytic_6_luma_kernels()
    for i in range(n_k):
        a = k_init[i, :, :, 0]
        a = a / max(np.abs(a).max(), 1e-6)
        b = K_luma[i, :, :, 0]
        b = b / max(np.abs(b).max(), 1e-6)
        c0 = i * 4
        mosaic[0:3, c0 : c0 + 3] = a
        mosaic[4:7, c0 : c0 + 3] = b
    im = ax0.imshow(mosaic, cmap="coolwarm", vmin=-1.0, vmax=1.0, interpolation="nearest")
    ax0.set_title("1. Kernel 3×3: Riga sopra = Analitici | Riga sotto = Backprop Appresi")
    ax0.set_yticks([1, 5])
    ax0.set_yticklabels(["Analitici", "Backprop"])
    ax0.set_xticks([i * 4 + 1 for i in range(n_k)])
    ax0.set_xticklabels(["SobX", "SobY", "DoG", "Lap", "Blur", "Sharp"])
    fig.colorbar(im, ax=ax0, fraction=0.03, pad=0.03)

    # Panel 2: Train vs Val learning curves (Backprop 4Ch)
    ax1 = axes[0, 1]
    h4 = res["exp_a_history"]["Backprop_4Ch"]
    eps = [h["epoch"] for h in h4]
    ax1.plot(eps, [h["val_auroc"] * 100 for h in h4], "-o", color="#2563eb", lw=2.2, label="VAL AUROC (%)")
    ax1.plot(eps, [h["val_obj_f1"] * 100 for h in h4], "-s", color="#16a34a", lw=2.2, label="VAL Obj-F1 (%)")
    ax1.plot(eps, [h["val_cls_acc"] * 100 for h in h4], "-^", color="#9333ea", lw=2.2, label="VAL 6-Class Acc (%)")
    ax1.set_title("2. Curva Apprendimento Backprop 4Ch su VAL (6 video unseen)")
    ax1.set_xlabel("Epoca")
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(20, 102)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Panel 3: Exp A VAL comparison
    ax2 = axes[1, 0]
    m_names = ["Fixed_Analytic_Luma", "Backprop_Luma", "Backprop_4Ch", "BipolarOS_Backprop_4Ch"]
    labels = ["Analitici\nLuma (6k)", "Backprop\nLuma (6k)", "Backprop\n4Ch (8k)", "BipolarOS\n+ BP-4Ch"]
    x = np.arange(len(m_names))
    w = 0.27
    b1 = ax2.bar(x - w, [res["exp_a_classification"][k]["obj_auroc"] * 100 for k in m_names], w, color="#2563eb", label="AUROC")
    b2 = ax2.bar(x, [res["exp_a_classification"][k]["obj_f1"] * 100 for k in m_names], w, color="#16a34a", label="Obj-F1")
    b3 = ax2.bar(x + w, [res["exp_a_classification"][k]["cls_acc"] * 100 for k in m_names], w, color="#9333ea", label="6-Cls Acc")
    for grp in (b1, b2, b3):
        for b in grp:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=6.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("Score su VAL (%)")
    ax2.set_title("3. Oggetto/Sfondo & 6 Classi su VAL (Analitici vs Backprop)")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    # Panel 4: Exp B BBox refinement IoU on VAL
    ax3 = axes[1, 1]
    bkeys = ["Raw_Proposal", "Fixed_Sobel_DoG_Sep", "Backprop_BBox_Kernels", "Backprop_BBox_Plus_Cue24", "BipolarOS_Backprop_BBox"]
    blabs = ["Raw", "Sobel+DoG\n(Fissi)", "Backprop\nBBox", "BP-BBox\n+Cue24", "BipolarOS\n+BP-BBox"]
    xb = np.arange(len(bkeys))
    wb = 0.27
    ba = ax3.bar(xb - wb, [res["exp_b_bbox"][k]["all"]["mean_iou"] * 100 for k in bkeys], wb, color="#0284c7", label="ALL IoU")
    ax3.bar(xb, [res["exp_b_bbox"][k]["shadow"]["mean_iou"] * 100 for k in bkeys], wb, color="#9333ea", label="Ombre (SH)")
    ax3.bar(xb + wb, [res["exp_b_bbox"][k]["shift_scale"]["mean_iou"] * 100 for k in bkeys], wb, color="#0d9488", label="Shift+Scala")
    for b in ba:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=6.8, fontweight="bold")
    ax3.set_xticks(xb)
    ax3.set_xticklabels(blabs, fontsize=8.2)
    ax3.set_ylim(40, 82)
    ax3.set_ylabel("Mean IoU su VAL (%)")
    ax3.set_title("4. Raffinamento Bounding Box su VAL (Kernel Appresi)")
    ax3.legend(fontsize=8)
    ax3.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("=== [Exp 10] Backpropagation Puro NumPy per Kernel Convoluzionali SDD (TRAIN -> VAL) ===", flush=True)

    # 0. Sanity: zero overlap between TRAIN_12 and VAL_6 + official split check
    meta = json.loads((PROJ_ROOT / "01_trajectory_reasoning" / "results" / "sdd_processed_meta.json").read_text())
    assert set(TRAIN_12).issubset(set(meta["video_assignments"]["train"])), "TRAIN_12 contains non-train videos!"
    assert set(VAL_6) == set(meta["video_assignments"]["val"]), "VAL_6 mismatch!"
    assert not (set(TRAIN_12) & set(VAL_6)), "Overlap between TRAIN and VAL!"

    # 1. Numerical finite-difference gradient check BEFORE training
    rng_g = np.random.default_rng(0)
    Xg = rng_g.normal(0.0, 0.5, size=(6, 12, 12, 4))
    Yg_obj = np.array([1, 0, 1, 0, 1, 0], dtype=np.float64)
    Yg_cls = np.array([0, -1, 1, -1, 4, -1], dtype=np.int64)
    Yg_box = rng_g.uniform(-0.3, 0.3, size=(6, 4))
    grad_err_clf = bk.verify_gradients_finite_diff(bk.BackpropConvClassifier(4, 3, 3, 4, seed=1), Xg, Yg_obj, Yg_cls)
    grad_err_reg = bk.verify_gradients_finite_diff(bk.BackpropConvBBoxRegressor(4, 3, 3, 4, 12, 12, seed=2), Xg, Yg_box, None)
    print(f"  Gradient check (central diff): clf={grad_err_clf:.2e}, bbox={grad_err_reg:.2e}", flush=True)
    assert grad_err_clf < 1e-5 and grad_err_reg < 1e-5, "Gradient check failed!"

    # 2. Parallel extraction from TRAIN_12 & VAL_6 (12 workers)
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    tr_tasks = [(i, vk, str(entries_map[vk].video_path), str(entries_map[vk].annotations_path), 8, 12, 12, 8, 42) for i, vk in enumerate(TRAIN_12)]
    va_tasks = [(i, vk, str(entries_map[vk].video_path), str(entries_map[vk].annotations_path), 6, 12, 12, 8, 999) for i, vk in enumerate(VAL_6)]

    print(f"  Estrazione parallela TRAIN ({len(tr_tasks)} video) e VAL ({len(va_tasks)} video)...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        tr_parts = list(ex.map(_worker_extract_video, tr_tasks))
        va_parts = list(ex.map(_worker_extract_video, va_tasks))

    tr = _merge_parts(tr_parts)
    va = _merge_parts(va_parts)
    print(
        f"  TRAIN: cls={len(tr['cls_X'])} (pos={int(tr['cls_y_obj'].sum())}, neg={int((tr['cls_y_obj']==0).sum())}), bbox={len(tr['box_X'])}",
        flush=True,
    )
    print(
        f"  VAL  : cls={len(va['cls_X'])} (pos={int(va['cls_y_obj'].sum())}, neg={int((va['cls_y_obj']==0).sum())}), bbox={len(va['box_X'])}",
        flush=True,
    )

    # =========================================================================
    # EXP A: Object/BG + 6-Class Classification (Fixed vs Backprop Kernels)
    # =========================================================================
    print("\n=== [Exp A] Classificazione & Objectness su VAL (Analitici vs Backprop) ===", flush=True)
    X_tr_luma, X_va_luma = tr["cls_X"][..., :1], va["cls_X"][..., :1]
    X_tr_4ch, X_va_4ch = tr["cls_X"], va["cls_X"]

    # A1: Fixed analytic 6 luminance kernels (frozen!)
    m_fix = bk.BackpropConvClassifier(6, 3, 3, 1, init_kernels=_analytic_6_luma_kernels(), freeze_kernels=True, seed=10)
    res_fix, h_fix = _train_classifier(m_fix, X_tr_luma, tr["cls_y_obj"], tr["cls_y_cls"], X_va_luma, va["cls_y_obj"], va["cls_y_cls"], epochs=35, lr=0.02, tag="Fixed_Analytic")

    # A2: Backprop-learned 6 luminance kernels (initialized from analytic -> fine-tuned by backprop!)
    m_bp_l = bk.BackpropConvClassifier(6, 3, 3, 1, init_kernels=_analytic_6_luma_kernels(), freeze_kernels=False, seed=10)
    res_bp_l, h_bp_l = _train_classifier(m_bp_l, X_tr_luma, tr["cls_y_obj"], tr["cls_y_cls"], X_va_luma, va["cls_y_obj"], va["cls_y_cls"], epochs=35, lr=0.015, tag="Backprop_Luma")

    # A3: Backprop-learned 8 4-channel kernels (from scratch!)
    m_bp_4 = bk.BackpropConvClassifier(8, 3, 3, 4, freeze_kernels=False, seed=42)
    res_bp_4, h_bp_4 = _train_classifier(m_bp_4, X_tr_4ch, tr["cls_y_obj"], tr["cls_y_cls"], X_va_4ch, va["cls_y_obj"], va["cls_y_cls"], epochs=40, lr=0.015, tag="Backprop_4Ch")

    # A4: Export Backprop_4Ch learned kernels into native BipolarOS & verify EXACT equivalence!
    os_bp = BipolarOS()
    names_4ch = bk.install_learned_kernels_in_bipolar_os(os_bp, "conv_bp4", m_bp_4.params["K"], m_bp_4.params["b_conv"])
    names_luma = bk.install_learned_kernels_in_bipolar_os(os_bp, "conv_bpl", m_bp_l.params["K"], m_bp_l.params["b_conv"])
    eq_err_4ch = bk.verify_bipolar_os_equivalence(os_bp, names_4ch, m_bp_4.params["K"], m_bp_4.params["b_conv"], X_va_4ch)
    eq_err_luma = bk.verify_bipolar_os_equivalence(os_bp, names_luma, m_bp_l.params["K"], m_bp_l.params["b_conv"], X_va_luma)
    print(f"  Verifica equivalenza BipolarOS.execute(tanh): 4Ch max_err={eq_err_4ch:.2e}, Luma max_err={eq_err_luma:.2e}", flush=True)
    assert eq_err_4ch < 1e-10 and eq_err_luma < 1e-10

    # Run native BipolarOS classifier on top of Backprop_4Ch pooled features!
    _, _, c_tr = m_bp_4.forward(X_tr_4ch)
    _, _, c_va = m_bp_4.forward(X_va_4ch)
    Ftr_4 = c_tr["F"]
    Fva_4 = c_va["F"]
    mu_f, sd_f = Ftr_4.mean(axis=0), np.where(Ftr_4.std(axis=0) > 1e-5, Ftr_4.std(axis=0), 1.0)
    Ztr_f = (Ftr_4 - mu_f) / sd_f
    Ztr_f = Ztr_f / np.maximum(np.linalg.norm(Ztr_f, axis=1, keepdims=True), 1e-8)
    Zva_f = (Fva_4 - mu_f) / sd_f
    Zva_f = Zva_f / np.maximum(np.linalg.norm(Zva_f, axis=1, keepdims=True), 1e-8)

    # Balanced witness selection (up to 900 witnesses) inside BipolarOS
    rng_s = np.random.default_rng(42)
    y_full_tr = np.where(tr["cls_y_obj"] < 0.5, 0, tr["cls_y_cls"] + 1)
    sel_l, mass_l = [], []
    present_tr = sorted(set(y_full_tr.tolist()))
    per_c = max(12, 900 // len(present_tr))
    for c in present_tr:
        ci = np.flatnonzero(y_full_tr == c)
        pick = rng_s.choice(ci, size=per_c, replace=False) if len(ci) > per_c else ci
        sel_l.append(pick)
        mass_l.append(np.full(len(pick), 1.0 / len(pick)))
    sel = np.concatenate(sel_l)
    mass = np.concatenate(mass_l)
    P_tr = np.zeros((len(sel), 7), dtype=np.float64)
    P_tr[np.arange(len(sel)), y_full_tr[sel]] = 1.0
    os_bp.install(Instruction("clf_bp4_syn2pre", Ztr_f[sel], P_tr, [f"w_{i}" for i in range(len(sel))], mass=mass))

    probs_bp_os = np.zeros((len(Zva_f), 7), dtype=np.float64)
    for i in range(len(Zva_f)):
        p = np.clip(np.asarray(os_bp.execute("clf_bp4_syn2pre", minus=Zva_f[i].tolist(), temperature=0.035, mode="exact")["plus"], dtype=np.float64), 0.0, 1.0)
        s = float(p.sum())
        probs_bp_os[i] = p / s if s > 1e-12 else np.full(7, 1.0 / 7.0)
    res_bp_os = _cls_metrics(va["cls_y_obj"], 1.0 - probs_bp_os[:, 0], va["cls_y_cls"], probs_bp_os[:, 1:])
    print(f"  [BipolarOS_BP4   ] AUROC={res_bp_os['obj_auroc']*100:5.1f}% F1={res_bp_os['obj_f1']*100:5.1f}% 6Cls={res_bp_os['cls_acc']*100:5.1f}% MacroF1={res_bp_os['cls_macro_f1']*100:5.1f}%", flush=True)

    # Per-scene VAL breakdown for Backprop_4Ch & BipolarOS_BP4
    po_bp4_va, pc_bp4_va = m_bp_4.predict(X_va_4ch)
    per_scene_val = {}
    for sc in sorted(set(va["cls_scenes"])):
        ms = np.asarray([s == sc for s in va["cls_scenes"]], dtype=bool)
        per_scene_val[sc] = {
            "Backprop_4Ch": _cls_metrics(va["cls_y_obj"][ms], po_bp4_va[ms], va["cls_y_cls"][ms], pc_bp4_va[ms]),
            "BipolarOS_BP4": _cls_metrics(va["cls_y_obj"][ms], 1.0 - probs_bp_os[ms, 0], va["cls_y_cls"][ms], probs_bp_os[ms, 1:]),
        }

    # =========================================================================
    # EXP B: Backprop-Learned Kernels Directly for BBox Refinement
    # =========================================================================
    print("\n=== [Exp B] Raffinamento Bounding Box su VAL (Kernel Fissi vs Backprop) ===", flush=True)
    # Standardize Cue24 strictly on TRAIN
    mu_c = tr["box_cues"].mean(axis=0)
    sd_c = np.where(tr["box_cues"].std(axis=0) > 1e-5, tr["box_cues"].std(axis=0), 1.0)
    C_tr = (tr["box_cues"] - mu_c) / sd_c
    C_va = (va["box_cues"] - mu_c) / sd_c

    sh_va = va["box_sh"]
    raw_box_res = {
        "all": _box_metrics(va["box_prop"], va["box_gt"], va["box_wh"], None),
        "shadow": _box_metrics(va["box_prop"][sh_va], va["box_gt"][sh_va], va["box_wh"][sh_va], None),
        "shift_scale": _box_metrics(va["box_prop"][~sh_va], va["box_gt"][~sh_va], va["box_wh"][~sh_va], None),
    }

    mb_fix = bk.BackpropConvBBoxRegressor(6, 3, 3, 4, CROP_SZ, CROP_SZ, init_kernels=_analytic_sobel_dog_4ch(), freeze_kernels=True, seed=1)
    res_b_fix, _, _ = _train_bbox_reg(mb_fix, tr["box_X"], tr["box_Y"], None, va["box_X"], va["box_Y"], None, va, epochs=45, lr=0.015, tag="Fixed_Sobel_DoG")

    mb_bp = bk.BackpropConvBBoxRegressor(6, 3, 3, 4, CROP_SZ, CROP_SZ, init_kernels=_analytic_sobel_dog_4ch(), freeze_kernels=False, seed=1)
    res_b_bp, _, h_b_bp = _train_bbox_reg(mb_bp, tr["box_X"], tr["box_Y"], None, va["box_X"], va["box_Y"], None, va, epochs=45, lr=0.012, tag="Backprop_BBox")

    mb_bp_c = bk.BackpropConvBBoxRegressor(6, 3, 3, 4, CROP_SZ, CROP_SZ, extra_dim=24, init_kernels=_analytic_sobel_dog_4ch(), freeze_kernels=False, seed=1)
    res_b_bpc, _, _ = _train_bbox_reg(mb_bp_c, tr["box_X"], tr["box_Y"], C_tr, va["box_X"], va["box_Y"], C_va, va, epochs=45, lr=0.012, tag="Backprop_BBox+Cue")

    # Install Backprop-BBox kernels into BipolarOS and run native BipolarOS bbox regressor!
    names_bb = bk.install_learned_kernels_in_bipolar_os(os_bp, "conv_bp_bbox", mb_bp_c.params["K"], mb_bp_c.params["b_conv"])
    eq_err_bb = bk.verify_bipolar_os_equivalence(os_bp, names_bb, mb_bp_c.params["K"], mb_bp_c.params["b_conv"], va["box_X"])
    print(f"  Verifica equivalenza BipolarOS (BP-BBox): max_err={eq_err_bb:.2e}", flush=True)

    _, cb_tr = mb_bp_c.forward(tr["box_X"], X_extra=C_tr)
    _, cb_va = mb_bp_c.forward(va["box_X"], X_extra=C_va)
    Fbt, Fbv = cb_tr["F"], cb_va["F"]
    mb_mu, mb_sd = Fbt.mean(axis=0), np.where(Fbt.std(axis=0) > 1e-5, Fbt.std(axis=0), 1.0)
    Zbt = (Fbt - mb_mu) / mb_sd
    Zbt = Zbt / np.maximum(np.linalg.norm(Zbt, axis=1, keepdims=True), 1e-8)
    Zbv = (Fbv - mb_mu) / mb_sd
    Zbv = Zbv / np.maximum(np.linalg.norm(Zbv, axis=1, keepdims=True), 1e-8)
    sel_b = np.linspace(0, len(Zbt) - 1, min(800, len(Zbt)), dtype=int)
    os_bp.install(Instruction("reg_bp_bbox_syn2pre", Zbt[sel_b], tr["box_Y"][sel_b], [f"r_{i}" for i in range(len(sel_b))]))
    pd_bb_os = np.zeros((len(Zbv), 4), dtype=np.float64)
    for i in range(len(Zbv)):
        pd_bb_os[i] = np.asarray(os_bp.execute("reg_bp_bbox_syn2pre", minus=Zbv[i].tolist(), temperature=0.045, mode="exact")["plus"], dtype=np.float64)
    res_b_os = {
        "all": _box_metrics(va["box_prop"], va["box_gt"], va["box_wh"], pd_bb_os, strength=0.90),
        "shadow": _box_metrics(va["box_prop"][sh_va], va["box_gt"][sh_va], va["box_wh"][sh_va], pd_bb_os[sh_va], strength=0.90),
        "shift_scale": _box_metrics(va["box_prop"][~sh_va], va["box_gt"][~sh_va], va["box_wh"][~sh_va], pd_bb_os[~sh_va], strength=0.90),
    }
    print(f"  [BipolarOS_BP_BBox   ] ALL IoU={res_b_os['all']['mean_iou']:.4f} (>=.5:{res_b_os['all']['iou_ge_50']*100:5.1f}%) | SH={res_b_os['shadow']['mean_iou']:.4f} | SS={res_b_os['shift_scale']['mean_iou']:.4f}", flush=True)

    # =========================================================================
    # EXP C: Real Video Annotation Test on VAL (coupa/video2 + gates/video1)
    # =========================================================================
    print("\n=== [Exp C] Test Reale Annotazione Video su VAL (40 frame, SharpChange proposals) ===", flush=True)
    vid_res = {}
    cache_p = ANN_DIR / "results" / "conv24_calibration_cache.json"
    if cache_p.is_file():
        vcache = json.loads(cache_p.read_text(encoding="utf-8"))["val"]
        # Gather real proposal patches & evaluate Backprop_4Ch + Backprop_BBox+Cue24
        prop_recs = []
        for vk, vd in vcache.items():
            with VideoReader(vd["video_path"]) as vr:
                for fd in vd["frames"]:
                    fr = vr.read_frame(fd["frame"])
                    if fr is None:
                        continue
                    gts = fd["gts"]
                    for pr in fd["props"]:
                        bx = pr["box_raw"]
                        best_ov = 0.0
                        best_lbl = -1
                        for g in gts:
                            ov = bbox_iou(bx, g["box"])
                            if ov > best_ov:
                                best_ov = ov
                                best_lbl = CLASS_TO_IDX.get(g["label"], -1)
                        patch_c = extract_4ch_patch(fr, bx, context_scale=CTX_SCALE_CLS, out_size=CROP_SZ)
                        patch_b = extract_4ch_patch(fr, bx, context_scale=CTX_SCALE_BOX, out_size=CROP_SZ)
                        cue_b = compute_border_shadow_cues(fr, bx)
                        prop_recs.append({
                            "vk": vk, "frame": fd["frame"], "box_raw": bx, "box_sg": pr["box_sg"],
                            "p_obj_24": pr["p_obj"], "p_gate_24": pr["p_gate"], "e_ratio_24": pr["e_ratio"],
                            "lbl_24": pr["label"], "gt_ov": best_ov, "gt_lbl": best_lbl,
                            "W": vd["width"], "H": vd["height"],
                            "patch_c": patch_c, "patch_b": patch_b, "cue_b": cue_b, "gts": gts,
                        })
        Xp_c = np.asarray([r["patch_c"] for r in prop_recs], dtype=np.float64)
        Xp_b = np.asarray([r["patch_b"] for r in prop_recs], dtype=np.float64)
        Cp_b = (np.asarray([r["cue_b"] for r in prop_recs], dtype=np.float64) - mu_c) / sd_c
        po_bp, pc_bp = m_bp_4.predict(Xp_c)
        pd_bp, _ = mb_bp_c.forward(Xp_b, X_extra=Cp_b)
        for i, r in enumerate(prop_recs):
            r["p_bp"] = float(po_bp[i])
            r["lbl_bp"] = CLASS_NAMES[int(np.argmax(pc_bp[i]))]
            r["box_bp"] = apply_box_delta(r["box_raw"], pd_bp[i], r["W"], r["H"], strength=0.80)

        def _eval_vid_mode(mode_name: str, score_fn, box_key: str, th: float, use_e_gate: bool = False) -> dict:
            tp = fp = fn = cls_ok = 0
            ious = []
            y_bin, s_bin = [], []
            for vk, vd in vcache.items():
                for fd in vd["frames"]:
                    f_recs = [r for r in prop_recs if r["vk"] == vk and r["frame"] == fd["frame"]]
                    for r in f_recs:
                        y_bin.append(1 if r["gt_ov"] >= 0.30 else 0)
                        s_bin.append(score_fn(r))
                    cands = [
                        r for r in f_recs
                        if score_fn(r) >= th and (not use_e_gate or r["e_ratio_24"] <= 2.0)
                    ]
                    cands.sort(key=score_fn, reverse=True)
                    keep = []
                    for r in cands:
                        if all(bbox_iou(r[box_key], k[box_key]) < 0.40 for k in keep):
                            keep.append(r)
                    matched = set()
                    for r in keep:
                        bi, bov = -1, 0.30
                        for gi, g in enumerate(fd["gts"]):
                            if gi in matched:
                                continue
                            ov = bbox_iou(r[box_key], g["box"])
                            if ov >= bov:
                                bov, bi = ov, gi
                        if bi >= 0:
                            matched.add(bi)
                            tp += 1
                            ious.append(bov)
                            use_lbl = r["lbl_bp"] if "bp" in mode_name.lower() and "24vid" not in mode_name.lower() else r["lbl_24"]
                            if use_lbl == fd["gts"][bi]["label"]:
                                cls_ok += 1
                        else:
                            fp += 1
                    fn += len(fd["gts"]) - len(matched)
            pr = tp / max(tp + fp, 1)
            rc = tp / max(tp + fn, 1)
            f1 = 2 * pr * rc / max(pr + rc, 1e-12)
            return {
                "tp": tp, "fp": fp, "fn": fn,
                "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4),
                "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
                "cls_acc": round(cls_ok / max(tp, 1), 4),
                "prop_auroc": round(float(auroc_binary(np.asarray(y_bin), np.asarray(s_bin))), 4),
            }

        vid_res = {
            "n_proposals_val": len(prop_recs),
            "Baseline_24VID_SG": _eval_vid_mode("24vid", lambda r: min(r["p_obj_24"], r["p_gate_24"]), "box_sg", 0.20, use_e_gate=True),
            "Baseline_24VID_BP_BBox": _eval_vid_mode("24vid_bpbox", lambda r: min(r["p_obj_24"], r["p_gate_24"]), "box_bp", 0.20, use_e_gate=True),
            "Backprop_4Ch_Only": _eval_vid_mode("bp_only", lambda r: r["p_bp"], "box_bp", 0.50, use_e_gate=False),
            "Fusion_24VID_Plus_BP4Ch": _eval_vid_mode("fusion", lambda r: 0.5 * r["p_gate_24"] + 0.5 * r["p_bp"], "box_bp", 0.40, use_e_gate=True),
        }
        for k, v in vid_res.items():
            if isinstance(v, dict):
                print(f"  [{k:24s}] TP={v['tp']:3d} FP={v['fp']:3d} | P={v['precision']*100:5.1f}% R={v['recall']*100:5.1f}% F1={v['f1']*100:5.1f}% | IoU={v['mean_iou']:.3f} | AUROC={v['prop_auroc']*100:5.1f}%", flush=True)

    # =========================================================================
    # Save Results, Learned Kernel Checkpoint & Figure
    # =========================================================================
    res_dir = EXP_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_p = EXP_DIR / "figures" / "fig_backprop_kernels_val.png"

    payload = {
        "experiment": "10_backprop_kernel_learning",
        "train_videos": list(TRAIN_12),
        "val_videos": list(VAL_6),
        "n_train_cls": int(len(tr["cls_X"])),
        "n_val_cls": int(len(va["cls_X"])),
        "n_train_bbox": int(len(tr["box_X"])),
        "n_val_bbox": int(len(va["box_X"])),
        "grad_check_rel_err": {"classifier": grad_err_clf, "bbox_regressor": grad_err_reg},
        "bipolar_os_equiv_max_err": {"bp_4ch": eq_err_4ch, "bp_luma": eq_err_luma, "bp_bbox": eq_err_bb},
        "exp_a_classification": {
            "Fixed_Analytic_Luma": res_fix,
            "Backprop_Luma": res_bp_l,
            "Backprop_4Ch": res_bp_4,
            "BipolarOS_Backprop_4Ch": res_bp_os,
        },
        "exp_a_per_scene_val": per_scene_val,
        "exp_a_history": {"Fixed_Analytic_Luma": h_fix, "Backprop_Luma": h_bp_l, "Backprop_4Ch": h_bp_4},
        "exp_b_bbox": {
            "Raw_Proposal": raw_box_res,
            "Fixed_Sobel_DoG_Sep": res_b_fix,
            "Backprop_BBox_Kernels": res_b_bp,
            "Backprop_BBox_Plus_Cue24": res_b_bpc,
            "BipolarOS_Backprop_BBox": res_b_os,
        },
        "exp_b_history": {"Backprop_BBox_Kernels": h_b_bp},
        "exp_c_video_annotation_val": vid_res,
        "learned_kernels_luma": np.round(m_bp_l.params["K"][:, :, :, 0], 4).tolist(),
        "learned_kernels_4ch_luma_ch": np.round(m_bp_4.params["K"][:, :, :, 0], 4).tolist(),
        "bipolar_os_ticks": int(os_bp.core.ticks),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }
    assert payload["forbidden_neural_modules"] == []

    (res_dir / "experiment_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    ckpt = {
        "format": "syn2pre_backprop_kernels_v1",
        "channels": ["luma_centered", "diff_bg", "luma_rel", "chroma_dist"],
        "bp_luma": {"K": m_bp_l.params["K"].tolist(), "b": m_bp_l.params["b_conv"].tolist()},
        "bp_4ch": {"K": m_bp_4.params["K"].tolist(), "b": m_bp_4.params["b_conv"].tolist()},
        "bp_bbox": {"K": mb_bp_c.params["K"].tolist(), "b": mb_bp_c.params["b_conv"].tolist()},
        "cue_stats": {"mu": mu_c.tolist(), "sd": sd_c.tolist()},
    }
    (res_dir / "learned_kernels_checkpoint.json").write_text(json.dumps(ckpt), encoding="utf-8")
    _plot_figure(payload, m_bp_l.params["K"], m_bp_4.params["K"], fig_p)
    print(f"\n[COMPLETATO in {payload['elapsed_sec']}s] Tick BipolarOS={payload['bipolar_os_ticks']:,} -> {res_dir / 'experiment_results.json'}", flush=True)


if __name__ == "__main__":
    main()
