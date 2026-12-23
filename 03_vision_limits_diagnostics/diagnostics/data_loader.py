"""Shared SDD Real Crop Loader & Pure-Syn²Pre Helpers for Vision-Limits Diagnostics.

Extracts a clean, deterministic train/test split of real SDD RGB object crops
(and matching background crops) strictly separating training scenes
(``bookstore/video0``, ``coupa/video2``, ``deathCircle/video0``, ``gates/video8``)
from completely unseen test scenes (``little/video0``, ``nexus/video5``, ``quad/video2``).
Zero neural libraries used anywhere.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve()
ROOT_DIR = _HERE.parents[1]
WORKSPACE_ROOT = next(
    (p for p in _HERE.parents if (p / "synpre" / "core.py").is_file()),
    _HERE.parents[4],
)
ANNOTATOR_DIR = ROOT_DIR.parent / "02_video_annotator"
SDD_ROOT = ROOT_DIR.parents[1] / "SDD"

for p in (WORKSPACE_ROOT, ANNOTATOR_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synpre.core import Instruction  # noqa: E402
from synpre.os import BipolarOS  # noqa: E402
from src.sdd_format import (  # noqa: E402
    ALL_DETECTOR_CLASSES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DETECTOR_CLASS_TO_IDX,
    bbox_iou,
    discover_sdd_videos,
    group_by_frame,
    read_annotations,
)
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.video_io import VideoReader  # noqa: E402


TRAIN_SCENES: tuple[str, ...] = (
    "bookstore/video0",
    "coupa/video2",
    "deathCircle/video0",
    "gates/video8",
)
TEST_SCENES: tuple[str, ...] = (
    "little/video0",
    "nexus/video5",
    "quad/video2",
)


def auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact pure-NumPy AUROC (higher score = positive)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    sum_pos = float(ranks[y == 1].sum())
    return float((sum_pos - len(pos) * (len(pos) + 1.0) / 2.0) / (len(pos) * len(neg)))


def resize_rgb_u8(img: np.ndarray, size: int) -> np.ndarray:
    im = Image.fromarray(np.asarray(img, dtype=np.uint8)).resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def _extract_crops_for_videos(
    entries_map: dict,
    video_keys: Sequence[str],
    *,
    frames_per_video: int,
    max_pos_per_frame: int,
    neg_per_frame: int,
    crop_res: int = 64,
    seed: int = 42,
) -> dict:
    """Extract standardized (crop_res x crop_res x 3) uint8 RGB crops + boxes + context rings."""
    rng = np.random.default_rng(seed)
    crops_64: list[np.ndarray] = []
    surround_rgb: list[np.ndarray] = []
    boxes: list[tuple[float, float, float, float]] = []
    orig_hws: list[tuple[int, int]] = []
    labels: list[int] = []   # 0 = Background, 1..6 = SDD classes
    vkeys: list[str] = []

    for vkey in video_keys:
        if vkey not in entries_map:
            continue
        entry = entries_map[vkey]
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        by_f = group_by_frame(rows, include_lost=False)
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
                gt_b = [r.box for r in gts]
                if len(gts) > max_pos_per_frame:
                    sel = rng.choice(len(gts), size=max_pos_per_frame, replace=False)
                    gts_use = [gts[i] for i in sel]
                else:
                    gts_use = gts

                def _grab_box(b: tuple[float, float, float, float], lbl_id: int) -> None:
                    x1 = int(np.clip(np.floor(b[0]), 0, W - 2))
                    y1 = int(np.clip(np.floor(b[1]), 0, H - 2))
                    x2 = int(np.clip(np.ceil(b[2]), x1 + 2, W))
                    y2 = int(np.clip(np.ceil(b[3]), y1 + 2, H))
                    c_raw = fr[y1:y2, x1:x2]
                    # Also grab a 2x context square for surround features
                    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    bw, bh = max(8.0, float(x2 - x1)), max(8.0, float(y2 - y1))
                    ox1 = int(np.clip(cx - bw, 0, W - 2))
                    oy1 = int(np.clip(cy - bh, 0, H - 2))
                    ox2 = int(np.clip(cx + bw, ox1 + 2, W))
                    oy2 = int(np.clip(cy + bh, oy1 + 2, H))
                    outer = fr[oy1:oy2, ox1:ox2]
                    ring_mean = outer.reshape(-1, 3).mean(axis=0).astype(np.float32)

                    crops_64.append(resize_rgb_u8(c_raw, crop_res))
                    surround_rgb.append(ring_mean)
                    boxes.append((float(x1), float(y1), float(x2), float(y2)))
                    orig_hws.append((H, W))
                    labels.append(lbl_id)
                    vkeys.append(vkey)

                for r in gts_use:
                    _grab_box(r.box, DETECTOR_CLASS_TO_IDX[r.label])

                # Sample realistic background crops at matching SDD box scales
                scale_pool = [(24, 24), (36, 48), (52, 68), (72, 48), (110, 58)]
                added = 0
                attempts = 0
                while added < neg_per_frame and attempts < neg_per_frame * 8:
                    attempts += 1
                    bw0, bh0 = scale_pool[int(rng.integers(0, len(scale_pool)))]
                    if bw0 >= W - 4 or bh0 >= H - 4:
                        continue
                    x1 = float(rng.integers(0, W - bw0))
                    y1 = float(rng.integers(0, H - bh0))
                    rb = (x1, y1, x1 + bw0, y1 + bh0)
                    if any(bbox_iou(rb, gb) > 0.08 for gb in gt_b):
                        continue
                    _grab_box(rb, 0)
                    added += 1

    return {
        "crops_64": np.asarray(crops_64, dtype=np.uint8),
        "surround_rgb": np.asarray(surround_rgb, dtype=np.float32),
        "boxes": np.asarray(boxes, dtype=np.float32),
        "orig_hws": np.asarray(orig_hws, dtype=np.int32),
        "labels": np.asarray(labels, dtype=np.int16),
        "video_keys": np.asarray(vkeys),
    }


def load_or_build_real_sdd_crops(cache_path: Path | None = None) -> tuple[dict, dict]:
    """Load cached real SDD train/test RGB crops (64x64x3) or extract them once."""
    cp = cache_path or (ROOT_DIR / "results" / "real_sdd_crops_64.npz")
    if cp.is_file():
        npz = np.load(cp, allow_pickle=False)
        tr = {k[3:]: npz[k] for k in npz.files if k.startswith("tr_")}
        te = {k[3:]: npz[k] for k in npz.files if k.startswith("te_")}
        return tr, te

    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    tr = _extract_crops_for_videos(
        entries_map, TRAIN_SCENES, frames_per_video=18, max_pos_per_frame=12, neg_per_frame=8, seed=42
    )
    te = _extract_crops_for_videos(
        entries_map, TEST_SCENES, frames_per_video=16, max_pos_per_frame=10, neg_per_frame=8, seed=123
    )
    cp.parent.mkdir(parents=True, exist_ok=True)
    save_d = {f"tr_{k}": v for k, v in tr.items()}
    save_d.update({f"te_{k}": v for k, v in te.items()})
    np.savez_compressed(cp, **save_d)
    return tr, te


def fit_and_eval_syn2pre_table(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    max_witnesses: int = 800,
    temperature: float = 1.0,
    standardize: bool = True,
    seed: int = 42,
) -> dict:
    """Educate a clean native ``BipolarOS`` ``Instruction`` and evaluate on test vectors."""
    rng = np.random.default_rng(seed)
    Xtr = np.asarray(X_train, dtype=np.float64)
    ytr = np.asarray(y_train, dtype=int)
    Xte = np.asarray(X_test, dtype=np.float64)
    yte = np.asarray(y_test, dtype=int)

    if standardize:
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0)
        sd = np.where(sd > 1e-4, sd, 1.0)
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd

    # Stratified balanced witness selection
    present = sorted(set(ytr.tolist()))
    n_classes = max(max(present), max(yte.tolist())) + 1
    per_c = max(8, max_witnesses // max(len(present), 1))
    sel_idx = []
    masses = []
    for c in present:
        ci = np.flatnonzero(ytr == c)
        if len(ci) > per_c:
            pick = rng.choice(ci, size=per_c, replace=False)
        else:
            pick = ci
        sel_idx.append(pick)
        masses.append(np.full(len(pick), 1.0 / max(len(pick), 1), dtype=np.float64))
    sel = np.concatenate(sel_idx)
    M_minus = Xtr[sel]
    M_plus = np.zeros((len(sel), n_classes), dtype=np.float64)
    M_plus[np.arange(len(sel)), ytr[sel]] = 1.0
    M_mass = np.concatenate(masses)

    os_inst = BipolarOS()
    instr = Instruction(
        name="diag_clf",
        minus=M_minus,
        plus=M_plus,
        symbols=[f"w_{i}" for i in range(len(sel))],
        mass=M_mass,
    )
    os_inst.install(instr)

    # Scale temperature linearly with feature dimension D so Boltzmann doesn't underflow to 1-NN
    D = max(M_minus.shape[1], 1)
    t_eff = max(1e-3, float(temperature) * (D / 40.0))

    probs = np.zeros((len(Xte), n_classes), dtype=np.float64)
    energies = np.zeros(len(Xte), dtype=np.float64)
    for i in range(len(Xte)):
        res = os_inst.execute("diag_clf", minus=Xte[i].tolist(), temperature=t_eff, mode="exact")
        p = np.clip(np.asarray(res["plus"], dtype=np.float64), 0.0, 1.0)
        s = float(p.sum())
        probs[i] = p / s if s > 1e-12 else np.full(n_classes, 1.0 / n_classes)
        energies[i] = float(res["energy"])

    # Binary Object-vs-BG (class 0 = Background, >0 = Object)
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

    # Object-only multi-class accuracy (among true objects, argmax over 1..n_classes-1)
    obj_mask = yte > 0
    if obj_mask.any() and n_classes > 2:
        cls_true = yte[obj_mask] - 1
        cls_pred = np.argmax(probs[obj_mask, 1:], axis=1)
        cls_acc = float(np.mean(cls_true == cls_pred))
        f1s = []
        for c in sorted(set(cls_true.tolist())):
            ctp = int(np.sum((cls_pred == c) & (cls_true == c)))
            cfp = int(np.sum((cls_pred == c) & (cls_true != c)))
            cfn = int(np.sum((cls_pred != c) & (cls_true == c)))
            cp = ctp / max(ctp + cfp, 1)
            cr = ctp / max(ctp + cfn, 1)
            f1s.append(2 * cp * cr / max(cp + cr, 1e-12))
        cls_macro_f1 = float(np.mean(f1s))
    else:
        cls_acc = float(np.mean(np.argmax(probs, axis=1) == yte))
        cls_macro_f1 = cls_acc

    return {
        "n_witnesses": int(len(sel)),
        "feature_dim": int(D),
        "obj_auroc": round(auroc_obj, 4),
        "obj_f1": round(f1_obj, 4),
        "obj_prec": round(prec, 4),
        "obj_rec": round(rec, 4),
        "cls_acc": round(cls_acc, 4),
        "cls_macro_f1": round(cls_macro_f1, 4),
        "mean_energy": round(float(energies.mean()), 3),
        "syn2pre_ticks": int(os_inst.core.ticks),
        "probs": probs,
        "energies": energies,
    }


__all__ = [
    "ROOT_DIR",
    "WORKSPACE_ROOT",
    "ANNOTATOR_DIR",
    "SDD_ROOT",
    "TRAIN_SCENES",
    "TEST_SCENES",
    "CLASS_NAMES",
    "ALL_DETECTOR_CLASSES",
    "auroc_binary",
    "resize_rgb_u8",
    "load_or_build_real_sdd_crops",
    "fit_and_eval_syn2pre_table",
    "verify_no_neural_libraries",
]
