"""Esperimento 11: Raw-Frame Single-Shot Object Detection via Pure-NumPy Backpropagation.

ZERO pre-detection, ZERO preprocessing (frame RGB originale / 255.0, nessun resize,
nessuna differenza tra frame, nessuna sottrazione di sfondo, nessun optical flow!).
Addestra kernel convoluzionali 1-layer e 2-layer completamente convoluzionali su tile
nativi 128×128 da 12 video ufficiali di TRAIN, li esporta in BipolarOS (equiv. tanh
esatta), e valuta su TUTTI i 6 video ufficiali di VAL (sia su tile che su FRAME INTERI
originali ~1400×1900!).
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

from synpre.os import BipolarOS  # noqa: E402
from src.sdd_format import CLASS_TO_IDX, bbox_iou, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.video_io import VideoReader  # noqa: E402
from diagnostics.data_loader import auroc_binary  # noqa: E402

import fcn_backprop as fb  # noqa: E402


TRAIN_12: tuple[str, ...] = (
    "bookstore/video0", "bookstore/video4",
    "coupa/video3",
    "deathCircle/video0", "deathCircle/video2",
    "gates/video0", "gates/video8",
    "hyang/video2", "hyang/video7", "hyang/video11",
    "nexus/video1", "nexus/video8",
)

VAL_6: tuple[str, ...] = (
    "bookstore/video3",
    "coupa/video2",
    "deathCircle/video3",
    "gates/video1",
    "hyang/video5",
    "nexus/video7",
)

TILE_SZ = 128
STRIDE = 16
GRID_SZ = TILE_SZ // STRIDE  # 8


def _encode_targets_for_tile(gts_local: list[tuple[float, float, float, float]], gh: int, gw: int, stride: int = STRIDE):
    """Build dense cell targets: y_obj (gh,gw), y_box (gh,gw,4), y_mask (gh,gw)."""
    y_obj = np.zeros((gh, gw), dtype=np.float32)
    y_box = np.zeros((gh, gw, 4), dtype=np.float32)
    y_mask = np.zeros((gh, gw), dtype=np.float32)
    for (x1, y1, x2, y2) in gts_local:
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = max(4.0, x2 - x1)
        bh = max(4.0, y2 - y1)
        gc = int(np.clip(cx // stride, 0, gw - 1))
        gr = int(np.clip(cy // stride, 0, gh - 1))
        y_obj[gr, gc] = 1.0
        y_mask[gr, gc] = 1.0
        dx = (cx - (gc + 0.5) * stride) / stride
        dy = (cy - (gr + 0.5) * stride) / stride
        y_box[gr, gc] = [dx, dy, np.log(bw / 64.0), np.log(bh / 64.0)]
    return y_obj, y_box, y_mask


def _worker_extract_tiles(args: tuple) -> dict:
    """Extract NATIVE raw-RGB 128×128 tiles directly from original frames (zero resize/preprocessing)."""
    vi, vkey, vpath, apath, n_frames, pos_per_f, neg_per_f, seed = args
    rng = np.random.default_rng(seed + vi * 173)
    scene = vkey.split("/")[0]
    rows = read_annotations(Path(apath), keep_lost=False)
    by_f = group_by_frame(rows, include_lost=False)

    X_l, yo_l, yb_l, ym_l, sc_l = [], [], [], [], []
    with VideoReader(vpath) as vr:
        W, H = vr.meta.width, vr.meta.height
        total_v = int(vr.meta.frame_count)
        avail = sorted(f for f in by_f if 0 <= f < total_v) if total_v > 0 else sorted(by_f.keys())
        if not avail:
            return {"n": 0}
        pick = [avail[i] for i in sorted(set(np.linspace(0, len(avail) - 1, min(n_frames, len(avail)), dtype=int).tolist()))]
        for fidx in pick:
            fr = vr.read_frame(fidx)
            if fr is None:
                continue
            gts = [tuple(float(v) for v in r.box) for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
            if not gts:
                continue
            # Positive tiles centered near real objects (randomly jittered!)
            sel_gts = list(gts)
            if len(sel_gts) > pos_per_f:
                idxs = rng.choice(len(sel_gts), size=pos_per_f, replace=False)
                sel_gts = [sel_gts[i] for i in idxs]
            for gb in sel_gts:
                gcx, gcy = 0.5 * (gb[0] + gb[2]), 0.5 * (gb[1] + gb[3])
                tx1 = int(np.clip(gcx - TILE_SZ * 0.5 + rng.uniform(-36, 36), 0, max(0, W - TILE_SZ)))
                ty1 = int(np.clip(gcy - TILE_SZ * 0.5 + rng.uniform(-36, 36), 0, max(0, H - TILE_SZ)))
                tx2, ty2 = tx1 + TILE_SZ, ty1 + TILE_SZ
                tile = fr[ty1:ty2, tx1:tx2]
                if tile.shape[:2] != (TILE_SZ, TILE_SZ):
                    continue
                local_gts = []
                for (x1, y1, x2, y2) in gts:
                    ocx, ocy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    if tx1 <= ocx < tx2 and ty1 <= ocy < ty2:
                        local_gts.append((x1 - tx1, y1 - ty1, x2 - tx1, y2 - ty1))
                yo, yb, ym = _encode_targets_for_tile(local_gts, GRID_SZ, GRID_SZ)
                # RAW RGB [0, 1] ONLY — NO PREPROCESSING!
                X_l.append((tile.astype(np.float32) / 255.0))
                yo_l.append(yo)
                yb_l.append(yb)
                ym_l.append(ym)
                sc_l.append(scene)

            # Pure background tiles (zero objects inside!)
            n_neg = 0
            tries = 0
            while n_neg < neg_per_f and tries < neg_per_f * 15:
                tries += 1
                tx1 = int(rng.integers(0, max(1, W - TILE_SZ)))
                ty1 = int(rng.integers(0, max(1, H - TILE_SZ)))
                tx2, ty2 = tx1 + TILE_SZ, ty1 + TILE_SZ
                has_obj = any((tx1 - 16 <= 0.5 * (x1 + x2) < tx2 + 16) and (ty1 - 16 <= 0.5 * (y1 + y2) < ty2 + 16) for (x1, y1, x2, y2) in gts)
                if has_obj:
                    continue
                tile = fr[ty1:ty2, tx1:tx2]
                if tile.shape[:2] != (TILE_SZ, TILE_SZ):
                    continue
                X_l.append(tile.astype(np.float32) / 255.0)
                yo_l.append(np.zeros((GRID_SZ, GRID_SZ), dtype=np.float32))
                yb_l.append(np.zeros((GRID_SZ, GRID_SZ, 4), dtype=np.float32))
                ym_l.append(np.zeros((GRID_SZ, GRID_SZ), dtype=np.float32))
                sc_l.append(scene)
                n_neg += 1

    return {
        "n": len(X_l),
        "X": np.asarray(X_l, dtype=np.float32),
        "yo": np.asarray(yo_l, dtype=np.float32),
        "yb": np.asarray(yb_l, dtype=np.float32),
        "ym": np.asarray(ym_l, dtype=np.float32),
        "scenes": sc_l,
    }


def _merge(parts: list[dict]) -> dict:
    parts = [p for p in parts if p["n"] > 0]
    return {
        "X": np.concatenate([p["X"] for p in parts], axis=0).astype(np.float64),
        "yo": np.concatenate([p["yo"] for p in parts], axis=0).astype(np.float64),
        "yb": np.concatenate([p["yb"] for p in parts], axis=0).astype(np.float64),
        "ym": np.concatenate([p["ym"] for p in parts], axis=0).astype(np.float64),
        "scenes": [s for p in parts for s in p["scenes"]],
    }


def _fixed_sobel_dog_rgb_k1(m1: int = 12, ksz: int = 5) -> np.ndarray:
    """Frozen analytic SobelX/SobelY/DoG/Blur kernels placed on raw R, G, B channels."""
    K = np.zeros((m1, ksz, ksz, 3), dtype=np.float64)
    c = ksz // 2
    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 4.0
    sy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64) / 4.0
    dg = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64) / 8.0
    bl = np.full((3, 3), 1.0 / 9.0, dtype=np.float64)
    bases = [sx, sy, dg, bl]
    idx = 0
    for ch in range(3):
        for bk in bases:
            if idx < m1:
                K[idx, c - 1 : c + 2, c - 1 : c + 2, ch] = bk
                idx += 1
    return K


def _cell_metrics(y_true: np.ndarray, p_pred: np.ndarray) -> dict:
    yt = (y_true.ravel() > 0.5).astype(int)
    pp = p_pred.ravel()
    auroc = float(auroc_binary(yt, pp))
    best_f1, best_th, best_p, best_r = 0.0, 0.5, 0.0, 0.0
    for th in np.linspace(0.15, 0.85, 15):
        pb = (pp >= th).astype(int)
        tp = int(np.sum((pb == 1) & (yt == 1)))
        fp = int(np.sum((pb == 1) & (yt == 0)))
        fn = int(np.sum((pb == 0) & (yt == 1)))
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-12)
        if f1 > best_f1:
            best_f1, best_th, best_p, best_r = f1, float(th), pr, rc
    return {
        "cell_auroc": round(auroc, 4),
        "best_cell_f1": round(best_f1, 4),
        "best_thresh": round(best_th, 2),
        "cell_precision": round(best_p, 4),
        "cell_recall": round(best_r, 4),
        "n_pos_cells": int(yt.sum()),
        "n_total_cells": int(len(yt)),
    }


def _train_model(
    model: fb.RawRGBFCNDetector,
    tr: dict,
    va: dict,
    *,
    epochs: int = 25,
    batch_size: int = 24,
    lr: float = 0.015,
    seed: int = 42,
    tag: str = "fcn",
) -> tuple[dict, list[dict]]:
    rng = np.random.default_rng(seed)
    opt = fb.Adam(model.params, lr=lr, wd=3e-4)
    N = len(tr["X"])
    best_score = -1.0
    best_params = {k: v.copy() for k, v in model.params.items()}
    history = []

    for ep in range(1, epochs + 1):
        perm = rng.permutation(N)
        ep_loss = 0.0
        nb = 0
        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1))))
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            loss, grads = model.loss_and_grads(tr["X"][idx], tr["yo"][idx], tr["yb"][idx], tr["ym"][idx], pos_weight=14.0, box_weight=1.5)
            opt.step(model.params, grads, lr=cur_lr)
            ep_loss += loss
            nb += 1

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            po_va, _, _ = model.forward(va["X"])
            cm = _cell_metrics(va["yo"], po_va)
            sc = cm["cell_auroc"] + 0.5 * cm["best_cell_f1"]
            if sc > best_score:
                best_score = sc
                best_params = {k: v.copy() for k, v in model.params.items()}
            history.append({"epoch": ep, "train_loss": round(ep_loss / max(nb, 1), 4), **cm})
            print(
                f"  [{tag:20s}] ep={ep:2d}/{epochs} | tr_loss={ep_loss/nb:.3f} "
                f"| VAL cell AUROC={cm['cell_auroc']*100:5.1f}% F1={cm['best_cell_f1']*100:5.1f}% (th={cm['best_thresh']:.2f})",
                flush=True,
            )

    model.params = best_params
    po_va, _, _ = model.forward(va["X"])
    return _cell_metrics(va["yo"], po_va), history


def _eval_full_frames_val(entries_map: dict, model: fb.RawRGBFCNDetector, score_thresh: float) -> tuple[dict, dict, dict | None]:
    """Run fully-convolutional model directly on FULL UNTOUCHED VAL FRAMES (~1400×1900)."""
    per_scene = {}
    tot_tp30 = tot_fp30 = tot_fn30 = 0
    tot_tp50 = tot_fp50 = tot_fn50 = 0
    all_ious30, all_ious50 = [], []
    all_yt, all_pp = [], []
    vis_sample = None

    for vk in VAL_6:
        entry = entries_map[vk]
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        by_f = group_by_frame(rows, include_lost=False)
        with VideoReader(entry.video_path) as vr:
            avail = sorted(by_f.keys())
            fidx = avail[len(avail) // 2]
            fr = vr.read_frame(fidx)
        if fr is None:
            continue

        H, W = fr.shape[:2]
        # Crop ONLY trailing remainder (<16 px) to be divisible by stride 16 — ZERO resize, ZERO preprocessing!
        H16, W16 = (H // STRIDE) * STRIDE, (W // STRIDE) * STRIDE
        fr_raw = fr[:H16, :W16]
        X_full = (fr_raw.astype(np.float64) / 255.0)[None, :, :, :]

        t0 = time.perf_counter()
        p_map_b, box_map_b, _ = model.forward(X_full)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        p_map = p_map_b[0]
        box_map = box_map_b[0]

        gts = [tuple(float(v) for v in r.box) for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
        yo_gt, _, _ = _encode_targets_for_tile(gts, p_map.shape[0], p_map.shape[1], stride=STRIDE)
        all_yt.append(yo_gt.ravel())
        all_pp.append(p_map.ravel())
        sc_auroc = float(auroc_binary((yo_gt.ravel() > 0.5).astype(int), p_map.ravel())) if yo_gt.sum() > 0 else 0.0

        dets = fb.decode_boxes_from_grid(p_map, box_map, W16, H16, stride=STRIDE, score_thresh=score_thresh, nms_iou=0.35, max_dets=120)

        def _match(iou_th: float):
            tp = fp = 0
            matched = set()
            ious = []
            for d in dets:
                bi, bov = -1, iou_th
                for gi, g in enumerate(gts):
                    if gi in matched:
                        continue
                    ov = bbox_iou(d["box"], g)
                    if ov >= bov:
                        bov, bi = ov, gi
                if bi >= 0:
                    matched.add(bi)
                    tp += 1
                    ious.append(bov)
                else:
                    fp += 1
            fn = len(gts) - len(matched)
            return tp, fp, fn, ious

        tp30, fp30, fn30, i30 = _match(0.30)
        tp50, fp50, fn50, i50 = _match(0.50)
        tot_tp30 += tp30; tot_fp30 += fp30; tot_fn30 += fn30; all_ious30.extend(i30)
        tot_tp50 += tp50; tot_fp50 += fp50; tot_fn50 += fn50; all_ious50.extend(i50)

        pr30 = tp30 / max(tp30 + fp30, 1)
        rc30 = tp30 / max(tp30 + fn30, 1)
        f1_30 = 2 * pr30 * rc30 / max(pr30 + rc30, 1e-12)
        per_scene[vk] = {
            "frame": int(fidx),
            "resolution": f"{W16}x{H16}",
            "ms": round(dt_ms, 1),
            "n_gt": len(gts),
            "n_dets": len(dets),
            "cell_auroc": round(sc_auroc, 4),
            "tp30": tp30, "fp30": fp30, "fn30": fn30,
            "p30": round(pr30, 4), "r30": round(rc30, 4), "f1_30": round(f1_30, 4),
            "mean_iou30": round(float(np.mean(i30)), 4) if i30 else 0.0,
            "tp50": tp50, "fp50": fp50, "fn50": fn50,
        }
        print(
            f"  [FullFrame {vk:18s}] {W16}x{H16} ({dt_ms:5.0f}ms) | GT={len(gts):2d} Det={len(dets):3d} "
            f"| AUROC={sc_auroc*100:5.1f}% | TP@30={tp30:2d} FP={fp30:3d} F1@30={f1_30*100:5.1f}% IoU={per_scene[vk]['mean_iou30']:.3f}",
            flush=True,
        )
        if vk == "coupa/video2" or vis_sample is None:
            vis_sample = {"vk": vk, "frame_u8": fr_raw, "p_map": p_map, "gts": gts, "dets": dets}

    pr30 = tot_tp30 / max(tot_tp30 + tot_fp30, 1)
    rc30 = tot_tp30 / max(tot_tp30 + tot_fn30, 1)
    f1_30 = 2 * pr30 * rc30 / max(pr30 + rc30, 1e-12)
    pr50 = tot_tp50 / max(tot_tp50 + tot_fp50, 1)
    rc50 = tot_tp50 / max(tot_tp50 + tot_fn50, 1)
    f1_50 = 2 * pr50 * rc50 / max(pr50 + rc50, 1e-12)
    global_auroc = float(auroc_binary((np.concatenate(all_yt) > 0.5).astype(int), np.concatenate(all_pp)))
    agg = {
        "score_thresh": round(score_thresh, 2),
        "global_cell_auroc": round(global_auroc, 4),
        "tp30": tot_tp30, "fp30": tot_fp30, "fn30": tot_fn30,
        "p30": round(pr30, 4), "r30": round(rc30, 4), "f1_30": round(f1_30, 4),
        "mean_iou30": round(float(np.mean(all_ious30)), 4) if all_ious30 else 0.0,
        "tp50": tot_tp50, "fp50": tot_fp50, "fn50": tot_fn50,
        "p50": round(pr50, 4), "r50": round(rc50, 4), "f1_50": round(f1_50, 4),
        "mean_iou50": round(float(np.mean(all_ious50)), 4) if all_ious50 else 0.0,
    }
    return agg, per_scene, vis_sample


def _plot_figure(res: dict, K1_2l: np.ndarray, vis: dict, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=150)

    # Panel 1: Learned raw-RGB Conv1 filters (12 × 5×5×3 color patches!)
    ax0 = axes[0, 0]
    m1 = K1_2l.shape[0]
    cols_n = 4
    rows_n = int(np.ceil(m1 / cols_n))
    kh, kw = K1_2l.shape[1], K1_2l.shape[2]
    mos = np.ones((rows_n * (kh + 1) - 1, cols_n * (kw + 1) - 1, 3), dtype=np.float64) * 0.15
    for i in range(m1):
        rr, cc = i // cols_n, i % cols_n
        k = K1_2l[i]
        kn = (k - k.min()) / max(k.max() - k.min(), 1e-6)
        mos[rr * (kh + 1) : rr * (kh + 1) + kh, cc * (kw + 1) : cc * (kw + 1) + kw] = kn
    ax0.imshow(mos, interpolation="nearest")
    ax0.set_title("1. Filtri Conv1 RGB Appresi (12 × 5×5×3, frame grezzo!)")
    ax0.axis("off")

    # Panel 2: Learning curves on VAL
    ax1 = axes[0, 1]
    h2 = res["history"]["Backprop_2L_RawRGB_FCN"]
    h1 = res["history"]["Backprop_1L_RawRGB"]
    ax1.plot([x["epoch"] for x in h2], [x["cell_auroc"] * 100 for x in h2], "-o", color="#2563eb", lw=2.2, label="2L FCN VAL AUROC")
    ax1.plot([x["epoch"] for x in h2], [x["best_cell_f1"] * 100 for x in h2], "-s", color="#16a34a", lw=2.2, label="2L FCN VAL Cell-F1")
    ax1.plot([x["epoch"] for x in h1], [x["cell_auroc"] * 100 for x in h1], "--^", color="#f59e0b", lw=1.8, label="1L Raw VAL AUROC")
    ax1.set_title("2. Apprendimento su Frame Grezzi (VAL 6 video unseen)")
    ax1.set_xlabel("Epoca")
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(20, 100)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.2)

    # Panel 3: Real Full-Frame VAL detection overlay
    ax2 = axes[1, 0]
    fr = vis["frame_u8"]
    ax2.imshow(fr)
    p_map = vis["p_map"]
    ax2.imshow(p_map, cmap="inferno", alpha=0.32, extent=(0, fr.shape[1], fr.shape[0], 0), interpolation="bilinear")
    for g in vis["gts"]:
        ax2.add_patch(patches.Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False, edgecolor="white", ls="--", lw=1.5))
    for d in vis["dets"]:
        b = d["box"]
        ax2.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor="#22c55e", lw=1.6))
    ax2.set_title(f"3. Frame Intero VAL Grezzo: {vis['vk']} (Bianco=GT, Verde=Det, Heatmap)")
    ax2.axis("off")

    # Panel 4: Per-scene full-frame VAL AUROC & F1@0.30
    ax3 = axes[1, 1]
    ps = res["full_frame_val_2L"]["per_scene"]
    scs = list(ps.keys())
    x = np.arange(len(scs))
    w = 0.36
    b1 = ax3.bar(x - w / 2, [ps[k]["cell_auroc"] * 100 for k in scs], w, color="#2563eb", label="Cell AUROC (%)")
    b2 = ax3.bar(x + w / 2, [ps[k]["f1_30"] * 100 for k in scs], w, color="#16a34a", label="Box F1@0.30 (%)")
    for grp in (b1, b2):
        for b in grp:
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", fontsize=7.0, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels([s.split("/")[0] for s in scs], fontsize=8.5)
    ax3.set_ylim(0, 105)
    ax3.set_ylabel("Score (%)")
    ax3.set_title("4. Risultati su Frame Interi VAL (Zero Pre-Processing)")
    ax3.legend(fontsize=8.2)
    ax3.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    print("=== [Exp 11] Raw-Frame Backprop Object Detection (ZERO Pre-Detection, ZERO Preprocessing) ===", flush=True)

    # 1. Verify official zero-leakage split
    meta = json.loads((PROJ_ROOT / "01_trajectory_reasoning" / "results" / "sdd_processed_meta.json").read_text())
    assert set(TRAIN_12).issubset(set(meta["video_assignments"]["train"]))
    assert set(VAL_6) == set(meta["video_assignments"]["val"])

    # 2. Finite-difference gradient check for BOTH 1L and 2L FCN detectors!
    rng = np.random.default_rng(0)
    Xg = rng.uniform(0.0, 1.0, size=(2, 64, 64, 3))
    yog = np.zeros((2, 4, 4), dtype=np.float64); yog[0, 1, 2] = 1.0; yog[1, 2, 1] = 1.0
    ybg = rng.normal(0.0, 0.2, size=(2, 4, 4, 4))
    ymg = yog.copy()
    g_err_1l = fb.verify_fcn_gradients(fb.RawRGBFCNDetector(two_layer=False, m1=6, seed=1), Xg, yog, ybg, ymg, eps=1e-5)
    g_err_2l = fb.verify_fcn_gradients(fb.RawRGBFCNDetector(two_layer=True, m1=6, m2=8, seed=2), Xg, yog, ybg, ymg, eps=1e-5)
    print(f"  Gradient check (central diff): 1L={g_err_1l:.2e}, 2L={g_err_2l:.2e}", flush=True)
    assert g_err_1l < 5e-5 and g_err_2l < 5e-5

    # 3. Extract native 128×128 raw-RGB tiles in parallel (12 workers)
    em = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    tr_tasks = [(i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 6, 4, 3, 42) for i, vk in enumerate(TRAIN_12)]
    va_tasks = [(i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 4, 4, 3, 999) for i, vk in enumerate(VAL_6)]
    print(f"  Estrazione tile raw RGB 128×128 (zero resize/preprocessing)...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        tr = _merge(list(ex.map(_worker_extract_tiles, tr_tasks)))
        va = _merge(list(ex.map(_worker_extract_tiles, va_tasks)))
    print(f"  TRAIN: {len(tr['X'])} tile ({int(tr['yo'].sum())} celle obj / {tr['yo'].size} tot)", flush=True)
    print(f"  VAL  : {len(va['X'])} tile ({int(va['yo'].sum())} celle obj / {va['yo'].size} tot)", flush=True)

    # 4. Train 3 models on raw untouched RGB
    print("\n=== Training Modelli Raw-RGB FCN ===", flush=True)
    m_fix = fb.RawRGBFCNDetector(two_layer=False, m1=12, init_k1=_fixed_sobel_dog_rgb_k1(12, 7), freeze_k1=True, seed=1)
    r_fix, h_fix = _train_model(m_fix, tr, va, epochs=25, lr=0.02, tag="Fixed_Sobel_RawRGB")

    m_1l = fb.RawRGBFCNDetector(two_layer=False, m1=12, seed=42)
    r_1l, h_1l = _train_model(m_1l, tr, va, epochs=30, lr=0.015, tag="Backprop_1L_RawRGB")

    m_2l = fb.RawRGBFCNDetector(two_layer=True, m1=12, m2=16, seed=42)
    r_2l, h_2l = _train_model(m_2l, tr, va, epochs=30, lr=0.015, tag="Backprop_2L_FCN")

    # 5. Export learned Conv1 raw-RGB filters into BipolarOS & verify exact tanh equivalence
    os_bp = BipolarOS()
    names_2l = fb.install_conv1_in_bipolar_os(os_bp, "raw_fcn_2l.c1", m_2l.params["K1"], m_2l.params["b1"])
    eq_err = fb.verify_conv1_bipolar_os_equiv(os_bp, names_2l, m_2l.params["K1"], m_2l.params["b1"], va["X"], pad=m_2l.pad1)
    print(f"\n  Verifica equivalenza BipolarOS.execute(Conv1 tanh): max_err={eq_err:.2e}", flush=True)
    assert eq_err < 1e-10

    # 6. Full untouched frame evaluation on ALL 6 VAL videos!
    print("\n=== Valutazione su FRAME INTERI ORIGINALI VAL (~1400×1900, Zero Pre-Processing) ===", flush=True)
    print("  -- Fixed_Sobel_RawRGB --", flush=True)
    ff_fix, ps_fix, _ = _eval_full_frames_val(em, m_fix, score_thresh=r_fix["best_thresh"])
    print("  -- Backprop_1L_RawRGB --", flush=True)
    ff_1l, ps_1l, _ = _eval_full_frames_val(em, m_1l, score_thresh=r_1l["best_thresh"])
    print("  -- Backprop_2L_RawRGB_FCN --", flush=True)
    ff_2l, ps_2l, vis_2l = _eval_full_frames_val(em, m_2l, score_thresh=r_2l["best_thresh"])

    res_dir = EXP_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_p = EXP_DIR / "figures" / "fig_raw_frame_backprop_detection.png"

    payload = {
        "experiment": "11_raw_frame_backprop_detection",
        "train_videos": list(TRAIN_12),
        "val_videos": list(VAL_6),
        "tile_size": TILE_SZ,
        "effective_stride": STRIDE,
        "n_train_tiles": int(len(tr["X"])),
        "n_val_tiles": int(len(va["X"])),
        "grad_check_rel_err": {"fcn_1l": g_err_1l, "fcn_2l": g_err_2l},
        "bipolar_os_conv1_max_err": eq_err,
        "tile_val_metrics": {
            "Fixed_Sobel_RawRGB": r_fix,
            "Backprop_1L_RawRGB": r_1l,
            "Backprop_2L_RawRGB_FCN": r_2l,
        },
        "full_frame_val_fix": {"overall": ff_fix, "per_scene": ps_fix},
        "full_frame_val_1L": {"overall": ff_1l, "per_scene": ps_1l},
        "full_frame_val_2L": {"overall": ff_2l, "per_scene": ps_2l},
        "history": {
            "Fixed_Sobel_RawRGB": h_fix,
            "Backprop_1L_RawRGB": h_1l,
            "Backprop_2L_RawRGB_FCN": h_2l,
        },
        "bipolar_os_ticks": int(os_bp.core.ticks),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }
    assert payload["forbidden_neural_modules"] == []
    (res_dir / "experiment_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    ckpt = {
        "format": "syn2pre_raw_rgb_fcn_v1",
        "stride": STRIDE,
        "fcn_1l": {k: v.tolist() for k, v in m_1l.params.items()},
        "fcn_2l": {k: v.tolist() for k, v in m_2l.params.items()},
    }
    (res_dir / "raw_rgb_kernels_checkpoint.json").write_text(json.dumps(ckpt), encoding="utf-8")
    if vis_2l is not None:
        _plot_figure(payload, m_2l.params["K1"], vis_2l, fig_p)

    print("\n=== RIEPILOGO FRAME INTERI VAL (6 scene unseen, zero pre-processing) ===", flush=True)
    for tag, ff in (("Fixed_Sobel_RawRGB", ff_fix), ("Backprop_1L_RawRGB", ff_1l), ("Backprop_2L_FCN", ff_2l)):
        print(f"  {tag:20s} | Cell AUROC={ff['global_cell_auroc']*100:5.1f}% | TP@30={ff['tp30']:3d} FP={ff['fp30']:3d} FN={ff['fn30']:3d} | P={ff['p30']*100:4.1f}% R={ff['r30']*100:4.1f}% F1={ff['f1_30']*100:4.1f}% IoU={ff['mean_iou30']:.3f}", flush=True)
    print(f"[COMPLETATO in {payload['elapsed_sec']}s] -> {res_dir / 'experiment_results.json'}", flush=True)


if __name__ == "__main__":
    main()
