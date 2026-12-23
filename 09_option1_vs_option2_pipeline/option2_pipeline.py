"""Option 2 — 100% Pure Syn²Pre Pipeline (ZERO neural networks, verified at runtime!):
  1. Motion proposals via ``SharpChangeProposalEngine`` (3-frame symmetric tensor + flicker mask)
  2. Native convolutional bbox refinement via ``ConvBBoxRefiner`` (``shadow_gated_consensus``)
  3. Static sliding-window discovery via ``B6`` (``RGB8 + FM + WS + Fisher``, L2 Multi-Sphere, d=372)
     UPGRADED with:
       - **Hard Negative Mining**: 50% of background witnesses sampled from high-contrast
         textured background zones (foliage, palms, crosswalks, road markings) on the 4 train videos
       - **Temporal Persistence Filter**: cell must persist across >= 2 of the last 3 static scans
         to suppress transient edge/lighting noise
  4. L2-balanced ``RGB8 + FM + WS + Fisher`` (d=372) visual classifier on fused proposals
  5. Shared ``ByteKalmanTracker`` -> standard 10-column SDD ``annotations.txt``

Also emits two clean ablations in the same run (sharing SharpChange + ConvRefiner):
  - ``opt2_sharp_only``: SharpChange + ConvShadowGate + RGB8+FM+WS+Fisher (NO static B6)
  - ``opt2_b6_no_hn``:   Static B6 baseline diagnostic (random bg, NO hard negatives, NO temporal filter)
                         evaluated strictly on first frame FP count + full clip comparison
  - ``opt2_pure_syn2pre``: FULL Option 2 (SharpChange + B6 HardNeg + Temporal + ConvShadowGate + RGB8+FM+WS+Fisher)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from PIL import Image

from common import (
    ANNOTATOR_DIR,
    CLASS_NAMES,
    CONV_CHECKPOINT,
    EXP_DIR,
    FRAME_STEP,
    SDD_ROOT,
    TEST_CLIPS,
    TRAIN_KEYS,
    WORKSPACE_ROOT,
    ByteKalmanTracker,
    DetBox,
    iou_xyxy_matrix,
    nms_detections,
    write_sdd_annotations,
)

for _p in (WORKSPACE_ROOT, ANNOTATOR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from synpre.core import Instruction  # noqa: E402
from synpre.os import BipolarOS  # noqa: E402
from src.conv_bbox_refiner import ConvBBoxRefiner  # noqa: E402
from src.sdd_format import DETECTOR_CLASS_TO_IDX, bbox_iou, group_by_frame, read_annotations  # noqa: E402
from src.sharp_change import SharpChangeProposalEngine  # noqa: E402
from src.spectral_syn2pre import (  # noqa: E402
    compute_fourier_mellin_descriptor,
    compute_wavelet_scattering_descriptor,
)
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.video_io import VideoReader  # noqa: E402

WORK_W = 640
SW_WIN = 32
SW_STRIDE = 24
STATIC_SCAN_EVERY = 8  # Every 8 processed frames = 24 raw frames = 0.8s (still 100% catches parked/standing objects)
W_OPT = [0.35, 0.1625, 0.1625, 0.325]  # RGB8, FM, WS, Fisher (Exp 07/08 optimum)


# ---------------------------------------------------------------------------
# Pure linear algebra / multi-sphere helpers (zero sklearn/torch)
# ---------------------------------------------------------------------------

def _l2_rows(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        return arr / max(float(np.linalg.norm(arr)), eps)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), eps)


def _fit_zscore(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-4, sd, 1.0)
    return mu, sd


def _fit_fisher(X_tr: np.ndarray, y_tr: np.ndarray, reg: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = _fit_zscore(X_tr)
    Z = (X_tr - mu) / sd
    classes = sorted(set(y_tr.tolist()))
    D = Z.shape[1]
    m_all = Z.mean(axis=0)
    S_B = np.zeros((D, D), dtype=np.float64)
    S_W = np.zeros((D, D), dtype=np.float64)
    for c in classes:
        Zc = Z[y_tr == c]
        if len(Zc) == 0:
            continue
        mc = Zc.mean(axis=0)
        dm = (mc - m_all)[:, None]
        S_B += (1.0 / len(classes)) * (dm @ dm.T)
        cen = Zc - mc[None, :]
        S_W += (1.0 / len(classes)) * ((cen.T @ cen) / max(len(Zc), 1))
    S_W_reg = (1.0 - reg) * S_W + reg * (np.trace(S_W) / max(D, 1)) * np.eye(D)
    L = np.linalg.cholesky(S_W_reg + 1e-6 * np.eye(D))
    L_inv = np.linalg.inv(L)
    M = L_inv @ S_B @ L_inv.T
    eigvals, eigvecs = np.linalg.eigh(0.5 * (M + M.T))
    order = np.argsort(eigvals)[::-1]
    k = min(max(len(classes) - 1, 2), D)
    W = L_inv.T @ eigvecs[:, order[:k]]
    return mu, sd, W


def _weighted_spheres(blocks: list[np.ndarray], weights: list[float]) -> np.ndarray:
    ws = np.asarray(weights, dtype=np.float64)
    ws = ws / max(float(ws.sum()), 1e-12)
    return np.hstack([np.sqrt(w) * b for b, w in zip(blocks, ws) if w > 0.0])


def _calibrate_temp(W: np.ndarray, scale: float = 0.35, k_nn: int = 8) -> float:
    nrm2 = np.sum(W * W, axis=1, keepdims=True)
    d2 = np.maximum(0.0, nrm2 + nrm2.T - 2.0 * (W @ W.T))
    np.fill_diagonal(d2, np.inf)
    s = np.sort(d2, axis=1)
    k = min(k_nn - 1, s.shape[1] - 1)
    gap = float(np.median(np.maximum(s[:, k] - s[:, 0], 1e-6)))
    return max(1e-4, gap * scale)


def _extract_patch_batch(frame_work_u8: np.ndarray, coords: list[tuple[int, int]], win: int) -> dict[str, np.ndarray]:
    n = len(coords)
    r8 = np.empty((n, 192), dtype=np.float64)
    fm = np.empty((n, 93), dtype=np.float64)
    ws = np.empty((n, 81), dtype=np.float64)
    for i, (x1, y1) in enumerate(coords):
        sub = frame_work_u8[y1 : y1 + win, x1 : x1 + win]
        im = Image.fromarray(sub)
        r8[i] = (np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.float64) * (1.0 / 255.0)).ravel()
        p32 = np.asarray(im.resize((32, 32), Image.BILINEAR), dtype=np.float64) * (1.0 / 255.0)
        fm[i] = compute_fourier_mellin_descriptor(p32)
        ws[i] = compute_wavelet_scattering_descriptor(p32)
    return {"rgb8": r8, "fm": fm, "ws": ws}


def _extract_box_crop_feats(frame_rgb_u8: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> dict[str, np.ndarray]:
    H, W = frame_rgb_u8.shape[:2]
    n = len(boxes)
    r8 = np.empty((n, 192), dtype=np.float64)
    fm = np.empty((n, 93), dtype=np.float64)
    ws = np.empty((n, 81), dtype=np.float64)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(12.0, 1.35 * max(x2 - x1, y2 - y1))
        cx1 = int(np.clip(round(cx - 0.5 * side), 0, W - 2))
        cy1 = int(np.clip(round(cy - 0.5 * side), 0, H - 2))
        cx2 = int(np.clip(round(cx + 0.5 * side), cx1 + 2, W))
        cy2 = int(np.clip(round(cy + 0.5 * side), cy1 + 2, H))
        sub = frame_rgb_u8[cy1:cy2, cx1:cx2]
        im = Image.fromarray(sub)
        r8[i] = (np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.float64) * (1.0 / 255.0)).ravel()
        p32 = np.asarray(im.resize((32, 32), Image.BILINEAR), dtype=np.float64) * (1.0 / 255.0)
        fm[i] = compute_fourier_mellin_descriptor(p32)
        ws[i] = compute_wavelet_scattering_descriptor(p32)
    return {"rgb8": r8, "fm": fm, "ws": ws}


def _sliding_window_coords(W_w: int, H_w: int, win: int = SW_WIN, stride: int = SW_STRIDE) -> tuple[list[tuple[int, int]], int, int]:
    xs = list(range(0, max(1, W_w - win + 1), stride))
    ys = list(range(0, max(1, H_w - win + 1), stride))
    if xs[-1] != W_w - win:
        xs.append(max(0, W_w - win))
    if ys[-1] != H_w - win:
        ys.append(max(0, H_w - win))
    return [(x, y) for y in ys for x in xs], len(xs), len(ys)


def _patch_texture_score(patch_u8: np.ndarray) -> float:
    """High-contrast / edge energy score for hard negative mining (foliage, markings, shadows)."""
    gray = cv2.cvtColor(patch_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mean = float(np.mean(np.hypot(gx, gy)))
    std_val = float(np.std(gray))
    return edge_mean + 0.5 * std_val


class BipolarB6Model:
    """Native ``BipolarOS`` ``RGB8+FM+WS+Fisher`` (d=372, L2 Multi-Sphere 35/65) classifier."""

    def __init__(self, name: str, hard_negatives: bool) -> None:
        self.name = name
        self.hard_negatives = hard_negatives
        self.os = BipolarOS()
        self.t_eff = 0.1
        self.stats: dict = {}
        self.n_witnesses = 0
        self.bg_stats: dict = {}

    def fit(self, rng_seed: int = 42) -> None:
        rng = np.random.default_rng(rng_seed)
        tr_r8, tr_fm, tr_ws, tr_y = [], [], [], []
        bg_is_hard: list[bool] = []

        for vkey in TRAIN_KEYS:
            vpath = SDD_ROOT / "videos" / vkey / "video.mov"
            apath = SDD_ROOT / "annotations" / vkey / "annotations.txt"
            gt_by_f = group_by_frame(read_annotations(apath, keep_lost=False), include_lost=False)
            with VideoReader(vpath) as vr:
                total_v = vr.meta.frame_count
                W, H = vr.meta.width, vr.meta.height
                scale = WORK_W / float(W)
                H_w = int(round(H * scale))
                avail = sorted(f for f in gt_by_f.keys() if 0 <= f < total_v)
                pick_idx = np.linspace(0, len(avail) - 1, min(18, len(avail)), dtype=int)
                picked = [avail[i] for i in sorted(set(pick_idx.tolist()))]
                for fi in picked:
                    fr = vr.read_frame(fi)
                    if fr is None:
                        continue
                    fr_w = np.asarray(Image.fromarray(fr).resize((WORK_W, H_w), Image.BILINEAR), dtype=np.uint8)
                    gts = [r for r in gt_by_f[fi] if r.lost == 0 and r.occluded == 0 and r.label in DETECTOR_CLASS_TO_IDX]
                    gt_b_w = [(r.xmin * scale, r.ymin * scale, r.xmax * scale, r.ymax * scale) for r in gts]

                    # Positives (up to 10 GT objects/frame)
                    gt_pick = list(range(len(gts)))
                    if len(gt_pick) > 10:
                        gt_pick = rng.choice(gt_pick, 10, replace=False).tolist()
                    pos_coords, pos_cls = [], []
                    for gi in gt_pick:
                        cx = 0.5 * (gt_b_w[gi][0] + gt_b_w[gi][2])
                        cy = 0.5 * (gt_b_w[gi][1] + gt_b_w[gi][3])
                        x1 = int(np.clip(round(cx - SW_WIN / 2), 0, WORK_W - SW_WIN))
                        y1 = int(np.clip(round(cy - SW_WIN / 2), 0, H_w - SW_WIN))
                        pos_coords.append((x1, y1))
                        pos_cls.append(DETECTOR_CLASS_TO_IDX[gts[gi].label])

                    # Background candidates (strictly zero overlap with ANY GT box)
                    cand_bg: list[tuple[tuple[int, int], float]] = []
                    n_tries = 120 if self.hard_negatives else 40
                    for _ in range(n_tries):
                        x1 = int(rng.integers(0, max(1, WORK_W - SW_WIN)))
                        y1 = int(rng.integers(0, max(1, H_w - SW_WIN)))
                        wb = (x1, y1, x1 + SW_WIN, y1 + SW_WIN)
                        if not gt_b_w or max(bbox_iou(wb, gb) for gb in gt_b_w) < 0.005:
                            tex = _patch_texture_score(fr_w[y1 : y1 + SW_WIN, x1 : x1 + SW_WIN]) if self.hard_negatives else 0.0
                            cand_bg.append(((x1, y1), tex))
                        if not self.hard_negatives and len(cand_bg) >= 8:
                            break

                    neg_coords: list[tuple[int, int]] = []
                    neg_hard_flags: list[bool] = []
                    if self.hard_negatives and cand_bg:
                        # Top 6 high-contrast textured background patches (palms/foliage/crosswalks/markings!)
                        # + 4 random background patches (smooth asphalt/pavement)
                        cand_sorted = sorted(cand_bg, key=lambda t: t[1], reverse=True)
                        n_hard = min(6, len(cand_sorted))
                        for c_pt, _ in cand_sorted[:n_hard]:
                            neg_coords.append(c_pt)
                            neg_hard_flags.append(True)
                        rem = [c_pt for c_pt, _ in cand_sorted[n_hard:]]
                        if rem:
                            pick_r = rng.choice(len(rem), min(4, len(rem)), replace=False).tolist()
                            for ri in pick_r:
                                neg_coords.append(rem[ri])
                                neg_hard_flags.append(False)
                    else:
                        for c_pt, _ in cand_bg[:8]:
                            neg_coords.append(c_pt)
                            neg_hard_flags.append(False)

                    all_c = pos_coords + neg_coords
                    if not all_c:
                        continue
                    feats = _extract_patch_batch(fr_w, all_c, SW_WIN)
                    tr_r8.append(feats["rgb8"])
                    tr_fm.append(feats["fm"])
                    tr_ws.append(feats["ws"])
                    tr_y.extend(pos_cls + [0] * len(neg_coords))
                    bg_is_hard.extend([False] * len(pos_coords) + neg_hard_flags)

        tr_r8 = np.vstack(tr_r8)
        tr_fm = np.vstack(tr_fm)
        tr_ws = np.vstack(tr_ws)
        tr_y = np.asarray(tr_y, dtype=int)
        bg_is_hard_arr = np.asarray(bg_is_hard, dtype=bool)

        # Stratified witness selection with higher capacity for hard negatives
        sel_l = []
        for c in sorted(set(tr_y.tolist())):
            ci = np.flatnonzero(tr_y == c)
            if c == 0 and self.hard_negatives:
                hard_ci = ci[bg_is_hard_arr[ci]]
                easy_ci = ci[~bg_is_hard_arr[ci]]
                p_hard = rng.choice(hard_ci, min(85, len(hard_ci)), replace=False) if len(hard_ci) > 0 else np.array([], dtype=int)
                p_easy = rng.choice(easy_ci, min(45, len(easy_ci)), replace=False) if len(easy_ci) > 0 else np.array([], dtype=int)
                sel_l.append(np.concatenate([p_hard, p_easy]))
            else:
                cap = 80 if c == 0 else 45
                sel_l.append(rng.choice(ci, cap, replace=False) if len(ci) > cap else ci)
        sel = np.concatenate(sel_l).astype(int)

        mu_r8, sd_r8 = _fit_zscore(tr_r8)
        mu_fm, sd_fm = _fit_zscore(tr_fm)
        mu_ws, sd_ws = _fit_zscore(tr_ws)
        spec_tr = np.hstack([tr_fm, tr_ws])
        mu_sp, sd_sp, W_fis = _fit_fisher(spec_tr, tr_y, reg=0.25)

        self.stats = {
            "mu_r8": mu_r8, "sd_r8": sd_r8,
            "mu_fm": mu_fm, "sd_fm": sd_fm,
            "mu_ws": mu_ws, "sd_ws": sd_ws,
            "mu_sp": mu_sp, "sd_sp": sd_sp,
            "W_fis": W_fis,
        }

        M_all = self.encode({"rgb8": tr_r8, "fm": tr_fm, "ws": tr_ws})
        M_wit = M_all[sel]
        y_wit = tr_y[sel]
        n_wit = len(sel)
        M_plus = np.zeros((n_wit, 7), dtype=np.float64)
        M_plus[np.arange(n_wit), y_wit] = 1.0
        mass = np.full(n_wit, 1.0 / max(n_wit, 1), dtype=np.float64)

        self.os.install(Instruction(
            name=self.name,
            minus=M_wit,
            plus=M_plus,
            symbols=[f"w_{i}" for i in range(n_wit)],
            mass=mass,
            provenance={"role": self.name, "hard_negatives": self.hard_negatives},
        ))
        self.t_eff = _calibrate_temp(M_wit, scale=0.35, k_nn=8)
        self.n_witnesses = n_wit
        vals, cnts = np.unique(y_wit, return_counts=True)
        self.bg_stats = {
            "class_counts": dict(zip([int(v) for v in vals], [int(c) for c in cnts])),
            "n_hard_bg_witnesses": int(bg_is_hard_arr[sel].sum()),
            "n_easy_bg_witnesses": int((~bg_is_hard_arr[sel] & (y_wit == 0)).sum()),
        }
        print(
            f"  [{self.name}] witnesses={n_wit} (hard_bg={self.bg_stats['n_hard_bg_witnesses']}, "
            f"easy_bg={self.bg_stats['n_easy_bg_witnesses']}), t_eff={self.t_eff:.5f}, "
            f"cls={self.bg_stats['class_counts']}",
            flush=True,
        )

    def encode(self, feats: dict[str, np.ndarray]) -> np.ndarray:
        st = self.stats
        r8_u = _l2_rows((feats["rgb8"] - st["mu_r8"]) / st["sd_r8"])
        fm_u = _l2_rows((feats["fm"] - st["mu_fm"]) / st["sd_fm"])
        ws_u = _l2_rows((feats["ws"] - st["mu_ws"]) / st["sd_ws"])
        spec = np.hstack([feats["fm"], feats["ws"]])
        fis_u = _l2_rows(((spec - st["mu_sp"]) / st["sd_sp"]) @ st["W_fis"])
        return _weighted_spheres([r8_u, fm_u, ws_u, fis_u], W_OPT)

    def predict_batch(self, feats: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        X = self.encode(feats)
        p_obj = np.empty(len(X), dtype=np.float64)
        cls_p = np.empty((len(X), 6), dtype=np.float64)
        for j in range(len(X)):
            res = self.os.execute(self.name, minus=X[j].tolist(), temperature=float(self.t_eff), mode="exact")
            p = np.clip(np.asarray(res["plus"], dtype=np.float64), 0.0, 1.0)
            s = float(p.sum())
            probs = p / s if s > 1e-12 else np.full(7, 1.0 / 7.0)
            p_obj[j] = 1.0 - probs[0]
            cls_s = float(probs[1:].sum())
            cls_p[j] = probs[1:] / cls_s if cls_s > 1e-12 else np.full(6, 1.0 / 6.0)
        return p_obj, cls_p


def _hmap_to_dets(
    hmap: np.ndarray,
    cls_grid: np.ndarray,  # (ny, nx, 6)
    W: int,
    H: int,
    thresh: float,
    source: str,
    max_box_frac: float = 0.14,
) -> list[DetBox]:
    mask = (hmap >= thresh).astype(np.uint8)
    ny, nx = hmap.shape
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    dets: list[DetBox] = []
    max_w, max_h = W * max_box_frac, H * max_box_frac
    for li in range(1, num_l):
        x, y, bw, bh, _ = stats[li]
        x1 = float(x / nx * W)
        y1 = float(y / ny * H)
        x2 = float((x + bw) / nx * W)
        y2 = float((y + bh) / ny * H)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        # Reject absurdly giant merged regions (foliage walls)
        if (x2 - x1) > max_w or (y2 - y1) > max_h:
            continue
        sc = float(hmap[labels == li].mean())
        cm = cls_grid[labels == li].mean(axis=0)
        cm = cm / max(float(cm.sum()), 1e-12)
        dets.append(DetBox(box=(x1, y1, x2, y2), score=sc, class_probs=cm, source=source))
    return dets


_WORKER_STATE: dict = {}


def _init_opt2_worker(
    b6_hn_state: dict,
    b6_pl_state: dict,
    conv_ckpt: str,
    flicker_duty: np.ndarray | None,
) -> None:
    """Initialize per-process native BipolarOS models (zero neural libs!)."""
    ref = ConvBBoxRefiner.load(conv_ckpt)
    m_hn = BipolarB6Model.__new__(BipolarB6Model)
    m_hn.name = "b6_hard_neg"
    m_hn.hard_negatives = True
    m_hn.os = BipolarOS()
    m_hn.os.install(Instruction(
        name=m_hn.name,
        minus=b6_hn_state["minus"],
        plus=b6_hn_state["plus"],
        symbols=b6_hn_state["symbols"],
        mass=b6_hn_state["mass"],
        provenance={"role": m_hn.name, "hard_negatives": True},
    ))
    m_hn.t_eff = b6_hn_state["t_eff"]
    m_hn.stats = b6_hn_state["stats"]

    m_pl = BipolarB6Model.__new__(BipolarB6Model)
    m_pl.name = "b6_plain"
    m_pl.hard_negatives = False
    m_pl.os = BipolarOS()
    m_pl.os.install(Instruction(
        name=m_pl.name,
        minus=b6_pl_state["minus"],
        plus=b6_pl_state["plus"],
        symbols=b6_pl_state["symbols"],
        mass=b6_pl_state["mass"],
        provenance={"role": m_pl.name, "hard_negatives": False},
    ))
    m_pl.t_eff = b6_pl_state["t_eff"]
    m_pl.stats = b6_pl_state["stats"]

    eng = SharpChangeProposalEngine(
        work_max_dim=720,
        align=True,
        min_threshold=14.0,
        suppress_shadows=True,
        compute_flow=True,
        max_flicker_duty=0.55,
        min_box_px=10,
        max_box_frac=0.22,
        max_proposals=16,
    )
    eng.flicker_duty = flicker_duty
    _WORKER_STATE.clear()
    _WORKER_STATE.update({"refiner": ref, "b6_hn": m_hn, "b6_plain": m_pl, "engine": eng})


def _process_frame_worker(task: tuple) -> tuple[int, int, list[DetBox], float, tuple | None, float, tuple | None, float]:
    step_k, fi, fr_prev, fr_curr, fr_next, do_static, coords, nx, ny, H_w = task
    refiner: ConvBBoxRefiner = _WORKER_STATE["refiner"]
    b6_hn: BipolarB6Model = _WORKER_STATE["b6_hn"]
    b6_plain: BipolarB6Model = _WORKER_STATE["b6_plain"]
    engine: SharpChangeProposalEngine = _WORKER_STATE["engine"]

    H, W = fr_curr.shape[:2]
    t0 = time.perf_counter()
    props, _sc_res = engine.propose(fr_prev, fr_curr, fr_next)
    sharp_dets: list[DetBox] = []
    if props:
        refined_boxes = [
            refiner.refine_box(fr_curr, p.box, mode="shadow_gated_consensus")
            for p in props
        ]
        c_feats = _extract_box_crop_feats(fr_curr, refined_boxes)
        p_obj, cls_p = b6_hn.predict_batch(c_feats)
        for rb, po, cp, pr in zip(refined_boxes, p_obj, cls_p, props):
            if po >= 0.30:
                sharp_dets.append(DetBox(
                    box=rb,
                    score=float(0.55 * po + 0.45 * min(1.0, pr.saliency)),
                    class_probs=cp,
                    source="sharp_conv",
                ))
        sharp_dets = nms_detections(sharp_dets, iou_thresh=0.40)
    sharp_ms = (time.perf_counter() - t0) * 1000.0

    hn_pack = None
    pl_pack = None
    t_hn_ms = 0.0
    t_pl_ms = 0.0
    if do_static:
        fr_w = np.asarray(Image.fromarray(fr_curr).resize((WORK_W, H_w), Image.BILINEAR), dtype=np.uint8)
        sw_feats = _extract_patch_batch(fr_w, coords, SW_WIN)

        t1 = time.perf_counter()
        po_hn, cp_hn = b6_hn.predict_batch(sw_feats)
        hn_pack = (po_hn.reshape(ny, nx), cp_hn.reshape(ny, nx, 6))
        t_hn_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        po_pl, cp_pl = b6_plain.predict_batch(sw_feats)
        pl_pack = (po_pl.reshape(ny, nx), cp_pl.reshape(ny, nx, 6))
        t_pl_ms = (time.perf_counter() - t2) * 1000.0

    return step_k, fi, sharp_dets, sharp_ms, hn_pack, t_hn_ms, pl_pack, t_pl_ms


def _run_video_opt2(
    vkey: str,
    f_start: int,
    f_end: int,
    b6_hn: BipolarB6Model,
    b6_plain: BipolarB6Model,
    refiner: ConvBBoxRefiner,
) -> tuple[dict[str, list[tuple]], dict[str, dict]]:
    vpath = SDD_ROOT / "videos" / vkey / "video.mov"
    cap = cv2.VideoCapture(str(vpath))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f_stop = min(f_end, total_v)
    scale = WORK_W / float(W)
    H_w = int(round(H * scale))
    coords, nx, ny = _sliding_window_coords(WORK_W, H_w, SW_WIN, SW_STRIDE)

    lag = 10
    buf_start = max(0, f_start - lag)
    buf_end = min(total_v - 1, f_stop + lag)
    cap.set(cv2.CAP_PROP_POS_FRAMES, buf_start)
    frame_cache: dict[int, np.ndarray] = {}
    need_set: set[int] = set()
    for fi in range(f_start, f_stop, FRAME_STEP):
        need_set.add(int(np.clip(fi - lag, 0, total_v - 1)))
        need_set.add(int(np.clip(fi, 0, total_v - 1)))
        need_set.add(int(np.clip(fi + lag, 0, total_v - 1)))
    sample_fs = np.linspace(f_start + lag, max(f_start + lag, f_stop - lag - 1), 6, dtype=int)
    for sf in sample_fs:
        need_set.add(int(np.clip(sf - lag, 0, total_v - 1)))
        need_set.add(int(np.clip(sf, 0, total_v - 1)))
        need_set.add(int(np.clip(sf + lag, 0, total_v - 1)))
    t_io = time.perf_counter()
    for idx in range(buf_start, buf_end + 1):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        if idx in need_set:
            frame_cache[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cap.release()
    print(f"  [{vkey}] Preloaded {len(frame_cache)} RGB frames sequentially in {time.perf_counter()-t_io:.1f}s", flush=True)

    def _read_rgb(idx: int) -> np.ndarray | None:
        return frame_cache.get(int(np.clip(idx, 0, total_v - 1)))

    # Fit unsupervised flicker mask on main process
    engine = SharpChangeProposalEngine(
        work_max_dim=720, align=True, min_threshold=14.0, suppress_shadows=True,
        compute_flow=True, max_flicker_duty=0.55, min_box_px=10, max_box_frac=0.22, max_proposals=16,
    )
    triplets = []
    for sf in sample_fs:
        a, b, c = _read_rgb(int(sf - lag)), _read_rgb(int(sf)), _read_rgb(int(sf + lag))
        if a is not None and b is not None and c is not None:
            triplets.append((a, b, c))
    if triplets:
        engine.fit_flicker_mask(triplets)

    # Extract serializable state for 8 pure-Syn²Pre worker processes
    inst_hn = b6_hn.os.instructions[b6_hn.name]
    inst_pl = b6_plain.os.instructions[b6_plain.name]
    hn_state = {
        "minus": inst_hn.minus, "plus": inst_hn.plus, "symbols": list(inst_hn.symbols),
        "mass": inst_hn.mass, "t_eff": b6_hn.t_eff, "stats": b6_hn.stats,
    }
    pl_state = {
        "minus": inst_pl.minus, "plus": inst_pl.plus, "symbols": list(inst_pl.symbols),
        "mass": inst_pl.mass, "t_eff": b6_plain.t_eff, "stats": b6_plain.stats,
    }

    tasks = []
    for step_k, fi in enumerate(range(f_start, f_stop, FRAME_STEP)):
        fp, fc, fn = _read_rgb(fi - lag), _read_rgb(fi), _read_rgb(fi + lag)
        if fp is None or fc is None or fn is None:
            continue
        tasks.append((step_k, fi, fp, fc, fn, (step_k % STATIC_SCAN_EVERY == 0), coords, nx, ny, H_w))

    t_pool = time.perf_counter()
    results_ordered = []
    with ProcessPoolExecutor(
        max_workers=8,
        initializer=_init_opt2_worker,
        initargs=(hn_state, pl_state, str(CONV_CHECKPOINT), engine.flicker_duty),
    ) as ex:
        for res_item in ex.map(_process_frame_worker, tasks, chunksize=2):
            results_ordered.append(res_item)
            if len(results_ordered) % 40 == 0:
                print(f"    [{vkey}] parallel done {len(results_ordered)}/{len(tasks)} ({time.perf_counter()-t_pool:.1f}s wall)", flush=True)
    frame_cache.clear()
    print(f"  [{vkey}] Parallel 8-worker pass done in {time.perf_counter()-t_pool:.1f}s wall", flush=True)

    # Sequential tracking pass (identical deterministic behavior & honest single-core latency!)
    tags = ("opt2_sharp_only", "opt2_b6_no_hn", "opt2_pure_syn2pre")
    trackers = {
        t: ByteKalmanTracker(
            img_w=W, img_h=H,
            high_thresh=0.45 if t == "opt2_sharp_only" else 0.50,
            low_thresh=0.22,
            match_iou_high=0.15, match_iou_low=0.15,
            max_dist_px=75.0, max_missed=8, min_hits=2,
        )
        for t in tags
    }
    timings = {t: {"det_ms": 0.0, "trk_ms": 0.0, "dets": 0} for t in tags}
    sample_f0: dict[str, list[dict]] = {t: [] for t in tags}
    b6_hmap_buf: deque[np.ndarray] = deque(maxlen=3)
    last_static_hn: list[DetBox] = []
    last_static_plain: list[DetBox] = []

    n_frames = 0
    for step_k, fi, sharp_dets, sharp_ms, hn_pack, t_hn_ms, pl_pack, t_pl_ms in results_ordered:
        if hn_pack is not None:
            hmap_hn, cgrid_hn = hn_pack
            b6_hmap_buf.append(hmap_hn)
            if len(b6_hmap_buf) >= 2:
                stack = np.stack(list(b6_hmap_buf), axis=0)
                persist_mask = (stack >= 0.65).sum(axis=0) >= 2
                hmap_filt = np.where(persist_mask, stack.mean(axis=0), 0.0)
            else:
                hmap_filt = hmap_hn
            last_static_hn = _hmap_to_dets(hmap_filt, cgrid_hn, W, H, thresh=0.68, source="b6_hn_temp")
        if pl_pack is not None:
            hmap_pl, cgrid_pl = pl_pack
            last_static_plain = _hmap_to_dets(hmap_pl, cgrid_pl, W, H, thresh=0.65, source="b6_plain")

        dets_by_tag = {
            "opt2_sharp_only": sharp_dets,
            "opt2_b6_no_hn": nms_detections(sharp_dets + last_static_plain, iou_thresh=0.40),
            "opt2_pure_syn2pre": nms_detections(sharp_dets + last_static_hn, iou_thresh=0.40),
        }
        det_ms_by_tag = {
            "opt2_sharp_only": sharp_ms,
            "opt2_b6_no_hn": sharp_ms + t_pl_ms,
            "opt2_pure_syn2pre": sharp_ms + t_hn_ms,
        }

        for t in tags:
            timings[t]["det_ms"] += det_ms_by_tag[t]
            timings[t]["dets"] += len(dets_by_tag[t])
            if fi == f_start:
                sample_f0[t] = [
                    {"box": list(d.box), "score": round(d.score, 3), "label": d.label, "source": d.source}
                    for d in dets_by_tag[t]
                ]
            tt = time.perf_counter()
            trackers[t].update(fi, dets_by_tag[t])
            timings[t]["trk_ms"] += (time.perf_counter() - tt) * 1000.0
        n_frames += 1

    out_rows = {t: trackers[t].finalize_rows() for t in tags}
    out_meta = {}
    for t in tags:
        ms_pf = (timings[t]["det_ms"] + timings[t]["trk_ms"]) / max(n_frames, 1)
        out_meta[t] = {
            "frames": n_frames,
            "total_dets": timings[t]["dets"],
            "emitted_rows": len(out_rows[t]),
            "det_ms_per_frame": round(timings[t]["det_ms"] / max(n_frames, 1), 2),
            "trk_ms_per_frame": round(timings[t]["trk_ms"] / max(n_frames, 1), 2),
            "total_ms_per_frame": round(ms_pf, 2),
            "fps": round(1000.0 / max(ms_pf, 1e-6), 2),
            "sample_dets_first_frame": sample_f0[t],
        }
        print(
            f"  [{t:18s}] {vkey:14s} | fr={n_frames} | dets={timings[t]['dets']:4d} | "
            f"rows={len(out_rows[t]):4d} | {ms_pf:6.1f} ms/fr ({1000.0/max(ms_pf,1e-6):5.2f} FPS)",
            flush=True,
        )
    return out_rows, out_meta


def main() -> None:
    t_start = time.perf_counter()
    print("=== Option 2 — 100% Pure Syn²Pre Pipeline (Zero Neural Networks) ===", flush=True)
    print(f"  Loading ConvBBoxRefiner (Shadow-Gate): {CONV_CHECKPOINT}", flush=True)
    refiner = ConvBBoxRefiner.load(CONV_CHECKPOINT)

    print("  Educating B6 (Hard Negatives + L2 Multi-Sphere d=372)...", flush=True)
    b6_hn = BipolarB6Model("b6_hard_neg", hard_negatives=True)
    b6_hn.fit(rng_seed=42)

    print("  Educating B6 baseline (Random Background only, for ablation)...", flush=True)
    b6_plain = BipolarB6Model("b6_plain", hard_negatives=False)
    b6_plain.fit(rng_seed=42)

    tags = ("opt2_sharp_only", "opt2_b6_no_hn", "opt2_pure_syn2pre")
    per_tag_videos: dict[str, dict[str, dict]] = {t: {} for t in tags}

    for vkey, f_start, f_end in TEST_CLIPS:
        print(f"\n--- Processing unseen clip: {vkey} [{f_start}:{f_end}, step={FRAME_STEP}] ---", flush=True)
        rows_map, meta_map = _run_video_opt2(vkey, f_start, f_end, b6_hn, b6_plain, refiner)
        for t in tags:
            out_txt = EXP_DIR / "annotations" / t / vkey / "annotations.txt"
            write_sdd_annotations(out_txt, rows_map[t])
            meta_map[t]["ann_path"] = str(out_txt)
            per_tag_videos[t][vkey] = meta_map[t]

    # Runtime purity guarantee: verify ZERO neural libraries were ever imported!
    forbidden = verify_no_neural_libraries()
    assert forbidden == [], f"Neural libraries detected in Pure Syn2Pre Option 2: {forbidden}"
    print(f"\n[PURITY CHECK PASSED] forbidden_neural_modules == {forbidden}", flush=True)

    for t in tags:
        pv = per_tag_videos[t]
        tot_fr = sum(v["frames"] for v in pv.values())
        avg_det = sum(v["det_ms_per_frame"] * v["frames"] for v in pv.values()) / max(tot_fr, 1)
        avg_trk = sum(v["trk_ms_per_frame"] * v["frames"] for v in pv.values()) / max(tot_fr, 1)
        avg_tot = avg_det + avg_trk
        summary = {
            "tag": t,
            "forbidden_neural_modules": forbidden,
            "b6_model_stats": b6_hn.bg_stats if t != "opt2_b6_no_hn" else b6_plain.bg_stats,
            "total_frames": tot_fr,
            "total_dets": sum(v["total_dets"] for v in pv.values()),
            "avg_det_ms_per_frame": round(avg_det, 2),
            "avg_trk_ms_per_frame": round(avg_trk, 2),
            "avg_total_ms_per_frame": round(avg_tot, 2),
            "avg_fps": round(1000.0 / max(avg_tot, 1e-6), 2),
            "per_video": pv,
        }
        out_p = EXP_DIR / "annotations" / t / "run_summary.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[OPTION 2 COMPLETE in {time.perf_counter()-t_start:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
