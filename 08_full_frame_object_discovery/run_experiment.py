"""Esperimento 08 — Scoperta di Oggetti dal Frame Intero in Syn²Pre Puro
(ZERO bounding box in partenza, ZERO SharpChangeProposalEngine, ZERO reti neurali).

Confronta due paradigmi genuinamente proposal-free in 100% nativo ``BipolarOS``:

  APPROCCIO A — Frame Intero -> Mappa di Occupazione Densa (``plus = 16x16 = 256`` celle):
    Syn²Pre riceve l'INTERO frame (ridimensionato a ``64x64x3`` RGB = 12.288 pixel) +
    filtri spettrali globali (Fourier-Mellin 93 + Wavelet Scattering 81) e predice
    direttamente una griglia 16x16 di probabilità di presenza oggetto in una sola chiamata.
    Valutato sia *same-scene* (frame temporali futuri della stessa camera) sia *cross-scene*
    (3 scene MAI viste: ``little/video0``, ``nexus/video5``, ``quad/video2``).

  APPROCCIO B — Scansione Densa Regular-Grid Sliding-Window (singolo frame statico):
    Il frame intero viene coperto al 100% da una griglia regolare di finestre RGB
    (scala di lavoro larghezza 640 px, finestra 32x32, passo 24 -> ~450-550 celle/frame),
    SENZA alcun rilevatore di movimento esterno. Ogni finestra viene codificata come
    RGB + filtri spettrali (FM, Wavelet, Fisher) e valutata da ``BipolarOS`` per produrre
    una heatmap densa di presenza oggetto e i bounding box finali (componenti connesse).

Genera:
  - ``results/experiment_results.json``
  - ``figures/fig01_approach_comparison.png``
  - ``figures/fig02_visual_discovery_maps.png``
  - ``figures/fig03_parameter_budget.png``
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve()
EXP_DIR = _HERE.parent
PROJECT_ROOT = EXP_DIR.parent
ANNOTATOR_DIR = PROJECT_ROOT / "02_video_annotator"
DIAG_DIR = PROJECT_ROOT / "03_vision_limits_diagnostics"
WORKSPACE_ROOT = next(
    (p for p in _HERE.parents if (p / "synpre" / "core.py").is_file()),
    PROJECT_ROOT.parents[1],
)

for p in (WORKSPACE_ROOT, ANNOTATOR_DIR, DIAG_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synpre.core import Instruction  # noqa: E402
from synpre.os import BipolarOS  # noqa: E402
from src.evaluation import evaluate_annotations  # noqa: E402
from src.sdd_format import (  # noqa: E402
    ALL_DETECTOR_CLASSES,
    CLASS_NAMES,
    DETECTOR_CLASS_TO_IDX,
    AnnotationRow,
    bbox_iou,
    discover_sdd_videos,
    group_by_frame,
    read_annotations,
)
from src.spectral_syn2pre import (  # noqa: E402
    compute_fourier_mellin_descriptor,
    compute_wavelet_scattering_descriptor,
)
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.video_io import VideoReader  # noqa: E402
from diagnostics.data_loader import auroc_binary  # noqa: E402
from diagnostics.exp07_spectral_spaces import _l2_normalize_rows  # noqa: E402


SDD_ROOT = PROJECT_ROOT.parents[0] / "SDD"
TRAIN_KEYS: tuple[str, ...] = (
    "bookstore/video0",
    "coupa/video2",
    "deathCircle/video0",
    "gates/video8",
)
TEST_VIDEOS: tuple[tuple[str, int], ...] = (
    ("little/video0", 0),
    ("nexus/video5", 500),
    ("quad/video2", 0),
)
GRID_G = 16  # 16x16 = 256 cells for Approach A
WORK_W = 640
SW_WIN = 32
SW_STRIDE = 24


# ---------------------------------------------------------------------------
# Shared linear algebra / multi-sphere helpers
# ---------------------------------------------------------------------------

def fit_zscore(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-4, sd, 1.0)
    return mu, sd


def apply_zscore(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (X - mu) / sd


def fit_fisher(X_tr: np.ndarray, y_tr: np.ndarray, reg: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = fit_zscore(X_tr)
    Z_tr = apply_zscore(X_tr, mu, sd)
    classes = sorted(set(y_tr.tolist()))
    D = Z_tr.shape[1]
    mean_all = Z_tr.mean(axis=0)
    S_B = np.zeros((D, D), dtype=np.float64)
    S_W = np.zeros((D, D), dtype=np.float64)
    for c in classes:
        Zc = Z_tr[y_tr == c]
        if len(Zc) == 0:
            continue
        mc = Zc.mean(axis=0)
        dm = (mc - mean_all)[:, None]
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


def apply_fisher_sphere(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, W: np.ndarray) -> np.ndarray:
    return _l2_normalize_rows(apply_zscore(X, mu, sd) @ W)


def weighted_spheres(blocks: list[np.ndarray], weights: list[float]) -> np.ndarray:
    ws = np.asarray(weights, dtype=np.float64)
    ws = ws / max(float(ws.sum()), 1e-12)
    return np.hstack([np.sqrt(w) * b for b, w in zip(blocks, ws) if w > 0.0])


def calibrate_temp(W: np.ndarray, scale: float = 0.35, k_nn: int = 5) -> float:
    nrm2 = np.sum(W * W, axis=1, keepdims=True)
    d2 = np.maximum(0.0, nrm2 + nrm2.T - 2.0 * (W @ W.T))
    np.fill_diagonal(d2, np.inf)
    s = np.sort(d2, axis=1)
    k = min(k_nn - 1, s.shape[1] - 1)
    gap = float(np.median(np.maximum(s[:, k] - s[:, 0], 1e-6)))
    return max(1e-4, gap * scale)


def resize_rgb_f64(img_u8: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.asarray(Image.fromarray(img_u8).resize((w, h), Image.BILINEAR), dtype=np.float64) * (1.0 / 255.0)


def build_occupancy_grid(gt_rows: list[AnnotationRow], W: int, H: int, G: int = GRID_G) -> np.ndarray:
    grid = np.zeros((G, G), dtype=np.float64)
    for r in gt_rows:
        if r.lost != 0:
            continue
        x1 = int(np.clip(np.floor(r.xmin / W * G), 0, G - 1))
        y1 = int(np.clip(np.floor(r.ymin / H * G), 0, G - 1))
        x2 = int(np.clip(np.floor(r.xmax / W * G), 0, G - 1))
        y2 = int(np.clip(np.floor(r.ymax / H * G), 0, G - 1))
        grid[y1 : y2 + 1, x1 : x2 + 1] = 1.0
    return grid


def grid_to_boxes(grid: np.ndarray, W: int, H: int, thresh: float) -> list[tuple[int, int, int, int, float]]:
    """Connected components of grid cells >= thresh -> bounding boxes in original image coordinates."""
    mask = (grid >= thresh).astype(np.uint8)
    G_h, G_w = grid.shape
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for li in range(1, num_l):
        x, y, bw, bh, area = stats[li]
        score = float(grid[labels == li].max())
        x1 = int(round(x / G_w * W))
        y1 = int(round(y / G_h * H))
        x2 = int(round((x + bw) / G_w * W))
        y2 = int(round((y + bh) / G_h * H))
        if x2 - x1 >= 6 and y2 - y1 >= 6:
            boxes.append((x1, y1, x2, y2, score))
    return boxes


# ---------------------------------------------------------------------------
# Approach A: Full Frame -> Dense 16x16 Occupancy Grid (ONE BipolarOS call/frame)
# ---------------------------------------------------------------------------

def run_approach_a(entries_map: dict) -> tuple[dict, dict]:
    print("=== [1/2] APPROCCIO A: Frame Intero -> Griglia Densa 16x16 (ZERO box, ZERO finestre) ===", flush=True)
    tr_rgb, tr_fm, tr_ws, tr_grid, tr_meta = [], [], [], [], []
    same_rgb, same_fm, same_ws, same_grid, same_meta = [], [], [], [], []

    # 18 frames per train video: first 14 educate BipolarOS, last 4 test SAME-SCENE temporal generalization
    for vkey in TRAIN_KEYS:
        entry = entries_map[vkey]
        gt_by_f = group_by_frame(read_annotations(entry.annotations_path, keep_lost=False), include_lost=False)
        with VideoReader(entry.video_path) as vr:
            total_v = vr.meta.frame_count
            W, H = vr.meta.width, vr.meta.height
            avail = sorted(f for f in gt_by_f.keys() if 0 <= f < total_v)
            pick_idx = np.linspace(0, len(avail) - 1, min(18, len(avail)), dtype=int)
            picked = [avail[i] for i in sorted(set(pick_idx.tolist()))]
            split = max(1, int(len(picked) * 0.78))
            for idx_k, fi in enumerate(picked):
                fr = vr.read_frame(fi)
                if fr is None:
                    continue
                rgb64 = resize_rgb_f64(fr, 64, 64).ravel()
                p32 = resize_rgb_f64(fr, 32, 32)
                fm = compute_fourier_mellin_descriptor(p32)
                ws = compute_wavelet_scattering_descriptor(p32)
                gr = build_occupancy_grid(gt_by_f[fi], W, H, GRID_G)
                meta = {"video_key": vkey, "frame_idx": int(fi), "W": int(W), "H": int(H), "gt_rows": gt_by_f[fi]}
                if idx_k < split:
                    tr_rgb.append(rgb64); tr_fm.append(fm); tr_ws.append(ws); tr_grid.append(gr.ravel()); tr_meta.append(meta)
                else:
                    same_rgb.append(rgb64); same_fm.append(fm); same_ws.append(ws); same_grid.append(gr.ravel()); same_meta.append(meta)

    # Unseen CROSS-SCENE test frames (10 per video, stride=10)
    te_rgb, te_fm, te_ws, te_grid, te_meta, te_frames_preview = [], [], [], [], [], {}
    for vkey, sf in TEST_VIDEOS:
        entry = entries_map[vkey]
        gt_by_f = group_by_frame(read_annotations(entry.annotations_path, keep_lost=False), include_lost=False)
        with VideoReader(entry.video_path) as vr:
            total_v = vr.meta.frame_count
            W, H = vr.meta.width, vr.meta.height
            for step in range(10):
                fi = sf + step * 10
                if fi >= total_v:
                    break
                fr = vr.read_frame(fi)
                if fr is None:
                    continue
                gts = gt_by_f.get(fi, [])
                te_rgb.append(resize_rgb_f64(fr, 64, 64).ravel())
                p32 = resize_rgb_f64(fr, 32, 32)
                te_fm.append(compute_fourier_mellin_descriptor(p32))
                te_ws.append(compute_wavelet_scattering_descriptor(p32))
                te_grid.append(build_occupancy_grid(gts, W, H, GRID_G).ravel())
                te_meta.append({"video_key": vkey, "frame_idx": int(fi), "W": int(W), "H": int(H), "gt_rows": gts})
                if step == 0 and vkey not in te_frames_preview:
                    te_frames_preview[vkey] = {"frame": fr, "W": int(W), "H": int(H), "fi": int(fi), "gt_rows": gts}

    tr_rgb, tr_fm, tr_ws, tr_grid = np.asarray(tr_rgb), np.asarray(tr_fm), np.asarray(tr_ws), np.asarray(tr_grid)
    same_rgb, same_fm, same_ws, same_grid = np.asarray(same_rgb), np.asarray(same_fm), np.asarray(same_ws), np.asarray(same_grid)
    te_rgb, te_fm, te_ws, te_grid = np.asarray(te_rgb), np.asarray(te_fm), np.asarray(te_ws), np.asarray(te_grid)

    mu_r, sd_r = fit_zscore(tr_rgb)
    mu_fm, sd_fm = fit_zscore(tr_fm)
    mu_ws, sd_ws = fit_zscore(tr_ws)

    def _u(X, mu, sd): return _l2_normalize_rows(apply_zscore(X, mu, sd))
    tr_r_s, same_r_s, te_r_s = apply_zscore(tr_rgb, mu_r, sd_r), apply_zscore(same_rgb, mu_r, sd_r), apply_zscore(te_rgb, mu_r, sd_r)
    tr_fm_s, same_fm_s, te_fm_s = apply_zscore(tr_fm, mu_fm, sd_fm), apply_zscore(same_fm, mu_fm, sd_fm), apply_zscore(te_fm, mu_fm, sd_fm)
    tr_ws_s, same_ws_s, te_ws_s = apply_zscore(tr_ws, mu_ws, sd_ws), apply_zscore(same_ws, mu_ws, sd_ws), apply_zscore(te_ws, mu_ws, sd_ws)

    tr_r_u, same_r_u, te_r_u = _l2_normalize_rows(tr_r_s), _l2_normalize_rows(same_r_s), _l2_normalize_rows(te_r_s)
    tr_fm_u, same_fm_u, te_fm_u = _l2_normalize_rows(tr_fm_s), _l2_normalize_rows(same_fm_s), _l2_normalize_rows(te_fm_s)
    tr_ws_u, same_ws_u, te_ws_u = _l2_normalize_rows(tr_ws_s), _l2_normalize_rows(same_ws_s), _l2_normalize_rows(te_ws_s)

    n_wit = len(tr_grid)
    M_mass = np.full(n_wit, 1.0 / max(n_wit, 1), dtype=np.float64)

    models_a = [
        ("a_full_rgb64", "A1. Intero Frame RGB 64x64x3 (Sfera)", tr_r_u, same_r_u, te_r_u, False),
        ("a_full_spectral", "A2. Intero Frame FM+Wavelet (Doppia Sfera)", weighted_spheres([tr_fm_u, tr_ws_u], [0.5, 0.5]), weighted_spheres([same_fm_u, same_ws_u], [0.5, 0.5]), weighted_spheres([te_fm_u, te_ws_u], [0.5, 0.5]), False),
        ("a_full_rgb64_spec_raw", "A3. Intero Frame RGB64+FM+WS (Concat Grezza)", np.hstack([tr_r_s, tr_fm_s, tr_ws_s]), np.hstack([same_r_s, same_fm_s, same_ws_s]), np.hstack([te_r_s, te_fm_s, te_ws_s]), True),
        ("a_full_rgb64_spec_sphere", "A4. Intero Frame RGB64+FM+WS (Tri-Sfera)", weighted_spheres([tr_r_u, tr_fm_u, tr_ws_u], [0.5, 0.25, 0.25]), weighted_spheres([same_r_u, same_fm_u, same_ws_u], [0.5, 0.25, 0.25]), weighted_spheres([te_r_u, te_fm_u, te_ws_u], [0.5, 0.25, 0.25]), False),
    ]

    results_a = []
    preview_maps_a = {}
    for mid, mlabel, M_tr, M_same, M_te, is_raw in models_a:
        os_inst = BipolarOS()
        os_inst.install(Instruction(
            name=mid, minus=M_tr, plus=tr_grid,
            symbols=[f"f_{i}" for i in range(n_wit)], mass=M_mass, provenance={"role": mid},
        ))
        t_eff = calibrate_temp(M_tr, scale=0.35 if not is_raw else 0.15)
        out_m = {
            "id": mid,
            "label": mlabel,
            "d_minus": int(M_tr.shape[1]),
            "d_plus": int(tr_grid.shape[1]),
            "n_witnesses": int(n_wit),
            "bipolar_table_params": int(n_wit * (M_tr.shape[1] + tr_grid.shape[1] + 1)),
            "t_eff": round(float(t_eff), 5),
        }

        for split_name, M_eval, Y_eval, meta_eval in [
            ("same_scene", M_same, same_grid, same_meta),
            ("cross_scene", M_te, te_grid, te_meta),
        ]:
            t0 = time.perf_counter()
            preds = np.zeros_like(Y_eval)
            for i in range(len(M_eval)):
                res = os_inst.execute(mid, minus=M_eval[i].tolist(), temperature=float(t_eff), mode="exact")
                preds[i] = np.clip(np.asarray(res["plus"], dtype=np.float64), 0.0, 1.0)
            ms_pf = (time.perf_counter() - t0) * 1000.0 / max(len(M_eval), 1)
            y_flat = (Y_eval.ravel() > 0.5).astype(int)
            p_flat = preds.ravel()
            cell_auroc = auroc_binary(y_flat, p_flat)
            # Pick best reasonable cell threshold from fixed 0.30
            pred_bin = (p_flat >= 0.30).astype(int)
            tp = int(np.sum((pred_bin == 1) & (y_flat == 1)))
            fp = int(np.sum((pred_bin == 1) & (y_flat == 0)))
            fn = int(np.sum((pred_bin == 0) & (y_flat == 1)))
            cp = tp / max(tp + fp, 1)
            cr = tp / max(tp + fn, 1)
            cf1 = 2 * cp * cr / max(cp + cr, 1e-12)

            # Box-level evaluation (connected components at thresh=0.30)
            gt_all, pr_all = [], []
            for i, mt in enumerate(meta_eval):
                fi = mt["frame_idx"]
                for r in mt["gt_rows"]:
                    if r.lost == 0:
                        gt_all.append(AnnotationRow(r.track_id, r.xmin, r.ymin, r.xmax, r.ymax, fi, 0, r.occluded, 0, r.label))
                bxs = grid_to_boxes(preds[i].reshape(GRID_G, GRID_G), mt["W"], mt["H"], thresh=0.30)
                for bi, (x1, y1, x2, y2, sc) in enumerate(bxs):
                    pr_all.append(AnnotationRow(bi, x1, y1, x2, y2, fi, 0, 0, 0, "Pedestrian"))
            # Evaluate per video then aggregate TP/FP/FN
            tp_b = fp_b = fn_b = 0
            for v_unique in sorted(set(m["video_key"] for m in meta_eval)):
                f_set = set(m["frame_idx"] for m in meta_eval if m["video_key"] == v_unique)
                gt_v = [r for r in gt_all if r.frame in f_set and any(m["video_key"] == v_unique and m["frame_idx"] == r.frame for m in meta_eval)]
                pr_v = [r for r in pr_all if r.frame in f_set and any(m["video_key"] == v_unique and m["frame_idx"] == r.frame for m in meta_eval)]
                # Simple per-frame greedy IoU>=0.30 match
                by_fg = group_by_frame(gt_v, include_lost=False)
                by_fp = group_by_frame(pr_v, include_lost=False)
                for fi_u in f_set:
                    gs = by_fg.get(fi_u, [])
                    ps = by_fp.get(fi_u, [])
                    used_g = set()
                    matched = 0
                    for p_r in ps:
                        best_i, best_gi = 0.0, -1
                        for gi, g_r in enumerate(gs):
                            if gi in used_g:
                                continue
                            iv = bbox_iou(p_r.box, g_r.box)
                            if iv > best_i:
                                best_i, best_gi = iv, gi
                        if best_i >= 0.30:
                            used_g.add(best_gi); matched += 1
                    tp_b += matched
                    fp_b += len(ps) - matched
                    fn_b += len(gs) - matched
            bp = tp_b / max(tp_b + fp_b, 1)
            br = tp_b / max(tp_b + fn_b, 1)
            bf1 = 2 * bp * br / max(bp + br, 1e-12)

            out_m[split_name] = {
                "n_frames": int(len(M_eval)),
                "cell_auroc": round(cell_auroc, 4),
                "cell_f1": round(cf1, 4),
                "cell_prec": round(cp, 4),
                "cell_rec": round(cr, 4),
                "box_prec": round(bp, 4),
                "box_rec": round(br, 4),
                "box_f1": round(bf1, 4),
                "ms_per_frame": round(ms_pf, 2),
            }
            if split_name == "cross_scene" and mid == "a_full_rgb64_spec_sphere":
                for i, mt in enumerate(meta_eval):
                    if mt["video_key"] in te_frames_preview and mt["frame_idx"] == te_frames_preview[mt["video_key"]]["fi"]:
                        preview_maps_a[mt["video_key"]] = preds[i].reshape(GRID_G, GRID_G)

        print(
            f"  {mlabel:44s} | d={out_m['d_minus']:5d} | SAME AUROC={out_m['same_scene']['cell_auroc']*100:5.1f}% "
            f"F1={out_m['same_scene']['box_f1']*100:4.1f}% | CROSS AUROC={out_m['cross_scene']['cell_auroc']*100:5.1f}% "
            f"F1={out_m['cross_scene']['box_f1']*100:4.1f}% | {out_m['cross_scene']['ms_per_frame']:5.1f} ms/fr",
            flush=True,
        )
        results_a.append(out_m)

    return {
        "n_train_frames": int(n_wit),
        "n_same_scene_test_frames": int(len(same_meta)),
        "n_cross_scene_test_frames": int(len(te_meta)),
        "grid_size": f"{GRID_G}x{GRID_G}",
        "models": results_a,
    }, {"previews": te_frames_preview, "maps_a": preview_maps_a}


# ---------------------------------------------------------------------------
# Approach B: Dense Regular-Grid Sliding-Window (ZERO proposals, ZERO motion!)
# ---------------------------------------------------------------------------

def _extract_patch_features_batch(frame_work_u8: np.ndarray, coords: list[tuple[int, int]], win: int) -> dict[str, np.ndarray]:
    n = len(coords)
    r8 = np.empty((n, 192), dtype=np.float64)
    r16 = np.empty((n, 768), dtype=np.float64)
    fm = np.empty((n, 93), dtype=np.float64)
    ws = np.empty((n, 81), dtype=np.float64)
    for i, (x1, y1) in enumerate(coords):
        sub = frame_work_u8[y1 : y1 + win, x1 : x1 + win]
        im = Image.fromarray(sub)
        r8[i] = (np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.float64) * (1.0 / 255.0)).ravel()
        r16[i] = (np.asarray(im.resize((16, 16), Image.BILINEAR), dtype=np.float64) * (1.0 / 255.0)).ravel()
        p32 = np.asarray(im.resize((32, 32), Image.BILINEAR), dtype=np.float64) * (1.0 / 255.0)
        fm[i] = compute_fourier_mellin_descriptor(p32)
        ws[i] = compute_wavelet_scattering_descriptor(p32)
    return {"rgb8": r8, "rgb16": r16, "fm": fm, "ws": ws}


def _sliding_window_coords(W_w: int, H_w: int, win: int = SW_WIN, stride: int = SW_STRIDE) -> tuple[list[tuple[int, int]], int, int]:
    xs = list(range(0, max(1, W_w - win + 1), stride))
    ys = list(range(0, max(1, H_w - win + 1), stride))
    if xs[-1] != W_w - win:
        xs.append(max(0, W_w - win))
    if ys[-1] != H_w - win:
        ys.append(max(0, H_w - win))
    coords = [(x, y) for y in ys for x in xs]
    return coords, len(xs), len(ys)


def run_approach_b(entries_map: dict, previews_a: dict) -> dict:
    print("\n=== [2/2] APPROCCIO B: Scansione Densa Sliding-Window (singolo frame, ZERO SharpChange) ===", flush=True)
    rng = np.random.default_rng(42)

    # 1) Build training witnesses strictly from single-frame GT patches + random background patches in TRAIN scenes
    tr_r8, tr_r16, tr_fm, tr_ws, tr_y = [], [], [], [], []
    for vkey in TRAIN_KEYS:
        entry = entries_map[vkey]
        gt_by_f = group_by_frame(read_annotations(entry.annotations_path, keep_lost=False), include_lost=False)
        with VideoReader(entry.video_path) as vr:
            total_v = vr.meta.frame_count
            W, H = vr.meta.width, vr.meta.height
            scale = WORK_W / float(W)
            H_w = int(round(H * scale))
            avail = sorted(f for f in gt_by_f.keys() if 0 <= f < total_v)
            pick_idx = np.linspace(0, len(avail) - 1, min(14, len(avail)), dtype=int)
            picked = [avail[i] for i in sorted(set(pick_idx.tolist()))]
            for fi in picked:
                fr = vr.read_frame(fi)
                if fr is None:
                    continue
                fr_w = np.asarray(Image.fromarray(fr).resize((WORK_W, H_w), Image.BILINEAR), dtype=np.uint8)
                gts = [r for r in gt_by_f[fi] if r.lost == 0 and r.occluded == 0 and r.label in DETECTOR_CLASS_TO_IDX]
                gt_b_w = [(r.xmin * scale, r.ymin * scale, r.xmax * scale, r.ymax * scale) for r in gts]

                # Positive windows centered on GT (at fixed native-scale window SW_WIN)
                gt_pick = list(range(len(gts)))
                if len(gt_pick) > 10:
                    gt_pick = rng.choice(gt_pick, 10, replace=False).tolist()
                pos_coords = []
                pos_cls = []
                for gi in gt_pick:
                    cx = 0.5 * (gt_b_w[gi][0] + gt_b_w[gi][2])
                    cy = 0.5 * (gt_b_w[gi][1] + gt_b_w[gi][3])
                    x1 = int(np.clip(round(cx - SW_WIN / 2), 0, WORK_W - SW_WIN))
                    y1 = int(np.clip(round(cy - SW_WIN / 2), 0, H_w - SW_WIN))
                    pos_coords.append((x1, y1))
                    pos_cls.append(DETECTOR_CLASS_TO_IDX[gts[gi].label])

                # Random pure-background windows (no overlap with any GT box)
                neg_coords = []
                for _ in range(40):
                    if len(neg_coords) >= 8:
                        break
                    x1 = int(rng.integers(0, max(1, WORK_W - SW_WIN)))
                    y1 = int(rng.integers(0, max(1, H_w - SW_WIN)))
                    wb = (x1, y1, x1 + SW_WIN, y1 + SW_WIN)
                    if not gt_b_w or max(bbox_iou(wb, gb) for gb in gt_b_w) < 0.01:
                        neg_coords.append((x1, y1))

                all_c = pos_coords + neg_coords
                if not all_c:
                    continue
                feats = _extract_patch_features_batch(fr_w, all_c, SW_WIN)
                tr_r8.append(feats["rgb8"])
                tr_r16.append(feats["rgb16"])
                tr_fm.append(feats["fm"])
                tr_ws.append(feats["ws"])
                tr_y.extend(pos_cls + [0] * len(neg_coords))

    tr_r8 = np.vstack(tr_r8)
    tr_r16 = np.vstack(tr_r16)
    tr_fm = np.vstack(tr_fm)
    tr_ws = np.vstack(tr_ws)
    tr_y = np.asarray(tr_y, dtype=int)

    # Balanced stratified witness selection (max ~280 witnesses for fast dense scanning)
    present = sorted(set(tr_y.tolist()))
    sel_l = []
    for c in present:
        ci = np.flatnonzero(tr_y == c)
        cap = 80 if c == 0 else 45
        pick = rng.choice(ci, cap, replace=False) if len(ci) > cap else ci
        sel_l.append(pick)
    sel = np.concatenate(sel_l)
    y_wit = tr_y[sel]
    n_wit = len(sel)
    M_mass = np.full(n_wit, 1.0 / max(n_wit, 1), dtype=np.float64)
    vals, cnts = np.unique(y_wit, return_counts=True)
    print(f"  Testimoni BipolarOS Sliding-Window: {n_wit} (da {len(tr_y)} finestre) | classi={dict(zip(vals.tolist(), cnts.tolist()))}", flush=True)

    mu_r8, sd_r8 = fit_zscore(tr_r8)
    mu_r16, sd_r16 = fit_zscore(tr_r16)
    mu_fm, sd_fm = fit_zscore(tr_fm)
    mu_ws, sd_ws = fit_zscore(tr_ws)
    spec_tr = np.hstack([tr_fm, tr_ws])
    mu_sp, sd_sp, W_fis = fit_fisher(spec_tr, tr_y, reg=0.25)

    r8_s = apply_zscore(tr_r8, mu_r8, sd_r8)
    r16_s = apply_zscore(tr_r16, mu_r16, sd_r16)
    fm_s = apply_zscore(tr_fm, mu_fm, sd_fm)
    ws_s = apply_zscore(tr_ws, mu_ws, sd_ws)

    r8_u = _l2_normalize_rows(r8_s)
    r16_u = _l2_normalize_rows(r16_s)
    fm_u = _l2_normalize_rows(fm_s)
    ws_u = _l2_normalize_rows(ws_s)
    fis_u = apply_fisher_sphere(spec_tr, mu_sp, sd_sp, W_fis)

    # Optimal spectral-RGB balance from Exp 07: w_RGB=35%, FM=16.25%, WS=16.25%, Fisher=32.5%
    w_opt = [0.35, 0.1625, 0.1625, 0.325]

    model_defs = [
        ("b_sw_rgb8", "B1. Sliding-Window RGB 8x8x3 (Sfera)", r8_u, lambda d: _l2_normalize_rows(apply_zscore(d["rgb8"], mu_r8, sd_r8)), False),
        ("b_sw_rgb16", "B2. Sliding-Window RGB 16x16x3 (Sfera)", r16_u, lambda d: _l2_normalize_rows(apply_zscore(d["rgb16"], mu_r16, sd_r16)), False),
        ("b_sw_fm_ws", "B3. Sliding-Window FM+Wavelet (Doppia Sfera)", weighted_spheres([fm_u, ws_u], [0.5, 0.5]), lambda d: weighted_spheres([_l2_normalize_rows(apply_zscore(d["fm"], mu_fm, sd_fm)), _l2_normalize_rows(apply_zscore(d["ws"], mu_ws, sd_ws))], [0.5, 0.5]), False),
        ("b_sw_fisher", "B4. Sliding-Window Fisher(FM+WS) (Sfera)", fis_u, lambda d: apply_fisher_sphere(np.hstack([d["fm"], d["ws"]]), mu_sp, sd_sp, W_fis), False),
        ("b_sw_rgb8_spec_raw", "B5. Sliding-Window RGB8+FM+WS+Fis (Raw)", np.hstack([r8_s, fm_s, ws_s, fis_u]), lambda d: np.hstack([apply_zscore(d["rgb8"], mu_r8, sd_r8), apply_zscore(d["fm"], mu_fm, sd_fm), apply_zscore(d["ws"], mu_ws, sd_ws), apply_fisher_sphere(np.hstack([d["fm"], d["ws"]]), mu_sp, sd_sp, W_fis)]), True),
        ("b_sw_rgb8_spec_opt", "B6. Sliding-Window RGB8+FM+WS+Fis (35/65)", weighted_spheres([r8_u, fm_u, ws_u, fis_u], w_opt), lambda d: weighted_spheres([_l2_normalize_rows(apply_zscore(d["rgb8"], mu_r8, sd_r8)), _l2_normalize_rows(apply_zscore(d["fm"], mu_fm, sd_fm)), _l2_normalize_rows(apply_zscore(d["ws"], mu_ws, sd_ws)), apply_fisher_sphere(np.hstack([d["fm"], d["ws"]]), mu_sp, sd_sp, W_fis)], w_opt), False),
        ("b_sw_rgb16_spec_opt", "B7. Sliding-Window RGB16+FM+WS+Fis (35/65)", weighted_spheres([r16_u, fm_u, ws_u, fis_u], w_opt), lambda d: weighted_spheres([_l2_normalize_rows(apply_zscore(d["rgb16"], mu_r16, sd_r16)), _l2_normalize_rows(apply_zscore(d["fm"], mu_fm, sd_fm)), _l2_normalize_rows(apply_zscore(d["ws"], mu_ws, sd_ws)), apply_fisher_sphere(np.hstack([d["fm"], d["ws"]]), mu_sp, sd_sp, W_fis)], w_opt), False),
    ]

    # Pre-install all 7 native BipolarOS tables
    installed = []
    for mid, mlabel, M_all, ffn, is_raw in model_defs:
        M_wit = M_all[sel]
        M_plus = np.zeros((n_wit, 7), dtype=np.float64)
        M_plus[np.arange(n_wit), y_wit] = 1.0
        os_inst = BipolarOS()
        os_inst.install(Instruction(
            name=mid, minus=M_wit, plus=M_plus,
            symbols=[f"w_{i}" for i in range(n_wit)], mass=M_mass, provenance={"role": mid},
        ))
        t_eff = (1.0 * M_wit.shape[1] / 40.0) if is_raw else calibrate_temp(M_wit, scale=0.35, k_nn=8)
        installed.append((mid, mlabel, os_inst, float(t_eff), int(M_wit.shape[1]), ffn))

    # Extract dense sliding-window features ONCE per test frame (3 unseen videos x 5 frames = 15 full frames -> ~7,500 windows!)
    test_frames = []
    for vkey, sf in TEST_VIDEOS:
        entry = entries_map[vkey]
        gt_by_f = group_by_frame(read_annotations(entry.annotations_path, keep_lost=False), include_lost=False)
        with VideoReader(entry.video_path) as vr:
            W, H = vr.meta.width, vr.meta.height
            scale = WORK_W / float(W)
            H_w = int(round(H * scale))
            coords, nx, ny = _sliding_window_coords(WORK_W, H_w, SW_WIN, SW_STRIDE)
            for step in range(5):
                fi = sf + step * 20
                if fi >= vr.meta.frame_count:
                    break
                fr = vr.read_frame(fi)
                if fr is None:
                    continue
                fr_w = np.asarray(Image.fromarray(fr).resize((WORK_W, H_w), Image.BILINEAR), dtype=np.uint8)
                gts = [r for r in gt_by_f.get(fi, []) if r.lost == 0]
                gt_b_w = [(r.xmin * scale, r.ymin * scale, r.xmax * scale, r.ymax * scale) for r in gts]
                # Label each window 1 if its center falls inside a GT box or IoU >= 0.15
                win_gt = np.zeros(len(coords), dtype=int)
                for i, (x1, y1) in enumerate(coords):
                    wb = (x1, y1, x1 + SW_WIN, y1 + SW_WIN)
                    cx, cy = x1 + SW_WIN * 0.5, y1 + SW_WIN * 0.5
                    for gb in gt_b_w:
                        if (gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3]) or bbox_iou(wb, gb) >= 0.15:
                            win_gt[i] = 1
                            break
                feats = _extract_patch_features_batch(fr_w, coords, SW_WIN)
                test_frames.append({
                    "video_key": vkey,
                    "frame_idx": int(fi),
                    "W": int(W),
                    "H": int(H),
                    "scale": scale,
                    "H_w": H_w,
                    "nx": nx,
                    "ny": ny,
                    "coords": coords,
                    "feats": feats,
                    "win_gt": win_gt,
                    "gt_rows": gts,
                })
    print(f"  Frame di test scansionati: {len(test_frames)} (totale finestre={sum(len(f['coords']) for f in test_frames)})", flush=True)

    results_b = []
    preview_maps_b = {}
    preview_boxes_b = {}
    for mid, mlabel, os_inst, t_eff, d_m, ffn in installed:
        t0 = time.perf_counter()
        all_y, all_p = [], []
        tp_b = fp_b = fn_b = cls_ok = cls_tot = 0
        ious_b = []
        for tf in test_frames:
            X = ffn(tf["feats"])
            p_obj_arr = np.zeros(len(X), dtype=np.float64)
            cls_map = np.zeros((len(X), 6), dtype=np.float64)
            for j in range(len(X)):
                res = os_inst.execute(mid, minus=X[j].tolist(), temperature=float(t_eff), mode="exact")
                p = np.clip(np.asarray(res["plus"], dtype=np.float64), 0.0, 1.0)
                s = float(p.sum())
                probs = p / s if s > 1e-12 else np.full(7, 1.0 / 7.0)
                p_obj_arr[j] = 1.0 - probs[0]
                cls_map[j] = probs[1:]
            all_y.append(tf["win_gt"])
            all_p.append(p_obj_arr)

            # Reconstruct 2D heatmap & connected-component boxes (thresh=0.65)
            hmap = p_obj_arr.reshape(tf["ny"], tf["nx"])
            if mid == "b_sw_rgb8_spec_opt" and tf["video_key"] not in preview_maps_b:
                preview_maps_b[tf["video_key"]] = hmap
                preview_boxes_b[tf["video_key"]] = grid_to_boxes(hmap, tf["W"], tf["H"], thresh=0.65)

            pred_boxes = grid_to_boxes(hmap, tf["W"], tf["H"], thresh=0.65)
            gs = tf["gt_rows"]
            used_g = set()
            matched = 0
            for (x1, y1, x2, y2, sc) in pred_boxes:
                best_i, best_gi = 0.0, -1
                for gi, g_r in enumerate(gs):
                    if gi in used_g:
                        continue
                    iv = bbox_iou((x1, y1, x2, y2), g_r.box)
                    if iv > best_i:
                        best_i, best_gi = iv, gi
                if best_i >= 0.25:
                    used_g.add(best_gi)
                    matched += 1
                    ious_b.append(best_i)
                    # Dominant class in that box center
                    cx_n = int(np.clip((0.5 * (x1 + x2)) / tf["W"] * (tf["nx"] - 1), 0, tf["nx"] - 1))
                    cy_n = int(np.clip((0.5 * (y1 + y2)) / tf["H"] * (tf["ny"] - 1), 0, tf["ny"] - 1))
                    c_pred = CLASS_NAMES[int(np.argmax(cls_map[cy_n * tf["nx"] + cx_n]))]
                    cls_tot += 1
                    if c_pred == gs[best_gi].label:
                        cls_ok += 1
            tp_b += matched
            fp_b += len(pred_boxes) - matched
            fn_b += len(gs) - matched

        ms_pf = (time.perf_counter() - t0) * 1000.0 / max(len(test_frames), 1)
        y_all = np.concatenate(all_y)
        p_all = np.concatenate(all_p)
        auroc = auroc_binary(y_all, p_all)
        mean_pos = float(p_all[y_all == 1].mean()) if np.any(y_all == 1) else 0.0
        mean_neg = float(p_all[y_all == 0].mean()) if np.any(y_all == 0) else 0.0
        bp = tp_b / max(tp_b + fp_b, 1)
        br = tp_b / max(tp_b + fn_b, 1)
        bf1 = 2 * bp * br / max(bp + br, 1e-12)
        cacc = cls_ok / max(cls_tot, 1)
        miou = float(np.mean(ious_b)) if ious_b else 0.0

        row = {
            "id": mid,
            "label": mlabel,
            "d_minus": d_m,
            "d_plus": 7,
            "n_witnesses": n_wit,
            "bipolar_table_params": int(n_wit * (d_m + 8)),
            "t_eff": round(t_eff, 5),
            "win_auroc": round(auroc, 4),
            "mean_p_obj_gt": round(mean_pos, 4),
            "mean_p_obj_bg": round(mean_neg, 4),
            "box_prec_iou25": round(bp, 4),
            "box_rec_iou25": round(br, 4),
            "box_f1_iou25": round(bf1, 4),
            "class_acc_matched": round(cacc, 4),
            "mean_iou": round(miou, 4),
            "ms_per_frame": round(ms_pf, 1),
        }
        print(
            f"  {mlabel:44s} | d={d_m:3d} | WinAUROC={auroc*100:5.1f}% (pGT={mean_pos:.2f} pBG={mean_neg:.2f}) | "
            f"BoxF1={bf1*100:4.1f}% (P={bp*100:4.1f}% R={br*100:4.1f}%) | Cls={cacc*100:4.1f}% | {ms_pf:6.0f} ms/fr",
            flush=True,
        )
        results_b.append(row)

    return {
        "work_width": WORK_W,
        "window_px": SW_WIN,
        "stride_px": SW_STRIDE,
        "n_test_frames": len(test_frames),
        "n_witnesses": n_wit,
        "models": results_b,
        "_preview_maps_b": preview_maps_b,
        "_preview_boxes_b": preview_boxes_b,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_figures(res_a: dict, res_b: dict, prev_a: dict, fig_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # Figure 1: Approach A (Same vs Cross-Scene) vs Approach B (Window AUROC & Box F1)
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.6), dpi=150)

    ax = axes[0]
    ma = res_a["models"]
    xa = np.arange(len(ma))
    ax.bar(xa - 0.18, [m["same_scene"]["cell_auroc"] * 100 for m in ma], 0.34, color="#2563eb", label="Same-Scene (stessa camera)")
    ax.bar(xa + 0.18, [m["cross_scene"]["cell_auroc"] * 100 for m in ma], 0.34, color="#ef4444", label="Cross-Scene (mai vista)")
    ax.axhline(50, color="#64748b", ls=":", lw=1.2, label="Caso (50%)")
    for i, m in enumerate(ma):
        ax.text(i - 0.18, m["same_scene"]["cell_auroc"] * 100 + 1.2, f"{m['same_scene']['cell_auroc']*100:.1f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(i + 0.18, m["cross_scene"]["cell_auroc"] * 100 + 1.2, f"{m['cross_scene']['cell_auroc']*100:.1f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(["RGB64\nSfera", "FM+WS\nSfera", "RGB64+Spec\nRaw", "RGB64+Spec\nTri-Sfera"], fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Cell AUROC (%)")
    ax.set_title("A. Approccio A: Frame Intero → Griglia 16×16")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    mb = res_b["models"]
    xb = np.arange(len(mb))
    colors_b = ["#94a3b8", "#64748b", "#38bdf8", "#0284c7", "#dc2626", "#16a34a", "#15803d"]
    bars = ax.bar(xb, [m["win_auroc"] * 100 for m in mb], color=colors_b, width=0.62)
    ax.axhline(50, color="#64748b", ls=":", lw=1.2)
    for b, m in zip(bars, mb):
        ax.text(b.get_x() + b.get_width() / 2, m["win_auroc"] * 100 + 1.2, f"{m['win_auroc']*100:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(["RGB8", "RGB16", "FM+WS", "Fisher", "RGB8+Spec\nRaw", "RGB8+Spec\n35/65", "RGB16+Spec\n35/65"], fontsize=7.8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Window AUROC su Scene Mai Viste (%)")
    ax.set_title("B. Approccio B: Sliding-Window Denso (Cross-Scene)")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    ax.bar(xb - 0.18, [m["box_f1_iou25"] * 100 for m in mb], 0.34, color="#7c3aed", label="Box F1 (IoU≥0.25)")
    ax.bar(xb + 0.18, [m["class_acc_matched"] * 100 for m in mb], 0.34, color="#d97706", label="Class Acc (match)")
    for i, m in enumerate(mb):
        if m["box_f1_iou25"] > 0.005:
            ax.text(i - 0.18, m["box_f1_iou25"] * 100 + 1.0, f"{m['box_f1_iou25']*100:.1f}", ha="center", fontsize=7.5, fontweight="bold")
        if m["class_acc_matched"] > 0.005:
            ax.text(i + 0.18, m["class_acc_matched"] * 100 + 1.0, f"{m['class_acc_matched']*100:.1f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(["RGB8", "RGB16", "FM+WS", "Fisher", "RGB8+Spec\nRaw", "RGB8+Spec\n35/65", "RGB16+Spec\n35/65"], fontsize=7.8)
    ax.set_ylim(0, 80)
    ax.set_ylabel("Punteggio (%)")
    ax.set_title("C. Approccio B: Riquadri Estratti (ZERO Proposal Esterne)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    p1 = fig_dir / "fig01_approach_comparison.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # Figure 2: Visual Discovery Maps across the 3 unseen test videos
    vkeys = [v for v, _ in TEST_VIDEOS if v in prev_a["previews"]]
    fig, axes = plt.subplots(len(vkeys), 3, figsize=(16.5, 4.3 * len(vkeys)), dpi=140)
    if len(vkeys) == 1:
        axes = axes[None, :]
    for ri, vk in enumerate(vkeys):
        info = prev_a["previews"][vk]
        fr = info["frame"]
        W, H = info["W"], info["H"]

        # Col 0: Original + GT
        ax0 = axes[ri, 0]
        ax0.imshow(fr)
        for r in info["gt_rows"]:
            if r.lost == 0:
                ax0.add_patch(patches.Rectangle((r.xmin, r.ymin), r.xmax - r.xmin, r.ymax - r.ymin, linewidth=1.8, edgecolor="#22c55e", facecolor="none"))
        ax0.set_title(f"{vk} (f={info['fi']}) — Ground Truth ({sum(1 for r in info['gt_rows'] if r.lost==0)} ogg.)")
        ax0.axis("off")

        # Col 1: Approach A heatmap (Full Frame -> 16x16 grid)
        ax1 = axes[ri, 1]
        ax1.imshow(fr)
        ma_map = prev_a["maps_a"].get(vk)
        if ma_map is not None:
            up_a = np.asarray(Image.fromarray(np.clip(ma_map * 255, 0, 255).astype(np.uint8)).resize((W, H), Image.NEAREST)) / 255.0
            ax1.imshow(up_a, cmap="hot", alpha=0.52, vmin=0.0, vmax=0.7)
        ax1.set_title("Approccio A: Frame Intero → Griglia 16×16")
        ax1.axis("off")

        # Col 2: Approach B heatmap + extracted boxes (RGB8+FM+WS+Fisher)
        ax2 = axes[ri, 2]
        ax2.imshow(fr)
        mb_map = res_b["_preview_maps_b"].get(vk)
        if mb_map is not None:
            up_b = np.asarray(Image.fromarray(np.clip(mb_map * 255, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) / 255.0
            ax2.imshow(up_b, cmap="inferno", alpha=0.48, vmin=0.35, vmax=0.95)
        for (x1, y1, x2, y2, sc) in res_b["_preview_boxes_b"].get(vk, [])[:35]:
            ax2.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.2, edgecolor="#38bdf8", facecolor="none"))
        ax2.set_title("Approccio B: Sliding-Window RGB8+FM+WS+Fisher")
        ax2.axis("off")

    fig.tight_layout()
    p2 = fig_dir / "fig02_visual_discovery_maps.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # Figure 3: Parameter Budget Comparison (Full Frame vs Sliding Window)
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=150)
    names_p = [m["label"].split(". ", 1)[1] for m in ma] + [m["label"].split(". ", 1)[1] for m in mb]
    d_vals = [m["d_minus"] for m in ma] + [m["d_minus"] for m in mb]
    cols_p = ["#ef4444"] * len(ma) + ["#16a34a"] * len(mb)
    yp = np.arange(len(names_p))
    ax.barh(yp, d_vals, color=cols_p)
    ax.set_xscale("log")
    ax.set_yticks(yp)
    ax.set_yticklabels(names_p, fontsize=8.5)
    ax.invert_yaxis()
    for i, v in enumerate(d_vals):
        ax.text(v * 1.12, i, f"{v:,}", va="center", fontsize=8, fontweight="bold")
    ax.set_xlabel("Dimensione vettore di input d_minus per chiamata BipolarOS (scala log)")
    ax.set_title("Confronto Parametri in Input: Frame Intero (Rosso) vs Sliding-Window (Verde)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    p3 = fig_dir / "fig03_parameter_budget.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def main() -> None:
    t0 = time.perf_counter()
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    res_a, prev_a = run_approach_a(entries_map)
    res_b = run_approach_b(entries_map, prev_a)

    figs = make_figures(res_a, res_b, prev_a, EXP_DIR / "figures")
    forbidden = verify_no_neural_libraries()
    assert forbidden == [], f"Librerie neurali rilevate: {forbidden}"

    clean_b = {k: v for k, v in res_b.items() if not k.startswith("_")}
    payload = {
        "experiment": "08_full_frame_object_discovery",
        "title": "Scoperta di Oggetti dal Frame Intero in Syn²Pre Puro (Zero Box, Zero SharpChangeProposalEngine)",
        "approach_a_full_frame_grid": res_a,
        "approach_b_sliding_window": clean_b,
        "figures": figs,
        "forbidden_neural_modules": forbidden,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = EXP_DIR / "results" / "experiment_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[COMPLETATO in {payload['elapsed_sec']}s] JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
