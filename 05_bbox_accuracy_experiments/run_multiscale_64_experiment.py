"""Esperimento: Finestre a Grandezza Incrementale (16x16 -> 32x32 -> 64x64, SENZA 8x8) in Puro Syn²Pre.

Confronta su scene reali SDD MAI VISTE (split rigoroso per scena, zero taglia box, zero reti neurali):
  1. `fixed_16_quad`        : Baseline fisso 16x16 (Img16 + FM/F + WS/F + HOG/F a contesto 1.45x)
  2. `only_64_img_sph`      : Solo pixel 64x64 su sfera unitaria (controllo scala singola grande)
  3. `pyr_16_32_64_raw_sph` : Piramide risoluzioni [Img16, Img32, Img64] su sfera (1/3 energia ciascuna)
  4. `concentric_ctx_16_32_64`: 3 finestre concentriche crescenti:
                                - 1.05x (nucleo)   @ 16x16
                                - 1.45x (oggetto)  @ 32x32 (spettrale FM+WS+HOG+Fisher)
                                - 2.00x (contesto) @ 64x64 (spettrale fine + anello sfondo/ombra)
  5. `full_16_32_64_quad`   : Combinazione completa multi-risoluzione (16x16 img + 32x32 spec/F + 64x64 spec/F)
                              con pesi bilanciati sulla sfera unitaria L2
  6. `cascade_16_32_64`     : Cascata coarse-to-fine (16x16 filtra lo sfondo ovvio -> 32x32 -> 64x64 spettrale)
                              misurando SIA accuratezza SIA tempo medio (ms/candidato)!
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
    CLASS_TO_IDX,
    DETECTOR_CLASS_TO_IDX,
    bbox_iou,
    discover_sdd_videos,
    group_by_frame,
    read_annotations,
)
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.video_io import VideoReader  # noqa: E402
from diagnostics.data_loader import TEST_SCENES, TRAIN_SCENES, auroc_binary  # noqa: E402
from diagnostics.exp07_spectral_spaces import (  # noqa: E402
    _build_morlet_filter_bank_fft,
    _fit_fisher_sphere,
    _l2_normalize_rows,
    extract_fourier_mellin_space,
    extract_wavelet_scattering_2d,
)


# ---------------------------------------------------------------------------
# Extract Real Context Crops (1.05x, 1.45x, 2.00x) directly from SDD videos
# ---------------------------------------------------------------------------

def _grab_ctx(frame_u8: np.ndarray, box: Sequence[float], ctx_scale: float, out_size: int) -> np.ndarray:
    H, W = frame_u8.shape[:2]
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    bw = max(6.0, float(box[2]) - float(box[0])) * ctx_scale
    bh = max(6.0, float(box[3]) - float(box[1])) * ctx_scale
    x1 = int(np.clip(np.floor(cx - 0.5 * bw), 0, W - 2))
    y1 = int(np.clip(np.floor(cy - 0.5 * bh), 0, H - 2))
    x2 = int(np.clip(np.ceil(cx + 0.5 * bw), x1 + 2, W))
    y2 = int(np.clip(np.ceil(cy + 0.5 * bh), y1 + 2, H))
    sub = frame_u8[y1:y2, x1:x2]
    return np.asarray(Image.fromarray(sub).resize((out_size, out_size), Image.BILINEAR), dtype=np.uint8)


def _extract_split_crops(entries_map: dict, keys: Sequence[str], frames_per_vid: int, max_pos: int, neg_per_f: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    c105_16, c145_32, c145_64, c200_64 = [], [], [], []
    labels = []
    scale_pool = [(24, 24), (36, 48), (52, 68), (72, 48), (110, 58)]

    for vk in keys:
        if vk not in entries_map:
            continue
        entry = entries_map[vk]
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        by_f = group_by_frame(rows, include_lost=False)
        with VideoReader(entry.video_path) as vr:
            W, H = vr.meta.width, vr.meta.height
            total_v = int(vr.meta.frame_count)
            avail = sorted(f for f in by_f if 0 <= f < total_v)
            pick = np.linspace(0, len(avail) - 1, min(frames_per_vid, len(avail)), dtype=int)
            picked = [avail[i] for i in sorted(set(pick.tolist()))]
            for fidx in picked:
                fr = vr.read_frame(fidx)
                if fr is None:
                    continue
                gts = [r for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
                gt_b = [r.box for r in gts]
                if len(gts) > max_pos:
                    sel = rng.choice(len(gts), size=max_pos, replace=False)
                    gts_use = [gts[i] for i in sel]
                else:
                    gts_use = gts

                def _push(box, lbl):
                    c105_16.append(_grab_ctx(fr, box, 1.05, 16))
                    c145_32.append(_grab_ctx(fr, box, 1.45, 32))
                    c145_64.append(_grab_ctx(fr, box, 1.45, 64))
                    c200_64.append(_grab_ctx(fr, box, 2.00, 64))
                    labels.append(lbl)

                for r in gts_use:
                    _push(r.box, DETECTOR_CLASS_TO_IDX[r.label])

                added = 0
                att = 0
                while added < neg_per_f and att < neg_per_f * 8:
                    att += 1
                    bw0, bh0 = scale_pool[int(rng.integers(0, len(scale_pool)))]
                    if bw0 >= W - 4 or bh0 >= H - 4:
                        continue
                    x1, y1 = float(rng.integers(0, W - bw0)), float(rng.integers(0, H - bh0))
                    rb = (x1, y1, x1 + bw0, y1 + bh0)
                    if any(bbox_iou(rb, gb) > 0.08 for gb in gt_b):
                        continue
                    _push(rb, 0)
                    added += 1

    return {
        "c105_16": np.asarray(c105_16, dtype=np.uint8),
        "c145_32": np.asarray(c145_32, dtype=np.uint8),
        "c145_64": np.asarray(c145_64, dtype=np.uint8),
        "c200_64": np.asarray(c200_64, dtype=np.uint8),
        "labels": np.asarray(labels, dtype=np.int16),
    }


def load_or_build_multiscale_cache() -> tuple[dict, dict]:
    cp = EXP_DIR / "results" / "multiscale_sdd_crops.npz"
    if cp.is_file():
        npz = np.load(cp, allow_pickle=False)
        tr = {k[3:]: npz[k] for k in npz.files if k.startswith("tr_")}
        te = {k[3:]: npz[k] for k in npz.files if k.startswith("te_")}
        return tr, te

    print("[Cache] Estrazione finestre reali SDD (1.05x@16, 1.45x@32, 1.45x@64, 2.00x@64)...", flush=True)
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    tr = _extract_split_crops(entries_map, TRAIN_SCENES, frames_per_vid=14, max_pos=10, neg_per_f=7, seed=42)
    te = _extract_split_crops(entries_map, TEST_SCENES, frames_per_vid=12, max_pos=10, neg_per_f=7, seed=123)
    cp.parent.mkdir(parents=True, exist_ok=True)
    sd = {f"tr_{k}": v for k, v in tr.items()}
    sd.update({f"te_{k}": v for k, v in te.items()})
    np.savez_compressed(cp, **sd)
    print(f"  -> Salvati Train={len(tr['labels'])}, Test={len(te['labels'])} in {cp.name}", flush=True)
    return tr, te


# ---------------------------------------------------------------------------
# Fast 64x64 Spectral Descriptors (FM-64, WS-64, HOG-64) — Zero Neural
# ---------------------------------------------------------------------------

def _precompute_fm_64():
    N = 64
    yy, xx = np.indices((N, N), dtype=np.float64)
    r_sp = np.hypot(xx - 31.5, yy - 31.5) / 32.0
    hann = np.where(r_sp <= 1.0, 0.5 * (1.0 + np.cos(np.pi * r_sp)), 0.0)
    fy = np.fft.fftshift(np.fft.fftfreq(N)) * N
    fx = np.fft.fftshift(np.fft.fftfreq(N)) * N
    uu, vv = np.meshgrid(fx, fy)
    rf = np.hypot(uu, vv)
    phi = np.arctan2(vv, uu)
    edges = np.geomspace(1.0, N / 2.0 + 0.1, 8)  # 7 octave rings for finer 64x64 spectrum!
    rings = [(rf >= edges[k]) & (rf < edges[k + 1]) for k in range(7)]
    harms = [np.exp(-1j * m * phi) for m in range(5)]
    dc = rf < 1.0
    return hann, dc, rings, harms


_FM64 = _precompute_fm_64()
_WS64_PSIS, _ = _build_morlet_filter_bank_fft(64, J=4, L=6)  # 4 scales at 64x64!


def extract_fm_64(crops64_u8: np.ndarray) -> np.ndarray:
    hann, dc, rings, harms = _FM64
    out = np.empty((len(crops64_u8), 3 * (1 + len(rings) * len(harms))), dtype=np.float64)
    for i, c in enumerate(crops64_u8):
        can = preprocess_frame(c, method="canonical_struct").astype(np.float64) / 255.0
        feats = []
        for ch in range(3):
            sig = (can[..., ch] - can[..., ch].mean()) * hann
            mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(sig))))
            feats.append(float(mag[dc].mean()))
            for rm in rings:
                vals = mag[rm]
                for eh in harms:
                    feats.append(float(np.abs(np.mean(vals * eh[rm]))))
        out[i] = feats
    return out


def extract_ws_64(crops64_u8: np.ndarray) -> np.ndarray:
    """2D Morlet Wavelet Log-Scattering at 64x64 (J=4 scales, L=6 orientations, Orders 0,1,2)."""
    psis = _WS64_PSIS
    J, L, N, _ = psis.shape
    yy, xx = np.indices((N, N), dtype=np.float64)
    rn = np.hypot(xx - 31.5, yy - 31.5) / 32.0
    w_core = np.exp(-0.5 * (rn / 0.45) ** 2)
    w_core /= w_core.sum()
    w_ring = np.where((rn >= 0.45) & (rn <= 0.98), 1.0, 0.0)
    w_ring /= max(w_ring.sum(), 1.0)
    hann = np.where(rn <= 1.0, 0.5 * (1.0 + np.cos(np.pi * rn)), 0.0)
    ang = np.arange(L, dtype=np.float64)
    e_m2 = np.exp(-1j * 2.0 * (ang * np.pi / L))
    e_m4 = np.exp(-1j * 4.0 * (ang * np.pi / L))

    rows = []
    for c in crops64_u8:
        can = preprocess_frame(c, method="canonical_struct").astype(np.float64) / 255.0
        feats = []
        for ch in range(3):
            img = can[..., ch]
            s0_c = float((img * w_core).sum())
            s0_r = float((img * w_ring).sum())
            s0_s = float(np.sqrt(np.maximum(0.0, ((img - s0_c) ** 2 * w_core).sum())))
            feats.extend([s0_c, s0_c - s0_r, s0_s])
            F_sig = np.fft.fft2((img - s0_r) * hann)
            U1 = np.abs(np.fft.ifft2(F_sig[None, None, :, :] * psis))
            S1_c = np.log1p((U1 * w_core[None, None, :, :]).sum(axis=(-2, -1)) * 12.0)
            S1_r = np.log1p((U1 * w_ring[None, None, :, :]).sum(axis=(-2, -1)) * 12.0)
            for j1 in range(J):
                vc, vr = S1_c[j1], S1_r[j1]
                feats.extend([float(vc.mean()), float(vc.mean() - vr.mean()), float(np.abs(np.mean(vc * e_m2))), float(np.abs(np.mean(vc * e_m4)))])
            # Cross-scale order 2 (3 adjacent scale pairs for speed)
            for j1 in range(J - 1):
                F_u1 = np.fft.fft2(U1[j1])
                U2 = np.abs(np.fft.ifft2(F_u1[:, None, :, :] * psis[j1 + 1][None, :, :, :]))
                S2_c = np.log1p((U2 * w_core[None, None, :, :]).sum(axis=(-2, -1)) * 20.0)
                for d_ell in range(L // 2 + 1):
                    vals = [S2_c[l1, (l1 + d_ell) % L] for l1 in range(L)]
                    feats.append(float(np.mean(vals)))
        rows.append(feats)
    return np.asarray(rows, dtype=np.float64)


def extract_hog_generic(crops_u8: np.ndarray, cells: int = 4, n_bins: int = 8) -> np.ndarray:
    N = crops_u8.shape[1]
    csz = max(2, N // cells)
    out = np.empty((len(crops_u8), cells * cells * n_bins), dtype=np.float64)
    for i, c in enumerate(crops_u8):
        im = c.astype(np.float64) / 255.0
        g = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
        gx = np.zeros_like(g)
        gy = np.zeros_like(g)
        gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
        gy[1:-1, :] = g[2:, :] - g[:-2, :]
        mag = np.hypot(gx, gy)
        ang = np.mod(np.arctan2(gy, gx), np.pi)
        bidx = np.clip((ang / np.pi * n_bins).astype(int), 0, n_bins - 1)
        vec = np.zeros((cells, cells, n_bins), dtype=np.float64)
        for cy in range(cells):
            for cx in range(cells):
                mc = mag[cy * csz:(cy + 1) * csz, cx * csz:(cx + 1) * csz]
                bc = bidx[cy * csz:(cy + 1) * csz, cx * csz:(cx + 1) * csz]
                for b in range(n_bins):
                    vec[cy, cx, b] = float(mc[bc == b].sum())
        flat = vec.ravel()
        out[i] = flat / max(float(np.linalg.norm(flat)), 1e-8)
    return out


def _img_sphere(crops_tr: np.ndarray, crops_te: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    def _flat(arr):
        out = np.empty((len(arr), size * size * 3), dtype=np.float64)
        for i, c in enumerate(arr):
            if c.shape[0] != size:
                c = np.asarray(Image.fromarray(c).resize((size, size), Image.BILINEAR), dtype=np.uint8)
            out[i] = c.ravel() / 255.0
        return out
    Xtr, Xte = _flat(crops_tr), _flat(crops_te)
    mu = Xtr.mean(axis=0)
    sd = np.where(Xtr.std(axis=0) > 1e-4, Xtr.std(axis=0), 1.0)
    return _l2_normalize_rows((Xtr - mu) / sd), _l2_normalize_rows((Xte - mu) / sd)


def _eval_os_table(
    M_tr: np.ndarray, y_tr: np.ndarray, M_te: np.ndarray, y_te: np.ndarray,
    sel: np.ndarray, mass: np.ndarray, t_eff: float, name: str,
) -> tuple[dict, np.ndarray]:
    n_c = 7
    Mp = np.zeros((len(sel), n_c), dtype=np.float64)
    Mp[np.arange(len(sel)), y_tr[sel]] = 1.0
    os_i = BipolarOS()
    os_i.install(Instruction("clf", M_tr[sel], Mp, [f"w_{i}" for i in range(len(sel))], mass=mass))

    t0 = time.perf_counter()
    probs = np.zeros((len(M_te), n_c), dtype=np.float64)
    for i in range(len(M_te)):
        r = os_i.execute("clf", minus=M_te[i].tolist(), temperature=float(t_eff), mode="exact")
        p = np.clip(np.asarray(r["plus"], dtype=np.float64), 0.0, 1.0)
        s = float(p.sum())
        probs[i] = p / s if s > 1e-12 else np.full(n_c, 1.0 / n_c)
    ms_per_q = 1000.0 * (time.perf_counter() - t0) / max(len(M_te), 1)

    return _metrics_from_probs(probs, y_te, M_tr.shape[1], ms_per_q, name), probs


def _metrics_from_probs(probs: np.ndarray, y_te: np.ndarray, dim: int, ms_per_q: float, name: str) -> dict:
    yb = (y_te > 0).astype(int)
    po = 1.0 - probs[:, 0]
    auroc = auroc_binary(yb, po)
    pb = (po >= 0.5).astype(int)
    tp = int(np.sum((pb == 1) & (yb == 1)))
    fp = int(np.sum((pb == 1) & (yb == 0)))
    fn = int(np.sum((pb == 0) & (yb == 1)))
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1o = 2 * pr * rc / max(pr + rc, 1e-12)

    om = y_te > 0
    ct, cp = y_te[om] - 1, np.argmax(probs[om, 1:], axis=1)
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
        "feature_dim": int(dim),
        "obj_auroc": round(auroc, 4),
        "obj_f1": round(f1o, 4),
        "cls_acc": round(cls_acc, 4),
        "cls_macro_f1": round(float(np.mean(f1s)), 4),
        "ms_per_query": round(ms_per_q, 3),
    }


def plot_results(rows: list[dict], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.2), dpi=150)
    names = [r["short"] for r in rows]
    x = np.arange(len(rows))
    w = 0.26

    ax0 = axes[0]
    b1 = ax0.bar(x - w, [r["obj_auroc"] * 100 for r in rows], w, color="#2563eb", label="AUROC Ogg./Sfondo (%)")
    b2 = ax0.bar(x, [r["obj_f1"] * 100 for r in rows], w, color="#06b6d4", label="F1 Ogg./Sfondo (%)")
    b3 = ax0.bar(x + w, [r["cls_acc"] * 100 for r in rows], w, color="#16a34a", label="Acc. 6 Classi (%)")
    for bg in (b1, b2, b3):
        for b in bg:
            h = b.get_height()
            ax0.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", fontsize=6.9, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(names, fontsize=8.0)
    ax0.set_ylim(0, 104)
    ax0.set_ylabel("Performance su Scene SDD Mai Viste (%)")
    ax0.set_title("A. Finestre Incrementali 16×16 → 32×32 → 64×64 (Zero 8×8)")
    ax0.legend(fontsize=8, loc="upper left")
    ax0.grid(axis="y", alpha=0.3)

    ax1 = axes[1]
    b_t = ax1.bar(x, [r["ms_per_query"] for r in rows], color=["#94a3b8", "#f59e0b", "#ef4444", "#0ea5e9", "#8b5cf6", "#16a34a"])
    for b in b_t:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.04, f"{h:.2f} ms", ha="center", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.0)
    ax1.set_ylabel("Tempo Medio per Candidato in BipolarOS (ms)")
    ax1.set_title("B. Costo Computazionale (Inclusa Cascata 16→32→64)")
    ax1.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    tr, te = load_or_build_multiscale_cache()
    y_tr, y_te = tr["labels"].astype(int), te["labels"].astype(int)

    # Shared stratified witness selection
    rng = np.random.default_rng(42)
    present = sorted(set(y_tr.tolist()))
    per_c = max(8, 800 // len(present))
    sel_l, m_l = [], []
    for c in present:
        ci = np.flatnonzero(y_tr == c)
        pick = rng.choice(ci, size=per_c, replace=False) if len(ci) > per_c else ci
        sel_l.append(pick)
        m_l.append(np.full(len(pick), 1.0 / len(pick)))
    sel = np.concatenate(sel_l)
    mass = np.concatenate(m_l)

    print("[Features] Estrazione rappresentazioni 16x16, 32x32 e 64x64 (senza 8x8)...", flush=True)
    # Image spheres across 16, 32, 64
    I16_tr, I16_te = _img_sphere(tr["c145_32"], te["c145_32"], 16)
    I16c_tr, I16c_te = _img_sphere(tr["c105_16"], te["c105_16"], 16)
    I32_tr, I32_te = _img_sphere(tr["c145_32"], te["c145_32"], 32)
    I64_tr, I64_te = _img_sphere(tr["c145_64"], te["c145_64"], 64)

    # 32x32 spectral + Fisher sphere (context 1.45x)
    FM32_tr, FM32_te = _fit_fisher_sphere(extract_fourier_mellin_space(tr["c145_32"]), y_tr, extract_fourier_mellin_space(te["c145_32"]), reg=0.25)
    WS32_tr, WS32_te = _fit_fisher_sphere(extract_wavelet_scattering_2d(tr["c145_32"]), y_tr, extract_wavelet_scattering_2d(te["c145_32"]), reg=0.25)
    HG32_tr, HG32_te = _fit_fisher_sphere(extract_hog_generic(tr["c145_32"], cells=4, n_bins=8), y_tr, extract_hog_generic(te["c145_32"], cells=4, n_bins=8), reg=0.25)

    # 64x64 spectral + Fisher sphere (context 1.45x AND wide context 2.00x!)
    FM64_tr, FM64_te = _fit_fisher_sphere(extract_fm_64(tr["c145_64"]), y_tr, extract_fm_64(te["c145_64"]), reg=0.25)
    WS64_tr, WS64_te = _fit_fisher_sphere(extract_ws_64(tr["c145_64"]), y_tr, extract_ws_64(te["c145_64"]), reg=0.25)
    HG64_tr, HG64_te = _fit_fisher_sphere(extract_hog_generic(tr["c145_64"], cells=6, n_bins=8), y_tr, extract_hog_generic(te["c145_64"], cells=6, n_bins=8), reg=0.25)

    FM200_tr, FM200_te = _fit_fisher_sphere(extract_fm_64(tr["c200_64"]), y_tr, extract_fm_64(te["c200_64"]), reg=0.25)
    WS200_tr, WS200_te = _fit_fisher_sphere(extract_ws_64(tr["c200_64"]), y_tr, extract_ws_64(te["c200_64"]), reg=0.25)

    c2 = 1.0 / np.sqrt(2.0)
    c3 = 1.0 / np.sqrt(3.0)
    c4 = 0.5
    c5 = 1.0 / np.sqrt(5.0)

    print("\n=== Risultati Confronto Finestre Incrementali (16×16 → 32×32 → 64×64) ===", flush=True)
    m1, p16 = _eval_os_table(
        np.hstack([c4 * I16_tr, c4 * FM32_tr, c4 * WS32_tr, c4 * HG32_tr]), y_tr,
        np.hstack([c4 * I16_te, c4 * FM32_te, c4 * WS32_te, c4 * HG32_te]), y_te,
        sel, mass, 0.017, "1. Fisso 16×16 Quad-Sphere (Baseline)",
    )
    m1["short"] = "Fisso 16×16\n(Baseline)"

    m2, _ = _eval_os_table(
        I64_tr, y_tr, I64_te, y_te, sel, mass, 0.012, "2. Solo Immagine 64×64 (Sfera Unitaria)",
    )
    m2["short"] = "Solo Img\n64×64"

    m3, _ = _eval_os_table(
        np.hstack([c3 * I16_tr, c3 * I32_tr, c3 * I64_tr]), y_tr,
        np.hstack([c3 * I16_te, c3 * I32_te, c3 * I64_te]), y_te,
        sel, mass, 0.015, "3. Piramide Pixel [16+32+64] su Sfera",
    )
    m3["short"] = "Piramide Pixel\n16+32+64"

    # Concentric growing windows: 1.05x@16 (core) + 1.45x@32 (object+edge) + 2.00x@64 (wide context+shadow)
    M_conc_tr = np.hstack([c5 * I16c_tr, c5 * FM32_tr, c5 * WS32_tr, c5 * FM200_tr, c5 * WS200_tr])
    M_conc_te = np.hstack([c5 * I16c_te, c5 * FM32_te, c5 * WS32_te, c5 * FM200_te, c5 * WS200_te])
    m4, p_conc = _eval_os_table(
        M_conc_tr, y_tr, M_conc_te, y_te, sel, mass, 0.018, "4. Concentriche [1.05×@16, 1.45×@32, 2.0×@64]",
    )
    m4["short"] = "Concentriche\n1.05/1.45/2.0×"

    # Full 16+32+64 multi-resolution spectral sphere (equal budget across 16 Img, 32 Spec, 64 Spec)
    w_16 = np.sqrt(0.20)
    w_32 = np.sqrt(0.40 / 3.0)
    w_64 = np.sqrt(0.40 / 3.0)
    M_full_tr = np.hstack([w_16 * I16_tr, w_32 * FM32_tr, w_32 * WS32_tr, w_32 * HG32_tr, w_64 * FM64_tr, w_64 * WS64_tr, w_64 * HG64_tr])
    M_full_te = np.hstack([w_16 * I16_te, w_32 * FM32_te, w_32 * WS32_te, w_32 * HG32_te, w_64 * FM64_te, w_64 * WS64_te, w_64 * HG64_te])
    m5, p_full = _eval_os_table(
        M_full_tr, y_tr, M_full_te, y_te, sel, mass, 0.018, "5. Multi-Risoluzione Spettrale [16+32+64]",
    )
    m5["short"] = "Multi-Ris. Spec\n16+32+64"

    # 6. Coarse-to-Fine Cascade: 16x16 img fast gate -> if uncertain [0.20, 0.85] -> 32x32 spec -> if [0.25, 0.80] -> 64x64 full
    n_c = 7
    Mp = np.zeros((len(sel), n_c), dtype=np.float64)
    Mp[np.arange(len(sel)), y_tr[sel]] = 1.0
    os_c = BipolarOS()
    os_c.install(Instruction("s16", I16_tr[sel], Mp, [f"w_{i}" for i in range(len(sel))], mass=mass))
    os_c.install(Instruction("s32", np.hstack([c3 * FM32_tr, c3 * WS32_tr, c3 * HG32_tr])[sel], Mp, [f"w_{i}" for i in range(len(sel))], mass=mass))
    os_c.install(Instruction("s64", M_full_tr[sel], Mp, [f"w_{i}" for i in range(len(sel))], mass=mass))

    Q32 = np.hstack([c3 * FM32_te, c3 * WS32_te, c3 * HG32_te])
    p_cas = np.zeros((len(y_te), n_c), dtype=np.float64)
    n_s32 = n_s64 = 0
    tc0 = time.perf_counter()
    for i in range(len(y_te)):
        r1 = os_c.execute("s16", minus=I16_te[i].tolist(), temperature=0.012, mode="exact")
        pr1 = np.clip(np.asarray(r1["plus"], dtype=np.float64), 0.0, 1.0)
        pr1 /= max(float(pr1.sum()), 1e-12)
        po1 = float(1.0 - pr1[0])
        if po1 < 0.18 or po1 > 0.90:
            p_cas[i] = pr1
            continue
        n_s32 += 1
        r2 = os_c.execute("s32", minus=Q32[i].tolist(), temperature=0.016, mode="exact")
        pr2 = np.clip(np.asarray(r2["plus"], dtype=np.float64), 0.0, 1.0)
        pr2 /= max(float(pr2.sum()), 1e-12)
        po2 = float(1.0 - pr2[0])
        if po2 < 0.25 or po2 > 0.85:
            p_cas[i] = pr2
            continue
        n_s64 += 1
        r3 = os_c.execute("s64", minus=M_full_te[i].tolist(), temperature=0.018, mode="exact")
        pr3 = np.clip(np.asarray(r3["plus"], dtype=np.float64), 0.0, 1.0)
        pr3 /= max(float(pr3.sum()), 1e-12)
        p_cas[i] = pr3
    ms_cas = 1000.0 * (time.perf_counter() - tc0) / max(len(y_te), 1)
    m6 = _metrics_from_probs(p_cas, y_te, M_full_tr.shape[1], ms_cas, "6. Cascata 16→32→64 (No 8×8)")
    m6["short"] = "Cascata\n16→32→64"
    m6["pct_reached_32"] = round(n_s32 / max(len(y_te), 1), 4)
    m6["pct_reached_64"] = round(n_s64 / max(len(y_te), 1), 4)

    rows = [m1, m2, m3, m4, m5, m6]
    for r in rows:
        print(
            f"  {r['name']:46s} | AUROC={r['obj_auroc']*100:5.1f}% | F1={r['obj_f1']*100:5.1f}% "
            f"| 6-Cls={r['cls_acc']*100:5.1f}% | MacroF1={r['cls_macro_f1']*100:5.1f}% | {r['ms_per_query']:.2f} ms",
            flush=True,
        )
    print(f"  [Cascata] Passati a 32×32: {m6['pct_reached_32']*100:.1f}% | Passati a 64×64: {m6['pct_reached_64']*100:.1f}%", flush=True)

    fig_p = EXP_DIR / "figures" / "fig_multiscale_16_32_64.png"
    plot_results(rows, fig_p)
    forbidden = verify_no_neural_libraries()
    assert forbidden == []

    out = {
        "experiment": "multiscale_16_32_64_no_8x8",
        "n_train": int(len(y_tr)),
        "n_witnesses": int(len(sel)),
        "n_test": int(len(y_te)),
        "models": rows,
        "figure_path": str(fig_p),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "forbidden_neural_modules": forbidden,
    }
    res_p = EXP_DIR / "results" / "multiscale_16_32_64_results.json"
    res_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE in {out['elapsed_sec']}s] -> {res_p}", flush=True)


if __name__ == "__main__":
    main()
