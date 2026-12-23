"""Esperimento 12h: Dati Classici Immagine + Dati Spettrali (2D FFT Band-Pass).

Confronta in modo controllato su TRAIN_12 -> VAL_6 (stessi tile, stesso seed=42,
pos_weight=4.0, OHEM, stessa decodifica NMS `fb.decode_boxes_from_grid`):
  - S1_Syn2Pre_RGB_Spec     : 6 canali [R, G, B, S_low, S_mid, S_high], sigmoid
  - S2_Syn2Pre_RGB_TD_Spec  : 7 canali [R, G, B, |Δgray|, S_low, S_mid, S_high], sigmoid
  - S3_ReLU_RGB_TD_Spec     : 7 canali [R, G, B, |Δgray|, S_low, S_mid, S_high], ReLU

Estrazione spettrale (2D FFT veloce su luminanza):
  - H_low(f)  = exp(-f² / (2 * f1²))           (bassa frequenza: illuminazione/sfondo uniforme)
  - H_mid(f)  = exp(-f² / (2 * f2²)) - H_low   (banda media: scala compatta di pedoni/bici/auto)
  - H_high(f) = 1 - exp(-f² / (2 * f2²))       (alta frequenza: texture fine di foglie/alberi/bordi)
  Le mappe spaziali di risposta spettrale sono `log1p(|ifft2(F * H)| * scale)`, normalizzate in [0, 1].
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve()
EXP_DIR = _HERE.parent
PROJ_ROOT = EXP_DIR.parent
EXP11_DIR = PROJ_ROOT / "11_raw_frame_backprop_detection"
ANN_DIR = PROJ_ROOT / "02_video_annotator"
DIAG_DIR = PROJ_ROOT / "03_vision_limits_diagnostics"
SDD_ROOT = PROJ_ROOT.parent / "SDD"

for p in (EXP11_DIR, EXP_DIR, ANN_DIR, DIAG_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import fcn_backprop as fb  # noqa: E402
import run_experiment as e11  # noqa: E402
import run_fp_reduction_ablation as ab  # noqa: E402
import run_temporal_diff_experiment as td  # noqa: E402
from diagnostics.data_loader import auroc_binary  # noqa: E402
from src.sdd_format import CLASS_TO_IDX, bbox_iou, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.video_io import VideoReader  # noqa: E402

DT_FRAMES = td.DT_FRAMES


def compute_spectral_channels(gray01: np.ndarray, f1: float = 0.015, f2: float = 0.08) -> np.ndarray:
    """Calcola 3 canali spettrali (H, W, 3) = [S_low, S_mid, S_high] via 2D rFFT."""
    H, W = gray01.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    r2 = fy * fy + fx * fx

    F = np.fft.rfft2(gray01.astype(np.float32))
    h_low = np.exp(-r2 / (2.0 * f1 * f1))
    h_lp2 = np.exp(-r2 / (2.0 * f2 * f2))
    h_mid = np.clip(h_lp2 - h_low, 0.0, 1.0)
    h_high = np.clip(1.0 - h_lp2, 0.0, 1.0)

    s_low = np.clip(np.fft.irfft2(F * h_low, s=(H, W)), 0.0, 1.0)
    s_mid = np.abs(np.fft.irfft2(F * h_mid, s=(H, W)))
    s_high = np.abs(np.fft.irfft2(F * h_high, s=(H, W)))

    # Compressione logaritmica morbida e normalizzazione in [0, 1]
    s_mid = np.clip(np.log1p(s_mid * 8.0) / np.log1p(8.0), 0.0, 1.0)
    s_high = np.clip(np.log1p(s_high * 10.0) / np.log1p(10.0), 0.0, 1.0)

    return np.stack([s_low, s_mid, s_high], axis=-1).astype(np.float32)


def make_multichannel_frame(fr_curr: np.ndarray, fr_prev: np.ndarray | None, use_td: bool = True) -> np.ndarray:
    """Restituisce (H, W, 7) [R, G, B, |Δgray|, S_low, S_mid, S_high] o (H, W, 6) se use_td=False."""
    rgb = fr_curr.astype(np.float32) / 255.0
    gc = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    spec = compute_spectral_channels(gc)
    if not use_td:
        return np.concatenate([rgb, spec], axis=-1)
    if fr_prev is None or fr_prev.shape != fr_curr.shape:
        diff = np.zeros((fr_curr.shape[0], fr_curr.shape[1], 1), dtype=np.float32)
    else:
        rp = fr_prev.astype(np.float32) / 255.0
        gp = 0.299 * rp[..., 0] + 0.587 * rp[..., 1] + 0.114 * rp[..., 2]
        diff = np.clip(np.abs(gc - gp), 0.0, 1.0)[..., None]
    return np.concatenate([rgb, diff, spec], axis=-1)


class Syn2PreCNN4LSpectral(nn.Module):
    """4-layer CNN multi-canale (RGB + opzionale TempDiff + 3 canali spettrali 2D FFT)."""

    def __init__(self, in_ch: int = 7, act: str = "sigmoid", c1: int = 32, c2: int = 64) -> None:
        super().__init__()
        self.act_name = act
        self.conv1 = nn.Conv2d(in_ch, c1, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c1, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c1)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)
        self.conv4 = nn.Conv2d(c2, c2, 3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(c2)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.obj_head = nn.Conv2d(c2, 1, 1)
        self.box_head = nn.Conv2d(c2, 4, 1)
        nn.init.constant_(self.obj_head.bias, -2.5)
        with torch.no_grad():
            self.box_head.bias.copy_(
                torch.tensor([0.0, 0.0, float(np.log(34.0 / 64.0)), float(np.log(40.0 / 64.0))])
            )

    def _act(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(z) if self.act_name == "sigmoid" else torch.relu(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._act(self.bn1(self.conv1(x)))
        h = self.pool1(self._act(self.bn2(self.conv2(h))))
        h = self._act(self.bn3(self.conv3(h)))
        h = self.pool2(self._act(self.bn4(self.conv4(h))))
        return self.obj_head(h)[:, 0], self.box_head(h).permute(0, 2, 3, 1)


def _worker_extract_tiles_7ch(args):
    vid_i, vk, vpath, apath, n_frames, pos_per_f, neg_per_f, seed = args
    rng = np.random.default_rng(seed + vid_i * 1009)
    tile_sz = e11.TILE_SZ
    stride = 16
    gw = gh = tile_sz // stride

    rows = read_annotations(Path(apath), keep_lost=False)
    by_f = group_by_frame(rows, include_lost=False)
    avail = sorted(by_f.keys())
    if not avail:
        return {
            "n": 0,
            "scenes": [],
            "X": np.zeros((0, tile_sz, tile_sz, 7), dtype=np.float32),
            "yo": np.zeros((0, gh, gw), dtype=np.float32),
            "yb": np.zeros((0, gh, gw, 4), dtype=np.float32),
            "ym": np.zeros((0, gh, gw), dtype=np.float32),
        }

    if len(avail) <= n_frames:
        fidxs = avail
    else:
        pos = np.linspace(int(len(avail) * 0.08), int(len(avail) * 0.92), n_frames).astype(int)
        fidxs = [avail[int(p)] for p in pos]

    X_l, yo_l, yb_l, ym_l = [], [], [], []
    with VideoReader(Path(vpath)) as vr:
        for fidx in fidxs:
            fr_curr = vr.read_frame(fidx)
            if fr_curr is None:
                continue
            prev_idx = max(0, fidx - DT_FRAMES)
            fr_prev = vr.read_frame(prev_idx) if prev_idx != fidx else None
            fr7 = make_multichannel_frame(fr_curr, fr_prev, use_td=True)
            H, W = fr7.shape[:2]
            if H < tile_sz or W < tile_sz:
                continue

            gts = [
                tuple(float(v) for v in r.box)
                for r in by_f[fidx]
                if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX
            ]
            if not gts:
                continue

            perm = rng.permutation(len(gts))
            for gi in perm[:pos_per_f]:
                x1, y1, x2, y2 = gts[int(gi)]
                cx = 0.5 * (x1 + x2) + float(rng.uniform(-24.0, 24.0))
                cy = 0.5 * (y1 + y2) + float(rng.uniform(-24.0, 24.0))
                tx1 = int(np.clip(cx - tile_sz * 0.5, 0, W - tile_sz))
                ty1 = int(np.clip(cy - tile_sz * 0.5, 0, H - tile_sz))
                tx2, ty2 = tx1 + tile_sz, ty1 + tile_sz
                local_gts = []
                for gx1, gy1, gx2, gy2 in gts:
                    gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
                    if tx1 <= gcx < tx2 and ty1 <= gcy < ty2:
                        local_gts.append((gx1 - tx1, gy1 - ty1, gx2 - tx1, gy2 - ty1))
                if not local_gts:
                    continue
                yo, yb, ym = e11._encode_targets_for_tile(local_gts, gh, gw, stride=stride)
                X_l.append(fr7[ty1:ty2, tx1:tx2])
                yo_l.append(yo.astype(np.float32))
                yb_l.append(yb.astype(np.float32))
                ym_l.append(ym.astype(np.float32))

            got_neg = 0
            for _ in range(neg_per_f * 8):
                if got_neg >= neg_per_f:
                    break
                tx1 = int(rng.integers(0, W - tile_sz + 1))
                ty1 = int(rng.integers(0, H - tile_sz + 1))
                tx2, ty2 = tx1 + tile_sz, ty1 + tile_sz
                has_obj = any(
                    tx1 - 12 <= 0.5 * (gx1 + gx2) <= tx2 + 12 and ty1 - 12 <= 0.5 * (gy1 + gy2) <= ty2 + 12
                    for gx1, gy1, gx2, gy2 in gts
                )
                if has_obj:
                    continue
                X_l.append(fr7[ty1:ty2, tx1:tx2])
                yo_l.append(np.zeros((gh, gw), dtype=np.float32))
                yb_l.append(np.zeros((gh, gw, 4), dtype=np.float32))
                ym_l.append(np.zeros((gh, gw), dtype=np.float32))
                got_neg += 1

    return {
        "n": len(X_l),
        "scenes": [vk] * len(X_l),
        "X": np.asarray(X_l, dtype=np.float32) if X_l else np.zeros((0, tile_sz, tile_sz, 7), dtype=np.float32),
        "yo": np.asarray(yo_l, dtype=np.float32) if yo_l else np.zeros((0, gh, gw), dtype=np.float32),
        "yb": np.asarray(yb_l, dtype=np.float32) if yb_l else np.zeros((0, gh, gw, 4), dtype=np.float32),
        "ym": np.asarray(ym_l, dtype=np.float32) if ym_l else np.zeros((0, gh, gw), dtype=np.float32),
    }


def _select_channels(ds: dict, ch_idx: list[int]) -> dict:
    return {
        "X": ds["X"][..., ch_idx],
        "yo": ds["yo"],
        "yb": ds["yb"],
        "ym": ds["ym"],
    }


def _mine_hard_negatives_spec(model, em: dict, device: torch.device, ch_idx: list[int], max_per_vid: int = 25) -> dict:
    model.eval()
    X_hn, yo_hn, yb_hn, ym_hn = [], [], [], []
    tile_sz = e11.TILE_SZ
    nc = len(ch_idx)
    for vk in e11.TRAIN_12:
        entry = em[vk]
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        by_f = group_by_frame(rows, include_lost=False)
        avail = sorted(by_f.keys())
        fidx = avail[len(avail) // 2]
        with VideoReader(entry.video_path) as vr:
            fr_curr = vr.read_frame(fidx)
            fr_prev = vr.read_frame(max(0, fidx - DT_FRAMES)) if fidx > 0 else None
        if fr_curr is None:
            continue
        H, W = fr_curr.shape[:2]
        H16, W16 = (H // 16) * 16, (W // 16) * 16
        fr7 = make_multichannel_frame(fr_curr[:H16, :W16], fr_prev[:H16, :W16] if fr_prev is not None else None, use_td=True)
        frc = fr7[..., ch_idx]
        x = torch.from_numpy(np.transpose(frc, (2, 0, 1))).unsqueeze(0).to(device)
        with torch.no_grad():
            pmap = torch.sigmoid(model(x)[0])[0].cpu().numpy()

        gts = [tuple(float(v) for v in r.box) for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
        fp_map = pmap.copy()
        gh, gw = fp_map.shape
        for x1, y1, x2, y2 in gts:
            r0 = max(0, int((y1 - 24) // 16))
            r1 = min(gh, int((y2 + 24) // 16) + 1)
            c0 = max(0, int((x1 - 24) // 16))
            c1 = min(gw, int((x2 + 24) // 16) + 1)
            fp_map[r0:r1, c0:c1] = -1.0

        order = np.argsort(-fp_map.ravel())
        picked_xy = []
        for idx in order:
            if len(picked_xy) >= max_per_vid:
                break
            r, c = divmod(int(idx), gw)
            if fp_map[r, c] < 0.25:
                break
            cx, cy = (c + 0.5) * 16.0, (r + 0.5) * 16.0
            if any(abs(cx - px) < 72 and abs(cy - py) < 72 for px, py in picked_xy):
                continue
            tx1 = int(np.clip(cx - tile_sz * 0.5, 0, W16 - tile_sz))
            ty1 = int(np.clip(cy - tile_sz * 0.5, 0, H16 - tile_sz))
            tx2, ty2 = tx1 + tile_sz, ty1 + tile_sz
            if any(tx1 <= 0.5 * (x1 + x2) < tx2 and ty1 <= 0.5 * (y1 + y2) < ty2 for x1, y1, x2, y2 in gts):
                continue
            picked_xy.append((cx, cy))
            X_hn.append(frc[ty1:ty2, tx1:tx2])
            yo_hn.append(np.zeros((8, 8), dtype=np.float32))
            yb_hn.append(np.zeros((8, 8, 4), dtype=np.float32))
            ym_hn.append(np.zeros((8, 8), dtype=np.float32))
    return {
        "X": np.asarray(X_hn, dtype=np.float32) if X_hn else np.zeros((0, tile_sz, tile_sz, nc), dtype=np.float32),
        "yo": np.asarray(yo_hn, dtype=np.float32) if yo_hn else np.zeros((0, 8, 8), dtype=np.float32),
        "yb": np.asarray(yb_hn, dtype=np.float32) if yb_hn else np.zeros((0, 8, 8, 4), dtype=np.float32),
        "ym": np.asarray(ym_hn, dtype=np.float32) if ym_hn else np.zeros((0, 8, 8), dtype=np.float32),
    }


def _eval_full_frames_spec(model, em: dict, device: torch.device, ch_idx: list[int], thresh_grid=None) -> tuple[dict, dict]:
    if thresh_grid is None:
        thresh_grid = [0.30, 0.40, 0.50, 0.60, 0.68, 0.75, 0.82, 0.88, 0.92, 0.95]
    model.eval()
    cached_frames = []
    all_yt, all_pp = [], []
    for vk in e11.VAL_6:
        entry = em[vk]
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        by_f = group_by_frame(rows, include_lost=False)
        avail = sorted(by_f.keys())
        fidx = avail[len(avail) // 2]
        with VideoReader(entry.video_path) as vr:
            fr_curr = vr.read_frame(fidx)
            fr_prev = vr.read_frame(max(0, fidx - DT_FRAMES)) if fidx > 0 else None
        H, W = fr_curr.shape[:2]
        H16, W16 = (H // 16) * 16, (W // 16) * 16
        fr7 = make_multichannel_frame(fr_curr[:H16, :W16], fr_prev[:H16, :W16] if fr_prev is not None else None, use_td=True)
        frc = fr7[..., ch_idx]
        x = torch.from_numpy(np.transpose(frc, (2, 0, 1))).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, bmap = model(x)
            pmap = torch.sigmoid(logits)[0].cpu().numpy()
            bmap_np = bmap[0].cpu().numpy()
        gts = [tuple(float(v) for v in r.box) for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
        yo_gt, _, _ = e11._encode_targets_for_tile(gts, pmap.shape[0], pmap.shape[1], stride=16)
        all_yt.append(yo_gt.ravel())
        all_pp.append(pmap.ravel())
        cached_frames.append((vk, W16, H16, pmap, bmap_np, gts))

    g_auc = float(auroc_binary((np.concatenate(all_yt) > 0.5).astype(int), np.concatenate(all_pp)))

    def _score_at(th: float) -> dict:
        tp = fp = fn = 0
        ious = []
        for _, W16, H16, pmap, bmap_np, gts in cached_frames:
            dets = fb.decode_boxes_from_grid(pmap, bmap_np, W16, H16, stride=16, score_thresh=th, nms_iou=0.35, max_dets=120)
            matched = set()
            for d in dets:
                bi, bov = -1, 0.30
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
            fn += len(gts) - len(matched)
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-12)
        return {
            "th": round(th, 2),
            "global_auroc": round(g_auc, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(pr, 4),
            "recall": round(rc, 4),
            "f1": round(f1, 4),
            "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        }

    sweep = [_score_at(t) for t in thresh_grid]
    best = max(sweep, key=lambda d: d["f1"])
    at_60 = next((d for d in sweep if abs(d["th"] - 0.60) < 1e-3), sweep[0])
    return best, at_60


def _measure_ms(model: nn.Module, in_ch: int, device: torch.device, H: int = 1408, W: int = 1920, runs: int = 20) -> float:
    model.eval()
    x = torch.randn(1, in_ch, H, W, device=device)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / runs
    return round(dt, 2)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp12h] Device: {device} | 2D FFT Spectral Channels (f1=0.015, f2=0.08) + dt={DT_FRAMES}", flush=True)
    em = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}

    print("[Exp12h] Estrazione tile 7ch [RGB + |Δgray| + S_low + S_mid + S_high] TRAIN_12 e VAL_6...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        tr_all = e11._merge(
            list(
                ex.map(
                    _worker_extract_tiles_7ch,
                    [
                        (i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 10, 5, 5, 42)
                        for i, vk in enumerate(e11.TRAIN_12)
                    ],
                )
            )
        )
        va_all = e11._merge(
            list(
                ex.map(
                    _worker_extract_tiles_7ch,
                    [
                        (i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 4, 4, 3, 999)
                        for i, vk in enumerate(e11.VAL_6)
                    ],
                )
            )
        )
    print(f"[Exp12h] Tile 7ch TRAIN={len(tr_all['X'])}, VAL={len(va_all['X'])}", flush=True)

    out_dir = EXP_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("S1_Syn2Pre_RGB_Spec", [0, 1, 2, 4, 5, 6], "sigmoid", out_dir / "spectral_S1_syn2pre_rgb.pt"),
        ("S2_Syn2Pre_RGB_TD_Spec", [0, 1, 2, 3, 4, 5, 6], "sigmoid", out_dir / "spectral_S2_syn2pre_td.pt"),
        ("S3_ReLU_RGB_TD_Spec", [0, 1, 2, 3, 4, 5, 6], "relu", out_dir / "spectral_S3_relu_td.pt"),
    ]

    results = []
    for name, ch_idx, act, pt_path in specs:
        torch.manual_seed(42)
        np.random.seed(42)
        in_ch = len(ch_idx)
        model = Syn2PreCNN4LSpectral(in_ch=in_ch, act=act, c1=32, c2=64)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n[Exp12h] === {name} | in_ch={in_ch} | act={act} | params={n_params:,} ===", flush=True)

        tr_c = _select_channels(tr_all, ch_idx)
        va_c = _select_channels(va_all, ch_idx)

        t0 = time.perf_counter()
        ab._train_model(model, tr_c, va_c, device, pos_weight=4.0, epochs=28, lr=3.0e-3, tag=f"{name}_pre")
        pre_best, _ = _eval_full_frames_spec(model, em, device, ch_idx)

        hn = _mine_hard_negatives_spec(model, em, device, ch_idx, max_per_vid=25)
        n_hn = len(hn["X"])
        tr_o = {k: np.concatenate([tr_c[k], hn[k]], axis=0) for k in ("X", "yo", "yb", "ym")}
        ab._train_model(model, tr_o, va_c, device, pos_weight=4.0, epochs=20, lr=1.2e-3, tag=name)
        best, th60 = _eval_full_frames_spec(model, em, device, ch_idx)
        ms = _measure_ms(model, in_ch, device)
        train_s = round(time.perf_counter() - t0, 1)

        torch.save(
            {
                "variant": name,
                "in_ch": in_ch,
                "ch_idx": ch_idx,
                "act": act,
                "dt_frames": DT_FRAMES,
                "params": int(n_params),
                "state_dict": model.state_dict(),
                "best_th": best["th"],
                "metrics": best,
            },
            pt_path,
        )
        row = {
            "name": name,
            "in_ch": in_ch,
            "act": act,
            "params": int(n_params),
            "ms_gpu": ms,
            "train_s": train_s,
            "n_hard_neg": int(n_hn),
            "pre_ohem_best": pre_best,
            "ohem_th60": th60,
            "ohem_best": best,
            "checkpoint": str(pt_path),
        }
        results.append(row)
        print(
            f"[Exp12h] {name}: best F1={best['f1']:.4f} @th={best['th']} "
            f"(TP={best['tp']}, FP={best['fp']}, FN={best['fn']}, P={best['precision']:.4f}, "
            f"R={best['recall']:.4f}, IoU={best['mean_iou']:.4f}, AUROC={best['global_auroc']:.4f}, "
            f"HN={n_hn}, {ms}ms)",
            flush=True,
        )

    out_json = out_dir / "spectral_experiment_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "device": str(device),
                "dt_frames": DT_FRAMES,
                "spectral_bands": {"f1": 0.015, "f2": 0.08, "channels": ["S_low", "S_mid", "S_high"]},
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\n[Exp12h] Salvato JSON: {out_json}", flush=True)


if __name__ == "__main__":
    main()
