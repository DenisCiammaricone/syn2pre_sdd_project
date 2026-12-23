"""Esperimento 12i: Full Fusion — Rimozione Ombre (Retinex) + TempDiff + Spettro 2D FFT.

Differenza rispetto a Exp 12h:
  In Exp 12h i 7 canali [R, G, B, |Δgray|, S_low, S_mid, S_high] erano calcolati sul
  frame RGB *grezzo* (con ombre statiche di alberi/edifici e ombre portate in movimento).
  In Exp 12i applichiamo PRIMA la rimozione ombre Retinex morbida (sigma=25, strength=0.75)
  sia a fr_curr che a fr_prev, poi calcoliamo TempDiff e i 3 canali spettrali 2D FFT
  sui frame depurati dalle ombre.

Stessa identica architettura (67,237 params), TRAIN_12 -> VAL_6, dt=6, pw=4.0, OHEM, seed=42:
  - F1_Syn2Pre_FullFusion : sigmoid (BipolarOS-compatibile)
  - F2_ReLU_FullFusion    : ReLU (baseline CNN classica a parità esatta di parametri)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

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
import run_shadow_protocol_experiment as sh  # noqa: E402
import run_spectral_experiment as sp  # noqa: E402
from diagnostics.data_loader import auroc_binary  # noqa: E402
from src.sdd_format import CLASS_TO_IDX, bbox_iou, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.video_io import VideoReader  # noqa: E402

DT_FRAMES = sp.DT_FRAMES


def make_7ch_full_fusion(fr_curr: np.ndarray, fr_prev: np.ndarray | None) -> np.ndarray:
    """Restituisce (H, W, 7) float32 = [R_ns, G_ns, B_ns, |Δgray_ns|, S_low_ns, S_mid_ns, S_high_ns]."""
    rgb_c = sh.remove_shadows_rgb(fr_curr)
    gc = 0.299 * rgb_c[..., 0] + 0.587 * rgb_c[..., 1] + 0.114 * rgb_c[..., 2]
    spec = sp.compute_spectral_channels(gc)
    if fr_prev is None or fr_prev.shape != fr_curr.shape:
        diff = np.zeros((fr_curr.shape[0], fr_curr.shape[1], 1), dtype=np.float32)
    else:
        rgb_p = sh.remove_shadows_rgb(fr_prev)
        gp = 0.299 * rgb_p[..., 0] + 0.587 * rgb_p[..., 1] + 0.114 * rgb_p[..., 2]
        diff = np.clip(np.abs(gc - gp), 0.0, 1.0)[..., None]
    return np.concatenate([rgb_c, diff, spec], axis=-1).astype(np.float32)


def _worker_extract_tiles_fusion(args):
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
            fr7 = make_7ch_full_fusion(fr_curr, fr_prev)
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


def _mine_hard_negatives_fusion(model, em: dict, device: torch.device, max_per_vid: int = 25) -> dict:
    model.eval()
    X_hn, yo_hn, yb_hn, ym_hn = [], [], [], []
    tile_sz = e11.TILE_SZ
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
        fr7 = make_7ch_full_fusion(fr_curr[:H16, :W16], fr_prev[:H16, :W16] if fr_prev is not None else None)
        x = torch.from_numpy(np.transpose(fr7, (2, 0, 1))).unsqueeze(0).to(device)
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
            X_hn.append(fr7[ty1:ty2, tx1:tx2])
            yo_hn.append(np.zeros((8, 8), dtype=np.float32))
            yb_hn.append(np.zeros((8, 8, 4), dtype=np.float32))
            ym_hn.append(np.zeros((8, 8), dtype=np.float32))
    return {
        "X": np.asarray(X_hn, dtype=np.float32) if X_hn else np.zeros((0, tile_sz, tile_sz, 7), dtype=np.float32),
        "yo": np.asarray(yo_hn, dtype=np.float32) if yo_hn else np.zeros((0, 8, 8), dtype=np.float32),
        "yb": np.asarray(yb_hn, dtype=np.float32) if yb_hn else np.zeros((0, 8, 8, 4), dtype=np.float32),
        "ym": np.asarray(ym_hn, dtype=np.float32) if ym_hn else np.zeros((0, 8, 8), dtype=np.float32),
    }


def _eval_full_frames_fusion(model, em: dict, device: torch.device, thresh_grid=None) -> tuple[dict, dict]:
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
        fr7 = make_7ch_full_fusion(fr_curr[:H16, :W16], fr_prev[:H16, :W16] if fr_prev is not None else None)
        x = torch.from_numpy(np.transpose(fr7, (2, 0, 1))).unsqueeze(0).to(device)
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


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp12i] Device: {device} | Full Fusion: ShadowRemoval + TempDiff(dt={DT_FRAMES}) + 2D FFT", flush=True)
    em = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}

    print("[Exp12i] Estrazione tile 7ch shadow-removed + spectral TRAIN_12 e VAL_6...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        tr_all = e11._merge(
            list(
                ex.map(
                    _worker_extract_tiles_fusion,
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
                    _worker_extract_tiles_fusion,
                    [
                        (i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 4, 4, 3, 999)
                        for i, vk in enumerate(e11.VAL_6)
                    ],
                )
            )
        )
    print(f"[Exp12i] Tile 7ch FullFusion TRAIN={len(tr_all['X'])}, VAL={len(va_all['X'])}", flush=True)

    out_dir = EXP_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("F1_Syn2Pre_FullFusion", "sigmoid", out_dir / "fusion_F1_syn2pre.pt"),
        ("F2_ReLU_FullFusion", "relu", out_dir / "fusion_F2_relu.pt"),
    ]

    results = []
    for name, act, pt_path in specs:
        torch.manual_seed(42)
        np.random.seed(42)
        model = sp.Syn2PreCNN4LSpectral(in_ch=7, act=act, c1=32, c2=64)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n[Exp12i] === {name} | in_ch=7 | act={act} | params={n_params:,} ===", flush=True)

        t0 = time.perf_counter()
        ab._train_model(model, tr_all, va_all, device, pos_weight=4.0, epochs=28, lr=3.0e-3, tag=f"{name}_pre")
        pre_best, _ = _eval_full_frames_fusion(model, em, device)

        hn = _mine_hard_negatives_fusion(model, em, device, max_per_vid=25)
        n_hn = len(hn["X"])
        tr_o = {k: np.concatenate([tr_all[k], hn[k]], axis=0) for k in ("X", "yo", "yb", "ym")}
        ab._train_model(model, tr_o, va_all, device, pos_weight=4.0, epochs=20, lr=1.2e-3, tag=name)
        best, th60 = _eval_full_frames_fusion(model, em, device)
        ms = sp._measure_ms(model, 7, device)
        train_s = round(time.perf_counter() - t0, 1)

        torch.save(
            {
                "variant": name,
                "in_ch": 7,
                "act": act,
                "shadow_removal": True,
                "spectral": True,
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
            "in_ch": 7,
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
            f"[Exp12i] {name}: best F1={best['f1']:.4f} @th={best['th']} "
            f"(TP={best['tp']}, FP={best['fp']}, FN={best['fn']}, P={best['precision']:.4f}, "
            f"R={best['recall']:.4f}, IoU={best['mean_iou']:.4f}, AUROC={best['global_auroc']:.4f}, "
            f"HN={n_hn}, {ms}ms)",
            flush=True,
        )

    out_json = out_dir / "full_fusion_experiment_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "device": str(device),
                "dt_frames": DT_FRAMES,
                "shadow_protocol": "Retinex_sigma25_str0.75",
                "spectral_bands": {"f1": 0.015, "f2": 0.08, "channels": ["S_low", "S_mid", "S_high"]},
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\n[Exp12i] Salvato JSON: {out_json}", flush=True)


if __name__ == "__main__":
    main()
