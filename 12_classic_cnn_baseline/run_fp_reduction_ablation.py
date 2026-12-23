"""Esperimento 12c: Ablazione per Ridurre i Falsi Positivi della Syn²Pre CNN 4L.

Testa in modo controllato le migliorie diagnosticate (tutte 100% compatibili con
`BipolarOS`: `tanh` o `sigmoid` native a 2 testimoni + `MaxPool` + `BN` folded):
  - A0 : Baseline `Syn2Pre_CNN_4L_Tanh_32_64` (`490` tile, `pos_weight=14`, `th=0.60`)
  - A1 : Stesso modello A0 + **soglia calibrata** (sweep `th` su 0.60..0.97)
  - A2 : **`pos_weight=4.0`** (penalizza equamente i falsi positivi)
  - A3 : **`pos_weight=4.0` + Più dati (`~1,000` tile) + Hard Negative Mining (OHEM)**
         (raccoglie falsi positivi reali su frame interi `TRAIN_12`: alberi, pali, ombre, tetti!)
  - A4 : **`sigmoid` nativa `BipolarOS`** (`plus=[+1,0]`, spenge lo sfondo vicino a 0!)
         con `pos_weight=4.0` + dati estesi + Hard Negative Mining.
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
import torch.nn.functional as F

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
import run_cnn_baseline as cb  # noqa: E402
import run_experiment as e11  # noqa: E402
from diagnostics.data_loader import auroc_binary  # noqa: E402
from src.sdd_format import CLASS_TO_IDX, bbox_iou, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.video_io import VideoReader  # noqa: E402


class Syn2PreCNN4L(nn.Module):
    """4-layer CNN using Syn²Pre-native activations (`tanh` or `sigmoid`) + `MaxPool` + `BN`."""

    def __init__(self, act: str = "tanh", c1: int = 32, c2: int = 64) -> None:
        super().__init__()
        assert act in ("tanh", "sigmoid")
        self.act_name = act
        self.conv1 = nn.Conv2d(3, c1, 3, stride=2, padding=1, bias=False)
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
            self.box_head.bias.copy_(torch.tensor([0.0, 0.0, float(np.log(34.0 / 64.0)), float(np.log(40.0 / 64.0))]))

    def _act(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(z) if self.act_name == "tanh" else torch.sigmoid(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._act(self.bn1(self.conv1(x)))
        h = self.pool1(self._act(self.bn2(self.conv2(h))))
        h = self._act(self.bn3(self.conv3(h)))
        h = self.pool2(self._act(self.bn4(self.conv4(h))))
        return self.obj_head(h)[:, 0], self.box_head(h).permute(0, 2, 3, 1)


def _train_model(
    model: nn.Module,
    tr: dict,
    va: dict,
    device: torch.device,
    *,
    pos_weight: float = 4.0,
    epochs: int = 35,
    lr: float = 2.5e-3,
    tag: str = "m",
) -> None:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    X_tr = torch.from_numpy(np.transpose(tr["X"], (0, 3, 1, 2))).float()
    yo_tr = torch.from_numpy(tr["yo"]).float()
    yb_tr = torch.from_numpy(tr["yb"]).float()
    ym_tr = torch.from_numpy(tr["ym"]).float()
    X_va = torch.from_numpy(np.transpose(va["X"], (0, 3, 1, 2))).float().to(device)

    pw = torch.tensor(float(pos_weight), device=device)
    best_sc = -1.0
    best_state = None
    bs = 32
    N = len(X_tr)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            xb = X_tr[idx].to(device)
            yob = yo_tr[idx].to(device)
            ybb = yb_tr[idx].to(device)
            ymb = ym_tr[idx].to(device)
            opt.zero_grad()
            logits, bpred = model(xb)
            bce = F.binary_cross_entropy_with_logits(logits, yob, pos_weight=pw)
            n_pos = ymb.sum().clamp_min(1.0)
            bloss = (F.smooth_l1_loss(bpred, ybb, reduction="none", beta=0.25) * ymb.unsqueeze(-1)).sum() / (n_pos * 4.0)
            loss = bce + 1.5 * bloss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 7 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                pv = torch.sigmoid(model(X_va)[0]).cpu().numpy()
            cm = e11._cell_metrics(va["yo"], pv)
            sc = cm["cell_auroc"] + 0.5 * cm["best_cell_f1"]
            if sc > best_sc:
                best_sc = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)


def _mine_hard_negatives(model: nn.Module, em: dict, device: torch.device, max_per_vid: int = 22) -> dict:
    """Scan real full TRAIN_12 frames and collect highest-scoring FALSE POSITIVE 128×128 tiles."""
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
            fr = vr.read_frame(fidx)
        if fr is None:
            continue
        H, W = fr.shape[:2]
        H16, W16 = (H // 16) * 16, (W // 16) * 16
        fr_raw = fr[:H16, :W16]
        x = torch.from_numpy(np.transpose(fr_raw.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(device)
        with torch.no_grad():
            pmap = torch.sigmoid(model(x)[0])[0].cpu().numpy()

        gts = [tuple(float(v) for v in r.box) for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
        # Mask out GT centers (plus 24px buffer)
        fp_map = pmap.copy()
        gh, gw = fp_map.shape
        for (x1, y1, x2, y2) in gts:
            r0 = max(0, int((y1 - 24) // 16))
            r1 = min(gh, int((y2 + 24) // 16) + 1)
            c0 = max(0, int((x1 - 24) // 16))
            c1 = min(gw, int((x2 + 24) // 16) + 1)
            fp_map[r0:r1, c0:c1] = -1.0

        # Pick top distinct hard-negative locations
        order = np.argsort(-fp_map.ravel())
        picked_xy = []
        for idx in order:
            if len(picked_xy) >= max_per_vid:
                break
            r, c = divmod(int(idx), gw)
            if fp_map[r, c] < 0.25:
                break
            cx, cy = (c + 0.5) * 16.0, (r + 0.5) * 16.0
            if any(abs(cx - px) < 72 and abs(cy - py) < 72 for (px, py) in picked_xy):
                continue
            tx1 = int(np.clip(cx - tile_sz * 0.5, 0, W16 - tile_sz))
            ty1 = int(np.clip(cy - tile_sz * 0.5, 0, H16 - tile_sz))
            tx2, ty2 = tx1 + tile_sz, ty1 + tile_sz
            # Double-check no GT center falls inside the tile
            if any(tx1 <= 0.5 * (x1 + x2) < tx2 and ty1 <= 0.5 * (y1 + y2) < ty2 for (x1, y1, x2, y2) in gts):
                continue
            picked_xy.append((cx, cy))
            tile = fr_raw[ty1:ty2, tx1:tx2]
            X_hn.append(tile.astype(np.float64) / 255.0)
            yo_hn.append(np.zeros((8, 8), dtype=np.float64))
            yb_hn.append(np.zeros((8, 8, 4), dtype=np.float64))
            ym_hn.append(np.zeros((8, 8), dtype=np.float64))
    return {
        "X": np.asarray(X_hn, dtype=np.float64),
        "yo": np.asarray(yo_hn, dtype=np.float64),
        "yb": np.asarray(yb_hn, dtype=np.float64),
        "ym": np.asarray(ym_hn, dtype=np.float64),
    }


def _eval_full_frames_best_th(model: nn.Module, em: dict, device: torch.device, thresh_grid=None) -> tuple[dict, dict]:
    """Evaluate once on full VAL_6 frames and return both fixed th=0.60 and best-F1 threshold."""
    if thresh_grid is None:
        thresh_grid = [0.30, 0.40, 0.50, 0.60, 0.68, 0.75, 0.82, 0.88, 0.92, 0.95]
    model.eval()
    cached_frames = []
    all_yt, all_pp = [], []
    for vk in e11.VAL_6:
        entry = em[vk]
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        by_f = group_by_frame(rows, include_lost=False)
        with VideoReader(entry.video_path) as vr:
            avail = sorted(by_f.keys())
            fidx = avail[len(avail) // 2]
            fr = vr.read_frame(fidx)
        H, W = fr.shape[:2]
        H16, W16 = (H // 16) * 16, (W // 16) * 16
        fr_raw = fr[:H16, :W16]
        x = torch.from_numpy(np.transpose(fr_raw.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(device)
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
                    if gi in matched: continue
                    ov = bbox_iou(d["box"], g)
                    if ov >= bov: bov, bi = ov, gi
                if bi >= 0: matched.add(bi); tp += 1; ious.append(bov)
                else: fp += 1
            fn += len(gts) - len(matched)
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-12)
        return {
            "th": round(th, 2), "global_auroc": round(g_auc, 4),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4),
            "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        }

    sweep = [_score_at(t) for t in thresh_grid]
    best = max(sweep, key=lambda d: d["f1"])
    at_60 = next((d for d in sweep if abs(d["th"] - 0.60) < 1e-3), sweep[0])
    return best, at_60


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Exp 12c] Ablazione Riduzione Falsi Positivi — Syn²Pre CNN 4L (device={device}) ===", flush=True)

    em = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    with ProcessPoolExecutor(max_workers=12) as ex:
        tr_small = e11._merge(list(ex.map(e11._worker_extract_tiles, [(i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 6, 4, 3, 42) for i, vk in enumerate(e11.TRAIN_12)])))
        tr_big = e11._merge(list(ex.map(e11._worker_extract_tiles, [(i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 10, 5, 5, 42) for i, vk in enumerate(e11.TRAIN_12)])))
        va = e11._merge(list(ex.map(e11._worker_extract_tiles, [(i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 4, 4, 3, 999) for i, vk in enumerate(e11.VAL_6)])))
    print(f"  TRAIN_small={len(tr_small['X'])} tile | TRAIN_big={len(tr_big['X'])} tile | VAL={len(va['X'])} tile", flush=True)

    results = {}

    # A0 / A1: Baseline tanh, pos_weight=14, 490 tiles -> check th=0.60 vs calibrated best th
    m0 = Syn2PreCNN4L(act="tanh", c1=32, c2=64)
    _train_model(m0, tr_small, va, device, pos_weight=14.0, epochs=35, lr=2.5e-3, tag="A0_tanh_pw14")
    b0, at60 = _eval_full_frames_best_th(m0, em, device)
    results["A0_tanh_pw14_th60"] = at60
    results["A1_tanh_pw14_bestTh"] = b0
    print(f"  A0 (tanh, pw=14, th=0.60): AUROC={at60['global_auroc']*100:5.1f}% | TP={at60['tp']:2d} FP={at60['fp']:3d} P={at60['precision']*100:4.1f}% R={at60['recall']*100:4.1f}% F1={at60['f1']*100:4.1f}%", flush=True)
    print(f"  A1 (tanh, pw=14, th={b0['th']:.2f}): AUROC={b0['global_auroc']*100:5.1f}% | TP={b0['tp']:2d} FP={b0['fp']:3d} P={b0['precision']*100:4.1f}% R={b0['recall']*100:4.1f}% F1={b0['f1']*100:4.1f}% IoU={b0['mean_iou']:.3f}", flush=True)

    # A2: tanh, pos_weight=4.0 (less aggressive FP penalty!)
    m2 = Syn2PreCNN4L(act="tanh", c1=32, c2=64)
    _train_model(m2, tr_small, va, device, pos_weight=4.0, epochs=35, lr=2.5e-3, tag="A2_tanh_pw4")
    b2, _ = _eval_full_frames_best_th(m2, em, device)
    results["A2_tanh_pw4_bestTh"] = b2
    print(f"  A2 (tanh, pw=4,  th={b2['th']:.2f}): AUROC={b2['global_auroc']*100:5.1f}% | TP={b2['tp']:2d} FP={b2['fp']:3d} P={b2['precision']*100:4.1f}% R={b2['recall']*100:4.1f}% F1={b2['f1']*100:4.1f}% IoU={b2['mean_iou']:.3f}", flush=True)

    # A3: tanh, pos_weight=4.0 + TRAIN_big + Hard Negative Mining (OHEM)!
    m3 = Syn2PreCNN4L(act="tanh", c1=32, c2=64)
    _train_model(m3, tr_big, va, device, pos_weight=4.0, epochs=28, lr=2.5e-3, tag="A3_pre")
    hn = _mine_hard_negatives(m3, em, device, max_per_vid=25)
    print(f"  [OHEM] Hard negatives estratti su TRAIN_12: {len(hn['X'])} tile falsi positivi reali", flush=True)
    tr_ohem = {k: np.concatenate([tr_big[k], hn[k]], axis=0) for k in ("X", "yo", "yb", "ym")}
    _train_model(m3, tr_ohem, va, device, pos_weight=4.0, epochs=20, lr=1.0e-3, tag="A3_tanh_OHEM")
    b3, _ = _eval_full_frames_best_th(m3, em, device)
    results["A3_tanh_big_OHEM"] = b3
    print(f"  A3 (tanh, big+OHEM, th={b3['th']:.2f}): AUROC={b3['global_auroc']*100:5.1f}% | TP={b3['tp']:2d} FP={b3['fp']:3d} P={b3['precision']*100:4.1f}% R={b3['recall']*100:4.1f}% F1={b3['f1']*100:4.1f}% IoU={b3['mean_iou']:.3f}", flush=True)

    # A4: SIGMOID (native BipolarOS activation [0,1]!) + pos_weight=4.0 + TRAIN_big + OHEM!
    m4 = Syn2PreCNN4L(act="sigmoid", c1=32, c2=64)
    _train_model(m4, tr_big, va, device, pos_weight=4.0, epochs=28, lr=3.0e-3, tag="A4_pre")
    hn4 = _mine_hard_negatives(m4, em, device, max_per_vid=25)
    tr_ohem4 = {k: np.concatenate([tr_big[k], hn4[k]], axis=0) for k in ("X", "yo", "yb", "ym")}
    _train_model(m4, tr_ohem4, va, device, pos_weight=4.0, epochs=20, lr=1.2e-3, tag="A4_sig_OHEM")
    b4, _ = _eval_full_frames_best_th(m4, em, device)
    results["A4_sigmoid_big_OHEM"] = b4
    print(f"  A4 (sigmoid, big+OHEM, th={b4['th']:.2f}): AUROC={b4['global_auroc']*100:5.1f}% | TP={b4['tp']:2d} FP={b4['fp']:3d} P={b4['precision']*100:4.1f}% R={b4['recall']*100:4.1f}% F1={b4['f1']*100:4.1f}% IoU={b4['mean_iou']:.3f}", flush=True)

    # Reference: ClassicCNN_Standard_4L trained on the SAME tr_big + OHEM for fair comparison!
    m_re = cb.StandardCNN4L()
    _train_model(m_re, tr_ohem, va, device, pos_weight=4.0, epochs=35, lr=2.0e-3, tag="REF_ReLU_OHEM")
    b_re, _ = _eval_full_frames_best_th(m_re, em, device)
    results["REF_ReLU_big_OHEM"] = b_re
    print(f"  REF (ReLU, big+OHEM, th={b_re['th']:.2f}): AUROC={b_re['global_auroc']*100:5.1f}% | TP={b_re['tp']:2d} FP={b_re['fp']:3d} P={b_re['precision']*100:4.1f}% R={b_re['recall']*100:4.1f}% F1={b_re['f1']*100:4.1f}% IoU={b_re['mean_iou']:.3f}", flush=True)

    out_p = EXP_DIR / "results" / "fp_reduction_ablation_results.json"
    out_p.write_text(json.dumps({"elapsed_sec": round(time.perf_counter() - t0, 1), "results": results}, indent=2), encoding="utf-8")
    print(f"\n[COMPLETATO in {time.perf_counter()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
