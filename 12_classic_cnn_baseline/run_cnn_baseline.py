"""Confronto diretto: CNN classiche PyTorch (da zero, zero pretraining) sugli stessi
identici tile `TRAIN_12` e sugli stessi 6 frame interi `VAL_6` dell'Esperimento 11.

Modelli confrontati:
  1. `ClassicCNN_Small_ReLU`   : stessa identica capacità di Exp 11 2L (~2.7k parametri),
                                 ma con `ReLU` in PyTorch.
  2. `ClassicCNN_Standard_4L`  : CNN standard 4 layer (3->32->64->128->64, Conv+BN+ReLU,
                                 ~120k parametri) addestrata da zero sullo stesso identico split.
"""
from __future__ import annotations

import json
import sys
import time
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

for p in (EXP11_DIR, ANN_DIR, DIAG_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import fcn_backprop as fb  # noqa: E402
import run_experiment as e11  # noqa: E402
from diagnostics.data_loader import auroc_binary  # noqa: E402
from src.sdd_format import CLASS_TO_IDX, bbox_iou, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.video_io import VideoReader  # noqa: E402


class SmallReLUFCN(nn.Module):
    """Exact capacity mirror of Exp 11 Backprop_2L_FCN (~2.7k params), using ReLU."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 12, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1)
        self.obj_head = nn.Conv2d(16, 1, kernel_size=1)
        self.box_head = nn.Conv2d(16, 4, kernel_size=1)
        nn.init.constant_(self.obj_head.bias, -2.0)
        with torch.no_grad():
            self.box_head.bias.copy_(torch.tensor([0.0, 0.0, float(np.log(34.0 / 64.0)), float(np.log(40.0 / 64.0))]))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.avg_pool2d(F.relu(self.conv1(x)), 2, 2)
        h = F.avg_pool2d(F.relu(self.conv2(h)), 2, 2)
        return self.obj_head(h)[:, 0], self.box_head(h).permute(0, 2, 3, 1)


class StandardCNN4L(nn.Module):
    """Standard 4-layer CNN with BatchNorm + ReLU + MaxPool (~120k params, stride 16)."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.obj_head = nn.Conv2d(64, 1, 1)
        self.box_head = nn.Conv2d(64, 4, 1)
        nn.init.constant_(self.obj_head.bias, -2.5)
        with torch.no_grad():
            self.box_head.bias.copy_(torch.tensor([0.0, 0.0, float(np.log(34.0 / 64.0)), float(np.log(40.0 / 64.0))]))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.obj_head(h)[:, 0], self.box_head(h).permute(0, 2, 3, 1)


def _train_torch(model: nn.Module, tr: dict, va: dict, device: torch.device, epochs: int = 35, lr: float = 2e-3, tag: str = "cnn") -> tuple[dict, float]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    X_tr = torch.from_numpy(np.transpose(tr["X"], (0, 3, 1, 2))).float()
    yo_tr = torch.from_numpy(tr["yo"]).float()
    yb_tr = torch.from_numpy(tr["yb"]).float()
    ym_tr = torch.from_numpy(tr["ym"]).float()
    X_va = torch.from_numpy(np.transpose(va["X"], (0, 3, 1, 2))).float().to(device)

    pos_w = torch.tensor(14.0, device=device)
    best_sc = -1.0
    best_state = None
    best_cm = None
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
            bce = F.binary_cross_entropy_with_logits(logits, yob, pos_weight=pos_w)
            n_pos = ymb.sum().clamp_min(1.0)
            bloss = (F.smooth_l1_loss(bpred, ybb, reduction="none", beta=0.25) * ymb.unsqueeze(-1)).sum() / (n_pos * 4.0)
            loss = bce + 1.5 * bloss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vl, _ = model(X_va)
                pv = torch.sigmoid(vl).cpu().numpy()
            cm = e11._cell_metrics(va["yo"], pv)
            sc = cm["cell_auroc"] + 0.5 * cm["best_cell_f1"]
            if sc > best_sc:
                best_sc = sc
                best_cm = cm
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{tag:22s}] ep={ep:2d}/{epochs} | VAL cell AUROC={cm['cell_auroc']*100:5.1f}% F1={cm['best_cell_f1']*100:5.1f}% (th={cm['best_thresh']:.2f})", flush=True)

    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    return best_cm, float(best_cm["best_thresh"]), int(n_params)


def _eval_full_frames(model: nn.Module, em: dict, device: torch.device, score_thresh: float) -> tuple[dict, dict]:
    model.eval()
    per_scene = {}
    tot_tp30 = tot_fp30 = tot_fn30 = 0
    all_ious30, all_yt, all_pp, times_ms = [], [], [], []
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
        t0 = time.perf_counter()
        with torch.no_grad():
            logits, bmap = model(x)
            pmap = torch.sigmoid(logits)[0].cpu().numpy()
            bmap_np = bmap[0].cpu().numpy()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)

        gts = [tuple(float(v) for v in r.box) for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
        yo_gt, _, _ = e11._encode_targets_for_tile(gts, pmap.shape[0], pmap.shape[1], stride=16)
        all_yt.append(yo_gt.ravel())
        all_pp.append(pmap.ravel())
        auc = float(auroc_binary((yo_gt.ravel() > 0.5).astype(int), pmap.ravel())) if yo_gt.sum() > 0 else 0.0

        dets = fb.decode_boxes_from_grid(pmap, bmap_np, W16, H16, stride=16, score_thresh=score_thresh, nms_iou=0.35, max_dets=120)
        tp = fp = 0; matched = set(); ious = []
        for d in dets:
            bi, bov = -1, 0.30
            for gi, g in enumerate(gts):
                if gi in matched: continue
                ov = bbox_iou(d["box"], g)
                if ov >= bov: bov, bi = ov, gi
            if bi >= 0: matched.add(bi); tp += 1; ious.append(bov)
            else: fp += 1
        fn = len(gts) - len(matched)
        tot_tp30 += tp; tot_fp30 += fp; tot_fn30 += fn; all_ious30.extend(ious)
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-12)
        per_scene[vk] = {"auroc": round(auc, 4), "tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 4), "iou": round(float(np.mean(ious)), 4) if ious else 0.0}

    pr = tot_tp30 / max(tot_tp30 + tot_fp30, 1)
    rc = tot_tp30 / max(tot_tp30 + tot_fn30, 1)
    f1 = 2 * pr * rc / max(pr + rc, 1e-12)
    g_auc = float(auroc_binary((np.concatenate(all_yt) > 0.5).astype(int), np.concatenate(all_pp)))
    return {
        "global_cell_auroc": round(g_auc, 4),
        "tp30": tot_tp30, "fp30": tot_fp30, "fn30": tot_fn30,
        "p30": round(pr, 4), "r30": round(rc, 4), "f1_30": round(f1, 4),
        "mean_iou30": round(float(np.mean(all_ious30)), 4) if all_ious30 else 0.0,
        "avg_ms_per_frame": round(float(np.mean(times_ms)), 1),
    }, per_scene


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Exp 12] Classic PyTorch CNN Baseline on EXACT Exp 11 Split (device={device}) ===", flush=True)

    from concurrent.futures import ProcessPoolExecutor
    em = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    tr_tasks = [(i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 6, 4, 3, 42) for i, vk in enumerate(e11.TRAIN_12)]
    va_tasks = [(i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 4, 4, 3, 999) for i, vk in enumerate(e11.VAL_6)]
    with ProcessPoolExecutor(max_workers=12) as ex:
        tr = e11._merge(list(ex.map(e11._worker_extract_tiles, tr_tasks)))
        va = e11._merge(list(ex.map(e11._worker_extract_tiles, va_tasks)))
    print(f"  TRAIN: {len(tr['X'])} tile | VAL: {len(va['X'])} tile", flush=True)

    results = {}
    for tag, model, lr, ep in (
        ("ClassicCNN_Small_ReLU", SmallReLUFCN(), 5e-3, 30),
        ("ClassicCNN_Standard_4L", StandardCNN4L(), 2e-3, 35),
    ):
        cm, th, n_p = _train_torch(model, tr, va, device, epochs=ep, lr=lr, tag=tag)
        ff, ps = _eval_full_frames(model, em, device, score_thresh=th)
        results[tag] = {"n_params": n_p, "tile_val": cm, "full_frame_val": ff, "per_scene": ps}
        print(
            f"  ==> {tag:22s} ({n_p:6d} params) | FF AUROC={ff['global_cell_auroc']*100:5.1f}% "
            f"| TP={ff['tp30']:2d} FP={ff['fp30']:3d} FN={ff['fn30']:2d} "
            f"| P={ff['p30']*100:4.1f}% R={ff['r30']*100:4.1f}% F1={ff['f1_30']*100:4.1f}% IoU={ff['mean_iou30']:.3f} | {ff['avg_ms_per_frame']}ms",
            flush=True,
        )

    out_p = EXP_DIR / "results" / "classic_cnn_val_results.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"device": str(device), "results": results}, indent=2), encoding="utf-8")
    print(f"[SAVED] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
