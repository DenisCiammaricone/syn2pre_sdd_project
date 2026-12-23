"""Esperimento 12d: Ablazione Kernel di Dimensione Maggiore (5x5, Dilated, Contesto 7x7).

Confronta in modo controllato (stessi dati TRAIN_12 -> VAL_6, stessa attivazione `sigmoid`
compatibile BipolarOS, stesso pos_weight=4.0 + OHEM, stesso seed=42):
  - A4_baseline_3x3     : 4 layer 3x3 (RF = 41 px, ~66k parametri)
  - L1_deep_5x5         : conv1/2=3x3, conv3/4=5x5 (RF = 65 px)
  - L2_deep_dilated_3x3 : conv1/2=3x3, conv3 d=2, conv4 d=3 (RF = 81 px, ~66k parametri)
  - L3_ctx_7x7_branch   : backbone 3x3 + ramo parallelo 7x7 a stride 16 (RF = 137 px)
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

import run_experiment as e11  # noqa: E402
import run_fp_reduction_ablation as ab  # noqa: E402
from src.sdd_format import discover_sdd_videos  # noqa: E402


class Syn2PreCNN4LVariant(nn.Module):
    """Variante controllata di Syn2PreCNN4L (sigmoid + MaxPool + BN) con kernel grandi o dilatati."""

    def __init__(self, variant: str, c1: int = 32, c2: int = 64, c_ctx: int = 16) -> None:
        super().__init__()
        self.variant = variant
        self.conv1 = nn.Conv2d(3, c1, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c1, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c1)
        self.pool1 = nn.MaxPool2d(2, 2)

        if variant == "A4_baseline_3x3":
            self.conv3 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
            self.conv4 = nn.Conv2d(c2, c2, 3, stride=1, padding=1, bias=False)
            head_ch = c2
        elif variant == "L1_deep_5x5":
            self.conv3 = nn.Conv2d(c1, c2, 5, stride=2, padding=2, bias=False)
            self.conv4 = nn.Conv2d(c2, c2, 5, stride=1, padding=2, bias=False)
            head_ch = c2
        elif variant == "L2_deep_dilated_3x3":
            self.conv3 = nn.Conv2d(c1, c2, 3, stride=2, padding=2, dilation=2, bias=False)
            self.conv4 = nn.Conv2d(c2, c2, 3, stride=1, padding=3, dilation=3, bias=False)
            head_ch = c2
        elif variant == "L3_ctx_7x7_branch":
            self.conv3 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
            self.conv4 = nn.Conv2d(c2, c2, 3, stride=1, padding=1, bias=False)
            self.ctx_conv = nn.Conv2d(c2, c_ctx, 7, stride=1, padding=3, bias=False)
            self.ctx_bn = nn.BatchNorm2d(c_ctx)
            head_ch = c2 + c_ctx
        else:
            raise ValueError(f"Unknown variant: {variant}")

        self.bn3 = nn.BatchNorm2d(c2)
        self.bn4 = nn.BatchNorm2d(c2)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.obj_head = nn.Conv2d(head_ch, 1, 1)
        self.box_head = nn.Conv2d(head_ch, 4, 1)
        nn.init.constant_(self.obj_head.bias, -2.5)
        with torch.no_grad():
            self.box_head.bias.copy_(
                torch.tensor([0.0, 0.0, float(np.log(34.0 / 64.0)), float(np.log(40.0 / 64.0))])
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.sigmoid(self.bn1(self.conv1(x)))
        h = self.pool1(torch.sigmoid(self.bn2(self.conv2(h))))
        h = torch.sigmoid(self.bn3(self.conv3(h)))
        h = self.pool2(torch.sigmoid(self.bn4(self.conv4(h))))
        if self.variant == "L3_ctx_7x7_branch":
            hc = torch.sigmoid(self.ctx_bn(self.ctx_conv(h)))
            h = torch.cat([h, hc], dim=1)
        return self.obj_head(h)[:, 0], self.box_head(h).permute(0, 2, 3, 1)


def _measure_ms(model: nn.Module, device: torch.device, H: int = 1408, W: int = 1920, runs: int = 20) -> float:
    model.eval()
    x = torch.randn(1, 3, H, W, device=device)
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
    print(f"[Exp12d] Device: {device}", flush=True)
    em = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}

    print("[Exp12d] Estrazione tile TRAIN_12 e VAL_6...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        tr_big = e11._merge(
            list(
                ex.map(
                    e11._worker_extract_tiles,
                    [
                        (i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 10, 5, 5, 42)
                        for i, vk in enumerate(e11.TRAIN_12)
                    ],
                )
            )
        )
        va = e11._merge(
            list(
                ex.map(
                    e11._worker_extract_tiles,
                    [
                        (i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 4, 4, 3, 999)
                        for i, vk in enumerate(e11.VAL_6)
                    ],
                )
            )
        )
    print(f"[Exp12d] Tile TRAIN={len(tr_big['X'])}, VAL={len(va['X'])}", flush=True)

    specs = [
        ("A4_baseline_3x3", 41),
        ("L1_deep_5x5", 65),
        ("L2_deep_dilated_3x3", 81),
        ("L3_ctx_7x7_branch", 137),
    ]

    results = []
    best_f1 = -1.0
    best_name = None
    best_pack = None

    for name, rf_px in specs:
        torch.manual_seed(42)
        np.random.seed(42)
        model = Syn2PreCNN4LVariant(name)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n[Exp12d] === {name} | params={n_params:,} | RF={rf_px}px ===", flush=True)

        t0 = time.perf_counter()
        ab._train_model(model, tr_big, va, device, pos_weight=4.0, epochs=28, lr=3.0e-3, tag=f"{name}_pre")
        pre_best, pre_th60 = ab._eval_full_frames_best_th(model, em, device)

        hn = ab._mine_hard_negatives(model, em, device, max_per_vid=25)
        n_hn = len(hn["X"])
        tr_o = {k: np.concatenate([tr_big[k], hn[k]], axis=0) for k in ("X", "yo", "yb", "ym")}
        ab._train_model(model, tr_o, va, device, pos_weight=4.0, epochs=20, lr=1.2e-3, tag=name)
        best, th60 = ab._eval_full_frames_best_th(model, em, device)
        ms = _measure_ms(model, device)
        train_s = round(time.perf_counter() - t0, 1)

        row = {
            "name": name,
            "rf_px": rf_px,
            "params": int(n_params),
            "ms_gpu": ms,
            "train_s": train_s,
            "n_hard_neg": int(n_hn),
            "pre_ohem_best": pre_best,
            "ohem_th60": th60,
            "ohem_best": best,
        }
        results.append(row)
        print(
            f"[Exp12d] {name}: best F1={best['f1']:.4f} @th={best['th']} "
            f"(TP={best['tp']}, FP={best['fp']}, FN={best['fn']}, P={best['precision']:.4f}, "
            f"R={best['recall']:.4f}, IoU={best['mean_iou']:.4f}, AUROC={best['global_auroc']:.4f}, "
            f"HN={n_hn}, {ms}ms)",
            flush=True,
        )
        if best["f1"] > best_f1:
            best_f1 = best["f1"]
            best_name = name
            best_pack = {"variant": name, "rf_px": rf_px, "state_dict": model.state_dict(), "best_th": best["th"], "metrics": best}

    out_dir = EXP_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "large_kernel_ablation_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"device": str(device), "results": results, "best_variant": best_name}, f, indent=2)
    print(f"\n[Exp12d] Salvato JSON: {out_json}", flush=True)

    if best_pack is not None:
        out_pt = out_dir / f"best_large_kernel_{best_name}.pt"
        torch.save(best_pack, out_pt)
        print(f"[Exp12d] Salvato best checkpoint: {out_pt} (F1={best_f1:.4f})", flush=True)


if __name__ == "__main__":
    main()
