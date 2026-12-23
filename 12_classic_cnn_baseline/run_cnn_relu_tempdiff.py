"""Esperimento 12f: Classic CNN (ReLU) con 4° canale TempDiff — stessa identica architettura
e numero di parametri (66,373) del miglior modello Syn²Pre `T1_3x3_tempdiff`.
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
import run_temporal_diff_experiment as td  # noqa: E402
from src.sdd_format import discover_sdd_videos  # noqa: E402


class ClassicCNN4LReLUTempDiff(nn.Module):
    """Identica a Syn2PreCNN4LTempDiff (T1_3x3_tempdiff, 66,373 params) ma con ReLU classica."""

    def __init__(self, in_ch: int = 4, c1: int = 32, c2: int = 64) -> None:
        super().__init__()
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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.relu(self.bn1(self.conv1(x)))
        h = self.pool1(torch.relu(self.bn2(self.conv2(h))))
        h = torch.relu(self.bn3(self.conv3(h)))
        h = self.pool2(torch.relu(self.bn4(self.conv4(h))))
        return self.obj_head(h)[:, 0], self.box_head(h).permute(0, 2, 3, 1)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp12f] Device: {device} | dt={td.DT_FRAMES} frame | activation=ReLU", flush=True)
    em = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}

    print("[Exp12f] Estrazione tile 4-canali [RGB + |Δgray|] TRAIN_12 e VAL_6...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        tr_big = e11._merge(
            list(
                ex.map(
                    td._worker_extract_tiles_4ch,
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
                    td._worker_extract_tiles_4ch,
                    [
                        (i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 4, 4, 3, 999)
                        for i, vk in enumerate(e11.VAL_6)
                    ],
                )
            )
        )
    print(f"[Exp12f] Tile 4ch TRAIN={len(tr_big['X'])}, VAL={len(va['X'])}", flush=True)

    torch.manual_seed(42)
    np.random.seed(42)
    model = ClassicCNN4LReLUTempDiff(in_ch=4, c1=32, c2=64)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Exp12f] ClassicCNN_4L_ReLU_TempDiff | params={n_params:,} | RF=41px | in_ch=4", flush=True)

    t0 = time.perf_counter()
    ab._train_model(model, tr_big, va, device, pos_weight=4.0, epochs=28, lr=3.0e-3, tag="ReLU_TD_pre")
    pre_best, pre_th60 = td._eval_full_frames_4ch(model, em, device)

    hn = td._mine_hard_negatives_4ch(model, em, device, max_per_vid=25)
    n_hn = len(hn["X"])
    tr_o = {k: np.concatenate([tr_big[k], hn[k]], axis=0) for k in ("X", "yo", "yb", "ym")}
    ab._train_model(model, tr_o, va, device, pos_weight=4.0, epochs=20, lr=1.2e-3, tag="ReLU_TD")
    best, th60 = td._eval_full_frames_4ch(model, em, device)
    ms = td._measure_ms(model, device)
    train_s = round(time.perf_counter() - t0, 1)

    out_dir = EXP_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / "cnn_relu_T1_3x3.pt"
    torch.save(
        {
            "variant": "ClassicCNN_4L_ReLU_TempDiff",
            "dt_frames": td.DT_FRAMES,
            "in_ch": 4,
            "rf_px": 41,
            "params": int(n_params),
            "state_dict": model.state_dict(),
            "best_th": best["th"],
            "metrics": best,
        },
        pt_path,
    )
    out = {
        "name": "ClassicCNN_4L_ReLU_TempDiff",
        "activation": "relu",
        "rf_px": 41,
        "in_ch": 4,
        "dt_frames": td.DT_FRAMES,
        "params": int(n_params),
        "ms_gpu": ms,
        "train_s": train_s,
        "n_hard_neg": int(n_hn),
        "pre_ohem_best": pre_best,
        "ohem_th60": th60,
        "ohem_best": best,
        "checkpoint": str(pt_path),
    }
    out_json = out_dir / "cnn_relu_tempdiff_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(
        f"[Exp12f] ClassicCNN_4L_ReLU_TempDiff: best F1={best['f1']:.4f} @th={best['th']} "
        f"(TP={best['tp']}, FP={best['fp']}, FN={best['fn']}, P={best['precision']:.4f}, "
        f"R={best['recall']:.4f}, IoU={best['mean_iou']:.4f}, AUROC={best['global_auroc']:.4f}, "
        f"HN={n_hn}, {ms}ms)",
        flush=True,
    )
    print(f"[Exp12f] Salvato JSON: {out_json}", flush=True)


if __name__ == "__main__":
    main()
