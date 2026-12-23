"""Esperimento 12b: Scala la CNN Syn²Pre-compatibile a 4 layer (`~66k` parametri).

Usa ESATTAMENTE la stessa architettura di `ClassicCNN_Standard_4L`:
  3 -> 32(s=2) -> 32(s=1) -> MaxPool(2) -> 64(s=2) -> 64(s=1) -> MaxPool(2) -> 1×1 head
ma con attivazione **`tanh`** (attivazione nativa esatta a 2 testimoni di `BipolarOS`)
e **`MaxPool`** (operatore nativo `Core.choose` di `Syn²Pre`).

Al termine del training:
  1. Ripiega (`fold`) algebricamente ogni `BatchNorm2d` dentro `(K, b)` del `Conv2d`
     precedente (trasformazione affine ESATTA: nessuna approssimazione!).
  2. Esporta i filtri di `Conv1` dentro `BipolarOS` come `Instruction` a 2 testimoni
     (`tanh`) e verifica l'equivalenza numerica esatta con `BipolarOS.execute(...)`.
  3. Valuta su tutti e 6 i frame interi originali `VAL_6` (~1400×1900, zero preprocessing).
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
WORKSPACE_ROOT = next((p for p in _HERE.parents if (p / "synpre" / "core.py").is_file()), PROJ_ROOT.parents[1])

for p in (WORKSPACE_ROOT, EXP11_DIR, EXP_DIR, ANN_DIR, DIAG_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synpre.core import Instruction  # noqa: E402
from synpre.os import BipolarOS  # noqa: E402
import run_cnn_baseline as cb  # noqa: E402
import run_experiment as e11  # noqa: E402
from src.sdd_format import discover_sdd_videos  # noqa: E402


class Syn2PreCNN4LTanh(nn.Module):
    """Exact 4-layer mirror of ClassicCNN_Standard_4L using Syn²Pre-native `tanh` + `MaxPool`."""

    def __init__(self, c1: int = 32, c2: int = 64) -> None:
        super().__init__()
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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.bn1(self.conv1(x)))
        h = self.pool1(torch.tanh(self.bn2(self.conv2(h))))
        h = torch.tanh(self.bn3(self.conv3(h)))
        h = self.pool2(torch.tanh(self.bn4(self.conv4(h))))
        return self.obj_head(h)[:, 0], self.box_head(h).permute(0, 2, 3, 1)


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    """Algebraically fold BatchNorm2d into Conv2d -> exact (K_fold, b_fold) for BipolarOS."""
    W = conv.weight.detach().double().cpu().numpy()  # (C_out, C_in, kh, kw)
    gamma = bn.weight.detach().double().cpu().numpy()
    beta = bn.bias.detach().double().cpu().numpy()
    mean = bn.running_mean.detach().double().cpu().numpy()
    var = bn.running_var.detach().double().cpu().numpy()
    eps = float(bn.eps)
    inv_std = gamma / np.sqrt(var + eps)
    W_fold = W * inv_std[:, None, None, None]
    b_raw = conv.bias.detach().double().cpu().numpy() if conv.bias is not None else np.zeros(W.shape[0], dtype=np.float64)
    b_fold = (b_raw - mean) * inv_std + beta
    # Return (C_out, kh, kw, C_in) matching Syn²Pre patch flattening order
    return np.transpose(W_fold, (0, 2, 3, 1)), b_fold


def verify_bipolar_os_conv1_exact(K: np.ndarray, b: np.ndarray, sample_hwc: np.ndarray, model: Syn2PreCNN4LTanh, device: torch.device) -> tuple[float, int]:
    """Install folded Conv1 (32 filters) into BipolarOS and verify live tanh equivalence."""
    os_inst = BipolarOS()
    names = []
    for fi in range(K.shape[0]):
        kv = K[fi].ravel()
        bv = float(b[fi])
        fname = f"syn2pre4l.c1.f{fi}"
        os_inst.install(Instruction(
            name=fname,
            minus=np.vstack([kv, -kv]),
            plus=np.asarray([[1.0], [-1.0]], dtype=np.float64),
            symbols=["+k", "-k"],
            mass=np.array([1.0, 1.0], dtype=np.float64),
            cost=np.array([max(0.0, -4.0 * bv), max(0.0, 4.0 * bv)], dtype=np.float64),
            provenance={"type": "folded_conv_bn_tanh_4l", "bias": bv},
        ))
        names.append(fname)

    model.eval()
    x_t = torch.from_numpy(np.transpose(sample_hwc, (2, 0, 1))).float().unsqueeze(0).to(device)
    with torch.no_grad():
        ref = torch.tanh(model.bn1(model.conv1(x_t)))[0].cpu().numpy()  # (C, Oh, Ow)

    xp = np.pad(sample_hwc.astype(np.float64), ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
    max_err = 0.0
    for r in (0, 8, 16):
        for c in (0, 8, 16):
            patch = xp[r * 2 : r * 2 + 3, c * 2 : c * 2 + 3, :].ravel().tolist()
            for fi, fn in enumerate(names):
                val = float(os_inst.execute(fn, minus=patch, temperature=1.0, mode="exact")["plus"][0])
                max_err = max(max_err, abs(val - float(ref[fi, r, c])))
    return float(max_err), int(os_inst.core.ticks)


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Exp 12b] Scaled Syn²Pre-Compatible 4L Tanh CNN (device={device}) ===", flush=True)

    em = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    tr_tasks = [(i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 6, 4, 3, 42) for i, vk in enumerate(e11.TRAIN_12)]
    va_tasks = [(i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 4, 4, 3, 999) for i, vk in enumerate(e11.VAL_6)]
    with ProcessPoolExecutor(max_workers=12) as ex:
        tr = e11._merge(list(ex.map(e11._worker_extract_tiles, tr_tasks)))
        va = e11._merge(list(ex.map(e11._worker_extract_tiles, va_tasks)))
    print(f"  TRAIN: {len(tr['X'])} tile | VAL: {len(va['X'])} tile", flush=True)

    results = {}
    for tag, c1, c2, lr, ep in (
        ("Syn2Pre_CNN_4L_Tanh_32_64", 32, 64, 2.5e-3, 40),
        ("Syn2Pre_CNN_4L_Tanh_48_96", 48, 96, 2.0e-3, 40),
    ):
        model = Syn2PreCNN4LTanh(c1=c1, c2=c2)
        cm, th, n_p = cb._train_torch(model, tr, va, device, epochs=ep, lr=lr, tag=tag)
        ff, ps = cb._eval_full_frames(model, em, device, score_thresh=th)
        K1_f, b1_f = fold_conv_bn(model.conv1, model.bn1)
        eq_err, ticks = verify_bipolar_os_conv1_exact(K1_f, b1_f, va["X"][0], model, device)
        results[tag] = {
            "n_params": n_p,
            "tile_val": cm,
            "full_frame_val": ff,
            "per_scene": ps,
            "bipolar_os_conv1_max_err": eq_err,
            "bipolar_os_verify_ticks": ticks,
        }
        print(
            f"  ==> {tag:26s} ({n_p:6d} params) | FF AUROC={ff['global_cell_auroc']*100:5.1f}% "
            f"| TP={ff['tp30']:2d} FP={ff['fp30']:3d} FN={ff['fn30']:2d} "
            f"| P={ff['p30']*100:4.1f}% R={ff['r30']*100:4.1f}% F1={ff['f1_30']*100:4.1f}% IoU={ff['mean_iou30']:.3f} "
            f"| {ff['avg_ms_per_frame']}ms | BipolarOS err={eq_err:.2e}",
            flush=True,
        )

    out_p = EXP_DIR / "results" / "scaled_syn2pre_cnn_results.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"device": str(device), "elapsed_sec": round(time.perf_counter() - t0, 1), "results": results}, indent=2), encoding="utf-8")
    print(f"[SAVED in {time.perf_counter()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
