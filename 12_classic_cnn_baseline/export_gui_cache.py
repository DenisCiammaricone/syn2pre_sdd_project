"""Addestra rapidamente A3 (tanh+OHEM), A4 (sigmoid+OHEM) e REF (ReLU+OHEM) su GPU e
salva le predizioni dense sui 6 frame interi `VAL_6` per la GUI online (`:8808`).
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

import run_cnn_baseline as cb  # noqa: E402
import run_experiment as e11  # noqa: E402
import run_fp_reduction_ablation as ab  # noqa: E402
from src.sdd_format import discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.video_io import VideoReader  # noqa: E402


def _predict_val_frames(model: torch.nn.Module, em: dict, device: torch.device) -> dict:
    model.eval()
    out = {}
    for vk in e11.VAL_6:
        entry = em[vk]
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        by_f = group_by_frame(rows, include_lost=False)
        avail = sorted(by_f.keys())
        fidx = avail[len(avail) // 2]
        with VideoReader(entry.video_path) as vr:
            fr = vr.read_frame(fidx)
        H, W = fr.shape[:2]
        H16, W16 = (H // 16) * 16, (W // 16) * 16
        fr_raw = fr[:H16, :W16]
        x = torch.from_numpy(np.transpose(fr_raw.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, bmap = model(x)
            pmap = torch.sigmoid(logits)[0].cpu().numpy()
            bmap_np = bmap[0].cpu().numpy()
        out[vk] = {
            "p_map": np.round(pmap, 3).tolist(),
            "box_map": np.round(bmap_np, 3).tolist(),
            "gh": int(pmap.shape[0]),
            "gw": int(pmap.shape[1]),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ExportGUICache] device={device}", flush=True)

    em = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    with ProcessPoolExecutor(max_workers=12) as ex:
        tr_big = e11._merge(list(ex.map(e11._worker_extract_tiles, [(i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 10, 5, 5, 42) for i, vk in enumerate(e11.TRAIN_12)])))
        va = e11._merge(list(ex.map(e11._worker_extract_tiles, [(i, vk, str(em[vk].video_path), str(em[vk].annotations_path), 4, 4, 3, 999) for i, vk in enumerate(e11.VAL_6)])))

    cache = {"models": {}, "default_thresholds": {}}

    # A3: tanh + big + OHEM
    m3 = ab.Syn2PreCNN4L(act="tanh", c1=32, c2=64)
    ab._train_model(m3, tr_big, va, device, pos_weight=4.0, epochs=28, lr=2.5e-3, tag="A3_pre")
    hn3 = ab._mine_hard_negatives(m3, em, device, max_per_vid=25)
    tr_ohem3 = {k: np.concatenate([tr_big[k], hn3[k]], axis=0) for k in ("X", "yo", "yb", "ym")}
    ab._train_model(m3, tr_ohem3, va, device, pos_weight=4.0, epochs=20, lr=1.0e-3, tag="A3")
    b3, _ = ab._eval_full_frames_best_th(m3, em, device)
    cache["models"]["syn2pre_4l_tanh_ohem"] = _predict_val_frames(m3, em, device)
    cache["default_thresholds"]["syn2pre_4l_tanh_ohem"] = float(b3["th"])
    print(f"  A3 tanh+OHEM: F1={b3['f1']*100:.1f}% TP={b3['tp']} FP={b3['fp']} th={b3['th']}", flush=True)

    # A4: sigmoid (native BipolarOS) + big + OHEM
    m4 = ab.Syn2PreCNN4L(act="sigmoid", c1=32, c2=64)
    ab._train_model(m4, tr_big, va, device, pos_weight=4.0, epochs=28, lr=3.0e-3, tag="A4_pre")
    hn4 = ab._mine_hard_negatives(m4, em, device, max_per_vid=25)
    tr_ohem4 = {k: np.concatenate([tr_big[k], hn4[k]], axis=0) for k in ("X", "yo", "yb", "ym")}
    ab._train_model(m4, tr_ohem4, va, device, pos_weight=4.0, epochs=20, lr=1.2e-3, tag="A4")
    b4, _ = ab._eval_full_frames_best_th(m4, em, device)
    cache["models"]["syn2pre_4l_sigmoid_ohem"] = _predict_val_frames(m4, em, device)
    cache["default_thresholds"]["syn2pre_4l_sigmoid_ohem"] = float(b4["th"])
    print(f"  A4 sig+OHEM : F1={b4['f1']*100:.1f}% TP={b4['tp']} FP={b4['fp']} th={b4['th']}", flush=True)

    # REF: ReLU + big + OHEM
    mr = cb.StandardCNN4L()
    ab._train_model(mr, tr_ohem3, va, device, pos_weight=4.0, epochs=35, lr=2.0e-3, tag="REF")
    br, _ = ab._eval_full_frames_best_th(mr, em, device)
    cache["models"]["classic_4l_relu_ohem"] = _predict_val_frames(mr, em, device)
    cache["default_thresholds"]["classic_4l_relu_ohem"] = float(br["th"])
    print(f"  REF ReLU    : F1={br['f1']*100:.1f}% TP={br['tp']} FP={br['fp']} th={br['th']}", flush=True)

    out_p = EXP_DIR / "results" / "exp12c_gui_cache.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(cache), encoding="utf-8")
    print(f"[SAVED {out_p.stat().st_size/1024/1024:.2f} MB in {time.perf_counter()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
