"""GUI Web Online Interattiva (con VIDEO LIVE) per i Kernel Convoluzionali Appresi (Exp 10, 11 & 12c).

- **Tab 1 — Video Live Raw-Frame Detection (`60` frame reali `stride=6` per ognuno dei 6 video `VAL`)**:
    * Streaming JPEG LRU-cached + **Play / Pause** + scrubber frame + `◀ / ▶`;
    * Inferenza **LIVE su GPU (`~13 ms/frame`)** per **`★ Syn²Pre 4L Sigmoid + OHEM`**;
    * Inferenza **LIVE** anche per **`Backprop 2L FCN`**, **`Backprop 1L RawRGB`** e **`Fixed Sobel/DoG`**;
    * Slider live a 60 FPS per `score_thresh`, `nms_iou` e opacità della heatmap densa;
    * Metriche live sul frame corrente (`Cell AUROC`, `Box F1`, `Mean IoU`, `Precision`, `Recall`, `TP/GT`).
- **Tab 2 — Analisi Crop & BBox (`Exp 10`, Kernel Fissi vs Backprop + Export `BipolarOS`)**.

Uso:
  C:\\Users\\dciam\\anaconda3\\python.exe progetti\\syn2pre_sdd_project\\11_raw_frame_backprop_detection\\learned_kernels_web_gui.py --port 8808
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading
import urllib.parse
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from PIL import Image

EXP11_DIR = Path(__file__).resolve().parent
PROJ_ROOT = EXP11_DIR.parent
EXP10_DIR = PROJ_ROOT / "10_backprop_kernel_learning"
EXP12_DIR = PROJ_ROOT / "12_classic_cnn_baseline"
ANN_DIR = PROJ_ROOT / "02_video_annotator"
DIAG_DIR = PROJ_ROOT / "03_vision_limits_diagnostics"
SDD_ROOT = PROJ_ROOT.parent / "SDD"

for p in (EXP11_DIR, EXP12_DIR, ANN_DIR, DIAG_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import fcn_backprop as fb  # noqa: E402
from src.sdd_format import CLASS_TO_IDX, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.video_io import VideoReader  # noqa: E402

try:
    import torch
    import run_fp_reduction_ablation as ab
    import run_large_kernel_ablation as lk_ab
    import run_temporal_diff_experiment as td_ab
    import run_cnn_relu_tempdiff as relu_td
    _TORCH_OK = True
except Exception:
    _TORCH_OK = False


def _fixed_sobel_dog_rgb_k1(m1: int = 12, ksz: int = 7) -> np.ndarray:
    K = np.zeros((m1, ksz, ksz, 3), dtype=np.float64)
    c = ksz // 2
    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 4.0
    sy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64) / 4.0
    dg = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64) / 8.0
    bl = np.full((3, 3), 1.0 / 9.0, dtype=np.float64)
    idx = 0
    for ch in range(3):
        for bk in (sx, sy, dg, bl):
            if idx < m1:
                K[idx, c - 1 : c + 2, c - 1 : c + 2, ch] = bk
                idx += 1
    return K


class KernelsGUIState:
    def __init__(self, n_video_frames: int = 60, video_stride: int = 6) -> None:
        print("[KernelsGUI] Caricamento checkpoint ed esperimenti 10, 11 & 12c...", flush=True)
        self.exp11 = json.loads((EXP11_DIR / "results" / "experiment_results.json").read_text(encoding="utf-8"))
        self.exp10 = json.loads((EXP10_DIR / "results" / "experiment_results.json").read_text(encoding="utf-8"))
        ckpt11 = json.loads((EXP11_DIR / "results" / "raw_rgb_kernels_checkpoint.json").read_text(encoding="utf-8"))
        self.stride = int(ckpt11.get("stride", 16))

        self.m_1l = fb.RawRGBFCNDetector(two_layer=False, m1=12)
        self.m_1l.params = {k: np.asarray(v, dtype=np.float64) for k, v in ckpt11["fcn_1l"].items()}
        self.m_2l = fb.RawRGBFCNDetector(two_layer=True, m1=12, m2=16)
        self.m_2l.params = {k: np.asarray(v, dtype=np.float64) for k, v in ckpt11["fcn_2l"].items()}
        self.m_fix = fb.RawRGBFCNDetector(two_layer=False, m1=12, init_k1=_fixed_sobel_dog_rgb_k1(12, 7), freeze_k1=True)
        self.m_fix.params["W_obj"] = np.full((12, 1), 0.15, dtype=np.float64)
        self.m_fix.params["b_obj"] = np.array([-0.5], dtype=np.float64)
        self.np_models = {"fcn_2l": self.m_2l, "fcn_1l": self.m_1l, "fixed_sobel": self.m_fix}

        self.k1_2l_rgb = self.m_2l.params["K1"].tolist()
        self.k1_1l_rgb = self.m_1l.params["K1"].tolist()

        # Load ALL available live PyTorch Syn²Pre 4L models (.pt) onto GPU
        self.extra_thresholds: dict[str, float] = {}
        self.torch_kernels: dict[str, dict[str, Any]] = {}
        self.live_torch_models: dict[str, tuple[Any, bool, int]] = {}  # key -> (model, needs_tempdiff, dt_frames)
        self.torch_device = None
        if _TORCH_OK:
            self.torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            res_dir = EXP12_DIR / "results"
            specs = [
                ("syn2pre_4l_sigmoid_ohem", res_dir / "syn2pre_4l_sigmoid_ohem.pt", lambda: ab.Syn2PreCNN4L(act="sigmoid", c1=32, c2=64), False),
                ("large_L1_5x5", res_dir / "best_large_kernel_L1_deep_5x5.pt", lambda: lk_ab.Syn2PreCNN4LVariant("L1_deep_5x5"), False),
                ("temporal_T1_3x3", res_dir / "temporal_T1_3x3.pt", lambda: td_ab.Syn2PreCNN4LTempDiff("T1_3x3_tempdiff"), True),
                ("temporal_T2_5x5", res_dir / "temporal_T2_5x5.pt", lambda: td_ab.Syn2PreCNN4LTempDiff("T2_5x5_tempdiff"), True),
                ("cnn_relu_T1_3x3", res_dir / "cnn_relu_T1_3x3.pt", lambda: relu_td.ClassicCNN4LReLUTempDiff(in_ch=4, c1=32, c2=64), True),
            ]
            for key, pt_p, ctor, is_temp in specs:
                if not pt_p.is_file():
                    continue
                try:
                    ckpt_pt = torch.load(pt_p, map_location=self.torch_device, weights_only=False)
                    mdl = ctor()
                    mdl.load_state_dict(ckpt_pt["state_dict"])
                    mdl.to(self.torch_device)
                    mdl.eval()
                    dt_f = int(ckpt_pt.get("dt_frames", getattr(td_ab, "DT_FRAMES", 6)))
                    self.live_torch_models[key] = (mdl, is_temp, dt_f)
                    self.extra_thresholds[key] = float(ckpt_pt.get("best_th", 0.50))
                    # Extract real Conv1 RGB (+ TempDiff ch4) and Conv3 (5x5 if present) for visualization
                    with torch.no_grad():
                        w1 = mdl.conv1.weight.detach().cpu().numpy()  # (C1, Cin, 3, 3)
                        k1_rgb = np.transpose(w1[:12, :3, :, :], (0, 2, 3, 1))
                        k_info: dict[str, Any] = {
                            "k1_rgb": np.round(k1_rgb, 4).tolist(),
                            "k1_label": f"Conv1 · 12 filtri 3×3 RGB ({key})",
                            "k_large": None,
                            "k_large_label": "",
                        }
                        if is_temp and w1.shape[1] >= 4:
                            k1_dt = w1[:12, 3, :, :]
                            k_info["k_extra"] = np.round(k1_dt, 4).tolist()
                            k_info["k_extra_label"] = "Conv1 · canale 4 |Δgray| (TempDiff, 3×3)"
                        w3 = mdl.conv3.weight.detach().cpu().numpy()  # (C2, C1, kh, kw)
                        if w3.shape[-1] >= 5:
                            proj = w3.mean(axis=1)  # (C2, 5, 5)
                            norms = np.linalg.norm(proj.reshape(proj.shape[0], -1), axis=1)
                            top_idx = np.argsort(-norms)[:12]
                            k_info["k_large"] = np.round(proj[top_idx], 4).tolist()
                            k_info["k_large_label"] = f"Conv3 · 12 filtri {w3.shape[-2]}×{w3.shape[-1]} (dimensione maggiore)"
                        self.torch_kernels[key] = k_info
                    print(f"[KernelsGUI] Modello GPU LIVE caricato: {key} (tempdiff={is_temp}, dt={dt_f}, {self.torch_device})", flush=True)
                except Exception as exc:
                    print(f"[KernelsGUI] WARN impossibile caricare {key}: {exc}", flush=True)
        self.live_torch_model = self.live_torch_models.get("syn2pre_4l_sigmoid_ohem", (None,))[0]

        # Build video frame sequences (60 frames, stride=6 -> ~12 seconds of real footage per VAL video!)
        entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
        self.scenes: dict[str, dict[str, Any]] = {}
        self._readers: dict[str, VideoReader] = {}
        self._anns: dict[str, dict[int, list[list[float]]]] = {}
        self._jpg_cache: OrderedDict[tuple[str, int], bytes] = OrderedDict()
        self._pred_cache: OrderedDict[tuple[str, int, str], dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

        for vk in self.exp11["val_videos"]:
            if vk not in entries_map:
                continue
            entry = entries_map[vk]
            rows = read_annotations(entry.annotations_path, keep_lost=False)
            by_f = group_by_frame(rows, include_lost=False)
            with VideoReader(entry.video_path) as vr:
                W, H, total = vr.meta.width, vr.meta.height, int(vr.meta.frame_count)
                fps = float(vr.meta.fps or 30.0)
            H16, W16 = (H // self.stride) * self.stride, (W // self.stride) * self.stride
            avail = sorted(f for f in by_f if 0 <= f < total) if total > 0 else sorted(by_f.keys())
            if not avail:
                continue
            # Center a contiguous stride=6 clip of n_video_frames around the middle of the video
            mid_f = avail[len(avail) // 2]
            start_f = max(0, mid_f - (n_video_frames // 2) * video_stride)
            frames = [start_f + k * video_stride for k in range(n_video_frames) if start_f + k * video_stride < total]
            if not frames:
                frames = [mid_f]

            self._anns[vk] = {
                int(f): [
                    [round(float(v), 1) for v in r.box]
                    for r in by_f.get(f, [])
                    if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX
                ]
                for f in frames
            }
            self.scenes[vk] = {
                "key": vk,
                "video_path": str(entry.video_path),
                "width": W16,
                "height": H16,
                "fps": round(fps, 1),
                "stride_frames": video_stride,
                "frames": frames,
                "mid_pos": min(len(frames) - 1, len(frames) // 2),
                "n_gt": len(self._anns[vk].get(frames[min(len(frames) - 1, len(frames) // 2)], [])),
            }
        print(f"[KernelsGUI] Pronto! {len(self.scenes)} video VAL (fino a {n_video_frames} frame/video, LIVE).", flush=True)

    def _read_raw_frame(self, vk: str, fidx: int) -> np.ndarray:
        vr = self._readers.get(vk)
        if vr is None:
            vr = VideoReader(self.scenes[vk]["video_path"])
            self._readers[vk] = vr
        fr = vr.read_frame(fidx)
        if fr is None:
            raise KeyError(f"Frame {fidx} non leggibile per {vk}")
        sc = self.scenes[vk]
        return fr[: sc["height"], : sc["width"]]

    def get_frame_jpeg(self, vk: str, fidx: int) -> bytes:
        ck = (vk, fidx)
        with self._lock:
            if ck in self._jpg_cache:
                self._jpg_cache.move_to_end(ck)
                return self._jpg_cache[ck]
            fr_raw = self._read_raw_frame(vk, fidx)
            buf = io.BytesIO()
            Image.fromarray(fr_raw).save(buf, format="JPEG", quality=80)
            raw = buf.getvalue()
            self._jpg_cache[ck] = raw
            if len(self._jpg_cache) > 180:
                self._jpg_cache.popitem(last=False)
            return raw

    def get_prediction(self, vk: str, fidx: int, model_key: str) -> dict[str, Any]:
        ck = (vk, fidx, model_key)
        with self._lock:
            if ck in self._pred_cache:
                self._pred_cache.move_to_end(ck)
                return self._pred_cache[ck]

            fr_raw = self._read_raw_frame(vk, fidx)
            sc = self.scenes[vk]
            gts = self._anns[vk].get(fidx, [])

            if model_key in self.live_torch_models:
                mdl_t, is_temp, dt_f = self.live_torch_models[model_key]
                if is_temp:
                    prev_idx = max(0, fidx - dt_f)
                    fr_prev = self._read_raw_frame(vk, prev_idx) if prev_idx != fidx else None
                    fr4 = td_ab.make_4ch_frame(fr_raw, fr_prev)
                    x = torch.from_numpy(np.transpose(fr4, (2, 0, 1))).unsqueeze(0).to(self.torch_device)
                else:
                    x = torch.from_numpy(np.transpose(fr_raw.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(self.torch_device)
                with torch.no_grad():
                    logits, bmap = mdl_t(x)
                    pmap = torch.sigmoid(logits)[0].cpu().numpy()
                    bmap_np = bmap[0].cpu().numpy()
            else:
                mk = model_key if model_key in self.np_models else "fcn_2l"
                mdl = self.np_models[mk]
                X_full = (fr_raw.astype(np.float64) / 255.0)[None, :, :, :]
                p_b, b_b, _ = mdl.forward(X_full)
                pmap, bmap_np = p_b[0], b_b[0]

            out = {
                "scene": {"key": vk, "frame": fidx, "width": sc["width"], "height": sc["height"], "n_gt": len(gts), "gts": gts},
                "model": model_key,
                "stride": self.stride,
                "p_map": np.round(pmap, 3).tolist(),
                "box_map": np.round(bmap_np, 3).tolist(),
                "gh": int(pmap.shape[0]),
                "gw": int(pmap.shape[1]),
            }
            self._pred_cache[ck] = out
            if len(self._pred_cache) > 120:
                self._pred_cache.popitem(last=False)
            return out

    def close_all(self) -> None:
        with self._lock:
            for vr in self._readers.values():
                try:
                    vr.close()
                except Exception:
                    pass
            self._readers.clear()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Syn²Pre — GUI VIDEO LIVE Kernel Convoluzionali Appresi</title>
<style>
  :root {
    --bg: #080f1d; --panel: #101a2e; --panel2: #182542; --border: #2c3f63;
    --text: #e2e8f0; --muted: #94a3b8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "Segoe UI", system-ui, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    padding: 10px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }
  header h1 { margin: 0; font-size: 16px; font-weight: 700; }
  .tabs { display: flex; gap: 6px; }
  .tab {
    padding: 6px 13px; border-radius: 7px; border: 1px solid var(--border);
    background: var(--panel2); color: var(--muted); cursor: pointer; font-size: 12.5px; font-weight: 600;
  }
  .tab.active { background: #2563eb; border-color: #3b82f6; color: #fff; }
  .pill {
    font-size: 11px; padding: 3px 9px; border-radius: 999px;
    background: rgba(34,197,94,0.16); color: #86efac; border: 1px solid rgba(34,197,94,0.4);
  }
  .view { flex: 1; min-height: 0; display: none; }
  .view.active { display: grid; }
  #view11 { grid-template-columns: 1fr 370px; }
  #view10 { grid-template-columns: 1fr 1fr; padding: 14px; gap: 14px; overflow-y: auto; }
  .left11 { display: flex; flex-direction: column; padding: 12px; gap: 8px; min-height: 0; }
  .bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; font-size: 12px;
  }
  select, button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer;
  }
  button.play { background: #16a34a; border-color: #22c55e; color: #041208; font-weight: 700; min-width: 82px; }
  .cv-wrap {
    flex: 1; background: #040812; border: 1px solid var(--border); border-radius: 10px;
    display: flex; align-items: center; justify-content: center; overflow: hidden; min-height: 0; position: relative;
  }
  canvas#cv11 { max-width: 100%; max-height: 100%; }
  .right11 {
    background: var(--panel); border-left: 1px solid var(--border);
    padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px;
  }
  .card { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 11px 12px; }
  .card h2 { margin: 0 0 8px 0; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.6px; color: #cbd5e1; }
  .sl-row { display: flex; flex-direction: column; gap: 2px; margin-bottom: 8px; font-size: 12px; }
  .sl-top { display: flex; justify-content: space-between; }
  input[type="range"] { width: 100%; accent-color: #22c55e; }
  .kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .kpi { background: #0b1326; border: 1px solid var(--border); border-radius: 8px; padding: 7px 6px; text-align: center; }
  .kpi .v { font-size: 16px; font-weight: 700; color: #86efac; }
  .kpi .l { font-size: 10.5px; color: var(--muted); }
  .toggles { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 11.5px; }
  .tg { display: flex; align-items: center; gap: 6px; background: #0b1326; border: 1px solid var(--border); border-radius: 6px; padding: 5px 7px; cursor: pointer; }
  .dot { width: 10px; height: 10px; border-radius: 2px; }
  .k-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
  .k-grid canvas { width: 100%; aspect-ratio: 1; border-radius: 5px; border: 1px solid var(--border); image-rendering: pixelated; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 5px 5px; text-align: right; border-bottom: 1px solid rgba(148,163,184,0.14); }
  th:first-child, td:first-child { text-align: left; }
  tr.win td { color: #86efac; font-weight: 600; }
  .hint { font-size: 11px; color: var(--muted); }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:10px;">
    <h1>Syn²Pre — VIDEO LIVE Kernel Convoluzionali Appresi</h1>
    <span class="pill" id="eqPill">GPU LIVE</span>
  </div>
  <div class="tabs">
    <div class="tab active" data-tab="view11">Video Live · Raw-Frame Detection</div>
    <div class="tab" data-tab="view10">Exp 10 · Analisi Crop & BBox</div>
  </div>
</header>

<div class="view active" id="view11">
  <div class="left11">
    <div class="bar">
      <label class="hint">Video VAL:</label>
      <select id="scSel"></select>
      <label class="hint">Modello:</label>
      <select id="mdlSel">
        <option value="temporal_T1_3x3">★ Syn²Pre 4L Sigmoid + TempDiff (66k · F1 47.5% · FP 32)</option>
        <option value="cnn_relu_T1_3x3">★ Classic CNN 4L ReLU + TempDiff (66k · F1 49.5% · FP 55)</option>
        <option value="temporal_T2_5x5">Syn²Pre 4L 5×5 + TempDiff (165k · F1 44.0% · AUROC 92.4%)</option>
        <option value="large_L1_5x5">Syn²Pre 4L 5×5 Static RGB (164k · F1 40.8%)</option>
        <option value="syn2pre_4l_sigmoid_ohem">Syn²Pre 4L 3×3 Static RGB (66k · F1 36.5–42.5%)</option>
        <option value="fcn_2l">Backprop 2L FCN (12×5×5 → 16×3×3)</option>
        <option value="fcn_1l">Backprop 1L RawRGB (12×7×7)</option>
        <option value="fixed_sobel">Fixed Sobel/DoG (fissi, baseline)</option>
      </select>
      <span class="hint" id="resTag" style="margin-left:auto;">—</span>
    </div>
    <div class="cv-wrap"><canvas id="cv11"></canvas></div>
    <div class="bar">
      <button class="play" id="btnPlay">▶ Play</button>
      <button id="btnPrev">◀</button>
      <input type="range" id="fRange" min="0" max="0" value="0" style="flex:1;accent-color:#3b82f6;"/>
      <button id="btnNext">▶</button>
      <span id="fLbl" style="min-width:130px;text-align:right;font-variant-numeric:tabular-nums;">Frame —</span>
    </div>
  </div>

  <div class="right11">
    <div class="card">
      <h2>Metriche Live (Frame Corrente)</h2>
      <div class="kpi-grid">
        <div class="kpi"><div class="v" id="kAuroc">—</div><div class="l">Cell AUROC</div></div>
        <div class="kpi"><div class="v" id="kF1">—</div><div class="l">Box F1</div></div>
        <div class="kpi"><div class="v" id="kIou">—</div><div class="l">Mean IoU</div></div>
        <div class="kpi"><div class="v" id="kP">—</div><div class="l">Precision</div></div>
        <div class="kpi"><div class="v" id="kR">—</div><div class="l">Recall</div></div>
        <div class="kpi"><div class="v" id="kTp">—</div><div class="l">TP / GT</div></div>
      </div>
      <div class="hint" id="frameCounts" style="margin-top:6px;">—</div>
    </div>

    <div class="card">
      <h2>Controlli Live (60 FPS)</h2>
      <div class="sl-row">
        <div class="sl-top"><span>Soglia confidenza (<code>score_thresh</code>)</span><strong id="vTh">0.50</strong></div>
        <input id="sTh" type="range" min="0.10" max="0.90" step="0.02" value="0.50"/>
      </div>
      <div class="sl-row">
        <div class="sl-top"><span><code>nms_iou</code> (soppressione duplicati)</span><strong id="vNms">0.35</strong></div>
        <input id="sNms" type="range" min="0.20" max="0.70" step="0.05" value="0.35"/>
      </div>
      <div class="sl-row">
        <div class="sl-top"><span>Opacità heatmap densa</span><strong id="vHm">0.35</strong></div>
        <input id="sHm" type="range" min="0.00" max="0.80" step="0.05" value="0.35"/>
      </div>
      <div class="toggles">
        <label class="tg"><input type="checkbox" id="tGt" checked/><span class="dot" style="background:#fff"></span>Ground Truth</label>
        <label class="tg"><input type="checkbox" id="tTp" checked/><span class="dot" style="background:#22c55e"></span>Mostra TP</label>
        <label class="tg"><input type="checkbox" id="tFp" checked/><span class="dot" style="background:#f43f5e"></span>Mostra FP</label>
        <label class="tg"><input type="checkbox" id="tHm" checked/><span class="dot" style="background:#f59e0b"></span>Heatmap</label>
      </div>
    </div>

    <div class="card">
      <h2 id="kRgbTitle">I 12 Filtri RGB Appresi (Conv1)</h2>
      <div class="k-grid" id="rgbKernels"></div>
      <div id="largeKernelsWrap" style="display:none;margin-top:10px;">
        <h2 id="kLargeTitle">Filtri di dimensione maggiore (5×5)</h2>
        <div class="k-grid" id="largeKernels"></div>
      </div>
      <div id="extraKernelsWrap" style="display:none;margin-top:10px;">
        <h2 id="kExtraTitle">Canale 4 TempDiff (|Δgray|)</h2>
        <div class="k-grid" id="extraKernels"></div>
      </div>
    </div>
  </div>
</div>

<div class="view" id="view10">
  <div class="card">
    <h2>Exp 10 · Oggetto/Sfondo & 6 Classi (VAL, 6 scene unseen)</h2>
    <table>
      <thead><tr><th>Modello</th><th>AUROC</th><th>P</th><th>R</th><th>Obj-F1</th><th>6-Cls</th></tr></thead>
      <tbody id="tb10a"></tbody>
    </table>
    <div style="margin-top:12px;">
      <h2>Curve di Apprendimento Backprop 4Ch su VAL</h2>
      <svg id="svgCurves" viewBox="0 0 460 190" style="width:100%;background:#0b1326;border-radius:8px;border:1px solid #2c3f63;"></svg>
    </div>
  </div>
  <div class="card">
    <h2>Exp 10 · Raffinamento Bounding Box su VAL (n=260)</h2>
    <table>
      <thead><tr><th>Metodo</th><th>ALL IoU</th><th>≥.50</th><th>Err(px)</th><th>SH</th><th>SS</th></tr></thead>
      <tbody id="tb10b"></tbody>
    </table>
    <div style="margin-top:12px;">
      <h2>Exp 10 · Test Reale Annotazione Video (40 frame VAL)</h2>
      <table>
        <thead><tr><th>Pipeline</th><th>TP</th><th>FP</th><th>P</th><th>R</th><th>F1</th><th>IoU</th><th>AUROC</th></tr></thead>
        <tbody id="tb10c"></tbody>
      </table>
    </div>
  </div>
  <div class="card">
    <h2>Breakdown AUROC per Scena VAL (Backprop 4Ch)</h2>
    <table>
      <thead><tr><th>Scena</th><th>N</th><th>AUROC</th><th>Obj-F1</th><th>6-Cls Acc</th></tr></thead>
      <tbody id="tb10s"></tbody>
    </table>
  </div>
  <div class="card">
    <h2>Kernel 3×3 Luminanza: Appresi via Backprop (Exp 10)</h2>
    <div style="display:grid;grid-template-columns:repeat(6,1fr);gap:6px;" id="lumaKernels"></div>
    <div class="hint" style="margin-top:10px;" id="exp10Meta">—</div>
  </div>
</div>

<script>
let S = { init: null, pred: null, img: null, vk: "", fi: 0, playing: false, busy: false, timer: null };

document.querySelectorAll(".tab").forEach(t => {
  t.onclick = () => {
    document.querySelectorAll(".tab").forEach(x => x.classList.remove("active"));
    document.querySelectorAll(".view").forEach(x => x.classList.remove("active"));
    t.classList.add("active");
    document.getElementById(t.dataset.tab).classList.add("active");
  };
});

function iou(a, b) {
  const ix1 = Math.max(a[0], b[0]), iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]), iy2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  if (inter <= 0) return 0;
  return inter / Math.max((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter, 1e-9);
}

function calcAuroc(yt, sc) {
  const pairs = yt.map((y, i) => [sc[i], y]).sort((a,b) => a[0] - b[0]);
  let pos = 0, neg = 0, rankSum = 0;
  pairs.forEach((p, i) => { if (p[1] === 1) { pos++; rankSum += (i + 1); } else neg++; });
  return (!pos || !neg) ? 0 : (rankSum - pos * (pos + 1) / 2) / (pos * neg);
}

function decodeBoxes(pred, th, nmsTh) {
  const { p_map, box_map, gh, gw, stride, scene } = pred;
  const W = scene.width, H = scene.height, cands = [];
  for (let r = 0; r < gh; r++) for (let c = 0; c < gw; c++) {
    const sc = p_map[r][c]; if (sc < th) continue;
    let isPeak = true;
    for (let dr = -1; dr <= 1 && isPeak; dr++) for (let dc = -1; dc <= 1; dc++) {
      if (!dr && !dc) continue;
      const rr = r + dr, cc = c + dc;
      if (rr >= 0 && rr < gh && cc >= 0 && cc < gw && p_map[rr][cc] > sc) { isPeak = false; break; }
    }
    if (!isPeak) continue;
    const [dx, dy, lw, lh] = box_map[r][c];
    const cx = (c + 0.5) * stride + Math.max(-1.5, Math.min(1.5, dx)) * stride;
    const cy = (r + 0.5) * stride + Math.max(-1.5, Math.min(1.5, dy)) * stride;
    const bw = Math.max(14, Math.min(220, Math.exp(Math.max(-1.8, Math.min(1.6, lw))) * 64));
    const bh = Math.max(14, Math.min(220, Math.exp(Math.max(-1.8, Math.min(1.6, lh))) * 64));
    const x1 = Math.max(0, Math.min(W - 2, cx - 0.5 * bw));
    const y1 = Math.max(0, Math.min(H - 2, cy - 0.5 * bh));
    cands.push({ box: [x1, y1, Math.max(x1+2, Math.min(W, cx + 0.5*bw)), Math.max(y1+2, Math.min(H, cy + 0.5*bh))], score: sc });
  }
  cands.sort((a,b) => b.score - a.score);
  const keep = [];
  for (const d of cands) { if (keep.every(k => iou(d.box, k.box) < nmsTh)) { keep.push(d); if (keep.length >= 120) break; } }
  return keep;
}

function renderBipolarKernels(containerId, kList) {
  const box = document.getElementById(containerId); box.innerHTML = "";
  kList.forEach(k => {
    const kh = k.length, kw = k[0].length, cv = document.createElement("canvas");
    cv.width = kw; cv.height = kh; const ctx = cv.getContext("2d");
    const mx = Math.max(...k.flat().map(Math.abs), 1e-6), id = ctx.createImageData(kw, kh);
    for (let r = 0; r < kh; r++) for (let c = 0; c < kw; c++) {
      const v = k[r][c] / mx, i = (r * kw + c) * 4;
      id.data[i] = v >= 0 ? Math.round(128 + 127 * v) : Math.round(128 + 100 * v);
      id.data[i+1] = Math.round(128 * (1 - Math.abs(v) * 0.65));
      id.data[i+2] = v < 0 ? Math.round(128 - 127 * v) : Math.round(128 - 100 * v);
      id.data[i+3] = 255;
    }
    ctx.putImageData(id, 0, 0); box.appendChild(cv);
  });
}

function updateKernelsForModel(mk) {
  const tk = (S.init.torch_kernels || {})[mk];
  const lw = document.getElementById("largeKernelsWrap");
  const ew = document.getElementById("extraKernelsWrap");
  if (tk) {
    document.getElementById("kRgbTitle").textContent = tk.k1_label;
    renderRgbKernels(tk.k1_rgb);
    if (tk.k_large && tk.k_large.length) {
      document.getElementById("kLargeTitle").textContent = tk.k_large_label;
      renderBipolarKernels("largeKernels", tk.k_large);
      lw.style.display = "block";
    } else {
      lw.style.display = "none";
    }
    if (tk.k_extra && tk.k_extra.length) {
      document.getElementById("kExtraTitle").textContent = tk.k_extra_label;
      renderBipolarKernels("extraKernels", tk.k_extra);
      ew.style.display = "block";
    } else {
      ew.style.display = "none";
    }
  } else {
    document.getElementById("kRgbTitle").textContent =
      mk === "fcn_1l" ? "Exp 11 · Conv1 12 filtri 7×7 RGB (1L)" : "Exp 11 · Conv1 12 filtri 5×5 RGB (2L)";
    renderRgbKernels(mk === "fcn_1l" ? S.init.k1_1l_rgb : S.init.k1_2l_rgb);
    lw.style.display = "none";
    ew.style.display = "none";
  }
}

function renderRgbKernels(kList) {
  const box = document.getElementById("rgbKernels"); box.innerHTML = "";
  kList.forEach(k => {
    const kh = k.length, kw = k[0].length, cv = document.createElement("canvas");
    cv.width = kw; cv.height = kh; const ctx = cv.getContext("2d");
    let mn = 1e9, mx = -1e9;
    k.forEach(row => row.forEach(px => px.forEach(v => { mn = Math.min(mn, v); mx = Math.max(mx, v); })));
    const rng = Math.max(mx - mn, 1e-6), id = ctx.createImageData(kw, kh);
    for (let r = 0; r < kh; r++) for (let c = 0; c < kw; c++) {
      const i = (r * kw + c) * 4;
      id.data[i] = Math.round((k[r][c][0] - mn) / rng * 255);
      id.data[i+1] = Math.round((k[r][c][1] - mn) / rng * 255);
      id.data[i+2] = Math.round((k[r][c][2] - mn) / rng * 255);
      id.data[i+3] = 255;
    }
    ctx.putImageData(id, 0, 0); box.appendChild(cv);
  });
}

function renderExp10(e10) {
  const tbA = document.getElementById("tb10a");
  Object.entries(e10.exp_a_classification).forEach(([k, v]) => {
    tbA.innerHTML += `<tr class="${k==='Backprop_4Ch'?'win':''}"><td>${k}</td><td>${(v.obj_auroc*100).toFixed(1)}%</td><td>${(v.obj_precision*100).toFixed(1)}%</td><td>${(v.obj_recall*100).toFixed(1)}%</td><td>${(v.obj_f1*100).toFixed(1)}%</td><td>${(v.cls_acc*100).toFixed(1)}%</td></tr>`;
  });
  const tbB = document.getElementById("tb10b");
  Object.entries(e10.exp_b_bbox).forEach(([k, v]) => {
    tbB.innerHTML += `<tr class="${k==='Backprop_BBox_Plus_Cue24'?'win':''}"><td>${k}</td><td>${v.all.mean_iou.toFixed(4)}</td><td>${(v.all.iou_ge_50*100).toFixed(1)}%</td><td>${v.all.mean_center_err_px.toFixed(2)}</td><td>${v.shadow.mean_iou.toFixed(3)}</td><td>${v.shift_scale.mean_iou.toFixed(3)}</td></tr>`;
  });
  const tbC = document.getElementById("tb10c");
  Object.entries(e10.exp_c_video_annotation_val).forEach(([k, v]) => {
    if (typeof v !== "object") return;
    tbC.innerHTML += `<tr class="${k==='Backprop_4Ch_Only'?'win':''}"><td>${k}</td><td>${v.tp}</td><td>${v.fp}</td><td>${(v.precision*100).toFixed(1)}%</td><td>${(v.recall*100).toFixed(1)}%</td><td>${(v.f1*100).toFixed(1)}%</td><td>${v.mean_iou.toFixed(3)}</td><td>${(v.prop_auroc*100).toFixed(1)}%</td></tr>`;
  });
  const tbS = document.getElementById("tb10s");
  Object.entries(e10.exp_a_per_scene_val).forEach(([sc, v]) => {
    const m = v.Backprop_4Ch;
    tbS.innerHTML += `<tr><td>${sc}</td><td>${m.n_total}</td><td>${(m.obj_auroc*100).toFixed(1)}%</td><td>${(m.obj_f1*100).toFixed(1)}%</td><td>${(m.cls_acc*100).toFixed(1)}%</td></tr>`;
  });
  const h = e10.exp_a_history.Backprop_4Ch, svg = document.getElementById("svgCurves"), maxEp = h[h.length - 1].epoch;
  const px = ep => 36 + (ep / maxEp) * 405, py = val => 165 - val * 145;
  const mk = (key, col) => `<polyline fill="none" stroke="${col}" stroke-width="2.6" points="${h.map(x => `${px(x.epoch)},${py(x[key])}`).join(' ')}"/>`;
  svg.innerHTML = `<line x1="36" y1="20" x2="36" y2="165" stroke="#475569"/><line x1="36" y1="165" x2="445" y2="165" stroke="#475569"/>
    <text x="8" y="25" fill="#94a3b8" font-size="10">100%</text><text x="14" y="95" fill="#94a3b8" font-size="10">50%</text><text x="20" y="168" fill="#94a3b8" font-size="10">0%</text>
    ${mk("val_auroc","#38bdf8")}${mk("val_obj_f1","#22c55e")}${mk("val_cls_acc","#a855f7")}
    <text x="50" y="182" fill="#38bdf8" font-size="10.5">● AUROC</text><text x="125" y="182" fill="#22c55e" font-size="10.5">● Obj-F1</text><text x="200" y="182" fill="#a855f7" font-size="10.5">● 6-Cls Acc</text>`;
  const lk = document.getElementById("lumaKernels"); lk.innerHTML = "";
  e10.learned_kernels_luma.forEach(k => {
    const cv = document.createElement("canvas"); cv.width = 3; cv.height = 3;
    cv.style.cssText = "width:100%;aspect-ratio:1;image-rendering:pixelated;border:1px solid #2c3f63;border-radius:4px;";
    const ctx = cv.getContext("2d"), mx = Math.max(...k.flat().map(Math.abs), 1e-6), id = ctx.createImageData(3, 3);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      const v = k[r][c] / mx, i = (r * 3 + c) * 4;
      id.data[i] = v >= 0 ? Math.round(128 + 127*v) : Math.round(128 + 100*v);
      id.data[i+1] = Math.round(128 * (1 - Math.abs(v)*0.65));
      id.data[i+2] = v < 0 ? Math.round(128 - 127*v) : Math.round(128 - 100*v);
      id.data[i+3] = 255;
    }
    ctx.putImageData(id, 0, 0); lk.appendChild(cv);
  });
  document.getElementById("exp10Meta").textContent =
    `Gradient check: clf=${e10.grad_check_rel_err.classifier.toExponential(2)}, bbox=${e10.grad_check_rel_err.bbox_regressor.toExponential(2)}`;
}

async function init() {
  const res = await fetch("/api/init");
  S.init = await res.json();
  document.getElementById("eqPill").textContent =
    S.init.has_live_torch ? "★ Syn²Pre 4L Sigmoid GPU LIVE" : "CPU LIVE";

  const sel = document.getElementById("scSel");
  S.init.scenes.forEach(sc => {
    const opt = document.createElement("option");
    opt.value = sc.key;
    opt.textContent = `${sc.key} (${sc.frames.length} fr, ${sc.width}×${sc.height})`;
    sel.appendChild(opt);
  });
  if (S.init.scenes.some(s => s.key === "coupa/video2")) sel.value = "coupa/video2";
  S.vk = sel.value;
  if (!S.init.has_live_torch) document.getElementById("mdlSel").value = "fcn_2l";

  sel.onchange = () => { S.vk = sel.value; S.fi = getScene().mid_pos; syncRange(); applyModelThresh(); loadFrame(); };
  document.getElementById("mdlSel").onchange = () => {
    updateKernelsForModel(document.getElementById("mdlSel").value);
    applyModelThresh();
    loadFrame();
  };
  document.getElementById("btnPlay").onclick = togglePlay;
  document.getElementById("btnPrev").onclick = () => { const n = getScene().frames.length; S.fi = (S.fi - 1 + n) % n; syncRange(); loadFrame(); };
  document.getElementById("btnNext").onclick = () => { const n = getScene().frames.length; S.fi = (S.fi + 1) % n; syncRange(); loadFrame(); };
  document.getElementById("fRange").addEventListener("input", e => { S.fi = parseInt(e.target.value, 10); loadFrame(); });
  ["sTh","sNms","sHm","tGt","tTp","tFp","tHm"].forEach(id => document.getElementById(id).addEventListener("input", draw11));

  S.fi = getScene().mid_pos;
  syncRange();
  applyModelThresh();
  updateKernelsForModel(document.getElementById("mdlSel").value);
  renderExp10(S.init.exp10);
  await loadFrame();
}

function getScene() { return S.init.scenes.find(s => s.key === S.vk); }
function syncRange() { const r = document.getElementById("fRange"); r.max = Math.max(0, getScene().frames.length - 1); r.value = S.fi; }

function applyModelThresh() {
  const mdl = document.getElementById("mdlSel").value;
  if (S.init.extra_thresholds && S.init.extra_thresholds[mdl] !== undefined) document.getElementById("sTh").value = S.init.extra_thresholds[mdl];
  else if (mdl === "fcn_2l") document.getElementById("sTh").value = S.init.exp11.tile_val_metrics.Backprop_2L_RawRGB_FCN.best_thresh;
  else if (mdl === "fcn_1l") document.getElementById("sTh").value = S.init.exp11.tile_val_metrics.Backprop_1L_RawRGB.best_thresh;
  else document.getElementById("sTh").value = 0.45;
}

function togglePlay() {
  S.playing = !S.playing;
  const b = document.getElementById("btnPlay");
  b.textContent = S.playing ? "⏸ Pausa" : "▶ Play";
  if (S.playing) {
    S.timer = setInterval(async () => {
      if (!S.playing || S.busy) return;
      const n = getScene().frames.length;
      S.fi = (S.fi + 1) % n;
      syncRange();
      await loadFrame();
    }, 180);
  } else if (S.timer) {
    clearInterval(S.timer); S.timer = null;
  }
}

async function loadFrame() {
  const sc = getScene(), fidx = sc.frames[S.fi], mdl = document.getElementById("mdlSel").value;
  S.busy = true;
  document.getElementById("fLbl").textContent = `Frame ${fidx} (${S.fi+1}/${sc.frames.length})`;
  document.getElementById("resTag").textContent = `${sc.width}×${sc.height} · stride=${S.init.stride}px`;
  try {
    const [pred, img] = await Promise.all([
      fetch(`/api/predict?video=${encodeURIComponent(S.vk)}&frame=${fidx}&model=${mdl}`).then(r => r.json()),
      new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = `/api/frame?video=${encodeURIComponent(S.vk)}&frame=${fidx}`; })
    ]);
    S.pred = pred; S.img = img;
    draw11();
  } finally {
    S.busy = false;
  }
}

function draw11() {
  if (!S.pred || !S.img) return;
  const th = parseFloat(document.getElementById("sTh").value);
  const nms = parseFloat(document.getElementById("sNms").value);
  const hmA = parseFloat(document.getElementById("sHm").value);
  document.getElementById("vTh").textContent = th.toFixed(2);
  document.getElementById("vNms").textContent = nms.toFixed(2);
  document.getElementById("vHm").textContent = hmA.toFixed(2);

  const { p_map, gh, gw, stride, scene } = S.pred;
  const dets = decodeBoxes(S.pred, th, nms);
  const matched = new Set(); let tp = 0, fp = 0; const ious = [];
  dets.forEach(d => {
    let bi = -1, bov = 0.30;
    scene.gts.forEach((g, gi) => { if (matched.has(gi)) return; const ov = iou(d.box, g); if (ov >= bov) { bov = ov; bi = gi; } });
    if (bi >= 0) { matched.add(bi); tp++; ious.push(bov); d.isTP = true; d.ov = bov; } else { fp++; d.isTP = false; }
  });
  const fn = scene.gts.length - matched.size;
  const pr = tp / Math.max(tp + fp, 1), rc = tp / Math.max(tp + fn, 1);
  const f1 = 2 * pr * rc / Math.max(pr + rc, 1e-9);
  const miou = ious.length ? ious.reduce((a,b)=>a+b,0)/ious.length : 0;

  const yt = new Array(gh * gw).fill(0), sc = [];
  for (let r = 0; r < gh; r++) for (let c = 0; c < gw; c++) sc.push(p_map[r][c]);
  scene.gts.forEach(g => { yt[Math.max(0, Math.min(gh-1, Math.floor(0.5*(g[1]+g[3])/stride))) * gw + Math.max(0, Math.min(gw-1, Math.floor(0.5*(g[0]+g[2])/stride)))] = 1; });

  document.getElementById("kAuroc").textContent = `${(calcAuroc(yt, sc)*100).toFixed(1)}%`;
  document.getElementById("kF1").textContent = `${(f1*100).toFixed(1)}%`;
  document.getElementById("kIou").textContent = miou.toFixed(3);
  document.getElementById("kP").textContent = `${(pr*100).toFixed(1)}%`;
  document.getElementById("kR").textContent = `${(rc*100).toFixed(1)}%`;
  document.getElementById("kTp").textContent = `${tp}/${scene.gts.length}`;
  document.getElementById("frameCounts").textContent = `TP=${tp} · FP=${fp} · FN=${fn} · GT=${scene.gts.length}`;

  const cv = document.getElementById("cv11"), ctx = cv.getContext("2d");
  cv.width = S.img.naturalWidth; cv.height = S.img.naturalHeight;
  ctx.drawImage(S.img, 0, 0);

  if (document.getElementById("tHm").checked && hmA > 0) {
    const off = document.createElement("canvas"); off.width = gw; off.height = gh;
    const octx = off.getContext("2d"), id = octx.createImageData(gw, gh);
    for (let r = 0; r < gh; r++) for (let c = 0; c < gw; c++) {
      const v = p_map[r][c], i = (r * gw + c) * 4;
      id.data[i] = Math.round(Math.min(255, v * 360));
      id.data[i+1] = Math.round(Math.max(0, (v - 0.35) * 320));
      id.data[i+2] = Math.round(Math.max(0, 140 - v * 200));
      id.data[i+3] = Math.round(Math.min(255, v * hmA * 280));
    }
    octx.putImageData(id, 0, 0); ctx.drawImage(off, 0, 0, cv.width, cv.height);
  }
  if (document.getElementById("tGt").checked) scene.gts.forEach(g => {
    ctx.save(); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.4; ctx.setLineDash([6,4]);
    ctx.strokeRect(g[0], g[1], g[2]-g[0], g[3]-g[1]); ctx.restore();
  });
  dets.forEach(d => {
    if (d.isTP && !document.getElementById("tTp").checked) return;
    if (!d.isTP && !document.getElementById("tFp").checked) return;
    const b = d.box;
    ctx.save(); ctx.strokeStyle = d.isTP ? "#22c55e" : "#f43f5e"; ctx.lineWidth = d.isTP ? 3.0 : 1.8;
    ctx.strokeRect(b[0], b[1], b[2]-b[0], b[3]-b[1]); ctx.restore();
  });
}

init();
</script>
</body>
</html>
"""


def build_server(state: KernelsGUIState, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/init":
                self._send_json({
                    "scenes": list(state.scenes.values()),
                    "stride": state.stride,
                    "has_live_torch": bool(state.live_torch_models),
                    "k1_2l_rgb": state.k1_2l_rgb,
                    "k1_1l_rgb": state.k1_1l_rgb,
                    "extra_thresholds": state.extra_thresholds,
                    "torch_kernels": state.torch_kernels,
                    "exp11": state.exp11,
                    "exp10": state.exp10,
                })
                return
            if parsed.path == "/api/frame":
                vk = qs.get("video", [next(iter(state.scenes))])[0]
                fidx = int(qs.get("frame", [str(state.scenes[vk]["frames"][0])])[0])
                raw = state.get_frame_jpeg(vk, fidx)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "max-age=300")
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/predict":
                vk = qs.get("video", [next(iter(state.scenes))])[0]
                fidx = int(qs.get("frame", [str(state.scenes[vk]["frames"][0])])[0])
                mdl = qs.get("model", ["syn2pre_4l_sigmoid_ohem"])[0]
                self._send_json(state.get_prediction(vk, fidx, mdl))
                return
            self._send_json({"error": "Not found"}, status=404)

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    p = argparse.ArgumentParser(description="GUI Web Online VIDEO LIVE per Kernel Appresi.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8808)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    state = KernelsGUIState()
    srv = build_server(state, args.host, args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"[Syn²Pre VIDEO LIVE GUI] Online su {url} (Ctrl+C per uscire)", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        state.close_all()


if __name__ == "__main__":
    main()
