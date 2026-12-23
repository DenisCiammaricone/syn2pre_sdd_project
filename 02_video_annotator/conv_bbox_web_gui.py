"""GUI Web Online Interattiva per il Raffinatore Convoluzionale Syn²Pre delle Bounding Box.

Zero dipendenze web esterne (solo stdlib Python ``ThreadingHTTPServer`` + HTML5 Canvas):
  - Carica il checkpoint reale ``checkpoints/conv_bbox_refiner_sdd.json`` (100% puro ``BipolarOS``);
  - Permette di selezionare i video SDD mai visti (`little/video0`, `nexus/video5`, `quad/video2`),
    scorrere i frame con Play/Pause e generare proposte perturbate (Misto, Solo Coda d'Ombra,
    Solo Shift+Scala);
  - Esegue LIVE tramite ``BipolarOS.execute`` tutte le modalità convoluzionali:
      * Proposta Grezza
      * Baseline Exp 05 (24 Cue Bordi)
      * Conv-Side (4-Lati Condivisi, 4×)
      * Consenso (Cue + Side + 3-Sfere)
      * Shadow-Gate BipolarOS
      * Shadow-Gate + Consenso
  - Mostra sul canvas un confronto visivo multi-layer (toggle ON/OFF per ogni metodo) +
    metriche LIVE (Mean IoU, IoU≥0.50, IoU≥0.70, Err Centro px, ΔIoU, tick BipolarOS);
  - Cliccando su un oggetto si apre l'ispettore ravvicinato con:
      * Crop zoomato 2.0× con sovrapposizione GT / Grezzo / Raffinato
      * Heatmap convoluzionale 7×7 (Oggetto / Ombra / Sfondo) calcolata live da `conv_obj_shadow`
      * Voto direzionale sui 4 lati (L, R, T, B) di `Conv-Side` e probabilità `p_shadow` dello Shadow-Gate.

Uso:
  C:\\Users\\dciam\\anaconda3\\python.exe progetti\\syn2pre_sdd_project\\02_video_annotator\\conv_bbox_web_gui.py --port 8805
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import urllib.parse
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJ_DIR = Path(__file__).resolve().parent
DIAG_DIR = PROJ_DIR.parent / "03_vision_limits_diagnostics"
SDD_ROOT = PROJ_DIR.parents[1] / "SDD"

for p in (PROJ_DIR, DIAG_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from diagnostics.data_loader import TEST_SCENES  # noqa: E402
from src.conv_bbox_refiner import (  # noqa: E402
    ConvBBoxRefiner,
    _apply_side_deltas,
    _extract_canonical_4side_strips,
    _extract_conv_heatmap,
    _extract_conv_sep,
    _extract_grid_descriptors,
    _l2_normalize_rows,
    apply_box_delta,
    compute_border_shadow_cues,
    compute_box_target,
)
from src.sdd_format import CLASS_TO_IDX, bbox_iou, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.video_io import VideoReader  # noqa: E402


def _center_err(b1: list[float] | tuple[float, ...], b2: list[float] | tuple[float, ...]) -> float:
    return float(np.hypot(0.5 * (b1[0] + b1[2]) - 0.5 * (b2[0] + b2[2]), 0.5 * (b1[1] + b1[3]) - 0.5 * (b2[1] + b2[3])))


class ConvGUIState:
    def __init__(self, ckpt_path: Path) -> None:
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint non trovato: {ckpt_path}. Eseguire prima educate_conv_refiner.py."
            )
        self.ckpt_path = ckpt_path
        self.refiner = ConvBBoxRefiner.load(ckpt_path)
        self.forbidden = verify_no_neural_libraries()

        entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
        self.videos: dict[str, dict[str, Any]] = {}
        self._readers: dict[str, VideoReader] = {}
        self._frame_anns: dict[str, dict[int, list[Any]]] = {}
        self._jpg_cache: OrderedDict[tuple[str, int], bytes] = OrderedDict()
        self._eval_cache: OrderedDict[tuple[str, int, str, int], dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

        for vi, vk in enumerate(TEST_SCENES):
            if vk not in entries_map:
                continue
            entry = entries_map[vk]
            rows = read_annotations(entry.annotations_path, keep_lost=False)
            by_f = group_by_frame(rows, include_lost=False)
            with VideoReader(entry.video_path) as vr:
                W, H, fps, total = vr.meta.width, vr.meta.height, vr.meta.fps, int(vr.meta.frame_count)
            avail = sorted(f for f in by_f if 0 <= f < total) if total > 0 else sorted(by_f.keys())
            if not avail:
                continue
            # Sample up to 30 evenly spaced frames for instant browsing
            pick = [avail[i] for i in sorted(set(np.linspace(0, len(avail) - 1, min(30, len(avail)), dtype=int).tolist()))]
            self.videos[vk] = {
                "key": vk,
                "video_path": str(entry.video_path),
                "width": W,
                "height": H,
                "fps": round(float(fps), 2),
                "shadow_ang_deg": round(35.0 + 18.0 * (vi % 3), 1),
                "frames": pick,
            }
            self._frame_anns[vk] = {
                f: [r for r in by_f[f] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
                for f in pick
            }

        if not self.videos:
            raise RuntimeError("Nessun video SDD di test trovato in progetti/SDD.")

    def _get_reader(self, video_key: str) -> VideoReader:
        vr = self._readers.get(video_key)
        if vr is None:
            vr = VideoReader(self.videos[video_key]["video_path"])
            self._readers[video_key] = vr
        return vr

    def get_frame_rgb(self, video_key: str, frame_idx: int) -> np.ndarray:
        with self._lock:
            vr = self._get_reader(video_key)
            fr = vr.read_frame(frame_idx)
            if fr is None:
                raise KeyError(f"Frame {frame_idx} non leggibile per {video_key}")
            return fr

    def get_frame_jpeg(self, video_key: str, frame_idx: int) -> bytes:
        ck = (video_key, frame_idx)
        with self._lock:
            if ck in self._jpg_cache:
                self._jpg_cache.move_to_end(ck)
                return self._jpg_cache[ck]
            fr = self._get_reader(video_key).read_frame(frame_idx)
            if fr is None:
                raise KeyError(f"Frame {frame_idx} non leggibile per {video_key}")
            buf = io.BytesIO()
            Image.fromarray(fr).save(buf, format="JPEG", quality=82)
            raw = buf.getvalue()
            self._jpg_cache[ck] = raw
            if len(self._jpg_cache) > 90:
                self._jpg_cache.popitem(last=False)
            return raw

    def get_crop_jpeg(self, video_key: str, frame_idx: int, box: list[float], context_scale: float = 2.0, out_size: int = 240) -> bytes:
        fr = self.get_frame_rgb(video_key, frame_idx)
        H, W = fr.shape[:2]
        cx = 0.5 * (box[0] + box[2])
        cy = 0.5 * (box[1] + box[3])
        bw = max(8.0, box[2] - box[0]) * context_scale
        bh = max(8.0, box[3] - box[1]) * context_scale
        side = max(bw, bh)
        x1 = int(np.clip(np.floor(cx - 0.5 * side), 0, max(0, W - 2)))
        y1 = int(np.clip(np.floor(cy - 0.5 * side), 0, max(0, H - 2)))
        x2 = int(np.clip(np.ceil(cx + 0.5 * side), x1 + 2, W))
        y2 = int(np.clip(np.ceil(cy + 0.5 * side), y1 + 2, H))
        sub = fr[y1:y2, x1:x2]
        img = Image.fromarray(sub).resize((out_size, out_size), Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    def _refine_detailed(self, fr: np.ndarray, pb: tuple[float, float, float, float]) -> dict[str, Any]:
        """Run all convolutional modes live on ONE box and return boxes + heatmap + side votes."""
        H, W = fr.shape[:2]
        os_i = self.refiner.os
        st = self.refiner.stats

        # 1. Conv-Side (4-side weight-shared)
        sides = _extract_canonical_4side_strips(os_i, fr, pb)
        side_z = _l2_normalize_rows((sides - st["mu_side"]) / st["sd_side"])
        d_sides = np.empty(4, dtype=np.float64)
        for s_i in range(4):
            r = os_i.execute("reg_conv_side", minus=side_z[s_i].tolist(), temperature=0.045, mode="exact")
            d_sides[s_i] = float(r["plus"][0])
        box_side = _apply_side_deltas(pb, d_sides, W, H, strength=0.85)
        d_side = compute_box_target(pb, box_side)

        # 2. Cue24 + Conv-Sep + Conv-Heatmap (3-Sphere)
        cue = compute_border_shadow_cues(fr, pb)
        sep = _extract_conv_sep(os_i, fr, pb)
        hm_vec = _extract_conv_heatmap(os_i, fr, pb, st["hm_mu"], st["hm_sd"])

        q_cue = _l2_normalize_rows((cue - st["mu_cue"]) / st["sd_cue"])
        q_sep = _l2_normalize_rows((sep - st["mu_sep"]) / st["sd_sep"])
        q_hm = _l2_normalize_rows((hm_vec - st["mu_hm"]) / st["sd_hm"])
        w3 = 1.0 / np.sqrt(3.0)
        q_3s = np.concatenate([w3 * q_cue, w3 * q_sep, w3 * q_hm])

        d_cue = np.asarray(os_i.execute("reg_cue", minus=q_cue.tolist(), temperature=0.05, mode="exact")["plus"], dtype=np.float64)
        d_3s = np.asarray(os_i.execute("reg_3s", minus=q_3s.tolist(), temperature=0.05, mode="exact")["plus"], dtype=np.float64)

        p_sh = float(np.clip(
            os_i.execute("clf_shadow_gate", minus=q_3s.tolist(), temperature=0.06, mode="exact")["plus"][0],
            0.0, 1.0,
        ))
        d_cons = 0.35 * d_cue + 0.35 * d_side + 0.30 * d_3s
        d_sh = 0.55 * d_3s + 0.45 * d_cue
        d_gated = p_sh * d_sh + (1.0 - p_sh) * d_side
        d_gc = 0.5 * d_cons + 0.5 * d_gated

        box_cue = apply_box_delta(pb, d_cue, W, H, strength=0.85)
        box_cons = apply_box_delta(pb, d_cons, W, H, strength=0.88)
        box_gated = apply_box_delta(pb, d_gated, W, H, strength=0.85)
        box_gc = apply_box_delta(pb, d_gc, W, H, strength=0.88)

        # 3. Raw 7x7 heatmap probabilities for visual inspection (bg / shadow / object)
        desc, _ = _extract_grid_descriptors(fr, pb, context_scale=1.65, grid_n=7)
        flat_z = _l2_normalize_rows((desc.reshape(-1, 12) - st["hm_mu"]) / st["hm_sd"])
        hm_grid = []
        for i in range(len(flat_z)):
            r = os_i.execute("conv_obj_shadow", minus=flat_z[i].tolist(), temperature=0.08, mode="exact")
            p = np.clip(np.asarray(r["plus"], dtype=np.float64), 0.0, 1.0)
            s = float(p.sum())
            p = p / s if s > 1e-12 else np.array([1 / 3, 1 / 3, 1 / 3])
            hm_grid.append([round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)])

        return {
            "boxes": {
                "cue24": [round(float(v), 1) for v in box_cue],
                "conv_side": [round(float(v), 1) for v in box_side],
                "consensus": [round(float(v), 1) for v in box_cons],
                "shadow_gated": [round(float(v), 1) for v in box_gated],
                "shadow_gated_consensus": [round(float(v), 1) for v in box_gc],
            },
            "p_shadow": round(p_sh, 3),
            "side_votes": {
                "L": round(float(d_sides[0]), 3),
                "R": round(float(d_sides[1]), 3),
                "T": round(float(d_sides[2]), 3),
                "B": round(float(d_sides[3]), 3),
            },
            "heatmap_7x7": hm_grid,  # 49 x [p_bg, p_shadow, p_object]
        }

    def evaluate_frame(self, video_key: str, frame_idx: int, perturb: str = "mixed", seed: int = 123) -> dict[str, Any]:
        ck = (video_key, frame_idx, perturb, seed)
        with self._lock:
            if ck in self._eval_cache:
                self._eval_cache.move_to_end(ck)
                return self._eval_cache[ck]

        t0 = time.perf_counter()
        vmeta = self.videos[video_key]
        W, H = vmeta["width"], vmeta["height"]
        ang = np.deg2rad(float(vmeta["shadow_ang_deg"]))
        sdx_u, sdy_u = float(np.cos(ang)), float(np.sin(ang))
        fr = self.get_frame_rgb(video_key, frame_idx)
        gts = self._frame_anns[video_key].get(frame_idx, [])[:12]

        rng = np.random.default_rng(seed + frame_idx * 31)
        ticks_before = int(self.refiner.os.core.ticks)
        items = []

        with self._lock:
            for idx, r in enumerate(gts):
                gb = [float(v) for v in r.box]
                gw, gh = max(6.0, gb[2] - gb[0]), max(6.0, gb[3] - gb[1])
                gcx, gcy = 0.5 * (gb[0] + gb[2]), 0.5 * (gb[1] + gb[3])

                if perturb == "shadow":
                    is_sh = True
                elif perturb == "shift_scale":
                    is_sh = False
                else:
                    is_sh = bool(rng.random() < 0.50)

                if is_sh:
                    ext = float(rng.uniform(0.30, 0.65))
                    x1 = gb[0] + float(rng.uniform(-0.10, 0.08)) * gw
                    y1 = gb[1] + float(rng.uniform(-0.10, 0.08)) * gh
                    x2 = gb[2] + ext * sdx_u * gw + float(rng.uniform(-0.08, 0.12)) * gw
                    y2 = gb[3] + ext * sdy_u * gh + float(rng.uniform(-0.08, 0.12)) * gh
                else:
                    sx = float(rng.uniform(0.76, 1.36))
                    sy = float(rng.uniform(0.76, 1.36))
                    dx = float(rng.uniform(-0.26, 0.26)) * gw
                    dy = float(rng.uniform(-0.26, 0.26)) * gh
                    x1, y1 = gcx + dx - 0.5 * gw * sx, gcy + dy - 0.5 * gh * sy
                    x2, y2 = gcx + dx + 0.5 * gw * sx, gcy + dy + 0.5 * gh * sy

                px1 = float(np.clip(x1, 0.0, max(0.0, W - 4.0)))
                py1 = float(np.clip(y1, 0.0, max(0.0, H - 4.0)))
                px2 = float(np.clip(x2, px1 + 4.0, float(W)))
                py2 = float(np.clip(y2, py1 + 4.0, float(H)))
                pb = (px1, py1, px2, py2)

                det = self._refine_detailed(fr, pb)
                all_boxes = {"raw": [round(v, 1) for v in pb], **det["boxes"]}
                metrics = {
                    k: {
                        "iou": round(float(bbox_iou(b, gb)), 4),
                        "err_px": round(_center_err(b, gb), 2),
                    }
                    for k, b in all_boxes.items()
                }
                items.append({
                    "id": idx,
                    "label": r.label,
                    "is_shadow": is_sh,
                    "gt": [round(v, 1) for v in gb],
                    "boxes": all_boxes,
                    "metrics": metrics,
                    "p_shadow": det["p_shadow"],
                    "side_votes": det["side_votes"],
                    "heatmap_7x7": det["heatmap_7x7"],
                })

            ticks_delta = int(self.refiner.os.core.ticks) - ticks_before

        # Aggregate frame metrics per method
        method_keys = ("raw", "cue24", "conv_side", "consensus", "shadow_gated", "shadow_gated_consensus")
        summary = {}
        for mk in method_keys:
            if not items:
                summary[mk] = {"mean_iou": 0.0, "iou_ge_50": 0.0, "iou_ge_70": 0.0, "mean_err_px": 0.0}
                continue
            ious = [it["metrics"][mk]["iou"] for it in items]
            errs = [it["metrics"][mk]["err_px"] for it in items]
            summary[mk] = {
                "mean_iou": round(float(np.mean(ious)), 4),
                "iou_ge_50": round(float(np.mean([v >= 0.50 for v in ious])), 4),
                "iou_ge_70": round(float(np.mean([v >= 0.70 for v in ious])), 4),
                "mean_err_px": round(float(np.mean(errs)), 2),
            }

        payload = {
            "video": video_key,
            "frame": frame_idx,
            "perturb": perturb,
            "seed": seed,
            "n_objects": len(items),
            "ticks": ticks_delta,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "summary": summary,
            "items": items,
        }
        with self._lock:
            self._eval_cache[ck] = payload
            if len(self._eval_cache) > 60:
                self._eval_cache.popitem(last=False)
        return payload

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
<title>Syn²Pre — GUI Online Convoluzione Bounding Box</title>
<style>
  :root {
    --bg: #090f1d; --panel: #11192c; --panel2: #19243d; --border: #2a3a58;
    --text: #e2e8f0; --muted: #94a3b8;
    --gt: #ffffff; --raw: #f59e0b; --cue: #f472b6; --side: #14b8a6;
    --cons: #38bdf8; --gate: #a855f7; --win: #22c55e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "Segoe UI", system-ui, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; overflow: hidden;
    display: flex; flex-direction: column;
  }
  header {
    padding: 10px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
  }
  header h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: 0.2px; }
  .badge {
    font-size: 11px; padding: 3px 9px; border-radius: 999px;
    background: rgba(34,197,94,0.16); color: #86efac; border: 1px solid rgba(34,197,94,0.4);
  }
  .badge.blue {
    background: rgba(56,189,248,0.14); color: #7dd3fc; border-color: rgba(56,189,248,0.4);
  }
  .main {
    flex: 1; display: grid; grid-template-columns: 1fr 390px; min-height: 0;
  }
  .viewport-col {
    display: flex; flex-direction: column; padding: 12px; gap: 10px; min-height: 0;
  }
  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px;
  }
  select, button, input[type="number"] {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 9px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: #60a5fa; }
  button.primary { background: #2563eb; border-color: #3b82f6; font-weight: 600; }
  .canvas-wrap {
    flex: 1; position: relative; background: #050811; border: 1px solid var(--border);
    border-radius: 10px; overflow: hidden; display: flex; align-items: center; justify-content: center;
    min-height: 0;
  }
  canvas#mainCanvas { max-width: 100%; max-height: 100%; cursor: crosshair; }
  .scrubber {
    display: flex; align-items: center; gap: 10px; background: var(--panel);
    border: 1px solid var(--border); border-radius: 10px; padding: 8px 12px; font-size: 12px;
  }
  .scrubber input[type="range"] { flex: 1; accent-color: #3b82f6; }
  .side-col {
    background: var(--panel); border-left: 1px solid var(--border);
    padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px;
  }
  .card {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
  }
  .card h2 {
    margin: 0 0 8px 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.6px; color: #cbd5e1;
  }
  .layers { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 12px; }
  .layer-pill {
    display: flex; align-items: center; gap: 6px; padding: 5px 7px; border-radius: 7px;
    background: rgba(15,23,42,0.55); border: 1px solid var(--border); cursor: pointer; user-select: none;
  }
  .dot { width: 10px; height: 10px; border-radius: 2px; flex-shrink: 0; }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  th, td { padding: 4px 4px; text-align: right; border-bottom: 1px solid rgba(148,163,184,0.14); }
  th:first-child, td:first-child { text-align: left; }
  tr.win td { color: #86efac; font-weight: 600; }
  .insp-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .insp-box {
    background: #080d18; border: 1px solid var(--border); border-radius: 8px; padding: 4px; text-align: center;
  }
  .insp-box canvas, .insp-box img { width: 100%; aspect-ratio: 1; border-radius: 5px; display: block; object-fit: cover; }
  .insp-cap { font-size: 10.5px; color: var(--muted); margin-top: 4px; }
  .side-bars { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px; font-size: 11.5px; }
  .sbar { background: #0b1222; border: 1px solid var(--border); border-radius: 6px; padding: 5px 7px; }
  .kv { display: flex; justify-content: space-between; font-size: 12px; padding: 2px 0; }
  .hint { font-size: 11px; color: var(--muted); }
  .loading {
    position: absolute; top: 10px; right: 12px; background: rgba(15,23,42,0.9);
    border: 1px solid #3b82f6; color: #93c5fd; padding: 4px 10px; border-radius: 999px;
    font-size: 11.5px; display: none;
  }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:10px;">
    <h1>Syn²Pre — GUI Online Convoluzione Bounding Box</h1>
    <span class="badge">100% Puro BipolarOS · Zero Reti Neurali</span>
    <span class="badge blue" id="ticksBadge">Tick: —</span>
  </div>
  <div style="font-size:11.5px;color:#94a3b8;" id="metaInfo">Caricamento...</div>
</header>

<div class="main">
  <div class="viewport-col">
    <div class="toolbar">
      <label class="hint">Video Unseen:</label>
      <select id="videoSel"></select>
      <label class="hint">Perturbazione:</label>
      <select id="perturbSel">
        <option value="mixed">Misto (Ombra + Shift/Scala)</option>
        <option value="shadow">Solo Code d'Ombra</option>
        <option value="shift_scale">Solo Shift + Scala</option>
      </select>
      <label class="hint">Seed:</label>
      <input id="seedInp" type="number" value="123" style="width:68px"/>
      <button class="primary" id="btnRefresh">Ricalcola Frame</button>
      <button id="btnPlay">▶ Play</button>
    </div>

    <div class="canvas-wrap">
      <canvas id="mainCanvas"></canvas>
      <div class="loading" id="loadingTag">Esecuzione BipolarOS live...</div>
    </div>

    <div class="scrubber">
      <button id="btnPrev">◀</button>
      <input id="frameRange" type="range" min="0" max="0" value="0"/>
      <button id="btnNext">▶</button>
      <span id="frameLbl" style="min-width:110px;text-align:right;font-variant-numeric:tabular-nums;">Frame 0</span>
    </div>
  </div>

  <div class="side-col">
    <div class="card">
      <h2>Layer Visivi (Clicca per Toggle)</h2>
      <div class="layers" id="layersBox"></div>
    </div>

    <div class="card">
      <h2>Metriche Live sul Frame Corrente</h2>
      <table>
        <thead>
          <tr><th>Metodo</th><th>IoU</th><th>≥.5</th><th>≥.7</th><th>Err(px)</th></tr>
        </thead>
        <tbody id="metricsBody"></tbody>
      </table>
      <div class="hint" id="frameTiming" style="margin-top:6px;">—</div>
    </div>

    <div class="card">
      <h2>Ispettore Oggetto (Clicca un Box sul Video)</h2>
      <div id="inspEmpty" class="hint">Clicca qualsiasi bounding box sul frame per aprire lo zoom 2.0×, la heatmap convoluzionale 7×7 (Oggetto/Ombra/Sfondo) e i voti sui 4 lati condivisi di Conv-Side.</div>
      <div id="inspContent" style="display:none;">
        <div class="kv"><span class="hint">Oggetto / Tipo:</span><strong id="inspTitle">—</strong></div>
        <div class="kv"><span class="hint">Shadow-Gate <code>p_shadow</code>:</span><strong id="inspPsh">—</strong></div>
        <div class="kv"><span class="hint">ΔIoU (SG+Cons vs Grezzo):</span><strong id="inspDelta">—</strong></div>
        <div class="insp-grid" style="margin-top:8px;">
          <div class="insp-box">
            <canvas id="zoomCanvas" width="240" height="240"></canvas>
            <div class="insp-cap">Crop 2.0× (GT / Grezzo / SG+Cons)</div>
          </div>
          <div class="insp-box">
            <canvas id="hmCanvas" width="210" height="210"></canvas>
            <div class="insp-cap">Conv-Heatmap 7×7 (Verde=Ogg, Viola=Ombra)</div>
          </div>
        </div>
        <div class="side-bars" id="sideBars"></div>
      </div>
    </div>
  </div>
</div>

<script>
const METHODS = [
  { key: "gt", label: "Ground Truth", color: "#ffffff", dash: [5,4], on: true },
  { key: "raw", label: "Proposta Grezza", color: "#f59e0b", dash: [], on: true },
  { key: "cue24", label: "Exp05 Cue24", color: "#f472b6", dash: [3,3], on: false },
  { key: "conv_side", label: "Conv-Side 4L", color: "#14b8a6", dash: [], on: false },
  { key: "consensus", label: "Consenso 3S", color: "#38bdf8", dash: [], on: false },
  { key: "shadow_gated", label: "Shadow-Gate", color: "#a855f7", dash: [], on: false },
  { key: "shadow_gated_consensus", label: "SG + Consenso", color: "#22c55e", dash: [], on: true },
];

let state = {
  meta: null, video: null, framePos: 0, data: null, img: null, selectedId: null, playing: false, timer: null
};

function buildLayers() {
  const box = document.getElementById("layersBox");
  box.innerHTML = "";
  METHODS.forEach(m => {
    const lbl = document.createElement("label");
    lbl.className = "layer-pill";
    lbl.innerHTML = `<input type="checkbox" ${m.on ? "checked" : ""} data-k="${m.key}"/>
                     <span class="dot" style="background:${m.color}"></span><span>${m.label}</span>`;
    lbl.querySelector("input").addEventListener("change", (e) => {
      m.on = e.target.checked;
      drawMain();
      if (state.selectedId !== null) drawInspector();
    });
    box.appendChild(lbl);
  });
}

async function init() {
  buildLayers();
  const res = await fetch("/api/meta");
  state.meta = await res.json();
  document.getElementById("metaInfo").textContent =
    `Checkpoint: ${state.meta.checkpoint_name} · Forbidden neural libs: ${state.meta.forbidden.length}`;
  const sel = document.getElementById("videoSel");
  state.meta.videos.forEach(v => {
    const opt = document.createElement("option");
    opt.value = v.key;
    opt.textContent = `${v.key} (${v.width}×${v.height}, ${v.frames.length} frame)`;
    sel.appendChild(opt);
  });
  state.video = state.meta.videos[0];
  sel.addEventListener("change", () => {
    state.video = state.meta.videos.find(v => v.key === sel.value);
    state.framePos = 0;
    state.selectedId = null;
    updateScrubber();
    loadFrame();
  });
  document.getElementById("perturbSel").addEventListener("change", loadFrame);
  document.getElementById("btnRefresh").addEventListener("click", loadFrame);
  document.getElementById("frameRange").addEventListener("input", (e) => {
    state.framePos = parseInt(e.target.value, 10);
    loadFrame();
  });
  document.getElementById("btnPrev").addEventListener("click", () => {
    state.framePos = Math.max(0, state.framePos - 1);
    updateScrubber(); loadFrame();
  });
  document.getElementById("btnNext").addEventListener("click", () => {
    state.framePos = Math.min(state.video.frames.length - 1, state.framePos + 1);
    updateScrubber(); loadFrame();
  });
  document.getElementById("btnPlay").addEventListener("click", togglePlay);
  document.getElementById("mainCanvas").addEventListener("click", onCanvasClick);
  updateScrubber();
  await loadFrame();
}

function updateScrubber() {
  const rng = document.getElementById("frameRange");
  rng.max = Math.max(0, state.video.frames.length - 1);
  rng.value = state.framePos;
  const fidx = state.video.frames[state.framePos];
  document.getElementById("frameLbl").textContent = `Frame ${fidx} (${state.framePos+1}/${state.video.frames.length})`;
}

function togglePlay() {
  state.playing = !state.playing;
  document.getElementById("btnPlay").textContent = state.playing ? "⏸ Pausa" : "▶ Play";
  if (state.playing) {
    state.timer = setInterval(async () => {
      if (!state.playing) return;
      state.framePos = (state.framePos + 1) % state.video.frames.length;
      updateScrubber();
      await loadFrame();
    }, 1100);
  } else if (state.timer) {
    clearInterval(state.timer);
    state.timer = null;
  }
}

async function loadFrame() {
  const fidx = state.video.frames[state.framePos];
  const perturb = document.getElementById("perturbSel").value;
  const seed = parseInt(document.getElementById("seedInp").value || "123", 10);
  document.getElementById("frameLbl").textContent = `Frame ${fidx} (${state.framePos+1}/${state.video.frames.length})`;
  document.getElementById("loadingTag").style.display = "block";

  const imgUrl = `/api/frame?video=${encodeURIComponent(state.video.key)}&frame=${fidx}`;
  const evUrl = `/api/evaluate?video=${encodeURIComponent(state.video.key)}&frame=${fidx}&perturb=${perturb}&seed=${seed}`;
  const [imgRes, evRes] = await Promise.all([
    new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = reject;
      im.src = imgUrl;
    }),
    fetch(evUrl).then(r => r.json())
  ]);
  state.img = imgRes;
  state.data = evRes;
  document.getElementById("loadingTag").style.display = "none";
  document.getElementById("ticksBadge").textContent = `Tick: ${evRes.ticks.toLocaleString("it-IT")}`;
  document.getElementById("frameTiming").textContent =
    `${evRes.n_objects} oggetti · ${evRes.elapsed_ms} ms · ${evRes.ticks.toLocaleString("it-IT")} tick BipolarOS`;
  renderMetricsTable(evRes.summary);
  if (evRes.items.length > 0 && (state.selectedId === null || state.selectedId >= evRes.items.length)) {
    state.selectedId = 0;
  }
  drawMain();
  drawInspector();
}

function renderMetricsTable(sum) {
  const tb = document.getElementById("metricsBody");
  tb.innerHTML = "";
  const order = [
    ["raw", "Proposta Grezza"],
    ["cue24", "Exp05 Cue24"],
    ["conv_side", "Conv-Side 4L"],
    ["consensus", "Consenso 3S"],
    ["shadow_gated", "Shadow-Gate"],
    ["shadow_gated_consensus", "SG + Consenso"],
  ];
  order.forEach(([k, name]) => {
    const s = sum[k];
    const tr = document.createElement("tr");
    if (k === "shadow_gated_consensus") tr.className = "win";
    tr.innerHTML = `<td>${name}</td>
      <td>${s.mean_iou.toFixed(3)}</td>
      <td>${(s.iou_ge_50*100).toFixed(0)}%</td>
      <td>${(s.iou_ge_70*100).toFixed(0)}%</td>
      <td>${s.mean_err_px.toFixed(1)}</td>`;
    tb.appendChild(tr);
  });
}

function drawMain() {
  if (!state.img || !state.data) return;
  const cv = document.getElementById("mainCanvas");
  const ctx = cv.getContext("2d");
  cv.width = state.img.naturalWidth;
  cv.height = state.img.naturalHeight;
  ctx.drawImage(state.img, 0, 0);

  state.data.items.forEach(it => {
    const isSel = it.id === state.selectedId;
    METHODS.forEach(m => {
      if (!m.on) return;
      const b = m.key === "gt" ? it.gt : it.boxes[m.key];
      ctx.save();
      ctx.strokeStyle = m.color;
      ctx.lineWidth = isSel ? 3.2 : 2.0;
      ctx.setLineDash(m.dash);
      ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
      ctx.restore();
    });
    // Tag
    const bWin = it.boxes.shadow_gated_consensus;
    ctx.fillStyle = isSel ? "rgba(34,197,94,0.9)" : "rgba(15,23,42,0.78)";
    ctx.fillRect(bWin[0], Math.max(0, bWin[1] - 18), 118, 17);
    ctx.fillStyle = isSel ? "#041208" : "#e2e8f0";
    ctx.font = "bold 11px Segoe UI, sans-serif";
    const dIou = it.metrics.shadow_gated_consensus.iou - it.metrics.raw.iou;
    ctx.fillText(`#${it.id} ${it.is_shadow ? "SH" : "SS"} Δ${dIou>=0?"+":""}${dIou.toFixed(2)}`, bWin[0] + 4, Math.max(12, bWin[1] - 5));
  });
}

function onCanvasClick(e) {
  if (!state.data || !state.img) return;
  const cv = document.getElementById("mainCanvas");
  const rect = cv.getBoundingClientRect();
  const x = (e.clientX - rect.left) * (cv.width / rect.width);
  const y = (e.clientY - rect.top) * (cv.height / rect.height);
  let best = null, bestD = 1e9;
  state.data.items.forEach(it => {
    const b = it.boxes.raw;
    const inside = x >= b[0] - 10 && x <= b[2] + 10 && y >= b[1] - 10 && y <= b[3] + 10;
    const d = Math.hypot(x - 0.5*(b[0]+b[2]), y - 0.5*(b[1]+b[3]));
    if (inside && d < bestD) { bestD = d; best = it.id; }
  });
  if (best !== null) {
    state.selectedId = best;
    drawMain();
    drawInspector();
  }
}

function drawInspector() {
  if (!state.data || state.selectedId === null) return;
  const it = state.data.items.find(x => x.id === state.selectedId);
  if (!it) return;
  document.getElementById("inspEmpty").style.display = "none";
  document.getElementById("inspContent").style.display = "block";
  document.getElementById("inspTitle").textContent = `#${it.id} ${it.label} (${it.is_shadow ? "Coda d'Ombra" : "Shift+Scala"})`;
  document.getElementById("inspPsh").textContent = `${(it.p_shadow * 100).toFixed(1)}%`;
  const rIou = it.metrics.raw.iou;
  const wIou = it.metrics.shadow_gated_consensus.iou;
  const dIou = wIou - rIou;
  const elD = document.getElementById("inspDelta");
  elD.textContent = `${rIou.toFixed(3)} → ${wIou.toFixed(3)} (${dIou>=0?"+":""}${dIou.toFixed(3)})`;
  elD.style.color = dIou >= 0 ? "#86efac" : "#fda4af";

  // Zoomed crop canvas
  const zc = document.getElementById("zoomCanvas");
  const zctx = zc.getContext("2d");
  const pb = it.boxes.raw;
  const cx = 0.5 * (pb[0] + pb[2]), cy = 0.5 * (pb[1] + pb[3]);
  const side = Math.max(pb[2] - pb[0], pb[3] - pb[1], 12) * 2.0;
  const x1 = cx - 0.5 * side, y1 = cy - 0.5 * side;
  zctx.clearRect(0, 0, zc.width, zc.height);
  zctx.drawImage(state.img, x1, y1, side, side, 0, 0, zc.width, zc.height);
  const scale = zc.width / side;
  const drawZ = (b, col, dash, lw) => {
    zctx.save();
    zctx.strokeStyle = col; zctx.lineWidth = lw; zctx.setLineDash(dash);
    zctx.strokeRect((b[0]-x1)*scale, (b[1]-y1)*scale, (b[2]-b[0])*scale, (b[3]-b[1])*scale);
    zctx.restore();
  };
  drawZ(it.gt, "#ffffff", [5,4], 2.2);
  drawZ(it.boxes.raw, "#f59e0b", [], 2.2);
  drawZ(it.boxes.shadow_gated_consensus, "#22c55e", [], 2.8);

  // 7x7 Conv-Heatmap canvas
  const hc = document.getElementById("hmCanvas");
  const hctx = hc.getContext("2d");
  const cw = hc.width / 7, ch = hc.height / 7;
  it.heatmap_7x7.forEach((p, idx) => {
    const r = Math.floor(idx / 7), c = idx % 7;
    const pBg = p[0], pSh = p[1], pObj = p[2];
    const rr = Math.round(20 + 180 * pSh + 30 * pBg);
    const gg = Math.round(20 + 215 * pObj + 30 * pBg);
    const bb = Math.round(30 + 220 * pSh + 80 * pBg);
    hctx.fillStyle = `rgb(${rr},${gg},${bb})`;
    hctx.fillRect(c * cw, r * ch, cw, ch);
    hctx.strokeStyle = "rgba(0,0,0,0.22)";
    hctx.strokeRect(c * cw, r * ch, cw, ch);
  });

  // 4-side Conv-Side votes
  const sv = it.side_votes;
  document.getElementById("sideBars").innerHTML = `
    <div class="sbar">Lato Sinistro (L): <strong>${sv.L>=0?"+":""}${(sv.L*100).toFixed(1)}%</strong></div>
    <div class="sbar">Lato Destro (R): <strong>${sv.R>=0?"+":""}${(sv.R*100).toFixed(1)}%</strong></div>
    <div class="sbar">Lato Alto (T): <strong>${sv.T>=0?"+":""}${(sv.T*100).toFixed(1)}%</strong></div>
    <div class="sbar">Lato Basso (B): <strong>${sv.B>=0?"+":""}${(sv.B*100).toFixed(1)}%</strong></div>
  `;
}

init();
</script>
</body>
</html>
"""


def build_server(state: ConvGUIState, host: str, port: int) -> ThreadingHTTPServer:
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
            if parsed.path == "/api/meta":
                self._send_json({
                    "checkpoint_name": state.ckpt_path.name,
                    "forbidden": state.forbidden,
                    "videos": list(state.videos.values()),
                })
                return
            if parsed.path == "/api/frame":
                vk = qs.get("video", [next(iter(state.videos))])[0]
                fidx = int(qs.get("frame", ["0"])[0])
                raw = state.get_frame_jpeg(vk, fidx)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "max-age=300")
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/evaluate":
                vk = qs.get("video", [next(iter(state.videos))])[0]
                fidx = int(qs.get("frame", ["0"])[0])
                perturb = qs.get("perturb", ["mixed"])[0]
                seed = int(qs.get("seed", ["123"])[0])
                self._send_json(state.evaluate_frame(vk, fidx, perturb=perturb, seed=seed))
                return
            self._send_json({"error": "Not found"}, status=404)

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    p = argparse.ArgumentParser(description="GUI Web Online per ConvBBoxRefiner Syn²Pre.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8805)
    p.add_argument("--checkpoint", type=str, default=str(PROJ_DIR / "checkpoints" / "conv_bbox_refiner_sdd.json"))
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    state = ConvGUIState(Path(args.checkpoint))
    server = build_server(state, args.host, args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"[Syn²Pre Conv-BBox GUI] Online su {url} (Ctrl+C per uscire)", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.close_all()


if __name__ == "__main__":
    main()
