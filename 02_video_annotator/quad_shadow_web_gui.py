"""GUI Web Online Interattiva per verificare `quad_sphere_shadow` (Quadrupla Sfera + Regressore Coda d'Ombra)
e la taratura delle soglie (`obj_thresh`, `ood_max_ratio`) direttamente sui frame reali SDD.

Zero dipendenze web esterne (solo stdlib Python ``ThreadingHTTPServer`` + HTML5 Canvas):
  - Carica i video di validazione (`bookstore/video1`, `gates/video0`) e test mai visti (`little/video0`, `nexus/video5`, `quad/video2`);
  - Streaming JPEG LRU-cached dei frame reali SDD con Play/Pause e scrubber;
  - Slider LIVE (`obj_thresh`, `ood_max_ratio`, `nms_iou`) con ricalcolo istantaneo client-side di
    **Precision, Recall, F1, Mean IoU, Center-Hit, Class Acc, TP/FP/FN** (sia sul frame corrente sia sull'intera clip!);
  - Interruttore LIVE **Regressore Coda d'Ombra ON/OFF** per vedere subito sui box reali il taglio dell'ombra;
  - Pulsante **Applica Soglie Calibrate (VAL)** e vista comparativa Default vs Calibrato vs Shadow OFF.

Uso:
  python progetti/syn2pre_SDD_project/02_video_annotator/quad_shadow_web_gui.py --port 8799
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import urllib.parse
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.sdd_format import CLASS_COLORS  # noqa: E402
from src.video_io import VideoReader  # noqa: E402


class ViewerState:
    def __init__(self) -> None:
        cache_p = PROJ_DIR / "results" / "quad_shadow_calibration_cache.json"
        sum_p = PROJ_DIR / "results" / "quad_shadow_calibrated_summary.json"
        if not cache_p.is_file() or not sum_p.is_file():
            raise FileNotFoundError(
                f"Eseguire prima calibrate_quad_shadow.py (mancano {cache_p.name} o {sum_p.name})"
            )
        self.cache: dict[str, Any] = json.loads(cache_p.read_text(encoding="utf-8"))
        self.summary: dict[str, Any] = json.loads(sum_p.read_text(encoding="utf-8"))
        self.videos: dict[str, dict[str, Any]] = {}
        for split in ("val", "test"):
            for vk, vd in self.cache.get(split, {}).items():
                entry = dict(vd)
                entry["split"] = split
                self.videos[vk] = entry

        self._readers: dict[str, VideoReader] = {}
        self._lock = threading.Lock()
        self._jpg_cache: OrderedDict[tuple[str, int], bytes] = OrderedDict()

    def get_frame_jpeg(self, video_key: str, frame_idx: int) -> bytes:
        ck = (video_key, frame_idx)
        with self._lock:
            if ck in self._jpg_cache:
                self._jpg_cache.move_to_end(ck)
                return self._jpg_cache[ck]
            vmeta = self.videos[video_key]
            vr = self._readers.get(video_key)
            if vr is None:
                vr = VideoReader(vmeta["video_path"])
                self._readers[video_key] = vr
            fr = vr.read_frame(frame_idx)
            if fr is None:
                raise KeyError(f"Frame {frame_idx} non leggibile per {video_key}")
            buf = io.BytesIO()
            Image.fromarray(fr).save(buf, format="JPEG", quality=82)
            raw = buf.getvalue()
            self._jpg_cache[ck] = raw
            if len(self._jpg_cache) > 120:
                self._jpg_cache.popitem(last=False)
            return raw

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
<title>Syn²Pre — Taratura & Verifica Video Online (`quad_sphere_shadow`)</title>
<style>
  :root {
    --bg: #0b1120; --panel: #151e31; --panel2: #1e2a42; --border: #2e3d59;
    --text: #f1f5f9; --muted: #94a3b8; --blue: #3b82f6; --green: #22c55e;
    --amber: #f59e0b; --rose: #f43f5e; --cyan: #06b6d4;
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family:'Segoe UI',system-ui,sans-serif; background:var(--bg); color:var(--text); }
  header {
    background: linear-gradient(135deg, #0b1120, #172554);
    border-bottom: 1px solid var(--border); padding: 14px 22px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
  }
  header h1 { margin: 0; font-size: 1.18rem; }
  header p { margin: 2px 0 0; font-size: 0.82rem; color: var(--muted); }
  .badge {
    padding: 4px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 700;
    background: rgba(34,197,94,0.16); color: #4ade80; border: 1px solid rgba(74,222,128,0.35);
  }
  .layout { display: grid; grid-template-columns: 1fr 370px; gap: 14px; padding: 16px 20px; max-width: 1580px; margin: 0 auto; }
  @media (max-width: 1120px) { .layout { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-bottom: 14px; }
  .card h3 { margin: 0 0 10px; font-size: 0.96rem; display: flex; justify-content: space-between; align-items: center; }
  .canvas-wrap { background: #050811; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; display:flex; justify-content:center; align-items:center; }
  canvas { max-width: 100%; height: auto; display: block; }
  .controls-bar { display: flex; gap: 8px; align-items: center; margin-top: 10px; flex-wrap: wrap; }
  button, select {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 12px; font-size: 0.84rem; cursor: pointer; font-weight: 600;
  }
  button:hover { border-color: #64748b; }
  button.primary { background: var(--blue); border-color: var(--blue); color: #fff; }
  button.green { background: #15803d; border-color: #22c55e; color: #fff; }
  input[type="range"] { width: 100%; accent-color: var(--blue); cursor: pointer; }
  .slider-row { margin-bottom: 11px; }
  .slider-row label { display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 3px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .kpi { background: var(--panel2); border-radius: 8px; padding: 8px 10px; border: 1px solid rgba(255,255,255,0.05); }
  .kpi .l { font-size: 0.72rem; color: var(--muted); }
  .kpi .v { font-size: 1.18rem; font-weight: 700; }
  .toggles { display: flex; flex-direction: column; gap: 6px; font-size: 0.83rem; margin-top: 8px; }
  .toggles label { display: flex; align-items: center; gap: 8px; cursor: pointer; }
  table { width: 100%; border-collapse: collapse; font-size: 0.79rem; }
  th, td { padding: 6px 6px; text-align: right; border-bottom: 1px solid var(--border); }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); background: rgba(11,17,32,0.5); }
</style>
</head>
<body>
<header>
  <div>
    <h1>Syn²Pre — GUI Online di Taratura & Verifica Video (<code>quad_sphere_shadow</code>)</h1>
    <p>Quadrupla Sfera Unitaria + Regressore Coda d'Ombra (24 cue) • Valutazione live su SDD reale (Validazione + Test Mai Visti)</p>
  </div>
  <span class="badge">100% Pure Syn²Pre • Zero Reti Neurali</span>
</header>

<div class="layout">
  <div>
    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
        <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
          <label style="font-size:0.84rem; color:var(--muted);">Video:</label>
          <select id="video-select" onchange="onVideoChange()"></select>
          <span id="split-badge" class="badge"></span>
        </div>
        <div style="font-size:0.82rem; color:var(--muted);" id="frame-info">Frame 0</div>
      </div>

      <div class="canvas-wrap">
        <canvas id="video-canvas" width="960" height="540"></canvas>
      </div>

      <div class="controls-bar">
        <button class="primary" id="btn-play" onclick="togglePlay()">▶ Play</button>
        <button onclick="stepFrame(-1)">⟨ Prec</button>
        <button onclick="stepFrame(1)">Succ ⟩</button>
        <div style="flex:1; min-width:180px;">
          <input type="range" id="frame-scrubber" min="0" max="0" value="0" oninput="onScrub(this.value)"/>
        </div>
      </div>
    </div>

    <div class="card">
      <h3>Riepilogo Taratura: Default (<code>0.45 / 2.30</code>) vs Calibrato su Validazione vs Shadow OFF</h3>
      <div id="summary-table"></div>
    </div>
  </div>

  <div>
    <div class="card">
      <h3>
        <span>Taratura Live delle Soglie</span>
        <button class="green" style="padding:4px 9px; font-size:0.75rem;" onclick="applyCalibrated()">Applica Calibrate (VAL)</button>
      </h3>
      <div class="slider-row">
        <label><span>Soglia oggetto <code>obj_thresh</code></span><strong id="lbl-obj-thresh">0.45</strong></label>
        <input type="range" id="sl-obj-thresh" min="0.10" max="0.90" step="0.01" value="0.45" oninput="onThreshChange()"/>
      </div>
      <div class="slider-row">
        <label><span>Soglia energia OOD <code>ood_max_ratio</code></span><strong id="lbl-ood-ratio">2.30</strong></label>
        <input type="range" id="sl-ood-ratio" min="0.60" max="2.50" step="0.05" value="2.30" oninput="onThreshChange()"/>
      </div>
      <div class="slider-row">
        <label><span>Soglia sovrapposizione NMS <code>nms_iou</code></span><strong id="lbl-nms">0.38</strong></label>
        <input type="range" id="sl-nms" min="0.15" max="0.75" step="0.01" value="0.38" oninput="onThreshChange()"/>
      </div>
      <div class="toggles">
        <label><input type="checkbox" id="chk-shadow" checked onchange="onThreshChange()"/> <strong>Regressore Coda d'Ombra ON</strong> (usa <code>refined_box</code>)</label>
        <label><input type="checkbox" id="chk-gt" checked onchange="renderCurrentFrame()"/> Mostra Ground Truth reale (tratteggiato giallo)</label>
        <label><input type="checkbox" id="chk-ghost" onchange="renderCurrentFrame()"/> Mostra scartati Ghost (tratteggiato rosso tenue)</label>
        <label><input type="checkbox" id="chk-labels" checked onchange="renderCurrentFrame()"/> Mostra etichette classe & <code>p_obj</code></label>
      </div>
    </div>

    <div class="card">
      <h3>Metriche Live — Intera Clip (<span id="clip-video-name"></span>)</h3>
      <div class="kpi-grid" id="clip-kpis"></div>
      <div style="font-size:0.78rem; color:var(--muted); margin-top:8px;" id="clip-counts"></div>
    </div>

    <div class="card">
      <h3>Metriche Live — Frame Corrente</h3>
      <div class="kpi-grid" id="frame-kpis"></div>
    </div>
  </div>
</div>

<script>
let META = null;
let VDATA = null;
let CUR_KEY = null;
let CUR_POS = 0;
let PLAY_TIMER = null;
let IMG_CACHE = {};

const COLORS = {
  Pedestrian: "#22c55e",
  Biker: "#3b82f6",
  Skater: "#a855f7",
  Cart: "#f59e0b",
  Car: "#ef4444",
  Bus: "#ec4899"
};

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const iw = Math.max(0, x2 - x1), ih = Math.max(0, y2 - y1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 0 ? inter / ua : 0;
}

function getParams() {
  return {
    obj_thresh: parseFloat(document.getElementById('sl-obj-thresh').value),
    ood_max_ratio: parseFloat(document.getElementById('sl-ood-ratio').value),
    nms_iou: parseFloat(document.getElementById('sl-nms').value),
    use_shadow: document.getElementById('chk-shadow').checked
  };
}

function evalFrame(fobj, p) {
  const cands = fobj.dets.filter(d => d.p_object >= p.obj_thresh && d.ood_ratio <= p.ood_max_ratio);
  const ghosts = fobj.dets.filter(d => !(d.p_object >= p.obj_thresh && d.ood_ratio <= p.ood_max_ratio));
  cands.sort((a, b) => b.p_object - a.p_object);
  const kept = [];
  for (const c of cands) {
    const cb = p.use_shadow ? c.refined_box : c.raw_box;
    if (kept.every(k => iou(cb, p.use_shadow ? k.refined_box : k.raw_box) < p.nms_iou)) {
      kept.push(c);
    }
  }
  const gts = fobj.gts;
  const used = new Array(gts.length).fill(false);
  let tp = 0, fp = 0, chits = 0, clsOk = 0;
  const ious = [];
  for (const c of kept) {
    const cb = p.use_shadow ? c.refined_box : c.raw_box;
    const cx = 0.5 * (cb[0] + cb[2]), cy = 0.5 * (cb[1] + cb[3]);
    let bestGi = -1, bestOv = -1;
    for (let gi = 0; gi < gts.length; gi++) {
      if (used[gi]) continue;
      const ov = iou(cb, gts[gi].box);
      if (ov > bestOv) { bestOv = ov; bestGi = gi; }
    }
    if (bestGi >= 0) {
      const gb = gts[bestGi].box;
      if (cx >= gb[0] && cx <= gb[2] && cy >= gb[1] && cy <= gb[3]) chits++;
    }
    if (bestGi >= 0 && bestOv >= 0.25) {
      used[bestGi] = true;
      tp++;
      ious.push(bestOv);
      if (c.label === gts[bestGi].label) clsOk++;
    } else {
      fp++;
    }
  }
  const fn = used.filter(u => !u).length;
  return { kept, ghosts, gts, tp, fp, fn, chits, clsOk, ious };
}

function pct(v) { return (v * 100).toFixed(1) + '%'; }

function renderSummaryTable() {
  const s = META.summary;
  const b = s.val_best;
  let html = `<p style="font-size:0.8rem; color:var(--muted); margin:0 0 8px;">
    Miglior coppia trovata su Validazione (<code>${s.val_keys.join(', ')}</code>):
    <strong style="color:#4ade80;">obj_thresh = ${b.obj_thresh}</strong>,
    <strong style="color:#4ade80;">ood_max_ratio = ${b.ood_max_ratio}</strong>
    (F1 medio VAL = <strong>${pct(b.val_mean_f1)}</strong>, IoU medio VAL = <strong>${b.val_mean_iou.toFixed(3)}</strong>).
  </p>
  <table><thead><tr>
    <th>Video Test Unseen</th>
    <th>Default F1 (IoU)</th>
    <th>Calibrato Shadow ON (F1 / P / R / IoU)</th>
    <th>Shadow OFF (IoU)</th>
    <th>Cls Acc (Cal.)</th>
  </tr></thead><tbody>`;
  for (const [vk, d] of Object.entries(s.test_results)) {
    const df = d.default_045_230, c = d.calibrated_shadow_on, ns = d.calibrated_shadow_off;
    html += `<tr>
      <td><strong>${vk}</strong></td>
      <td>${pct(df.f1)} (${df.mean_iou.toFixed(3)})</td>
      <td><strong style="color:#4ade80;">${pct(c.f1)}</strong> / ${pct(c.precision)} / ${pct(c.recall)} / <strong>${c.mean_iou.toFixed(3)}</strong></td>
      <td>${ns.mean_iou.toFixed(3)}</td>
      <td>${pct(c.class_acc)}</td>
    </tr>`;
  }
  html += `</tbody></table>`;
  document.getElementById('summary-table').innerHTML = html;
}

async function init() {
  const res = await fetch('/api/meta');
  META = await res.json();
  const sel = document.getElementById('video-select');
  META.videos.forEach(v => {
    const opt = document.createElement('option');
    opt.value = v.key;
    opt.textContent = `${v.key} (${v.split === 'val' ? 'VALIDAZIONE' : 'TEST UNSEEN'})`;
    sel.appendChild(opt);
  });
  // Default to unseen little/video0 if present
  const defKey = META.videos.find(v => v.key === 'little/video0') ? 'little/video0' : META.videos[0].key;
  sel.value = defKey;
  renderSummaryTable();
  // Initialize sliders to calibrated validation thresholds
  const b = META.summary.val_best;
  document.getElementById('sl-obj-thresh').value = b.obj_thresh;
  document.getElementById('sl-ood-ratio').value = b.ood_max_ratio;
  await onVideoChange();
}

function applyCalibrated() {
  const b = META.summary.val_best;
  document.getElementById('sl-obj-thresh').value = b.obj_thresh;
  document.getElementById('sl-ood-ratio').value = b.ood_max_ratio;
  document.getElementById('sl-nms').value = 0.38;
  onThreshChange();
}

async function onVideoChange() {
  if (PLAY_TIMER) togglePlay();
  CUR_KEY = document.getElementById('video-select').value;
  const res = await fetch('/api/video_data?key=' + encodeURIComponent(CUR_KEY));
  VDATA = await res.json();
  CUR_POS = 0;
  IMG_CACHE = {};
  const sc = document.getElementById('frame-scrubber');
  sc.max = Math.max(0, VDATA.frames.length - 1);
  sc.value = 0;
  document.getElementById('split-badge').textContent = VDATA.split === 'val' ? 'VALIDAZIONE' : 'TEST MAI VISTO';
  document.getElementById('split-badge').style.color = VDATA.split === 'val' ? '#fbbf24' : '#4ade80';
  document.getElementById('clip-video-name').textContent = CUR_KEY;
  onThreshChange();
}

function onThreshChange() {
  const p = getParams();
  document.getElementById('lbl-obj-thresh').textContent = p.obj_thresh.toFixed(2);
  document.getElementById('lbl-ood-ratio').textContent = p.ood_max_ratio.toFixed(2);
  document.getElementById('lbl-nms').textContent = p.nms_iou.toFixed(2);
  if (!VDATA) return;

  // Recompute whole-clip metrics live
  let tp = 0, fp = 0, fn = 0, chits = 0, clsOk = 0, totGt = 0;
  const ious = [];
  for (const tf of VDATA.frames) {
    const fobj = VDATA.data[String(tf)];
    if (!fobj) continue;
    const ev = evalFrame(fobj, p);
    tp += ev.tp; fp += ev.fp; fn += ev.fn;
    chits += ev.chits; clsOk += ev.clsOk; totGt += ev.gts.length;
    for (const v of ev.ious) ious.push(v);
  }
  const prec = tp / Math.max(tp + fp, 1);
  const rec = tp / Math.max(tp + fn, 1);
  const f1 = 2 * prec * rec / Math.max(prec + rec, 1e-12);
  const miou = ious.length ? ious.reduce((a, b) => a + b, 0) / ious.length : 0;

  document.getElementById('clip-kpis').innerHTML = `
    <div class="kpi"><div class="l">F1 Score</div><div class="v" style="color:#4ade80">${pct(f1)}</div></div>
    <div class="kpi"><div class="l">Mean IoU</div><div class="v" style="color:#38bdf8">${miou.toFixed(3)}</div></div>
    <div class="kpi"><div class="l">Precision</div><div class="v">${pct(prec)}</div></div>
    <div class="kpi"><div class="l">Recall</div><div class="v">${pct(rec)}</div></div>
    <div class="kpi"><div class="l">Center-Hit</div><div class="v">${pct(chits / Math.max(totGt, 1))}</div></div>
    <div class="kpi"><div class="l">Class Acc (TP)</div><div class="v">${pct(clsOk / Math.max(tp, 1))}</div></div>
  `;
  document.getElementById('clip-counts').textContent = `TP=${tp} • FP=${fp} • FN=${fn} • Totale box GT=${totGt}`;
  renderCurrentFrame();
}

function onScrub(v) {
  CUR_POS = parseInt(v, 10);
  renderCurrentFrame();
}

function stepFrame(delta) {
  if (!VDATA) return;
  CUR_POS = (CUR_POS + delta + VDATA.frames.length) % VDATA.frames.length;
  document.getElementById('frame-scrubber').value = CUR_POS;
  renderCurrentFrame();
}

function togglePlay() {
  const btn = document.getElementById('btn-play');
  if (PLAY_TIMER) {
    clearInterval(PLAY_TIMER);
    PLAY_TIMER = null;
    btn.textContent = '▶ Play';
  } else {
    btn.textContent = '⏸ Pausa';
    PLAY_TIMER = setInterval(() => stepFrame(1), 220);
  }
}

function renderCurrentFrame() {
  if (!VDATA) return;
  const tf = VDATA.frames[CUR_POS];
  document.getElementById('frame-info').textContent = `Frame ${tf} (${CUR_POS + 1} / ${VDATA.frames.length})`;
  const key = CUR_KEY + ':' + tf;
  if (IMG_CACHE[key]) {
    drawOnCanvas(IMG_CACHE[key], tf);
    return;
  }
  const img = new Image();
  img.onload = () => {
    IMG_CACHE[key] = img;
    if (VDATA.frames[CUR_POS] === tf) drawOnCanvas(img, tf);
  };
  img.src = `/api/frame?key=${encodeURIComponent(CUR_KEY)}&frame=${tf}`;
}

function drawOnCanvas(img, tf) {
  const canvas = document.getElementById('video-canvas');
  const maxW = 980;
  const scale = Math.min(1, maxW / img.width);
  canvas.width = Math.round(img.width * scale);
  canvas.height = Math.round(img.height * scale);
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  const fobj = VDATA.data[String(tf)];
  if (!fobj) return;
  const p = getParams();
  const ev = evalFrame(fobj, p);
  const showGT = document.getElementById('chk-gt').checked;
  const showGhost = document.getElementById('chk-ghost').checked;
  const showLbl = document.getElementById('chk-labels').checked;

  // Frame KPIs
  const prec = ev.tp / Math.max(ev.tp + ev.fp, 1);
  const rec = ev.tp / Math.max(ev.tp + ev.fn, 1);
  const f1 = 2 * prec * rec / Math.max(prec + rec, 1e-12);
  const miou = ev.ious.length ? ev.ious.reduce((a, b) => a + b, 0) / ev.ious.length : 0;
  document.getElementById('frame-kpis').innerHTML = `
    <div class="kpi"><div class="l">F1 Frame</div><div class="v">${pct(f1)}</div></div>
    <div class="kpi"><div class="l">IoU Frame</div><div class="v">${miou.toFixed(3)}</div></div>
    <div class="kpi"><div class="l">TP / FP / FN</div><div class="v" style="font-size:1.0rem;">${ev.tp} / ${ev.fp} / ${ev.fn}</div></div>
    <div class="kpi"><div class="l">GT / Pred</div><div class="v" style="font-size:1.0rem;">${ev.gts.length} / ${ev.kept.length}</div></div>
  `;

  // Ghost filtered-out detections
  if (showGhost) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(244,63,94,0.45)';
    ctx.lineWidth = 1.3;
    for (const d of ev.ghosts) {
      const b = p.use_shadow ? d.refined_box : d.raw_box;
      ctx.strokeRect(b[0]*scale, b[1]*scale, (b[2]-b[0])*scale, (b[3]-b[1])*scale);
    }
    ctx.restore();
  }

  // Ground Truth overlay
  if (showGT) {
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = '#fde047';
    ctx.lineWidth = 2.0;
    for (const g of ev.gts) {
      const b = g.box;
      ctx.strokeRect(b[0]*scale, b[1]*scale, (b[2]-b[0])*scale, (b[3]-b[1])*scale);
      if (showLbl) {
        ctx.fillStyle = 'rgba(0,0,0,0.6)';
        ctx.fillRect(b[0]*scale, Math.max(0, b[1]*scale - 14), 68, 14);
        ctx.fillStyle = '#fde047'; ctx.font = 'bold 10px Segoe UI';
        ctx.fillText('GT:' + g.label.slice(0,5), b[0]*scale + 2, Math.max(10, b[1]*scale - 3));
      }
    }
    ctx.restore();
  }

  // Predicted boxes
  for (const d of ev.kept) {
    const b = p.use_shadow ? d.refined_box : d.raw_box;
    const col = COLORS[d.label] || '#38bdf8';
    ctx.strokeStyle = col;
    ctx.lineWidth = 2.4;
    ctx.strokeRect(b[0]*scale, b[1]*scale, (b[2]-b[0])*scale, (b[3]-b[1])*scale);
    if (showLbl) {
      const txt = `${d.label.slice(0,4)} ${d.p_object.toFixed(2)}`;
      ctx.fillStyle = col;
      ctx.fillRect(b[0]*scale, b[3]*scale, 64, 15);
      ctx.fillStyle = '#090f1d'; ctx.font = 'bold 10px Segoe UI';
      ctx.fillText(txt, b[0]*scale + 3, b[3]*scale + 11);
    }
  }
}

init();
</script>
</body>
</html>
"""


def make_handler(state: ViewerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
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
                vlist = [{"key": k, "split": v["split"], "frames": len(v["frames"])} for k, v in state.videos.items()]
                self._send_json({"videos": vlist, "summary": state.summary})
                return

            if parsed.path == "/api/video_data":
                key = qs.get("key", [""])[0]
                if key not in state.videos:
                    self.send_error(404, "Video not found")
                    return
                self._send_json(state.videos[key])
                return

            if parsed.path == "/api/frame":
                key = qs.get("key", [""])[0]
                fidx = int(qs.get("frame", ["0"])[0])
                try:
                    raw = state.get_frame_jpeg(key, fidx)
                except Exception as exc:
                    self.send_error(404, str(exc))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(404, "Not Found")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="GUI Web Online Taratura & Verifica quad_sphere_shadow")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    state = ViewerState()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    url = f"http://{args.host}:{args.port}/"
    print(f"[Syn²Pre Quad+Shadow Web GUI] Server attivo su {url}", flush=True)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        state.close_all()


if __name__ == "__main__":
    main()
