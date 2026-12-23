"""GUI Web Online di Calibrazione e Verifica Manuale per i modelli 24VID (`sdd_real_sharp_strict_24vid` + `shadow_gated`).

Zero dipendenze web esterne (solo stdlib Python `ThreadingHTTPServer` + HTML5 Canvas):
  - Carica `results/conv24_calibration_cache.json` e `results/conv24_calibration_summary.json`;
  - Permette di ispezionare frame reali di `VAL` (`coupa/video2`, `gates/video1`) e `TEST` (`coupa/video0`, `nexus/video5`);
  - Slider LIVE a 60 FPS per `gate_thresh`, `ood_energy_mult`, `motion_obj_thresh`, `nms_iou`, `iou_thresh`;
  - Interruttore LIVE **`24VID shadow_gated` ON/OFF** + pulsanti preset ("Vecchio --strict" vs "Calibrato su VAL");
  - Ricalcolo istantaneo client-side di **TP, FP, FN, Precision, Recall, F1, Mean IoU, ClsAcc** sul frame corrente e su tutta la clip.

Uso:
  C:\\Users\\dciam\\anaconda3\\python.exe progetti\\syn2pre_sdd_project\\02_video_annotator\\conv24_calib_web_gui.py --port 8807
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

from src.video_io import VideoReader  # noqa: E402


class Calib24State:
    def __init__(self) -> None:
        c_p = PROJ_DIR / "results" / "conv24_calibration_cache.json"
        s_p = PROJ_DIR / "results" / "conv24_calibration_summary.json"
        if not c_p.is_file() or not s_p.is_file():
            raise FileNotFoundError(f"Mancano {c_p.name} o {s_p.name}: eseguire prima calibrate_conv24.py")
        self.cache: dict[str, Any] = json.loads(c_p.read_text(encoding="utf-8"))
        self.summary: dict[str, Any] = json.loads(s_p.read_text(encoding="utf-8"))
        self.videos: dict[str, dict[str, Any]] = {}
        for split in ("val", "test"):
            for vk, vd in self.cache.get(split, {}).items():
                entry = dict(vd)
                entry["split"] = split
                self.videos[vk] = entry
        self._readers: dict[str, VideoReader] = {}
        self._jpg_cache: OrderedDict[tuple[str, int], bytes] = OrderedDict()
        self._lock = threading.Lock()

    def get_frame_jpeg(self, vk: str, fidx: int) -> bytes:
        ck = (vk, fidx)
        with self._lock:
            if ck in self._jpg_cache:
                self._jpg_cache.move_to_end(ck)
                return self._jpg_cache[ck]
            vr = self._readers.get(vk)
            if vr is None:
                vr = VideoReader(self.videos[vk]["video_path"])
                self._readers[vk] = vr
            fr = vr.read_frame(fidx)
            if fr is None:
                raise KeyError(f"Frame {fidx} non leggibile per {vk}")
            buf = io.BytesIO()
            Image.fromarray(fr).save(buf, format="JPEG", quality=82)
            raw = buf.getvalue()
            self._jpg_cache[ck] = raw
            if len(self._jpg_cache) > 100:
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
<title>Syn²Pre 24VID — GUI Calibrazione & Verifica Manuale</title>
<style>
  :root {
    --bg: #080f1e; --panel: #10192d; --panel2: #182540; --border: #2c3e60;
    --text: #e2e8f0; --muted: #94a3b8;
    --gt: #f8fafc; --raw: #f59e0b; --sg: #22c55e; --fp: #f43f5e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "Segoe UI", system-ui, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; overflow: hidden;
    display: flex; flex-direction: column;
  }
  header {
    padding: 10px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }
  header h1 { margin: 0; font-size: 16px; font-weight: 700; }
  .pill {
    font-size: 11px; padding: 3px 9px; border-radius: 999px;
    background: rgba(34,197,94,0.16); color: #86efac; border: 1px solid rgba(34,197,94,0.4);
  }
  .pill.amber { background: rgba(245,158,11,0.15); color: #fde68a; border-color: rgba(245,158,11,0.4); }
  .main { flex: 1; display: grid; grid-template-columns: 1fr 370px; min-height: 0; }
  .left { display: flex; flex-direction: column; padding: 12px; gap: 10px; min-height: 0; }
  .bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; font-size: 12px;
  }
  select, button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: #60a5fa; }
  button.primary { background: #16a34a; border-color: #22c55e; font-weight: 600; color: #041208; }
  button.active { background: #2563eb; border-color: #3b82f6; }
  .cv-wrap {
    flex: 1; background: #040812; border: 1px solid var(--border); border-radius: 10px;
    display: flex; align-items: center; justify-content: center; overflow: hidden; min-height: 0;
  }
  canvas { max-width: 100%; max-height: 100%; }
  .right {
    background: var(--panel); border-left: 1px solid var(--border);
    padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 11px;
  }
  .card {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
  }
  .card h2 {
    margin: 0 0 8px 0; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.6px; color: #cbd5e1;
  }
  .sl-row { display: flex; flex-direction: column; gap: 2px; margin-bottom: 8px; font-size: 12px; }
  .sl-top { display: flex; justify-content: space-between; }
  .sl-row input[type="range"] { width: 100%; accent-color: #22c55e; }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  th, td { padding: 4px 3px; text-align: right; border-bottom: 1px solid rgba(148,163,184,0.14); }
  th:first-child, td:first-child { text-align: left; }
  tr.hi td { color: #86efac; font-weight: 600; }
  .toggles { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 11.5px; }
  .tg {
    display: flex; align-items: center; gap: 6px; background: rgba(8,15,30,0.6);
    border: 1px solid var(--border); border-radius: 6px; padding: 5px 7px; cursor: pointer;
  }
  .dot { width: 10px; height: 10px; border-radius: 2px; }
  .hint { font-size: 11px; color: var(--muted); }
  .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:10px;">
    <h1>Syn²Pre 24VID — Calibrazione & Verifica Manuale</h1>
    <span class="pill" id="tempPill">T calib: —</span>
    <span class="pill amber" id="splitPill">VAL / TEST</span>
  </div>
  <div class="hint">100% puro BipolarOS · Zero reti neurali · Ricalcolo live 60 FPS</div>
</header>

<div class="main">
  <div class="left">
    <div class="bar">
      <label class="hint">Video:</label>
      <select id="vidSel"></select>
      <button id="btnPlay">▶ Play</button>
      <button id="btnPrev">◀</button>
      <input type="range" id="fRange" min="0" max="0" value="0" style="flex:1;accent-color:#3b82f6;"/>
      <button id="btnNext">▶</button>
      <span id="fLbl" style="min-width:110px;text-align:right;font-variant-numeric:tabular-nums;">Frame —</span>
    </div>
    <div class="cv-wrap"><canvas id="cv"></canvas></div>
    <div class="bar" style="justify-content:space-between;">
      <span class="hint">Verde = TP con <code>shadow_gated</code> · Rosso = FP · Bianco tratteggiato = Ground Truth · Arancione = Box grezzo pre-refiner</span>
      <span id="frameQuick" style="font-weight:600;color:#86efac;">—</span>
    </div>
  </div>

  <div class="right">
    <div class="card">
      <h2>Preset Rapidi</h2>
      <div class="btn-row">
        <button id="btnOld">Vecchio --strict</button>
        <button class="primary" id="btnCalib">Calibrato su VAL</button>
        <button id="btnSG" class="active">shadow_gated: ON</button>
      </div>
    </div>

    <div class="card">
      <h2>Soglie Live (Ricalcolo Istantaneo)</h2>
      <div class="sl-row">
        <div class="sl-top"><span><code>gate_thresh</code> (objectness)</span><strong id="vGate">0.30</strong></div>
        <input id="sGate" type="range" min="0.05" max="0.80" step="0.01" value="0.30"/>
      </div>
      <div class="sl-row">
        <div class="sl-top"><span><code>ood_energy_mult</code> (max energia)</span><strong id="vEne">2.50</strong></div>
        <input id="sEne" type="range" min="1.00" max="4.00" step="0.05" value="2.50"/>
      </div>
      <div class="sl-row">
        <div class="sl-top"><span><code>motion_obj_thresh</code></span><strong id="vMot">0.30</strong></div>
        <input id="sMot" type="range" min="0.05" max="0.80" step="0.01" value="0.30"/>
      </div>
      <div class="sl-row">
        <div class="sl-top"><span><code>nms_iou</code></span><strong id="vNms">0.40</strong></div>
        <input id="sNms" type="range" min="0.20" max="0.80" step="0.02" value="0.40"/>
      </div>
      <div class="sl-row" style="margin-bottom:0;">
        <div class="sl-top"><span>Soglia IoU valutazione</span><strong id="vIou">0.30</strong></div>
        <input id="sIou" type="range" min="0.15" max="0.60" step="0.05" value="0.30"/>
      </div>
    </div>

    <div class="card">
      <h2>Layer Visivi</h2>
      <div class="toggles">
        <label class="tg"><input type="checkbox" id="tGt" checked/><span class="dot" style="background:#f8fafc"></span>Ground Truth</label>
        <label class="tg"><input type="checkbox" id="tRaw"/><span class="dot" style="background:#f59e0b"></span>Pre-refiner</label>
        <label class="tg"><input type="checkbox" id="tDet" checked/><span class="dot" style="background:#22c55e"></span>TP / Box attivi</label>
        <label class="tg"><input type="checkbox" id="tFp" checked/><span class="dot" style="background:#f43f5e"></span>Mostra FP</label>
      </div>
    </div>

    <div class="card">
      <h2>Metriche Clip Corrente (SG OFF vs SG ON)</h2>
      <table>
        <thead><tr><th>Modalità</th><th>P</th><th>R</th><th>F1</th><th>IoU</th><th>Cls</th></tr></thead>
        <tbody id="clipBody"></tbody>
      </table>
      <div class="hint" id="clipCounts" style="margin-top:6px;">—</div>
    </div>

    <div class="card">
      <h2>Riepilogo Calibrazione Temperatura Refiner</h2>
      <div class="hint" id="refCalTxt">—</div>
    </div>
  </div>
</div>

<script>
let S = {
  meta: null, vk: null, fi: 0, img: null, imgKey: "", useSG: true, playing: false, timer: null
};

function iou(a, b) {
  const ix1 = Math.max(a[0], b[0]), iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]), iy2 = Math.min(a[3], b[3]);
  const iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const aa = Math.max(0, a[2]-a[0]) * Math.max(0, a[3]-a[1]);
  const ab = Math.max(0, b[2]-b[0]) * Math.max(0, b[3]-b[1]);
  return inter / Math.max(aa + ab - inter, 1e-9);
}

function getParams() {
  return {
    g: parseFloat(document.getElementById("sGate").value),
    e: parseFloat(document.getElementById("sEne").value),
    m: parseFloat(document.getElementById("sMot").value),
    nms: parseFloat(document.getElementById("sNms").value),
    evalIou: parseFloat(document.getElementById("sIou").value),
  };
}

function setParams(p) {
  document.getElementById("sGate").value = p.gate_thresh;
  document.getElementById("sEne").value = p.ood_energy_mult;
  document.getElementById("sMot").value = p.motion_obj_thresh;
  refresh();
}

function evalFrame(fd, p, useSG) {
  const cands = fd.props.filter(x => x.p_gate >= p.g && x.e_ratio <= p.e && x.p_obj >= p.m)
    .sort((a,b) => Math.min(b.p_obj, b.p_gate) - Math.min(a.p_obj, a.p_gate));
  const keep = [];
  cands.forEach(c => {
    const bx = useSG ? c.box_sg : c.box_raw;
    if (keep.every(k => iou(bx, useSG ? k.box_sg : k.box_raw) < p.nms)) keep.push(c);
  });
  const matchedGt = new Set();
  const dets = [];
  let tp = 0, fp = 0, clsOk = 0;
  const ious = [];
  keep.forEach(k => {
    const bx = useSG ? k.box_sg : k.box_raw;
    let bestI = -1, bestOv = p.evalIou;
    fd.gts.forEach((g, gi) => {
      if (matchedGt.has(gi)) return;
      const ov = iou(bx, g.box);
      if (ov >= bestOv) { bestOv = ov; bestI = gi; }
    });
    if (bestI >= 0) {
      matchedGt.add(bestI); tp++; ious.push(bestOv);
      const cok = k.label === fd.gts[bestI].label;
      if (cok) clsOk++;
      dets.push({ ...k, box: bx, isTP: true, ov: bestOv, gtLbl: fd.gts[bestI].label });
    } else {
      fp++;
      dets.push({ ...k, box: bx, isTP: false, ov: 0 });
    }
  });
  const fn = fd.gts.length - matchedGt.size;
  return { tp, fp, fn, clsOk, ious, dets };
}

function evalClip(vd, p, useSG) {
  let tp=0, fp=0, fn=0, clsOk=0, allIous=[];
  vd.frames.forEach(fd => {
    const r = evalFrame(fd, p, useSG);
    tp += r.tp; fp += r.fp; fn += r.fn; clsOk += r.clsOk;
    allIous.push(...r.ious);
  });
  const pr = tp / Math.max(tp + fp, 1);
  const rc = tp / Math.max(tp + fn, 1);
  const f1 = 2*pr*rc / Math.max(pr + rc, 1e-9);
  const mi = allIous.length ? allIous.reduce((a,b)=>a+b,0)/allIous.length : 0;
  const ca = clsOk / Math.max(tp, 1);
  return { tp, fp, fn, pr, rc, f1, mi, ca };
}

async function init() {
  const res = await fetch("/api/data");
  S.meta = await res.json();
  const sum = S.meta.summary;
  const bt = sum.refiner_temp_calibration_val.best;
  const dt = sum.refiner_temp_calibration_val.default;
  document.getElementById("tempPill").textContent = `T calib: Tb=${bt.t_box} Ts=${bt.t_side} Tg=${bt.t_gate}`;
  document.getElementById("refCalTxt").innerHTML =
    `Default VAL IoU: <strong>${dt.val_all_iou.toFixed(4)}</strong> (SH ${dt.val_sh_iou.toFixed(3)}, SS ${dt.val_ss_iou.toFixed(3)})<br/>` +
    `Calibrato VAL IoU: <strong style="color:#86efac">${bt.val_all_iou.toFixed(4)}</strong> (SH ${bt.val_sh_iou.toFixed(3)}, SS ${bt.val_ss_iou.toFixed(3)}, s=${bt.strength})`;

  const sel = document.getElementById("vidSel");
  Object.values(S.meta.videos).forEach(v => {
    const opt = document.createElement("option");
    opt.value = v.key;
    opt.textContent = `[${v.split.toUpperCase()}] ${v.key} (${v.frames.length} fr)`;
    sel.appendChild(opt);
  });
  // Start on coupa/video0 TEST so user sees real improvement immediately!
  S.vk = S.meta.videos["coupa/video0"] ? "coupa/video0" : Object.keys(S.meta.videos)[0];
  sel.value = S.vk;
  sel.onchange = () => { S.vk = sel.value; S.fi = 0; syncRange(); loadFrame(); };

  ["sGate","sEne","sMot","sNms","sIou","tGt","tRaw","tDet","tFp"].forEach(id =>
    document.getElementById(id).addEventListener("input", refresh)
  );
  document.getElementById("btnOld").onclick = () => setParams(sum.detector_default_strict);
  document.getElementById("btnCalib").onclick = () => setParams(sum.detector_calibrated_val);
  document.getElementById("btnSG").onclick = () => {
    S.useSG = !S.useSG;
    const b = document.getElementById("btnSG");
    b.textContent = `shadow_gated: ${S.useSG ? "ON" : "OFF"}`;
    b.classList.toggle("active", S.useSG);
    refresh();
  };
  document.getElementById("btnPrev").onclick = () => { const n = S.meta.videos[S.vk].frames.length; S.fi = (S.fi - 1 + n) % n; syncRange(); loadFrame(); };
  document.getElementById("btnNext").onclick = () => { const n = S.meta.videos[S.vk].frames.length; S.fi = (S.fi + 1) % n; syncRange(); loadFrame(); };
  document.getElementById("btnPlay").onclick = togglePlay;
  document.getElementById("fRange").addEventListener("input", e => { S.fi = parseInt(e.target.value, 10); loadFrame(); });

  setParams(sum.detector_calibrated_val);
  syncRange();
  await loadFrame();
}

function syncRange() {
  const n = S.meta.videos[S.vk].frames.length;
  const r = document.getElementById("fRange");
  r.max = Math.max(0, n - 1);
  r.value = S.fi;
}

function togglePlay() {
  S.playing = !S.playing;
  document.getElementById("btnPlay").textContent = S.playing ? "⏸ Pausa" : "▶ Play";
  if (S.playing) {
    S.timer = setInterval(async () => {
      if (!S.playing) return;
      const n = S.meta.videos[S.vk].frames.length;
      S.fi = (S.fi + 1) % n;
      syncRange();
      await loadFrame();
    }, 650);
  } else if (S.timer) {
    clearInterval(S.timer); S.timer = null;
  }
}

async function loadFrame() {
  const vd = S.meta.videos[S.vk];
  const fd = vd.frames[S.fi];
  document.getElementById("splitPill").textContent = `${vd.split.toUpperCase()}: ${vd.key}`;
  document.getElementById("fLbl").textContent = `Frame ${fd.frame} (${S.fi+1}/${vd.frames.length})`;
  const key = `${S.vk}_${fd.frame}`;
  if (S.imgKey !== key) {
    S.img = await new Promise((res, rej) => {
      const im = new Image(); im.onload = () => res(im); im.onerror = rej;
      im.src = `/api/frame?video=${encodeURIComponent(S.vk)}&frame=${fd.frame}`;
    });
    S.imgKey = key;
  }
  refresh();
}

function refresh() {
  if (!S.meta || !S.vk) return;
  const p = getParams();
  document.getElementById("vGate").textContent = p.g.toFixed(2);
  document.getElementById("vEne").textContent = p.e.toFixed(2);
  document.getElementById("vMot").textContent = p.m.toFixed(2);
  document.getElementById("vNms").textContent = p.nms.toFixed(2);
  document.getElementById("vIou").textContent = p.evalIou.toFixed(2);

  const vd = S.meta.videos[S.vk];
  const cOff = evalClip(vd, p, false);
  const cOn  = evalClip(vd, p, true);
  document.getElementById("clipBody").innerHTML = `
    <tr><td>SG OFF</td><td>${(cOff.pr*100).toFixed(1)}%</td><td>${(cOff.rc*100).toFixed(1)}%</td><td>${(cOff.f1*100).toFixed(1)}%</td><td>${cOff.mi.toFixed(3)}</td><td>${(cOff.ca*100).toFixed(0)}%</td></tr>
    <tr class="hi"><td>SG ON</td><td>${(cOn.pr*100).toFixed(1)}%</td><td>${(cOn.rc*100).toFixed(1)}%</td><td>${(cOn.f1*100).toFixed(1)}%</td><td>${cOn.mi.toFixed(3)}</td><td>${(cOn.ca*100).toFixed(0)}%</td></tr>`;
  document.getElementById("clipCounts").textContent = `SG ON: TP=${cOn.tp} · FP=${cOn.fp} · FN=${cOn.fn}`;

  if (!S.img) return;
  const fd = vd.frames[S.fi];
  const fr = evalFrame(fd, p, S.useSG);
  document.getElementById("frameQuick").textContent = `Frame: TP=${fr.tp} · FP=${fr.fp} · FN=${fr.fn}`;

  const cv = document.getElementById("cv");
  const ctx = cv.getContext("2d");
  cv.width = S.img.naturalWidth;
  cv.height = S.img.naturalHeight;
  ctx.drawImage(S.img, 0, 0);

  const showGt = document.getElementById("tGt").checked;
  const showRaw = document.getElementById("tRaw").checked;
  const showDet = document.getElementById("tDet").checked;
  const showFp = document.getElementById("tFp").checked;

  if (showGt) {
    fd.gts.forEach(g => {
      const b = g.box;
      ctx.save(); ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 2.0; ctx.setLineDash([5,4]);
      ctx.strokeRect(b[0], b[1], b[2]-b[0], b[3]-b[1]); ctx.restore();
    });
  }
  fr.dets.forEach(d => {
    if (d.isTP && !showDet) return;
    if (!d.isTP && !showFp) return;
    if (showRaw) {
      const r = d.box_raw;
      ctx.save(); ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.8; ctx.setLineDash([3,3]);
      ctx.strokeRect(r[0], r[1], r[2]-r[0], r[3]-r[1]); ctx.restore();
    }
    const b = d.box;
    const col = d.isTP ? "#22c55e" : "#f43f5e";
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = d.isTP ? 2.8 : 2.0;
    ctx.strokeRect(b[0], b[1], b[2]-b[0], b[3]-b[1]);
    ctx.fillStyle = d.isTP ? "rgba(34,197,94,0.88)" : "rgba(244,63,94,0.85)";
    const tag = d.isTP ? `${d.label} IoU=${d.ov.toFixed(2)}` : `FP g=${d.p_gate.toFixed(2)}`;
    ctx.fillRect(b[0], Math.max(0, b[1]-17), Math.max(92, tag.length*6.8), 16);
    ctx.fillStyle = "#041208"; ctx.font = "bold 11px Segoe UI, sans-serif";
    ctx.fillText(tag, b[0]+3, Math.max(12, b[1]-5));
    ctx.restore();
  });
}

init();
</script>
</body>
</html>
"""


def build_server(state: Calib24State, host: str, port: int) -> ThreadingHTTPServer:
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
            if parsed.path == "/api/data":
                self._send_json({"summary": state.summary, "videos": state.videos})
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
            self._send_json({"error": "Not found"}, status=404)

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    p = argparse.ArgumentParser(description="GUI Web di calibrazione 24VID + shadow_gated.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8807)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    state = Calib24State()
    srv = build_server(state, args.host, args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"[Syn²Pre 24VID Calib GUI] Online su {url} (Ctrl+C per uscire)", flush=True)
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
