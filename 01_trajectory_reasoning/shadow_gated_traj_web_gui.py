"""GUI Web Online per visualizzare LIVE il Trajectory Reasoning con `shadow_gated` (Convoluzionale Syn²Pre).

Confronta sullo stesso frame video reale SDD (`coupa/video0` e `nexus/video5`, annotazioni end-to-end
`auto_annotations_conv/` vs `auto_annotations/` originali vs `Human GT`):
  - La storia osservata (`t=0..7`) con i box medi e i centri usati come input dal modello cinematico;
  - Il futuro REALE (`t=8..19`, bianco tratteggiato);
  - La traiettoria futura predetta da `Syn²Pre` partendo dalle vecchie annotazioni (arancione);
  - La traiettoria futura predetta da `Syn²Pre` partendo dalle annotazioni **`shadow_gated`** (verde smeraldo);
  - Toggle **Occlusione 50%** (`t=2..5` mascherati come `None`) e **Top-20 multimodale**;
  - Selettore rapido delle finestre ordinate per miglioramento `ΔADE@1` + tabella comparativa LIVE.

Zero dipendenze web esterne (solo stdlib Python `ThreadingHTTPServer` + HTML5 Canvas).

Uso:
  C:\\Users\\dciam\\anaconda3\\python.exe progetti\\syn2pre_sdd_project\\01_trajectory_reasoning\\shadow_gated_traj_web_gui.py --port 8806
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

TRAJ_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRAJ_DIR.parent
ANNOTATOR_DIR = PROJECT_ROOT / "02_video_annotator"
SDD_ROOT = PROJECT_ROOT.parent / "SDD"

for p in (TRAJ_DIR / "src", ANNOTATOR_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import compare_existing_vs_conv as cec  # noqa: E402
import compare_gt_vs_annotator as cmp_mod  # noqa: E402
from sdd_features import (  # noqa: E402
    CLASS_NAMES,
    MANEUVER_NAMES,
    N_CLASSES,
    OBS_LEN,
    SEQ_LEN,
    Core,
    FeatureScaler,
    build_synpre_instruction,
    query_to_boundary,
)
from src.video_io import VideoReader  # noqa: E402


def _run_detailed_query(
    core: Core,
    I,
    scaler: FeatureScaler,
    Z_tr: np.ndarray,
    xy_in: np.ndarray,
    wh_in: np.ndarray,
    obs_in: np.ndarray,
    gt_xy_full: np.ndarray,
    top_k: int = 12,
) -> dict[str, Any] | None:
    valid_obs = np.flatnonzero(obs_in[:OBS_LEN])
    if len(valid_obs) < 3:
        return None
    shift = int(valid_obs[0])
    xy_q = np.zeros((SEQ_LEN, 2), dtype=np.float64)
    wh_q = np.zeros((SEQ_LEN, 2), dtype=np.float64)
    obs_q = np.zeros(SEQ_LEN, dtype=bool)
    n_keep = OBS_LEN - shift
    xy_q[:n_keep] = xy_in[shift:OBS_LEN]
    wh_q[:n_keep] = wh_in[shift:OBS_LEN]
    obs_q[:n_keep] = obs_in[shift:OBS_LEN]

    last_obs_orig = int(valid_obs[-1])
    anchor_shifted = last_obs_orig - shift
    anchor_xy = xy_in[last_obs_orig]
    z, fm, info = scaler.encode_query(xy_q, wh_q, obs_q)
    if fm.sum() < 4:
        return None

    T_eff = max(1.0 * float(fm.mean()), 1e-4)
    res = core.execute(I, minus=query_to_boundary(z, fm), plus=None, temperature=T_eff, mode="exact", hard=False)
    po = np.asarray(res["plus"], dtype=np.float64)
    pred_cls = int(np.argmax(po[:N_CLASSES]))
    pred_man = int(np.argmax(po[N_CLASSES:]))

    fut_orig_idx = np.arange(OBS_LEN, SEQ_LEN)
    fut_shift_idx = fut_orig_idx - shift
    valid_fut = (fut_shift_idx >= 0) & (fut_shift_idx < SEQ_LEN)
    fut_orig_idx = fut_orig_idx[valid_fut]
    fut_shift_idx = fut_shift_idx[valid_fut]
    gt_fut = gt_xy_full[fut_orig_idx]

    rec_mean = scaler.decode_positions_to_pixels(
        np.asarray(res["minus"], dtype=np.float64), info, anchor_shift_t=anchor_shifted, true_xy_anchor=anchor_xy
    )
    pred_fut = rec_mean[fut_shift_idx]
    dd = np.linalg.norm(pred_fut - gt_fut, axis=1)

    w = np.asarray(res["weights"], dtype=np.float64)
    k = min(top_k, len(w))
    top_ids = np.argpartition(-w, k - 1)[:k]
    top_ids = top_ids[np.argsort(-w[top_ids])]
    top_trajs = []
    for wi in top_ids:
        rc = scaler.decode_positions_to_pixels(Z_tr[wi], info, anchor_shift_t=anchor_shifted, true_xy_anchor=anchor_xy)
        top_trajs.append([[round(float(p[0]), 1), round(float(p[1]), 1)] for p in rc[fut_shift_idx]])

    return {
        "pred_cls": CLASS_NAMES[pred_cls],
        "pred_man": MANEUVER_NAMES[pred_man],
        "ade": round(float(dd.mean()), 2),
        "fde": round(float(dd[-1]), 2),
        "obs_xy": [[round(float(xy_in[t, 0]), 1), round(float(xy_in[t, 1]), 1)] for t in valid_obs],
        "fut_xy": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pred_fut],
        "top_trajs": top_trajs,
        "last_obs_idx": int(last_obs_orig),
    }


def _pack_inputs(w: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    xy = np.zeros((SEQ_LEN, 2), dtype=np.float64)
    wh = np.zeros((SEQ_LEN, 2), dtype=np.float64)
    obs = np.zeros(SEQ_LEN, dtype=bool)
    dists, ious = [], []
    for t, info in w["obs_hits"].items():
        b = info["box"]
        xy[t] = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
        wh[t] = (max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1]))
        obs[t] = True
        dists.append(float(np.hypot(xy[t, 0] - w["gt_xy"][t, 0], xy[t, 1] - w["gt_xy"][t, 1])))
        ious.append(float(cmp_mod._bbox_iou(info["gt_box"], b)))
    return xy, wh, obs, float(np.mean(dists)), float(np.mean(ious))


class TrajGUIState:
    def __init__(self) -> None:
        print("[TrajGUI] Caricamento modello cinematico Syn²Pre e finestre end-to-end...", flush=True)
        d = np.load(TRAJ_DIR / "results" / "sdd_processed.npz", allow_pickle=True)
        tr_xy, tr_wh, tr_cls, tr_man = d["train_xy"], d["train_wh"], d["train_cls"], d["train_man"]
        self.scaler = FeatureScaler.fit(tr_xy, tr_wh, align_rot=True, use_bbox=True, bbox_weight=0.35)
        self.Z_tr, _ = self.scaler.transform_dataset_complete(tr_xy, tr_wh)
        self.I = build_synpre_instruction(self.Z_tr, tr_cls, tr_man, name="sdd_unified_rot_bbox_bal")
        self.core = Core()

        old_root = TRAJ_DIR / "auto_annotations"
        new_root = TRAJ_DIR / "auto_annotations_conv"
        old_wins = {
            (w["vkey"], w["win_f"][0], tuple(np.round(w["gt_xy"][0], 1))): w
            for w in cec._collect_matched_windows(old_root)
            if w["vkey"] in ("coupa/video0", "nexus/video5")
        }
        new_wins = {
            (w["vkey"], w["win_f"][0], tuple(np.round(w["gt_xy"][0], 1))): w
            for w in cec._collect_matched_windows(new_root)
        }
        common_keys = sorted(set(old_wins.keys()) & set(new_wins.keys()))
        if not common_keys:
            raise RuntimeError("Nessuna finestra comune trovata tra auto_annotations/ e auto_annotations_conv/.")

        self.windows: list[dict[str, Any]] = []
        self._readers: dict[str, VideoReader] = {}
        self._jpg_cache: OrderedDict[tuple[str, int], bytes] = OrderedDict()
        self._lock = threading.Lock()
        self.video_sizes: dict[str, tuple[int, int]] = {}

        for key in common_keys:
            wo = old_wins[key]
            wn = new_wins[key]
            vk = wo["vkey"]
            if vk not in self.video_sizes:
                with VideoReader(wo["video_path"]) as vr:
                    self.video_sizes[vk] = (vr.meta.width, vr.meta.height)

            gt_xy, gt_wh = wo["gt_xy"], wo["gt_wh"]
            gt_obs = np.zeros(SEQ_LEN, dtype=bool)
            gt_obs[:OBS_LEN] = True
            xy_o, wh_o, obs_o, err_o, iou_o = _pack_inputs(wo)
            xy_n, wh_n, obs_n, err_n, iou_n = _pack_inputs(wn)

            res_ora = _run_detailed_query(self.core, self.I, self.scaler, self.Z_tr, gt_xy, gt_wh, gt_obs, gt_xy)
            res_old = _run_detailed_query(self.core, self.I, self.scaler, self.Z_tr, xy_o, wh_o, obs_o, gt_xy)
            res_new = _run_detailed_query(self.core, self.I, self.scaler, self.Z_tr, xy_n, wh_n, obs_n, gt_xy)
            if not (res_ora and res_old and res_new):
                continue

            # Precompute Occ50 (mask t=2..5)
            occ_o = obs_o.copy(); occ_o[2:6] = False
            occ_n = obs_n.copy(); occ_n[2:6] = False
            occ_g = gt_obs.copy(); occ_g[2:6] = False
            res_old_occ = _run_detailed_query(self.core, self.I, self.scaler, self.Z_tr, xy_o, wh_o, occ_o, gt_xy)
            res_new_occ = _run_detailed_query(self.core, self.I, self.scaler, self.Z_tr, xy_n, wh_n, occ_n, gt_xy)
            res_ora_occ = _run_detailed_query(self.core, self.I, self.scaler, self.Z_tr, gt_xy, gt_wh, occ_g, gt_xy)

            bg_frame = int(wo["win_f"][OBS_LEN - 1])  # t=7 (decision frame!)
            W, H = self.video_sizes[vk]
            boxes_old = {str(t): [round(v, 1) for v in info["box"]] for t, info in wo["obs_hits"].items()}
            boxes_new = {str(t): [round(v, 1) for v in info["box"]] for t, info in wn["obs_hits"].items()}
            boxes_gt = {str(t): [round(v, 1) for v in wo["gt_boxes"][t]] for t in range(OBS_LEN)}

            self.windows.append({
                "id": 0,  # filled after sort
                "video": vk,
                "video_path": wo["video_path"],
                "width": W,
                "height": H,
                "bg_frame": bg_frame,
                "win_frames": [int(f) for f in wo["win_f"]],
                "gt_cls": CLASS_NAMES[wo["gt_cls"]],
                "gt_man": MANEUVER_NAMES[wo["gt_man"]],
                "gt_obs_xy": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in gt_xy[:OBS_LEN]],
                "gt_fut_xy": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in gt_xy[OBS_LEN:]],
                "boxes_gt": boxes_gt,
                "boxes_old": boxes_old,
                "boxes_new": boxes_new,
                "obs_err_old": round(err_o, 1),
                "obs_iou_old": round(iou_o, 3),
                "obs_err_new": round(err_n, 1),
                "obs_iou_new": round(iou_n, 3),
                "delta_ade": round(res_new["ade"] - res_old["ade"], 2),
                "full": {"oracle": res_ora, "old": res_old, "new": res_new},
                "occ50": (
                    {"oracle": res_ora_occ, "old": res_old_occ, "new": res_new_occ}
                    if (res_ora_occ and res_old_occ and res_new_occ)
                    else None
                ),
            })

        # Sort by biggest ADE improvement first so the user immediately sees great wins!
        self.windows.sort(key=lambda x: x["delta_ade"])
        for i, w in enumerate(self.windows):
            w["id"] = i

        # Global aggregates across all common windows
        self.summary = {
            "n": len(self.windows),
            "old_ade": round(float(np.mean([w["full"]["old"]["ade"] for w in self.windows])), 2),
            "new_ade": round(float(np.mean([w["full"]["new"]["ade"] for w in self.windows])), 2),
            "ora_ade": round(float(np.mean([w["full"]["oracle"]["ade"] for w in self.windows])), 2),
            "old_fde": round(float(np.mean([w["full"]["old"]["fde"] for w in self.windows])), 2),
            "new_fde": round(float(np.mean([w["full"]["new"]["fde"] for w in self.windows])), 2),
            "ora_fde": round(float(np.mean([w["full"]["oracle"]["fde"] for w in self.windows])), 2),
            "old_man": round(float(np.mean([w["full"]["old"]["pred_man"] == w["gt_man"] for w in self.windows])) * 100, 1),
            "new_man": round(float(np.mean([w["full"]["new"]["pred_man"] == w["gt_man"] for w in self.windows])) * 100, 1),
            "ora_man": round(float(np.mean([w["full"]["oracle"]["pred_man"] == w["gt_man"] for w in self.windows])) * 100, 1),
            "ticks": int(self.core.ticks),
        }
        print(f"[TrajGUI] Pronto! {len(self.windows)} finestre comuni · ADE OLD={self.summary['old_ade']} → shadow_gated={self.summary['new_ade']} px", flush=True)

    def get_frame_jpeg(self, win_id: int, step: int = 7) -> bytes:
        w = self.windows[win_id]
        step = max(0, min(SEQ_LEN - 1, step))
        fidx = w["win_frames"][step]
        vk = w["video"]
        ck = (vk, fidx)
        with self._lock:
            if ck in self._jpg_cache:
                self._jpg_cache.move_to_end(ck)
                return self._jpg_cache[ck]
            vr = self._readers.get(vk)
            if vr is None:
                vr = VideoReader(w["video_path"])
                self._readers[vk] = vr
            fr = vr.read_frame(fidx)
            if fr is None:
                raise KeyError(f"Frame {fidx} non leggibile")
            buf = io.BytesIO()
            Image.fromarray(fr).save(buf, format="JPEG", quality=84)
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
<title>Syn²Pre — GUI Trajectory Reasoning con shadow_gated</title>
<style>
  :root {
    --bg: #080e1c; --panel: #10192b; --panel2: #18243c; --border: #2a3a58;
    --text: #e2e8f0; --muted: #94a3b8;
    --gt: #f8fafc; --old: #f59e0b; --new: #22c55e; --ora: #38bdf8;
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
  .pill.sky { background: rgba(56,189,248,0.15); color: #7dd3fc; border-color: rgba(56,189,248,0.4); }
  .main { flex: 1; display: grid; grid-template-columns: 275px 1fr 330px; min-height: 0; }
  .left-col, .right-col {
    background: var(--panel); overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 10px;
  }
  .left-col { border-right: 1px solid var(--border); }
  .right-col { border-left: 1px solid var(--border); }
  .center-col { display: flex; flex-direction: column; padding: 10px; gap: 8px; min-height: 0; }
  .win-item {
    padding: 8px 9px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel2); cursor: pointer; font-size: 12px; display: flex; flex-direction: column; gap: 3px;
  }
  .win-item:hover { border-color: #60a5fa; }
  .win-item.active { border-color: #22c55e; background: rgba(34,197,94,0.12); }
  .win-top { display: flex; justify-content: space-between; font-weight: 600; }
  .good { color: #86efac; } .bad { color: #fda4af; }
  .canvas-wrap {
    flex: 1; background: #04070f; border: 1px solid var(--border); border-radius: 10px;
    display: flex; align-items: center; justify-content: center; overflow: hidden; min-height: 0;
  }
  canvas { max-width: 100%; max-height: 100%; }
  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; font-size: 12px;
  }
  button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: #60a5fa; }
  button.active { background: #1d4ed8; border-color: #3b82f6; }
  .card {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 11px;
  }
  .card h2 {
    margin: 0 0 8px 0; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.6px; color: #cbd5e1;
  }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  th, td { padding: 4px 3px; text-align: right; border-bottom: 1px solid rgba(148,163,184,0.14); }
  th:first-child, td:first-child { text-align: left; }
  tr.new td { color: #86efac; font-weight: 600; }
  .legend { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 11.5px; }
  .lg {
    display: flex; align-items: center; gap: 6px; background: rgba(8,14,28,0.6);
    border: 1px solid var(--border); border-radius: 6px; padding: 4px 6px; cursor: pointer;
  }
  .sw { width: 12px; height: 4px; border-radius: 2px; }
  .kv { display: flex; justify-content: space-between; font-size: 12px; padding: 2px 0; }
  .hint { font-size: 11px; color: var(--muted); }
  .slider-row { display: flex; align-items: center; gap: 8px; width: 100%; }
  .slider-row input { flex: 1; accent-color: #22c55e; }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:10px;">
    <h1>Syn²Pre — Trajectory Reasoning con <code>shadow_gated</code> (End-to-End)</h1>
    <span class="pill" id="globalPill">ADE: —</span>
    <span class="pill sky" id="ticksPill">Tick: —</span>
  </div>
  <div class="hint">Frame reali SDD · <code>coupa/video0</code> & <code>nexus/video5</code> · Zero reti neurali</div>
</header>

<div class="main">
  <div class="left-col">
    <div class="hint" style="padding:2px 4px;">Finestre ordinate per miglior guadagno <strong>ΔADE@1</strong> (clicca per aprire):</div>
    <div id="winList" style="display:flex;flex-direction:column;gap:6px;"></div>
  </div>

  <div class="center-col">
    <div class="controls">
      <button id="btnPrev">◀ Prec</button>
      <button id="btnNext">Succ ▶</button>
      <button id="btnPlay">▶ Play</button>
      <button id="btnOcc">Occlusione 50%: OFF</button>
      <button id="btnTopK">Ventaglio Top-12: ON</button>
      <button id="btnZoom">Zoom sulla scena: ON</button>
    </div>
    <div class="canvas-wrap"><canvas id="cv"></canvas></div>
    <div class="controls">
      <div class="slider-row">
        <span style="min-width:95px;" id="stepLbl">Step t=7/19</span>
        <input type="range" id="stepRange" min="0" max="19" value="7"/>
        <span class="hint" id="frameLbl">Frame —</span>
      </div>
    </div>
  </div>

  <div class="right-col">
    <div class="card">
      <h2>Layer Traiettorie (Toggle)</h2>
      <div class="legend" id="legendBox"></div>
    </div>

    <div class="card">
      <h2>Finestra Selezionata</h2>
      <div class="kv"><span class="hint">Video / Frame inizio:</span><strong id="wTitle">—</strong></div>
      <div class="kv"><span class="hint">Classe GT / Manovra GT:</span><strong id="wGt">—</strong></div>
      <div class="kv"><span class="hint">Errore Box Oss. (OLD → NEW):</span><strong id="wObs">—</strong></div>
      <div class="kv"><span class="hint">IoU Box Oss. (OLD → NEW):</span><strong id="wIou">—</strong></div>
    </div>

    <div class="card">
      <h2>Confronto Predizione Futura</h2>
      <table>
        <thead><tr><th>Input</th><th>ADE</th><th>FDE</th><th>Manovra</th><th>Cls</th></tr></thead>
        <tbody id="cmpBody"></tbody>
      </table>
      <div class="hint" id="occNote" style="margin-top:6px;"></div>
    </div>

    <div class="card">
      <h2>Riepilogo Globale (27 Finestre E2E)</h2>
      <table>
        <thead><tr><th>Input</th><th>ADE</th><th>FDE</th><th>Man.%</th></tr></thead>
        <tbody id="globBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const LAYERS = [
  { key: "gt", label: "Human GT", color: "#f8fafc", on: true },
  { key: "old", label: "Vecchia Auto", color: "#f59e0b", on: true },
  { key: "new", label: "shadow_gated", color: "#22c55e", on: true },
  { key: "oracle", label: "Oracolo GT→Syn²", color: "#38bdf8", on: false },
];

let S = {
  meta: null, winIdx: 0, step: 7, occ: false, topk: true, zoom: true,
  playing: false, timer: null, img: null, imgKey: ""
};

function buildLegend() {
  const box = document.getElementById("legendBox");
  box.innerHTML = "";
  LAYERS.forEach(l => {
    const el = document.createElement("label");
    el.className = "lg";
    el.innerHTML = `<input type="checkbox" ${l.on?"checked":""}/>
                    <span class="sw" style="background:${l.color}"></span><span>${l.label}</span>`;
    el.querySelector("input").addEventListener("change", e => { l.on = e.target.checked; draw(); });
    box.appendChild(el);
  });
}

async function init() {
  buildLegend();
  const res = await fetch("/api/data");
  S.meta = await res.json();
  const g = S.meta.summary;
  document.getElementById("globalPill").textContent = `ADE@1: ${g.old_ade} → ${g.new_ade} px`;
  document.getElementById("ticksPill").textContent = `Tick: ${g.ticks.toLocaleString("it-IT")}`;
  renderGlobal(g);
  renderWinList();

  document.getElementById("btnPrev").onclick = () => selectWin((S.winIdx - 1 + S.meta.windows.length) % S.meta.windows.length);
  document.getElementById("btnNext").onclick = () => selectWin((S.winIdx + 1) % S.meta.windows.length);
  document.getElementById("btnPlay").onclick = togglePlay;
  document.getElementById("btnOcc").onclick = () => {
    S.occ = !S.occ;
    const b = document.getElementById("btnOcc");
    b.textContent = `Occlusione 50%: ${S.occ ? "ON" : "OFF"}`;
    b.classList.toggle("active", S.occ);
    draw(); updatePanel();
  };
  document.getElementById("btnTopK").onclick = () => {
    S.topk = !S.topk;
    const b = document.getElementById("btnTopK");
    b.textContent = `Ventaglio Top-12: ${S.topk ? "ON" : "OFF"}`;
    b.classList.toggle("active", S.topk);
    draw();
  };
  document.getElementById("btnZoom").onclick = () => {
    S.zoom = !S.zoom;
    const b = document.getElementById("btnZoom");
    b.textContent = `Zoom sulla scena: ${S.zoom ? "ON" : "OFF"}`;
    b.classList.toggle("active", S.zoom);
    draw();
  };
  document.getElementById("btnTopK").classList.add("active");
  document.getElementById("btnZoom").classList.add("active");
  document.getElementById("stepRange").addEventListener("input", e => {
    S.step = parseInt(e.target.value, 10);
    loadFrameAndDraw();
  });
  await selectWin(0);
}

function renderGlobal(g) {
  document.getElementById("globBody").innerHTML = `
    <tr><td>Vecchia Auto</td><td>${g.old_ade}</td><td>${g.old_fde}</td><td>${g.old_man}%</td></tr>
    <tr class="new"><td>shadow_gated</td><td>${g.new_ade}</td><td>${g.new_fde}</td><td>${g.new_man}%</td></tr>
    <tr><td>Oracolo GT</td><td>${g.ora_ade}</td><td>${g.ora_fde}</td><td>${g.ora_man}%</td></tr>`;
}

function renderWinList() {
  const el = document.getElementById("winList");
  el.innerHTML = "";
  S.meta.windows.forEach((w, i) => {
    const item = document.createElement("div");
    item.className = "win-item" + (i === S.winIdx ? " active" : "");
    const clsD = w.delta_ade <= 0 ? "good" : "bad";
    item.innerHTML = `
      <div class="win-top"><span>#${i+1} ${w.video}</span><span class="${clsD}">${w.delta_ade>=0?"+":""}${w.delta_ade.toFixed(1)} px</span></div>
      <div class="hint">${w.gt_cls} · ${w.gt_man} · f=${w.win_frames[0]} · ADE ${w.full.old.ade.toFixed(0)}→${w.full.new.ade.toFixed(0)}</div>`;
    item.onclick = () => selectWin(i);
    el.appendChild(item);
  });
}

async function selectWin(i) {
  S.winIdx = i;
  S.step = 7;
  document.getElementById("stepRange").value = 7;
  renderWinList();
  updatePanel();
  await loadFrameAndDraw();
}

function togglePlay() {
  S.playing = !S.playing;
  document.getElementById("btnPlay").textContent = S.playing ? "⏸ Pausa" : "▶ Play";
  if (S.playing) {
    S.timer = setInterval(async () => {
      if (!S.playing) return;
      S.step = (S.step + 1) % 20;
      document.getElementById("stepRange").value = S.step;
      await loadFrameAndDraw();
    }, 350);
  } else if (S.timer) {
    clearInterval(S.timer);
    S.timer = null;
  }
}

async function loadFrameAndDraw() {
  const w = S.meta.windows[S.winIdx];
  document.getElementById("stepLbl").textContent = `Step t=${S.step}/19 (${S.step<8?"storia":"futuro"})`;
  document.getElementById("frameLbl").textContent = `Frame ${w.win_frames[S.step]}`;
  const key = `${w.id}_${S.step}`;
  if (S.imgKey !== key) {
    S.img = await new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = reject;
      im.src = `/api/frame?win=${w.id}&step=${S.step}`;
    });
    S.imgKey = key;
  }
  draw();
}

function getResBlock(w) {
  if (S.occ && w.occ50) return w.occ50;
  return w.full;
}

function updatePanel() {
  const w = S.meta.windows[S.winIdx];
  document.getElementById("wTitle").textContent = `${w.video} (f=${w.win_frames[0]})`;
  document.getElementById("wGt").textContent = `${w.gt_cls} · ${w.gt_man}`;
  document.getElementById("wObs").textContent = `${w.obs_err_old} → ${w.obs_err_new} px`;
  document.getElementById("wIou").textContent = `${w.obs_iou_old.toFixed(3)} → ${w.obs_iou_new.toFixed(3)}`;

  const blk = getResBlock(w);
  document.getElementById("cmpBody").innerHTML = `
    <tr><td>Vecchia Auto</td><td>${blk.old.ade.toFixed(1)}</td><td>${blk.old.fde.toFixed(1)}</td><td>${blk.old.pred_man}</td><td>${blk.old.pred_cls}</td></tr>
    <tr class="new"><td>shadow_gated</td><td>${blk.new.ade.toFixed(1)}</td><td>${blk.new.fde.toFixed(1)}</td><td>${blk.new.pred_man}</td><td>${blk.new.pred_cls}</td></tr>
    <tr><td>Oracolo GT</td><td>${blk.oracle.ade.toFixed(1)}</td><td>${blk.oracle.fde.toFixed(1)}</td><td>${blk.oracle.pred_man}</td><td>${blk.oracle.pred_cls}</td></tr>`;
  document.getElementById("occNote").textContent =
    S.occ ? "Occlusione 50% attiva: gli step t=2,3,4,5 sono nascosti come None." : "Storia completa t=0..7 visibile al modello Syn²Pre.";
}

function draw() {
  if (!S.img) return;
  const w = S.meta.windows[S.winIdx];
  const blk = getResBlock(w);
  const cv = document.getElementById("cv");
  const ctx = cv.getContext("2d");

  let sx = 0, sy = 0, sw = w.width, sh = w.height;
  if (S.zoom) {
    const pts = [...w.gt_obs_xy, ...w.gt_fut_xy, ...blk.old.fut_xy, ...blk.new.fut_xy];
    let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
    pts.forEach(p => { minX = Math.min(minX, p[0]); minY = Math.min(minY, p[1]); maxX = Math.max(maxX, p[0]); maxY = Math.max(maxY, p[1]); });
    const pad = 95;
    sx = Math.max(0, minX - pad);
    sy = Math.max(0, minY - pad);
    const ex = Math.min(w.width, maxX + pad);
    const ey = Math.min(w.height, maxY + pad);
    sw = Math.max(220, ex - sx);
    sh = Math.max(220, ey - sy);
  }
  const maxDim = 920;
  const sc = Math.min(maxDim / sw, 680 / sh);
  cv.width = Math.round(sw * sc);
  cv.height = Math.round(sh * sc);
  ctx.drawImage(S.img, sx, sy, sw, sh, 0, 0, cv.width, cv.height);

  const tx = p => [(p[0] - sx) * sc, (p[1] - sy) * sc];
  const drawPoly = (pts, col, lw, dash=[]) => {
    if (!pts || pts.length < 2) return;
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash);
    ctx.beginPath(); pts.forEach((p, i) => { const [x,y]=tx(p); if(i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
    ctx.stroke(); ctx.restore();
  };
  const drawDots = (pts, col, r=4) => {
    ctx.save(); ctx.fillStyle = col;
    pts.forEach(p => { const [x,y]=tx(p); ctx.beginPath(); ctx.arc(x,y,r,0,Math.PI*2); ctx.fill(); });
    ctx.restore();
  };
  const drawBox = (b, col, dash=[]) => {
    if (!b) return;
    const [x1,y1] = tx([b[0], b[1]]); const [x2,y2] = tx([b[2], b[3]]);
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.setLineDash(dash);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1); ctx.restore();
  };
  const layerOn = k => LAYERS.find(l => l.key === k).on;

  // Multimodal Top-12 fan
  if (S.topk) {
    if (layerOn("old")) blk.old.top_trajs.forEach(tr => drawPoly([blk.old.obs_xy[blk.old.obs_xy.length-1], ...tr], "rgba(245,158,11,0.18)", 1.3));
    if (layerOn("new")) blk.new.top_trajs.forEach(tr => drawPoly([blk.new.obs_xy[blk.new.obs_xy.length-1], ...tr], "rgba(34,197,94,0.22)", 1.3));
  }

  // GT
  if (layerOn("gt")) {
    drawPoly(w.gt_obs_xy, "#f8fafc", 2.5);
    drawPoly([w.gt_obs_xy[w.gt_obs_xy.length-1], ...w.gt_fut_xy], "#f8fafc", 2.8, [7,5]);
    drawDots(w.gt_fut_xy, "#f8fafc", 3.2);
    if (S.step < 8) drawBox(w.boxes_gt[String(S.step)], "#f8fafc", [4,3]);
  }
  // Old Auto
  if (layerOn("old")) {
    drawPoly(blk.old.obs_xy, "#f59e0b", 2.4);
    drawPoly([blk.old.obs_xy[blk.old.obs_xy.length-1], ...blk.old.fut_xy], "#f59e0b", 3.0);
    drawDots(blk.old.fut_xy, "#f59e0b", 3.8);
    if (S.step < 8) drawBox(w.boxes_old[String(S.step)], "#f59e0b");
  }
  // shadow_gated (New)
  if (layerOn("new")) {
    drawPoly(blk.new.obs_xy, "#22c55e", 2.8);
    drawPoly([blk.new.obs_xy[blk.new.obs_xy.length-1], ...blk.new.fut_xy], "#22c55e", 3.4);
    drawDots(blk.new.fut_xy, "#22c55e", 4.2);
    if (S.step < 8) drawBox(w.boxes_new[String(S.step)], "#22c55e");
  }
  // Oracle GT -> Syn2Pre
  if (layerOn("oracle")) {
    drawPoly([blk.oracle.obs_xy[blk.oracle.obs_xy.length-1], ...blk.oracle.fut_xy], "#38bdf8", 2.6, [5,3]);
    drawDots(blk.oracle.fut_xy, "#38bdf8", 3.2);
  }
  // Current animated GT position dot
  const allGt = [...w.gt_obs_xy, ...w.gt_fut_xy];
  const [cx, cy] = tx(allGt[S.step]);
  ctx.save(); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.arc(cx, cy, 8, 0, Math.PI*2); ctx.stroke(); ctx.restore();
}

init();
</script>
</body>
</html>
"""


def build_server(state: TrajGUIState, host: str, port: int) -> ThreadingHTTPServer:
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
                self._send_json({"summary": state.summary, "windows": state.windows})
                return
            if parsed.path == "/api/frame":
                wid = int(qs.get("win", ["0"])[0])
                step = int(qs.get("step", ["7"])[0])
                raw = state.get_frame_jpeg(wid, step)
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
    p = argparse.ArgumentParser(description="GUI Online Trajectory Reasoning con shadow_gated.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8806)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    state = TrajGUIState()
    srv = build_server(state, args.host, args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"[Syn²Pre Traj-GUI shadow_gated] Online su {url} (Ctrl+C per uscire)", flush=True)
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
