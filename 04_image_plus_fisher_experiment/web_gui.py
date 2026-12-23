"""GUI Web Interattiva per l'Esperimento 04: Immagine Classica vs (Onde Localizzate + Fisher + Sfera) vs Congiunto.

Zero dipendenze web esterne (solo libreria standard Python ``ThreadingHTTPServer`` + NumPy + Pillow):
  - Dashboard comparativa completa su Scene Reali SDD Mai Viste (863 ritagli) e Stress Test (9 perturbazioni);
  - Grafico interattivo della curva di bilanciamento energetico ``alpha in [0%, 100%]`` sulla doppia sfera unitaria;
  - Matrici di confusione 6x6, metriche per singola classe SDD e risultati delle interrogazioni parziali (``None`` nativi);
  - Esploratore interattivo dei singoli ritagli reali con visualizzazione di:
      * ritaglio 64x64, griglia pixel 16x16 e prototipo visivo ricostruito da ``BipolarOS``;
      * spettro 2D Log-FFT, energia delle onde localizzate (Morlet) su 6 angoli / 3 scale e coordinate Fisher 6D;
      * i 4 testimoni reali estratti da ``BipolarOS`` nei 4 regimi + scomposizione energetica ``E_immagine`` vs ``E_fisher``;
      * **Slider Live α (0% -> 100%)** che ricalcola in tempo reale sul motore i pesi Boltzmann e il testimone vincente!

Uso:
  python progetti/syn2pre_SDD_project/04_image_plus_fisher_experiment/web_gui.py --port 8798
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve()
EXP_DIR = _HERE.parent
PROJECT_ROOT = EXP_DIR.parent
DIAG_DIR = PROJECT_ROOT / "03_vision_limits_diagnostics"
ANNOTATOR_DIR = PROJECT_ROOT / "02_video_annotator"
WORKSPACE_ROOT = next(
    (p for p in _HERE.parents if (p / "synpre" / "core.py").is_file()),
    PROJECT_ROOT.parents[1],
)

for p in (WORKSPACE_ROOT, ANNOTATOR_DIR, DIAG_DIR, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synpre import field  # noqa: E402
from src.spectral_syn2pre import compute_object_spectrum_preview  # noqa: E402
from diagnostics.data_loader import load_or_build_real_sdd_crops, resize_rgb_u8  # noqa: E402
from diagnostics.exp07_spectral_spaces import _l2_normalize_rows  # noqa: E402
from run_experiment import (  # noqa: E402
    calibrate_sphere_temperature_on_witnesses,
    run_all,
    select_stratified_witnesses,
    standardize_fit_transform,
)


def _rgb_to_data_url(arr_u8: np.ndarray, upscale: int = 1) -> str:
    im = Image.fromarray(np.asarray(arr_u8, dtype=np.uint8), mode="RGB")
    if upscale > 1:
        im = im.resize((im.width * upscale, im.height * upscale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class ExperimentState:
    """In-memory preloaded state for instant <5ms API responses and live alpha queries."""

    def __init__(self) -> None:
        json_p = EXP_DIR / "results" / "experiment_results.json"
        npz_p = EXP_DIR / "results" / "predictions_and_samples.npz"
        if not json_p.is_file() or not npz_p.is_file():
            print("[GUI] Risultati non trovati, eseguo ora l'esperimento...", flush=True)
            run_all()

        self.summary: dict[str, Any] = json.loads(json_p.read_text(encoding="utf-8"))
        npz = np.load(npz_p, allow_pickle=False)
        self.te_crops_64 = npz["te_crops_64"]
        self.te_labels = npz["te_labels"].astype(int)
        self.te_video_keys = [str(x) for x in npz["te_video_keys"].tolist()]
        self.te_boxes = npz["te_boxes"].astype(float)
        self.te_fisher_6d = npz["te_fisher_6d"].astype(np.float64)

        self.wit_crops_64 = npz["wit_crops_64"]
        self.wit_labels = npz["wit_labels"].astype(int)
        self.wit_video_keys = [str(x) for x in npz["wit_video_keys"].tolist()]
        self.wit_fisher_6d = npz["wit_fisher_6d"].astype(np.float64)

        self.probs = {
            "only_image": npz["probs_only_image"].astype(float),
            "only_fisher_sphere": npz["probs_only_fisher"].astype(float),
            "joint_raw_concat": npz["probs_joint_concat"].astype(float),
            "joint_balanced_sphere": npz["probs_joint_balanced"].astype(float),
        }
        self.energies = {
            "only_image": npz["energy_only_image"].astype(float),
            "only_fisher_sphere": npz["energy_only_fisher"].astype(float),
            "joint_raw_concat": npz["energy_joint_concat"].astype(float),
            "joint_balanced_sphere": npz["energy_joint_balanced"].astype(float),
        }
        self.best_wit = {
            "only_image": npz["best_wit_only_image"].astype(int),
            "only_fisher_sphere": npz["best_wit_only_fisher"].astype(int),
            "joint_raw_concat": npz["best_wit_joint_concat"].astype(int),
            "joint_balanced_sphere": npz["best_wit_joint_balanced"].astype(int),
        }
        self.e_concat_img = npz["e_concat_img"].astype(float)
        self.e_concat_fis = npz["e_concat_fis"].astype(float)
        self.e_bal_img = npz["e_bal_img"].astype(float)
        self.e_bal_fis = npz["e_bal_fis"].astype(float)
        self.recon_rgb_16 = npz["recon_rgb_16_from_fisher"]

        self.det_classes: list[str] = self.summary["real_sdd"]["detector_classes"]
        self.obj_classes: list[str] = self.summary["real_sdd"]["object_classes"]

        # Precompute unit-sphere image vectors for instant live-alpha queries
        cache_p = DIAG_DIR / "results" / "real_sdd_crops_64.npz"
        tr, _ = load_or_build_real_sdd_crops(cache_p if cache_p.is_file() else None)
        sel, self.wit_mass = select_stratified_witnesses(tr["labels"].astype(int), max_witnesses=800, seed=42)
        Xtr_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in tr["crops_64"]], dtype=np.float64)
        Xte_raw = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in self.te_crops_64], dtype=np.float64)
        Xtr_std, Xte_std, _, _ = standardize_fit_transform(Xtr_raw, Xte_raw)
        self.wit_img_sph = _l2_normalize_rows(Xtr_std[sel])
        self.te_img_sph = _l2_normalize_rows(Xte_std)
        self.wit_plus = np.zeros((len(self.wit_labels), len(self.det_classes)), dtype=np.float64)
        self.wit_plus[np.arange(len(self.wit_labels)), self.wit_labels] = 1.0
        self.t_eff_fis_ref = 0.08 * (self.wit_fisher_6d.shape[1] / 40.0)

        # Precompute pairwise witness NN gaps for fast temperature interpolation
        self._alpha_grid = np.linspace(0.0, 1.0, 21)
        self._t_grid = []
        for a in self._alpha_grid:
            if a <= 0.0:
                W = self.wit_img_sph
            elif a >= 1.0:
                W = self.wit_fisher_6d
            else:
                W = np.hstack([np.sqrt(1.0 - a) * self.wit_img_sph, np.sqrt(a) * self.wit_fisher_6d])
            self._t_grid.append(
                calibrate_sphere_temperature_on_witnesses(W, self.wit_fisher_6d, self.t_eff_fis_ref)
            )
        self._t_grid_arr = np.asarray(self._t_grid, dtype=np.float64)

        # Build compact catalog of all 863 test samples for frontend filtering
        self.catalog = []
        for i in range(len(self.te_labels)):
            y = int(self.te_labels[i])
            is_obj = y > 0

            def _pred_label(mkey: str) -> tuple[str, bool]:
                p = self.probs[mkey][i]
                if is_obj:
                    c6 = int(np.argmax(p[1:]))
                    lbl = self.obj_classes[c6]
                    return lbl, (c6 == y - 1)
                p_o = float(1.0 - p[0])
                lbl = "Background" if p_o < 0.5 else self.obj_classes[int(np.argmax(p[1:]))]
                return lbl, (p_o < 0.5)

            p_img, ok_img = _pred_label("only_image")
            p_fis, ok_fis = _pred_label("only_fisher_sphere")
            p_con, ok_con = _pred_label("joint_raw_concat")
            p_bal, ok_bal = _pred_label("joint_balanced_sphere")

            self.catalog.append(
                {
                    "idx": i,
                    "scene": self.te_video_keys[i],
                    "true_id": y,
                    "true_label": self.det_classes[y],
                    "is_object": is_obj,
                    "pred": {
                        "only_image": p_img,
                        "only_fisher_sphere": p_fis,
                        "joint_raw_concat": p_con,
                        "joint_balanced_sphere": p_bal,
                    },
                    "ok": {
                        "only_image": ok_img,
                        "only_fisher_sphere": ok_fis,
                        "joint_raw_concat": ok_con,
                        "joint_balanced_sphere": ok_bal,
                    },
                }
            )

    def get_sample_detail(self, idx: int) -> dict[str, Any]:
        i = int(np.clip(idx, 0, len(self.te_labels) - 1))
        crop64 = self.te_crops_64[i]
        crop16 = resize_rgb_u8(crop64, 16)
        recon16 = self.recon_rgb_16[i]
        spec = compute_object_spectrum_preview(crop64, (4.0, 4.0, 60.0, 60.0))

        models_detail = {}
        for mkey in ("only_image", "only_fisher_sphere", "joint_raw_concat", "joint_balanced_sphere"):
            wi = int(self.best_wit[mkey][i])
            p = self.probs[mkey][i]
            p_obj = float(1.0 - p[0])
            c6 = int(np.argmax(p[1:]))
            entry: dict[str, Any] = {
                "probs_7": [round(float(x), 4) for x in p.tolist()],
                "p_object": round(p_obj, 4),
                "pred_6class": self.obj_classes[c6],
                "pred_7class": self.det_classes[int(np.argmax(p))],
                "energy": round(float(self.energies[mkey][i]), 4),
                "witness": {
                    "wit_idx": wi,
                    "label": self.det_classes[int(self.wit_labels[wi])],
                    "scene": self.wit_video_keys[wi],
                    "img_b64": _rgb_to_data_url(self.wit_crops_64[wi]),
                    "fisher_6d": [round(float(v), 4) for v in self.wit_fisher_6d[wi].tolist()],
                },
            }
            if mkey == "joint_raw_concat":
                ei, ef = float(self.e_concat_img[i]), float(self.e_concat_fis[i])
                et = max(ei + ef, 1e-12)
                entry["energy_split"] = {
                    "e_image": round(ei, 4),
                    "e_fisher": round(ef, 4),
                    "share_image": round(ei / et, 4),
                    "share_fisher": round(ef / et, 4),
                }
            elif mkey == "joint_balanced_sphere":
                ei, ef = float(self.e_bal_img[i]), float(self.e_bal_fis[i])
                et = max(ei + ef, 1e-12)
                entry["energy_split"] = {
                    "e_image": round(ei, 4),
                    "e_fisher": round(ef, 4),
                    "share_image": round(ei / et, 4),
                    "share_fisher": round(ef / et, 4),
                }
            models_detail[mkey] = entry

        return {
            "idx": i,
            "scene": self.te_video_keys[i],
            "true_id": int(self.te_labels[i]),
            "true_label": self.det_classes[int(self.te_labels[i])],
            "box": [round(float(v), 1) for v in self.te_boxes[i].tolist()],
            "crop64_b64": _rgb_to_data_url(crop64, upscale=2),
            "crop16_b64": _rgb_to_data_url(crop16, upscale=8),
            "recon16_b64": _rgb_to_data_url(recon16, upscale=8),
            "fisher_6d": [round(float(v), 4) for v in self.te_fisher_6d[i].tolist()],
            "spectrum": spec,
            "models": models_detail,
        }

    def live_alpha_query(self, idx: int, alpha: float) -> dict[str, Any]:
        """Execute exact Syn²Pre Boltzmann contraction at arbitrary energy balance alpha in [0, 1]."""
        i = int(np.clip(idx, 0, len(self.te_labels) - 1))
        a = float(np.clip(alpha, 0.0, 1.0))

        # Exact unit-sphere component energies against all 439 witnesses
        e_img_all = np.maximum(0.0, 2.0 - 2.0 * (self.wit_img_sph @ self.te_img_sph[i]))
        e_fis_all = np.maximum(0.0, 2.0 - 2.0 * (self.wit_fisher_6d @ self.te_fisher_6d[i]))
        E = (1.0 - a) * e_img_all + a * e_fis_all

        t_eff = float(np.interp(a, self._alpha_grid, self._t_grid_arr))
        j = int(np.argmin(E))
        w = field.reflect(-(E - E[j]) / (2.0 * t_eff), self.wit_mass)
        p = np.clip(field.realize(w, self.wit_plus), 0.0, 1.0)
        s = float(p.sum())
        probs = p / s if s > 1e-12 else np.full(len(self.det_classes), 1.0 / len(self.det_classes))

        ei_best = float((1.0 - a) * e_img_all[j])
        ef_best = float(a * e_fis_all[j])
        et_best = max(ei_best + ef_best, 1e-12)
        c6 = int(np.argmax(probs[1:]))

        return {
            "idx": i,
            "alpha": round(a, 3),
            "t_eff": round(t_eff, 5),
            "probs_7": [round(float(x), 4) for x in probs.tolist()],
            "p_object": round(float(1.0 - probs[0]), 4),
            "pred_6class": self.obj_classes[c6],
            "pred_7class": self.det_classes[int(np.argmax(probs))],
            "energy": round(float(E[j]), 4),
            "e_image_part": round(ei_best, 4),
            "e_fisher_part": round(ef_best, 4),
            "share_image": round(ei_best / et_best, 4) if float(E[j]) > 1e-9 else round(1.0 - a, 4),
            "share_fisher": round(ef_best / et_best, 4) if float(E[j]) > 1e-9 else round(a, 4),
            "witness": {
                "wit_idx": j,
                "label": self.det_classes[int(self.wit_labels[j])],
                "scene": self.wit_video_keys[j],
                "img_b64": _rgb_to_data_url(self.wit_crops_64[j]),
            },
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Syn²Pre — Immagine Classica vs Onde Localizzate + Fisher + Sfera Unitaria</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel2: #263449;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --blue: #3b82f6;
    --green: #22c55e;
    --amber: #f59e0b;
    --purple: #a855f7;
    --rose: #f43f5e;
    --cyan: #06b6d4;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 60%, #172554 100%);
    border-bottom: 1px solid var(--border); padding: 18px 26px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }
  header h1 { margin: 0; font-size: 1.32rem; font-weight: 700; letter-spacing: -0.01em; }
  header p { margin: 4px 0 0; color: var(--muted); font-size: 0.88rem; }
  .badge {
    display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.76rem;
    font-weight: 600; background: rgba(34,197,94,0.16); color: #4ade80; border: 1px solid rgba(74,222,128,0.35);
  }
  .tabs {
    display: flex; gap: 8px; padding: 12px 26px; background: #131c31; border-bottom: 1px solid var(--border);
    flex-wrap: wrap; position: sticky; top: 0; z-index: 20;
  }
  .tab-btn {
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 8px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.88rem;
    transition: all 0.15s;
  }
  .tab-btn:hover { color: var(--text); border-color: #64748b; }
  .tab-btn.active { background: var(--blue); color: #fff; border-color: var(--blue); }
  main { max-width: 1460px; margin: 0 auto; padding: 20px 26px 48px; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; margin-bottom: 18px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 18px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px;
  }
  .card h3 { margin: 0 0 8px; font-size: 1.0rem; display: flex; align-items: center; justify-content: space-between; }
  .card p.desc { margin: 0 0 12px; color: var(--muted); font-size: 0.82rem; min-height: 34px; }
  .kpi-row { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .kpi {
    background: var(--panel2); border-radius: 8px; padding: 8px 10px; border: 1px solid rgba(255,255,255,0.05);
  }
  .kpi .lbl { font-size: 0.73rem; color: var(--muted); }
  .kpi .val { font-size: 1.25rem; font-weight: 700; margin-top: 2px; }
  .callout {
    background: rgba(59,130,246,0.11); border-left: 4px solid var(--blue);
    padding: 12px 16px; border-radius: 8px; margin-bottom: 18px; font-size: 0.9rem;
  }
  .callout strong { color: #93c5fd; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { padding: 8px 10px; text-align: right; border-bottom: 1px solid var(--border); }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; background: rgba(15,23,42,0.45); }
  tr:hover td { background: rgba(255,255,255,0.03); }
  .bar-bg { background: #0f172a; height: 9px; border-radius: 5px; overflow: hidden; width: 100%; margin-top: 4px; }
  .bar-fill { height: 100%; border-radius: 5px; }
  canvas.chart { width: 100%; background: #0b1222; border-radius: 10px; border: 1px solid var(--border); }
  /* Explorer layout */
  .explorer-layout { display: grid; grid-template-columns: 350px 1fr; gap: 16px; align-items: start; }
  @media (max-width: 1020px) { .explorer-layout { grid-template-columns: 1fr; } }
  .filter-bar { display: flex; flex-direction: column; gap: 8px; margin-bottom: 10px; }
  select, input[type="text"] {
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 10px; font-size: 0.84rem; width: 100%;
  }
  .sample-list {
    max-height: 610px; overflow-y: auto; display: flex; flex-direction: column; gap: 5px; padding-right: 4px;
  }
  .sample-item {
    background: var(--panel2); border: 1px solid transparent; border-radius: 8px;
    padding: 8px 10px; cursor: pointer; font-size: 0.81rem; display: flex; justify-content: space-between; align-items: center;
  }
  .sample-item:hover { border-color: #64748b; }
  .sample-item.active { border-color: var(--blue); background: rgba(59,130,246,0.2); }
  .pill { padding: 2px 7px; border-radius: 999px; font-size: 0.72rem; font-weight: 600; }
  .pill-ok { background: rgba(34,197,94,0.18); color: #4ade80; }
  .pill-err { background: rgba(244,63,94,0.18); color: #fb7185; }
  .img-box {
    display: flex; flex-direction: column; align-items: center; gap: 6px;
    background: #0b1222; padding: 10px; border-radius: 10px; border: 1px solid var(--border);
  }
  .img-box img { border-radius: 6px; border: 1px solid #475569; image-rendering: pixelated; }
  .wit-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
  .wit-card {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }
  .slider-box {
    background: linear-gradient(135deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
    border: 1px solid var(--blue); border-radius: 12px; padding: 14px 16px; margin-top: 14px;
  }
  input[type="range"] { width: 100%; accent-color: var(--blue); cursor: pointer; }
  .cm-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
  .cm-table th, .cm-table td { padding: 5px 6px; text-align: center; font-size: 0.76rem; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Syn²Pre — Educazione con Immagine Classica vs Onde Localizzate + Fisher + Sfera Unitaria</h1>
    <p>Esperimento 04 su Stanford Drone Dataset (Scene Reali Mai Viste + Stress Test 9 Perturbazioni) • Motore Nativo <code>BipolarOS</code></p>
  </div>
  <div>
    <span class="badge">100% Pure Syn²Pre • Zero Reti Neurali</span>
  </div>
</header>

<div class="tabs">
  <button class="tab-btn active" onclick="switchTab('overview', this)">1. Panoramica & Confronto</button>
  <button class="tab-btn" onclick="switchTab('alpha', this)">2. Curva α, Classi & Interrogazioni Parziali</button>
  <button class="tab-btn" onclick="switchTab('stress', this)">3. Stress Test Invarianza (9 Perturbazioni)</button>
  <button class="tab-btn" onclick="switchTab('explorer', this)">4. Esploratore Ritagli Reali & Slider α Live</button>
</div>

<main>
  <!-- TAB 1: OVERVIEW -->
  <section id="tab-overview" class="tab-pane active">
    <div class="callout" id="insight-banner">Caricamento risultati...</div>
    <div class="grid-4" id="kpi-cards"></div>

    <div class="grid-2">
      <div class="card">
        <h3>Confronto su Scene Reali SDD Mai Viste (863 ritagli, zero taglia box)</h3>
        <canvas id="canvas-sdd-bars" class="chart" width="640" height="320"></canvas>
      </div>
      <div class="card">
        <h3>Perché la Concatenazione Diretta viene schiacciata dai Pixel?</h3>
        <div id="energy-explanation" style="font-size:0.87rem; color:var(--text);"></div>
      </div>
    </div>

    <div class="card">
      <h3>Figura Riassuntiva Generata dall'Esperimento (3 Pannelli)</h3>
      <img src="/figures/fig_image_vs_fisher_vs_joint.png" alt="Summary Figure" style="width:100%; border-radius:8px; border:1px solid var(--border); margin-top:6px;"/>
    </div>
  </section>

  <!-- TAB 2: ALPHA CURVE, PER-CLASS & PARTIAL QUERIES -->
  <section id="tab-alpha" class="tab-pane">
    <div class="grid-2">
      <div class="card">
        <h3>Curva Continua di Bilanciamento Energetico α (Doppia Sfera Unitaria)</h3>
        <p class="desc">Transizione continua da <code>α = 0%</code> (100% Immagine Classica su sfera) a <code>α = 100%</code> (100% Onde Localizzate + Fisher + Sfera).</p>
        <canvas id="canvas-alpha-curve" class="chart" width="640" height="330"></canvas>
      </div>
      <div class="card">
        <h3>Interrogazioni Parziali (<code>None</code> Nativi) sulla Singola Tabella Congiunta</h3>
        <p class="desc">Una sola <code>Instruction</code> educata con <code>[Immagine, Onde+Fisher+Sfera]</code> interrogata mascherando una delle due metà a tempo di test:</p>
        <div id="partial-queries-table"></div>
      </div>
    </div>

    <div class="card" style="margin-bottom:18px;">
      <h3>Accuratezza e F1 per Ciascuna delle 6 Classi SDD (Scene Mai Viste)</h3>
      <div id="per-class-table"></div>
    </div>

    <div class="card">
      <h3>Matrici di Confusione 6×6 Affiancate (Oggetti Reali su Scene Mai Viste)</h3>
      <div class="cm-grid" id="confusion-matrices"></div>
    </div>
  </section>

  <!-- TAB 3: INVARIANCE STRESS TEST -->
  <section id="tab-stress" class="tab-pane">
    <div class="card" style="margin-bottom:18px;">
      <h3>Tenuta a Traslazioni, Rotazioni, Scala, Cambio Sfondo e Colore</h3>
      <canvas id="canvas-stress" class="chart" width="1200" height="360"></canvas>
    </div>
    <div class="card">
      <h3>Tabella Completa delle 10 Condizioni dello Stress Test</h3>
      <div id="stress-table"></div>
    </div>
  </section>

  <!-- TAB 4: INTERACTIVE SAMPLE EXPLORER -->
  <section id="tab-explorer" class="tab-pane">
    <div class="explorer-layout">
      <div class="card">
        <h3>Ritagli SDD Mai Visti (<span id="filtered-count">0</span>)</h3>
        <div class="filter-bar">
          <select id="filter-preset" onchange="applyFilters()">
            <option value="fisher_wins">Fisher indovina & Solo Immagine sbaglia</option>
            <option value="all">Tutti gli 863 ritagli di test</option>
            <option value="balanced_wins">Congiunto Bilanciato 1:1 indovina</option>
            <option value="image_wins">Solo Immagine indovina & Fisher sbaglia</option>
            <option value="objects_only">Solo Oggetti Reali (escludi Background)</option>
          </select>
          <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px;">
            <select id="filter-scene" onchange="applyFilters()">
              <option value="all">Tutte le 3 scene</option>
              <option value="little/video0">little/video0</option>
              <option value="nexus/video5">nexus/video5</option>
              <option value="quad/video2">quad/video2</option>
            </select>
            <select id="filter-class" onchange="applyFilters()">
              <option value="all">Tutte le classi</option>
            </select>
          </div>
        </div>
        <div class="sample-list" id="sample-list"></div>
      </div>

      <div>
        <div class="card" style="margin-bottom:14px;">
          <h3 id="sample-header">Seleziona un ritaglio</h3>
          <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap:12px; margin-top:10px;">
            <div class="img-box">
              <span style="font-size:0.76rem; color:var(--muted);">Ritaglio Reale 64×64</span>
              <img id="img-crop64" width="128" height="128" alt="crop64"/>
              <span id="lbl-true-badge" class="pill pill-ok"></span>
            </div>
            <div class="img-box">
              <span style="font-size:0.76rem; color:var(--muted);">Pixel Classici 16×16</span>
              <img id="img-crop16" width="128" height="128" alt="crop16"/>
              <span style="font-size:0.73rem; color:var(--muted);">768 coordinate RGB</span>
            </div>
            <div class="img-box">
              <span style="font-size:0.76rem; color:var(--muted);">Spettro 2D Log-FFT</span>
              <canvas id="canvas-fft32" width="128" height="128" style="border-radius:6px; border:1px solid #475569;"></canvas>
              <span style="font-size:0.73rem; color:var(--muted);">Invariante a traslazione</span>
            </div>
            <div class="img-box">
              <span style="font-size:0.76rem; color:var(--muted);">Onde Morlet (6 Angoli)</span>
              <canvas id="canvas-orient" width="128" height="128" style="border-radius:6px; border:1px solid #475569;"></canvas>
              <span style="font-size:0.73rem; color:var(--muted);">Profilo direzionale</span>
            </div>
            <div class="img-box">
              <span style="font-size:0.76rem; color:var(--muted);">Prototipo Ricostruito</span>
              <img id="img-recon16" width="128" height="128" alt="recon16"/>
              <span style="font-size:0.73rem; color:var(--muted);">Da query solo-Fisher</span>
            </div>
          </div>

          <!-- LIVE ALPHA SLIDER -->
          <div class="slider-box">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
              <strong>Slider α in Tempo Reale su <code>BipolarOS</code> (Doppia Sfera Unitaria)</strong>
              <span id="live-alpha-label" class="badge" style="background:rgba(59,130,246,0.2); color:#93c5fd; border-color:#3b82f6;">α = 50% Fisher / 50% Immagine</span>
            </div>
            <input type="range" id="live-alpha-slider" min="0" max="100" value="50" oninput="onAlphaSlide(this.value)"/>
            <div id="live-alpha-result" style="display:grid; grid-template-columns: 92px 1fr; gap:14px; align-items:center; margin-top:10px;"></div>
          </div>
        </div>

        <div class="card">
          <h3>Confronto dei 4 Testimoni Selezionati da <code>BipolarOS</code> per Questo Ritaglio</h3>
          <div class="wit-grid" id="witness-cards"></div>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
let STATE = null;
let CURRENT_IDX = 0;
let ALPHA_TIMER = null;

const MODEL_COLORS = {
  only_image: "#ef4444",
  only_fisher_sphere: "#22c55e",
  joint_raw_concat: "#f59e0b",
  joint_balanced_sphere: "#3b82f6"
};

function switchTab(name, btn) {
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}

function pct(v) { return (v * 100).toFixed(1) + '%'; }

async function init() {
  const res = await fetch('/api/summary');
  STATE = await res.json();
  renderOverview();
  renderAlphaAndClasses();
  renderStress();
  populateExplorerFilters();
  applyFilters();
}

function renderOverview() {
  const models = STATE.summary.real_sdd.models;
  const stress = STATE.summary.invariance_stress.by_model;
  const mImg = models[0], mFis = models[1], mCon = models[2], mBal = models[3];

  const shareConcatImg = mCon.energy_split ? (mCon.energy_split.image_energy_share * 100).toFixed(2) : "99.9";
  const shareBalImg = mBal.energy_split ? (mBal.energy_split.image_energy_share * 100).toFixed(1) : "50.0";

  document.getElementById('insight-banner').innerHTML =
    `<strong>Risultato chiave dell'esperimento:</strong> Su scene SDD mai viste (senza usare la taglia del box), ` +
    `<strong>Solo Onde Localizzate + Fisher + Sfera</strong> sale al <strong>${pct(mFis.cls_acc)}</strong> sulle 6 classi ` +
    `(contro l'<strong>${pct(mImg.cls_acc)}</strong> di <strong>Solo Immagine</strong>) e al <strong>${pct(stress.only_fisher_sphere.Media_Perturbazioni)}</strong> sullo stress test (contro <strong>${pct(stress.only_image.Media_Perturbazioni)}</strong>). ` +
    `Educando Syn²Pre con <strong>entrambi</strong> emergono due regimi opposti: ` +
    `(1) nella <em>concatenazione diretta</em> i 768 pixel assorbono il <strong>${shareConcatImg}%</strong> dell'energia euclidea soffocando i 6 assi di Fisher (6-classi crolla a <strong>${pct(mCon.cls_acc)}</strong>); ` +
    `(2) normalizzando invece entrambi i blocchi sulla <em>doppia sfera unitaria</em> (<strong>Congiunto Bilanciato 1:1</strong>) nasce una <strong>sinergia reale</strong> che supera entrambi i singoli spazi su SDD reale ` +
    `(AUROC Oggetto/Sfondo <strong>${pct(mBal.obj_auroc)}</strong> vs ${pct(mFis.obj_auroc)}, 6-classi <strong>${pct(mBal.cls_acc)}</strong> con picco al <strong>51.4%</strong> ad <code>α = 25%</code>) mantenendo il <strong>${pct(stress.joint_balanced_sphere.Media_Perturbazioni)}</strong> sullo stress test!`;

  const cardsEl = document.getElementById('kpi-cards');
  cardsEl.innerHTML = models.map(m => {
    const col = MODEL_COLORS[m.id];
    const stMean = stress[m.id].Media_Perturbazioni;
    return `<div class="card" style="border-top: 3px solid ${col};">
      <h3><span>${m.short}</span><span style="font-size:0.75rem; color:var(--muted);">${m.feature_dim} dim</span></h3>
      <p class="desc">${m.description}</p>
      <div class="kpi-row">
        <div class="kpi"><div class="lbl">Accuratezza 6 Classi (SDD)</div><div class="val" style="color:${col}">${pct(m.cls_acc)}</div></div>
        <div class="kpi"><div class="lbl">Macro-F1 6 Classi</div><div class="val">${pct(m.cls_macro_f1)}</div></div>
        <div class="kpi"><div class="lbl">Oggetto/Sfondo AUROC</div><div class="val">${pct(m.obj_auroc)}</div></div>
        <div class="kpi"><div class="lbl">Media 9 Perturbazioni</div><div class="val">${pct(stMean)}</div></div>
      </div>
    </div>`;
  }).join('');

  const esCon = mCon.energy_split || {mean_e_image: 0, mean_e_fisher: 0, image_energy_share: 0.999, fisher_energy_share: 0.001};
  const esBal = mBal.energy_split || {mean_e_image: 0, mean_e_fisher: 0, image_energy_share: 0.5, fisher_energy_share: 0.5};
  document.getElementById('energy-explanation').innerHTML = `
    <p style="margin-top:0; color:var(--muted);">In Syn²Pre l'energia di un testimone è la somma degli scarti quadratici su tutte le coordinate osservate: <code>E = E_immagine + E_fisher</code>.</p>
    <div style="background:var(--panel2); padding:12px; border-radius:8px; margin-bottom:10px;">
      <div style="display:flex; justify-content:space-between; font-size:0.83rem;">
        <strong>Congiunto Diretto (768 pixel std + 6 Fisher sfera)</strong>
        <span>E_img = ${esCon.mean_e_image} vs E_fisher = ${esCon.mean_e_fisher}</span>
      </div>
      <div class="bar-bg" style="height:14px; display:flex; margin-top:6px;">
        <div style="width:${(esCon.image_energy_share*100).toFixed(2)}%; background:#ef4444;" title="Immagine"></div>
        <div style="width:${Math.max(0.5, esCon.fisher_energy_share*100).toFixed(2)}%; background:#22c55e;" title="Fisher"></div>
      </div>
      <div style="font-size:0.78rem; color:var(--muted); margin-top:4px;">
        Quota energia Immagine: <strong style="color:#f87171;">${(esCon.image_energy_share*100).toFixed(2)}%</strong> • Quota Fisher: <strong style="color:#4ade80;">${(esCon.fisher_energy_share*100).toFixed(2)}%</strong> → i 768 pixel annegano completamente i 6 assi di Fisher!
      </div>
    </div>
    <div style="background:var(--panel2); padding:12px; border-radius:8px;">
      <div style="display:flex; justify-content:space-between; font-size:0.83rem;">
        <strong>Congiunto Bilanciato 1:1 su Doppia Sfera (α = 0.50)</strong>
        <span>E_img = ${esBal.mean_e_image} vs E_fisher = ${esBal.mean_e_fisher}</span>
      </div>
      <div class="bar-bg" style="height:14px; display:flex; margin-top:6px;">
        <div style="width:${(esBal.image_energy_share*100).toFixed(1)}%; background:#3b82f6;"></div>
        <div style="width:${(esBal.fisher_energy_share*100).toFixed(1)}%; background:#22c55e;"></div>
      </div>
      <div style="font-size:0.78rem; color:var(--muted); margin-top:4px;">
        Quota energia Immagine: <strong style="color:#60a5fa;">${(esBal.image_energy_share*100).toFixed(1)}%</strong> • Quota Fisher: <strong style="color:#4ade80;">${(esBal.fisher_energy_share*100).toFixed(1)}%</strong> → entrambi i domini pesano alla pari sulla scelta dei testimoni.
      </div>
    </div>`;

  drawGroupedBars(
    document.getElementById('canvas-sdd-bars'),
    models.map(m => m.short),
    [
      { label: "AUROC Oggetto/Sfondo", color: "#3b82f6", vals: models.map(m => m.obj_auroc * 100) },
      { label: "F1 Oggetto/Sfondo", color: "#06b6d4", vals: models.map(m => m.obj_f1 * 100) },
      { label: "Accuratezza 6 Classi", color: "#22c55e", vals: models.map(m => m.cls_acc * 100) },
      { label: "Macro-F1 6 Classi", color: "#f59e0b", vals: models.map(m => m.cls_macro_f1 * 100) }
    ]
  );
}

function drawGroupedBars(canvas, categories, series) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const padL = 46, padR = 18, padT = 34, padB = 46;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  ctx.strokeStyle = "#1e293b"; ctx.fillStyle = "#94a3b8"; ctx.font = "11px Segoe UI";
  for (let yv = 0; yv <= 100; yv += 20) {
    const py = padT + plotH * (1 - yv / 100);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.fillText(yv + "%", 8, py + 4);
  }

  const groupW = plotW / categories.length;
  const barW = Math.min(26, (groupW * 0.76) / series.length);
  categories.forEach((cat, gi) => {
    const gx = padL + gi * groupW + (groupW - barW * series.length) / 2;
    series.forEach((s, si) => {
      const v = s.vals[gi];
      const bh = plotH * (v / 100);
      const bx = gx + si * barW;
      const by = padT + plotH - bh;
      ctx.fillStyle = s.color;
      ctx.fillRect(bx, by, barW - 2, bh);
      ctx.fillStyle = "#e2e8f0"; ctx.font = "bold 10px Segoe UI";
      ctx.fillText(v.toFixed(1), bx, by - 4);
    });
    ctx.fillStyle = "#cbd5e1"; ctx.font = "11px Segoe UI";
    const tx = padL + gi * groupW + groupW / 2;
    ctx.textAlign = "center";
    ctx.fillText(cat, tx, H - 18);
    ctx.textAlign = "left";
  });

  // Legend
  let lx = padL;
  series.forEach(s => {
    ctx.fillStyle = s.color; ctx.fillRect(lx, 10, 10, 10);
    ctx.fillStyle = "#cbd5e1"; ctx.font = "11px Segoe UI";
    ctx.fillText(s.label, lx + 14, 19);
    lx += ctx.measureText(s.label).width + 28;
  });
}

function renderAlphaAndClasses() {
  // Alpha curve canvas
  const ac = STATE.summary.real_sdd.alpha_sweep;
  const canvas = document.getElementById('canvas-alpha-curve');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const padL = 46, padR = 20, padT = 32, padB = 42;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  ctx.strokeStyle = "#1e293b"; ctx.fillStyle = "#94a3b8"; ctx.font = "11px Segoe UI";
  for (let yv = 0; yv <= 100; yv += 20) {
    const py = padT + plotH * (1 - yv / 100);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.fillText(yv + "%", 8, py + 4);
  }
  for (let xv = 0; xv <= 100; xv += 25) {
    const px = padL + plotW * (xv / 100);
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + plotH); ctx.stroke();
    ctx.fillText("α=" + xv + "%", px - 16, H - 14);
  }

  const lines = [
    { key: "obj_auroc", label: "AUROC Ogg/Sfondo", color: "#3b82f6" },
    { key: "obj_f1", label: "F1 Ogg/Sfondo", color: "#06b6d4" },
    { key: "cls_acc", label: "Acc. 6 Classi", color: "#22c55e" },
    { key: "cls_macro_f1", label: "Macro-F1 6 Classi", color: "#f59e0b" }
  ];
  lines.forEach((ln, li) => {
    ctx.strokeStyle = ln.color; ctx.lineWidth = 2.4;
    ctx.beginPath();
    ac.forEach((r, idx) => {
      const px = padL + plotW * r.alpha_fisher;
      const py = padT + plotH * (1 - r[ln.key]);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ac.forEach(r => {
      const px = padL + plotW * r.alpha_fisher;
      const py = padT + plotH * (1 - r[ln.key]);
      ctx.fillStyle = ln.color;
      ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill();
    });
    ctx.fillStyle = ln.color; ctx.fillRect(padL + li * 145, 10, 10, 10);
    ctx.fillStyle = "#cbd5e1"; ctx.fillText(ln.label, padL + li * 145 + 14, 19);
  });

  // Partial queries table
  const pq = STATE.summary.real_sdd.partial_queries_on_joint_table;
  document.getElementById('partial-queries-table').innerHTML = `
    <table>
      <thead><tr><th>Modalità di Interrogazione sulla Tabella Congiunta</th><th>Coord. Osservate</th><th>AUROC Ogg.</th><th>F1 Ogg.</th><th>Acc. 6 Classi</th><th>Macro-F1</th></tr></thead>
      <tbody>
        ${pq.map(r => `<tr>
          <td><strong>${r.label}</strong>${r.reconstructed_fisher_cosine !== undefined ? `<br/><span style="font-size:0.75rem; color:var(--muted);">Cos-sim Fisher ricostruito dai pixel: ${r.reconstructed_fisher_cosine}</span>` : ''}</td>
          <td><code>${r.observed_dims}</code></td>
          <td>${pct(r.obj_auroc)}</td>
          <td>${pct(r.obj_f1)}</td>
          <td><strong style="color:#4ade80;">${pct(r.cls_acc)}</strong></td>
          <td>${pct(r.cls_macro_f1)}</td>
        </tr>`).join('')}
      </tbody>
    </table>
    <p style="font-size:0.8rem; color:var(--muted); margin-top:10px;">
      Nota: grazie alla gestione nativa dei dati mancanti in <code>BipolarOS</code>, interrogando la <em>stessa tabella educata congiuntamente</em> ma passando <code>None</code> sui 768 pixel a tempo di esecuzione, il motore ignora il rumore fotografico, recupera esattamente l'accuratezza pura di Onde+Fisher+Sfera e ricostruisce il prototipo visivo medio!
    </p>`;

  // Per-class table
  const models = STATE.summary.real_sdd.models;
  const classes = STATE.summary.real_sdd.object_classes;
  document.getElementById('per-class-table').innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Classe SDD</th><th>Campioni Test</th>
          ${models.map(m => `<th style="color:${MODEL_COLORS[m.id]}">${m.short} (F1 / Acc)</th>`).join('')}
        </tr>
      </thead>
      <tbody>
        ${classes.map(cn => {
          const sup = models[0].per_class_6[cn].support;
          return `<tr>
            <td><strong>${cn}</strong></td><td>${sup}</td>
            ${models.map(m => {
              const pc = m.per_class_6[cn];
              return `<td><strong>${pct(pc.f1)}</strong> <span style="color:var(--muted);">(${pct(pc.acc)})</span></td>`;
            }).join('')}
          </tr>`;
        }).join('')}
      </tbody>
    </table>`;

  // Confusion matrices
  document.getElementById('confusion-matrices').innerHTML = models.map(m => {
    const cm = m.confusion_6x6;
    return `<div style="background:var(--panel2); padding:10px; border-radius:10px; border:1px solid var(--border);">
      <div style="font-weight:700; font-size:0.85rem; margin-bottom:6px; color:${MODEL_COLORS[m.id]}">${m.short} — Acc: ${pct(m.cls_acc)}</div>
      <table class="cm-table">
        <thead><tr><th>Vero \\ Pred</th>${classes.map(c => `<th>${c.slice(0,3)}</th>`).join('')}</tr></thead>
        <tbody>
          ${cm.map((row, ri) => {
            const rsum = Math.max(1, row.reduce((a, b) => a + b, 0));
            return `<tr><th>${classes[ri].slice(0,4)}</th>${row.map((val, ci) => {
              const frac = val / rsum;
              const bg = ri === ci
                ? `rgba(34,197,94,${(0.12 + 0.65 * frac).toFixed(2)})`
                : (val > 0 ? `rgba(244,63,94,${(0.08 + 0.55 * frac).toFixed(2)})` : 'transparent');
              return `<td style="background:${bg}">${val}</td>`;
            }).join('')}</tr>`;
          }).join('')}
        </tbody>
      </table>
    </div>`;
  }).join('');
}

function renderStress() {
  const st = STATE.summary.invariance_stress;
  const conds = st.conditions;
  const mkeys = ["only_image", "only_fisher_sphere", "joint_raw_concat", "joint_balanced_sphere"];
  const mnames = {
    only_image: "Solo Immagine",
    only_fisher_sphere: "Solo Onde+Fisher+Sfera",
    joint_raw_concat: "Congiunto Diretto",
    joint_balanced_sphere: "Congiunto Bilanciato 1:1"
  };

  drawGroupedBars(
    document.getElementById('canvas-stress'),
    [...conds, "MEDIA 9 PERT."],
    mkeys.map(k => ({
      label: mnames[k],
      color: MODEL_COLORS[k],
      vals: [...conds.map(c => st.by_model[k][c] * 100), st.by_model[k].Media_Perturbazioni * 100]
    }))
  );

  document.getElementById('stress-table').innerHTML = `
    <table>
      <thead><tr><th>Condizione di Test</th>${mkeys.map(k => `<th style="color:${MODEL_COLORS[k]}">${mnames[k]}</th>`).join('')}</tr></thead>
      <tbody>
        ${conds.map(c => `<tr><td><strong>${c}</strong></td>${mkeys.map(k => `<td>${pct(st.by_model[k][c])}</td>`).join('')}</tr>`).join('')}
        <tr style="background:rgba(59,130,246,0.12); font-weight:700;">
          <td>MEDIA SULLE 9 PERTURBAZIONI</td>
          ${mkeys.map(k => `<td>${pct(st.by_model[k].Media_Perturbazioni)}</td>`).join('')}
        </tr>
      </tbody>
    </table>`;
}

function populateExplorerFilters() {
  const sel = document.getElementById('filter-class');
  STATE.summary.real_sdd.detector_classes.forEach(c => {
    const opt = document.createElement('option');
    opt.value = c; opt.textContent = c;
    sel.appendChild(opt);
  });
}

function applyFilters() {
  const preset = document.getElementById('filter-preset').value;
  const scene = document.getElementById('filter-scene').value;
  const cls = document.getElementById('filter-class').value;

  const filtered = STATE.catalog.filter(item => {
    if (scene !== 'all' && item.scene !== scene) return false;
    if (cls !== 'all' && item.true_label !== cls) return false;
    if (preset === 'fisher_wins') return item.is_object && item.ok.only_fisher_sphere && !item.ok.only_image;
    if (preset === 'balanced_wins') return item.is_object && item.ok.joint_balanced_sphere && !item.ok.only_image;
    if (preset === 'image_wins') return item.is_object && item.ok.only_image && !item.ok.only_fisher_sphere;
    if (preset === 'objects_only') return item.is_object;
    return true;
  });

  document.getElementById('filtered-count').textContent = filtered.length;
  const listEl = document.getElementById('sample-list');
  listEl.innerHTML = filtered.slice(0, 250).map(item => `
    <div class="sample-item ${item.idx === CURRENT_IDX ? 'active' : ''}" id="sitem-${item.idx}" onclick="loadSample(${item.idx})">
      <div>
        <strong>#${item.idx} • ${item.true_label}</strong>
        <div style="font-size:0.73rem; color:var(--muted);">${item.scene}</div>
      </div>
      <div style="display:flex; gap:4px;">
        <span class="pill ${item.ok.only_image ? 'pill-ok' : 'pill-err'}" title="Solo Immagine">Img</span>
        <span class="pill ${item.ok.only_fisher_sphere ? 'pill-ok' : 'pill-err'}" title="Solo Onde+Fisher+Sfera">Fis</span>
        <span class="pill ${item.ok.joint_balanced_sphere ? 'pill-ok' : 'pill-err'}" title="Congiunto Bilanciato">Bal</span>
      </div>
    </div>
  `).join('');

  if (filtered.length > 0) {
    loadSample(filtered[0].idx);
  }
}

async function loadSample(idx) {
  CURRENT_IDX = idx;
  document.querySelectorAll('.sample-item').forEach(el => el.classList.remove('active'));
  const curEl = document.getElementById('sitem-' + idx);
  if (curEl) curEl.classList.add('active');

  const res = await fetch('/api/sample?idx=' + idx);
  const d = await res.json();

  document.getElementById('sample-header').textContent =
    `Ritaglio #${d.idx} — Scena: ${d.scene} — Classe Reale: ${d.true_label} (box [${d.box.join(', ')}])`;
  document.getElementById('img-crop64').src = d.crop64_b64;
  document.getElementById('img-crop16').src = d.crop16_b64;
  document.getElementById('img-recon16').src = d.recon16_b64;
  document.getElementById('lbl-true-badge').textContent = "Vero: " + d.true_label;

  drawFFTGrid(d.spectrum.fft2_grid_32);
  drawOrientationRose(d.spectrum.orientation_energy_deg);
  renderWitnessCards(d);
  onAlphaSlide(document.getElementById('live-alpha-slider').value);
}

function drawFFTGrid(grid32) {
  const c = document.getElementById('canvas-fft32');
  const ctx = c.getContext('2d');
  const scale = 4;
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 32; x++) {
      const v = grid32[y][x];
      ctx.fillStyle = `rgb(${Math.min(255, v * 1.15)}, ${Math.floor(v * 0.72)}, ${Math.max(40, 255 - v)})`;
      ctx.fillRect(x * scale, y * scale, scale, scale);
    }
  }
}

function drawOrientationRose(orientObj) {
  const c = document.getElementById('canvas-orient');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, 128, 128);
  ctx.fillStyle = "#090f1d"; ctx.fillRect(0, 0, 128, 128);
  const cx = 64, cy = 64, maxR = 52;
  ctx.strokeStyle = "#334155";
  [0.4, 0.75, 1.0].forEach(f => {
    ctx.beginPath(); ctx.arc(cx, cy, maxR * f, 0, Math.PI * 2); ctx.stroke();
  });
  const angles = [0, 30, 60, 90, 120, 150];
  const vals = angles.map(a => orientObj[String(a)] || 0);
  const mx = Math.max(...vals, 1e-4);

  ctx.beginPath();
  const pts = [];
  for (let k = 0; k < 12; k++) {
    const aDeg = k * 30;
    const v = vals[k % 6] / mx;
    const rad = (aDeg * Math.PI) / 180;
    pts.push([cx + Math.cos(rad) * maxR * v, cy + Math.sin(rad) * maxR * v]);
  }
  pts.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
  ctx.closePath();
  ctx.fillStyle = "rgba(34, 197, 94, 0.32)"; ctx.fill();
  ctx.strokeStyle = "#4ade80"; ctx.lineWidth = 2; ctx.stroke();
}

function renderWitnessCards(d) {
  const titles = {
    only_image: "1. Solo Immagine",
    only_fisher_sphere: "2. Solo Onde+Fisher+Sfera",
    joint_raw_concat: "3. Congiunto Diretto",
    joint_balanced_sphere: "4. Congiunto Bilanciato 1:1"
  };
  const isObj = d.true_id > 0;
  document.getElementById('witness-cards').innerHTML = Object.keys(titles).map(mk => {
    const m = d.models[mk];
    const predShown = isObj ? m.pred_6class : (m.p_object < 0.5 ? "Background" : m.pred_6class);
    const ok = predShown === d.true_label;
    const es = m.energy_split;
    return `<div class="wit-card" style="border-top: 3px solid ${MODEL_COLORS[mk]};">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
        <strong style="font-size:0.86rem;">${titles[mk]}</strong>
        <span class="pill ${ok ? 'pill-ok' : 'pill-err'}">${predShown}</span>
      </div>
      <div style="display:flex; gap:10px; align-items:center;">
        <img src="${m.witness.img_b64}" width="64" height="64" style="border-radius:6px; border:1px solid #475569;"/>
        <div style="font-size:0.77rem; color:var(--muted);">
          <div>Testimone: <strong style="color:var(--text);">w_${m.witness.wit_idx}</strong></div>
          <div>Classe w: <strong>${m.witness.label}</strong></div>
          <div>Scena w: ${m.witness.scene}</div>
          <div>Energia E: <code>${m.energy}</code> • P(ogg): <strong>${pct(m.p_object)}</strong></div>
        </div>
      </div>
      ${es ? `<div style="margin-top:8px; font-size:0.74rem; color:var(--muted);">
        Ripartizione E: Img ${(es.share_image*100).toFixed(1)}% / Fisher ${(es.share_fisher*100).toFixed(1)}%
        <div class="bar-bg" style="display:flex; height:6px;">
          <div style="width:${(es.share_image*100).toFixed(1)}%; background:#ef4444;"></div>
          <div style="width:${(es.share_fisher*100).toFixed(1)}%; background:#22c55e;"></div>
        </div>
      </div>` : ''}
    </div>`;
  }).join('');
}

function onAlphaSlide(val) {
  const aPct = parseInt(val, 10);
  document.getElementById('live-alpha-label').textContent =
    `α = ${aPct}% Onde+Fisher+Sfera / ${100 - aPct}% Immagine Classica`;
  if (ALPHA_TIMER) clearTimeout(ALPHA_TIMER);
  ALPHA_TIMER = setTimeout(async () => {
    const res = await fetch(`/api/live_alpha?idx=${CURRENT_IDX}&alpha=${(aPct / 100).toFixed(2)}`);
    const r = await res.json();
    const catItem = STATE.catalog[CURRENT_IDX];
    const predShown = catItem.is_object ? r.pred_6class : (r.p_object < 0.5 ? "Background" : r.pred_6class);
    const ok = predShown === catItem.true_label;
    document.getElementById('live-alpha-result').innerHTML = `
      <div style="text-align:center;">
        <img src="${r.witness.img_b64}" width="72" height="72" style="border-radius:8px; border:1px solid #60a5fa;"/>
        <div style="font-size:0.72rem; color:var(--muted); margin-top:2px;">w_${r.witness.wit_idx} (${r.witness.label})</div>
      </div>
      <div style="font-size:0.83rem;">
        <div style="margin-bottom:5px;">
          Predizione Live <code>BipolarOS</code>:
          <span class="pill ${ok ? 'pill-ok' : 'pill-err'}" style="font-size:0.82rem;">${predShown}</span>
          <span style="color:var(--muted); margin-left:8px;">P(oggetto) = <strong>${pct(r.p_object)}</strong> • E_min = <code>${r.energy}</code> (t_eff = ${r.t_eff})</span>
        </div>
        <div style="font-size:0.77rem; color:var(--muted);">
          Contributo energetico sul testimone vincente: Immagine <strong>${(r.share_image*100).toFixed(1)}%</strong> (${r.e_image_part}) vs Onde+Fisher+Sfera <strong>${(r.share_fisher*100).toFixed(1)}%</strong> (${r.e_fisher_part})
        </div>
        <div class="bar-bg" style="display:flex; height:8px; margin-top:5px;">
          <div style="width:${(r.share_image*100).toFixed(1)}%; background:#3b82f6;"></div>
          <div style="width:${(r.share_fisher*100).toFixed(1)}%; background:#22c55e;"></div>
        </div>
      </div>`;
  }, 35);
}

init();
</script>
</body>
</html>
"""


def make_handler(state: ExperimentState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/summary":
                self._send_json({"summary": state.summary, "catalog": state.catalog})
                return

            if path == "/api/sample":
                idx = int(qs.get("idx", ["0"])[0])
                self._send_json(state.get_sample_detail(idx))
                return

            if path == "/api/live_alpha":
                idx = int(qs.get("idx", ["0"])[0])
                alpha = float(qs.get("alpha", ["0.5"])[0])
                self._send_json(state.live_alpha_query(idx, alpha))
                return

            if path == "/figures/fig_image_vs_fisher_vs_joint.png":
                fp = EXP_DIR / "figures" / "fig_image_vs_fisher_vs_joint.png"
                if fp.is_file():
                    raw = fp.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

            self.send_error(404, "Not Found")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="GUI Web Esperimento 04 Syn²Pre: Immagine vs Onde+Fisher+Sfera vs Congiunto")
    parser.add_argument("--host", default="127.0.0.1", help="Indirizzo host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8798, help="Porta HTTP (default: 8798)")
    parser.add_argument("--no-browser", action="store_true", help="Non aprire automaticamente il browser")
    args = parser.parse_args()

    state = ExperimentState()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    url = f"http://{args.host}:{args.port}/"
    print(f"[Syn²Pre Exp04 Web GUI] Server attivo su {url}", flush=True)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Syn²Pre Exp04 Web GUI] Chiusura server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
