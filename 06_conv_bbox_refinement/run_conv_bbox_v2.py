"""Esperimento 06b: Rifinitura mirata — Gate Ombra + Cascata Conv-Side su Stage-1 Migliorato.

Partendo dalle evidenze di Exp 06:
  1. Exp 05 (24 cue bordi) migliora molto sulle code d'ombra (0.5358 -> 0.7050),
     ma danneggia i box Shift+Scala senza ombra (0.6086 -> 0.5662).
  2. Conv-Side (4-lati condivisi, equivariante alla traslazione) NON danneggia Shift+Scala
     (0.6030) ed e' eccellente come Stadio 2 sui residui (err centro 9.20 px).
  3. Consenso (Cue + Side + 3-Sfere) arriva a 0.6447 IoU e 88.3% IoU>=0.50.

Questo script testa due ipotesi pulite (zero tuning su TEST, tutto stimato su TRAIN):
  - Ipotesi A (Shadow-Aware BipolarOS Gating / Adaptive Blending):
    Un secondo regressore/classificatore nativo BipolarOS stima dai soli segnali
    convoluzionali e di asimmetria `p_shadow ∈ [0, 1]` (proposta allungata da ombra vs shift/scala)
    e dosa automaticamente il peso tra lo specialista ombra (Conv-Fusion) e lo
    specialista equivariante (Conv-Side)!
  - Ipotesi B (Cascata 2-Stadi OOF: Stage-1 Conv-Fusion -> Stage-2 Conv-Side Residui):
    Applicare il votatore convoluzionale locale 4-lati ai residui di Stage-1 migliorato.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

_HERE = Path(__file__).resolve()
EXP_DIR = _HERE.parent
PROJECT_ROOT = EXP_DIR.parent
EXP05_DIR = PROJECT_ROOT / "05_bbox_accuracy_experiments"
ANNOTATOR_DIR = PROJECT_ROOT / "02_video_annotator"
DIAG_DIR = PROJECT_ROOT / "03_vision_limits_diagnostics"
SDD_ROOT = PROJECT_ROOT.parent / "SDD"
WORKSPACE_ROOT = next(
    (p for p in _HERE.parents if (p / "synpre" / "core.py").is_file()),
    PROJECT_ROOT.parents[1],
)

for p in (WORKSPACE_ROOT, ANNOTATOR_DIR, DIAG_DIR, EXP05_DIR, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synpre.core import Instruction  # noqa: E402
from synpre.os import BipolarOS  # noqa: E402
from src.sdd_format import discover_sdd_videos  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from diagnostics.data_loader import TEST_SCENES, TRAIN_SCENES  # noqa: E402
from diagnostics.exp07_spectral_spaces import _l2_normalize_rows  # noqa: E402

import run_bbox_experiments as exp05  # noqa: E402
import run_conv_bbox_experiments as exp06  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    print("=== [Exp 06b] Gate Ombra BipolarOS + Cascata 2-Stadi Conv-Side ===", flush=True)
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    tr_recs = exp05._collect_perturbed_proposals(entries_map, TRAIN_SCENES, frames_per_video=8, max_per_frame=10, seed=42)
    te_recs = exp05._collect_perturbed_proposals(entries_map, TEST_SCENES, frames_per_video=6, max_per_frame=10, seed=123)

    Y_tr = np.asarray([r["target"] for r in tr_recs], dtype=np.float64)
    Y_sides_tr = np.asarray([exp06._side_targets_from_boxes(r["prop_box"], r["gt_box"]) for r in tr_recs], dtype=np.float64)
    y_sh_tr = np.asarray([1.0 if r["is_shadow"] else 0.0 for r in tr_recs], dtype=np.float64).reshape(-1, 1)
    tr_scenes = np.asarray([r["video_key"] for r in tr_recs])

    gt_te = [r["gt_box"] for r in te_recs]
    raw_te = [r["prop_box"] for r in te_recs]
    is_shadow_te = np.asarray([r["is_shadow"] for r in te_recs], dtype=bool)

    os_syn = BipolarOS()
    exp06._build_conv_bank(os_syn)
    hm_mu, hm_sd = exp06._fit_conv_heatmap_instruction(os_syn, tr_recs, context_scale=1.65, grid_n=7, max_per_class=120, seed=42)

    tr_b = exp06._extract_bundle(os_syn, tr_recs, hm_mu, hm_sd)
    te_b = exp06._extract_bundle(os_syn, te_recs, hm_mu, hm_sd)

    Ztr_cue, Zte_cue, _, _ = exp05.standardize_fit(tr_b["cues"], te_b["cues"])
    Ztr_sep, Zte_sep, _, _ = exp05.standardize_fit(tr_b["sep"], te_b["sep"])
    Ztr_hm, Zte_hm, _, _ = exp05.standardize_fit(tr_b["hm"], te_b["hm"])
    Str_cue, Ste_cue = _l2_normalize_rows(Ztr_cue), _l2_normalize_rows(Zte_cue)
    Str_sep, Ste_sep = _l2_normalize_rows(Ztr_sep), _l2_normalize_rows(Zte_sep)
    Str_hm, Ste_hm = _l2_normalize_rows(Ztr_hm), _l2_normalize_rows(Zte_hm)

    D_side = tr_b["sides"].shape[2]
    Ztr_sf, Zte_sf, _, _ = exp05.standardize_fit(tr_b["sides"].reshape(-1, D_side), te_b["sides"].reshape(-1, D_side))
    Str_sf, Ste_sf = _l2_normalize_rows(Ztr_sf), _l2_normalize_rows(Zte_sf)
    y_sf = Y_sides_tr.reshape(-1, 1)

    syms = [f"b_{i}" for i in range(len(tr_recs))]
    syms_side = [f"s_{i}" for i in range(len(Str_sf))]

    # 1. Specialists
    w3 = 1.0 / np.sqrt(3.0)
    M_3s_tr = np.hstack([w3 * Str_cue, w3 * Str_sep, w3 * Str_hm])
    M_3s_te = np.hstack([w3 * Ste_cue, w3 * Ste_sep, w3 * Ste_hm])
    os_syn.install(Instruction("reg_3s", M_3s_tr, Y_tr, syms))
    pd_3s_te = exp06._exec_bipolar_vec(os_syn, "reg_3s", M_3s_te, 4, t_eff=0.05)

    os_syn.install(Instruction("reg_cue", Str_cue, Y_tr, syms))
    pd_cue_te = exp06._exec_bipolar_vec(os_syn, "reg_cue", Ste_cue, 4, t_eff=0.05)

    os_syn.install(Instruction("reg_side", Str_sf, y_sf, syms_side))
    pd_side_raw_te = exp06._exec_bipolar_vec(os_syn, "reg_side", Ste_sf, 1, t_eff=0.045).reshape(-1, 4)
    boxes_side_te = [exp06._apply_side_deltas(r["prop_box"], d, r["W"], r["H"], strength=0.85) for r, d in zip(te_recs, pd_side_raw_te)]
    pd_side_te = np.asarray([exp05.compute_box_target(r["prop_box"], b) for r, b in zip(te_recs, boxes_side_te)])

    # 2. BipolarOS Shadow-Gate Classifier (trained strictly on TRAIN!)
    # Combines shadow/edge asymmetry cues + separable 1D conv + heatmap shadow asymmetry
    os_syn.install(Instruction("clf_shadow_gate", M_3s_tr, y_sh_tr, syms))
    p_sh_te = exp06._exec_bipolar_vec(os_syn, "clf_shadow_gate", M_3s_te, 1, t_eff=0.06).ravel()
    p_sh_te = np.clip(p_sh_te, 0.0, 1.0)
    # Report simple accuracy of the shadow gate on unseen test!
    gate_acc = float(np.mean((p_sh_te >= 0.5) == is_shadow_te))
    print(f"  Accuratezza Shadow-Gate BipolarOS su scene unseen: {gate_acc*100:.1f}%", flush=True)

    # 3. OOF Stage-1 predictions (3-Sphere + Consensus) for Stage-2 residual training
    pd_s1_oof = np.zeros_like(Y_tr)
    pd_side_oof = np.zeros_like(Y_tr)
    for sc in sorted(set(tr_scenes.tolist())):
        tr_idx = np.flatnonzero(tr_scenes != sc)
        va_idx = np.flatnonzero(tr_scenes == sc)
        si_tr = np.concatenate([np.arange(i * 4, (i + 1) * 4) for i in tr_idx])
        si_va = np.concatenate([np.arange(i * 4, (i + 1) * 4) for i in va_idx])
        os_oof = BipolarOS()
        os_oof.install(Instruction("oof_3s", M_3s_tr[tr_idx], Y_tr[tr_idx], [f"a_{k}" for k in range(len(tr_idx))]))
        os_oof.install(Instruction("oof_sd", Str_sf[si_tr], y_sf[si_tr], [f"b_{k}" for k in range(len(si_tr))]))
        pd_s1_oof[va_idx] = exp06._exec_bipolar_vec(os_oof, "oof_3s", M_3s_tr[va_idx], 4, t_eff=0.05)
        sd_va = exp06._exec_bipolar_vec(os_oof, "oof_sd", Str_sf[si_va], 1, t_eff=0.045).reshape(-1, 4)
        for loc_i, orig_i in enumerate(va_idx):
            bs = exp06._apply_side_deltas(tr_recs[orig_i]["prop_box"], sd_va[loc_i], tr_recs[orig_i]["W"], tr_recs[orig_i]["H"], strength=0.85)
            pd_side_oof[orig_i] = exp05.compute_box_target(tr_recs[orig_i]["prop_box"], bs)

    # 4. Separate Shadow Specialist (trained on shadow+all) vs Non-Shadow Specialist
    # Gated blend between 3-Sphere+Cue (strong on shadows) and Conv-Side (strong on non-shadow!)
    boxes_gated = []
    boxes_gated_cons = []
    for r, d3, dc, ds, ps in zip(te_recs, pd_3s_te, pd_cue_te, pd_side_te, p_sh_te):
        d_sh = 0.55 * d3 + 0.45 * dc
        # Smooth gate: high p_sh -> trust shadow specialist; low p_sh -> trust translation-equivariant Conv-Side
        alpha = float(np.clip(ps, 0.0, 1.0))
        d_mix = alpha * d_sh + (1.0 - alpha) * ds
        boxes_gated.append(exp05.apply_box_delta(r["prop_box"], d_mix, r["W"], r["H"], strength=0.85))
        # Even gentler gate (mix with consensus)
        d_cons = 0.35 * dc + 0.35 * ds + 0.30 * d3
        d_gc = 0.5 * d_cons + 0.5 * d_mix
        boxes_gated_cons.append(exp05.apply_box_delta(r["prop_box"], d_gc, r["W"], r["H"], strength=0.88))

    # 5. Stage-1 Consensus -> Stage-2 Conv-Side Residual (OOF trained!)
    s1_tr_boxes = []
    for i, r in enumerate(tr_recs):
        d_cons = 0.50 * pd_s1_oof[i] + 0.50 * pd_side_oof[i]
        s1_tr_boxes.append(exp05.apply_box_delta(r["prop_box"], d_cons, r["W"], r["H"], strength=0.85))
    s1_te_boxes = []
    for r, d3, dc, ds in zip(te_recs, pd_3s_te, pd_cue_te, pd_side_te):
        d_cons = 0.35 * dc + 0.35 * ds + 0.30 * d3
        s1_te_boxes.append(exp05.apply_box_delta(r["prop_box"], d_cons, r["W"], r["H"], strength=0.88))

    s2_tr_recs = [{**r, "prop_box": b} for r, b in zip(tr_recs, s1_tr_boxes)]
    s2_te_recs = [{**r, "prop_box": b} for r, b in zip(te_recs, s1_te_boxes)]
    Y_s2_side_tr = np.asarray([exp06._side_targets_from_boxes(r["prop_box"], r["gt_box"]) for r in s2_tr_recs], dtype=np.float64)
    sides_s2_tr = np.asarray([exp06.extract_canonical_4side_strips(os_syn, r["frame"], r["prop_box"], span=0.25) for r in s2_tr_recs], dtype=np.float64)
    sides_s2_te = np.asarray([exp06.extract_canonical_4side_strips(os_syn, r["frame"], r["prop_box"], span=0.25) for r in s2_te_recs], dtype=np.float64)

    Ztr_sd2, Zte_sd2, _, _ = exp05.standardize_fit(sides_s2_tr.reshape(-1, D_side), sides_s2_te.reshape(-1, D_side))
    os_syn.install(Instruction("reg_s2_side_on_cons", _l2_normalize_rows(Ztr_sd2), Y_s2_side_tr.reshape(-1, 1), syms_side))
    pd_s2_s = exp06._exec_bipolar_vec(os_syn, "reg_s2_side_on_cons", _l2_normalize_rows(Zte_sd2), 1, t_eff=0.045).reshape(-1, 4)
    boxes_s2_on_cons = [exp06._apply_side_deltas(r["prop_box"], d, r["W"], r["H"], strength=0.65) for r, d in zip(s2_te_recs, pd_s2_s)]

    # Summaries
    boxes_cue_te = [exp05.apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=0.85) for r, d in zip(te_recs, pd_cue_te)]
    summaries = [
        exp06._summarize_all_subsets("0. Proposta Grezza", raw_te, gt_te, is_shadow_te),
        exp06._summarize_all_subsets("1. Baseline Exp05 (24 Cue)", boxes_cue_te, gt_te, is_shadow_te),
        exp06._summarize_all_subsets("2. Conv-Side (4-Lati)", boxes_side_te, gt_te, is_shadow_te),
        exp06._summarize_all_subsets("3. Stage-1 Consenso", s1_te_boxes, gt_te, is_shadow_te),
        exp06._summarize_all_subsets("4. Shadow-Gate BipolarOS", boxes_gated, gt_te, is_shadow_te),
        exp06._summarize_all_subsets("5. Shadow-Gate + Consenso", boxes_gated_cons, gt_te, is_shadow_te),
        exp06._summarize_all_subsets("6. Cascata 2S (Cons->Side)", boxes_s2_on_cons, gt_te, is_shadow_te),
    ]
    for s in summaries:
        a, sh, ns = s["all"], s["shadow"], s["shift_scale"]
        print(
            f"  {s['method']:28s} | ALL IoU={a['mean_iou']:.4f} (≥.5:{a['iou_ge_50']*100:5.1f}%, ≥.7:{a['iou_ge_70']*100:4.1f}%, err={a['mean_center_err_px']:5.2f}px) "
            f"| SH={sh['mean_iou']:.4f} | SS={ns['mean_iou']:.4f}",
            flush=True,
        )

    forbidden = verify_no_neural_libraries()
    assert forbidden == [], f"Librerie neurali rilevate: {forbidden}"

    out = {
        "experiment": "06b_shadow_gated_conv_cascade",
        "shadow_gate_accuracy_unseen": round(gate_acc, 4),
        "total_bipolar_ticks": int(os_syn.core.ticks),
        "results": summaries,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "forbidden_neural_modules": forbidden,
    }
    res_p = EXP_DIR / "results" / "conv_bbox_v2_results.json"
    res_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[COMPLETATO in {out['elapsed_sec']}s] -> {res_p}", flush=True)


if __name__ == "__main__":
    main()
