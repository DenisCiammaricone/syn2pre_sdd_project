"""Calibrazione rapida e rigorosa su VAL dei modelli da 24 video (zero data leakage su TEST).

Calibra:
  A. Le temperature (T_box, T_side, T_gate, strength) di `conv_bbox_refiner_sdd_24vid.json`
     sulle 6 scene di validazione (`bookstore/video3`, `coupa/video2`, `deathCircle/video3`,
     `gates/video1`, `hyang/video5`, `nexus/video7`).
  B. Le soglie di detection (`gate_thresh`, `ood_energy_mult`, `motion_obj_thresh`) di
     `sdd_real_sharp_strict_24vid.json` su `VAL` (`coupa/video2`, `gates/video1`),
     e pre-calcola una cache compatta di proposte reali su `VAL` e `TEST` (`coupa/video0`,
     `nexus/video5`) per la GUI Web interattiva di verifica manuale (`conv24_calib_web_gui.py`).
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
ANN_DIR = _HERE.parent
PROJ_DIR = ANN_DIR.parent
EXP05_DIR = PROJ_DIR / "05_bbox_accuracy_experiments"
SDD_ROOT = PROJ_DIR.parent / "SDD"

for p in (ANN_DIR, EXP05_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.conv_bbox_refiner import (  # noqa: E402
    ConvBBoxRefiner,
    _apply_side_deltas,
    _extract_canonical_4side_strips,
    _extract_conv_heatmap,
    _extract_conv_sep,
    _l2_normalize_rows,
    apply_box_delta,
    compute_border_shadow_cues,
    compute_box_target,
)
from src.sdd_format import CLASS_TO_IDX, bbox_iou, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.sharp_change import SharpChangeProposalEngine, compute_box_physical_cues, default_sharp_lag, scale_box_to_work  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402
from src.video_io import VideoReader  # noqa: E402
import run_bbox_experiments as e05  # noqa: E402

VAL_SCENES_ALL = ("bookstore/video3", "coupa/video2", "deathCircle/video3", "gates/video1", "hyang/video5", "nexus/video7")
VAL_DETECT_VIDEOS = ("coupa/video2", "gates/video1")
TEST_DETECT_VIDEOS = ("coupa/video0", "nexus/video5")


def calibrate_conv_refiner_on_val(entries_map: dict, ref: ConvBBoxRefiner) -> dict:
    print("=== [A] Calibrazione Temperature ConvBBoxRefiner 24VID su VAL (6 scene) ===", flush=True)
    t0 = time.perf_counter()
    val_recs = e05._collect_perturbed_proposals(entries_map, VAL_SCENES_ALL, frames_per_video=4, max_per_frame=8, seed=777)
    gt = [r["gt_box"] for r in val_recs]
    sh_idx = np.flatnonzero(np.asarray([r["is_shadow"] for r in val_recs], dtype=bool))
    ss_idx = np.flatnonzero(~np.asarray([r["is_shadow"] for r in val_recs], dtype=bool))
    print(f"  Proposte VAL raccolte: {len(val_recs)} (SH={len(sh_idx)}, SS={len(ss_idx)})", flush=True)

    # Pre-extract features ONCE
    os_i, st = ref.os, ref.stats
    w3 = 1.0 / np.sqrt(3.0)
    feats = []
    for r in val_recs:
        fr, pb = r["frame"], r["prop_box"]
        sides = _extract_canonical_4side_strips(os_i, fr, pb)
        side_z = _l2_normalize_rows((sides - st["mu_side"]) / st["sd_side"])
        cue = compute_border_shadow_cues(fr, pb)
        sep = _extract_conv_sep(os_i, fr, pb)
        hm = _extract_conv_heatmap(os_i, fr, pb, st["hm_mu"], st["hm_sd"])
        q_cue = _l2_normalize_rows((cue - st["mu_cue"]) / st["sd_cue"])
        q_sep = _l2_normalize_rows((sep - st["mu_sep"]) / st["sd_sep"])
        q_hm = _l2_normalize_rows((hm - st["mu_hm"]) / st["sd_hm"])
        q_3s = np.concatenate([w3 * q_cue, w3 * q_sep, w3 * q_hm])
        feats.append((side_z, q_cue, q_3s))

    # Precompute raw distances^2 (fast vectorized sweep matching exact BipolarOS softmin weights!)
    def _exec_table(instr_name: str, Q: np.ndarray, T: float) -> np.ndarray:
        out = np.empty((len(Q), os_i.instructions[instr_name].plus.shape[1]), dtype=np.float64)
        for i in range(len(Q)):
            out[i] = np.asarray(os_i.execute(instr_name, minus=Q[i].tolist(), temperature=float(T), mode="exact")["plus"], dtype=np.float64)
        return out

    Q_cue = np.asarray([f[1] for f in feats])
    Q_3s = np.asarray([f[2] for f in feats])
    Q_side = np.asarray([s for f in feats for s in f[0]])

    t_box_grid = (0.015, 0.025, 0.035, 0.050)
    t_side_grid = (0.015, 0.025, 0.035, 0.045)
    t_gate_grid = (0.025, 0.040, 0.060)

    d_cue_map = {T: _exec_table("reg_cue", Q_cue, T) for T in t_box_grid}
    d_3s_map = {T: _exec_table("reg_3s", Q_3s, T) for T in t_box_grid}
    p_sh_map = {T: np.clip(_exec_table("clf_shadow_gate", Q_3s, T).ravel(), 0.0, 1.0) for T in t_gate_grid}
    d_side_map = {}
    for Ts in t_side_grid:
        ds = _exec_table("reg_conv_side", Q_side, Ts).reshape(len(val_recs), 4)
        d_s_vec = np.empty((len(val_recs), 4), dtype=np.float64)
        for i, r in enumerate(val_recs):
            bs = _apply_side_deltas(r["prop_box"], ds[i], r["W"], r["H"], strength=0.85)
            d_s_vec[i] = compute_box_target(r["prop_box"], bs)
        d_side_map[Ts] = d_s_vec

    # Vectorized sweep on VAL
    best_cfg = None
    best_iou = -1.0
    sweep = []
    for Tb in t_box_grid:
        d_sh = 0.55 * d_3s_map[Tb] + 0.45 * d_cue_map[Tb]
        for Ts in t_side_grid:
            d_sd = d_side_map[Ts]
            for Tg in t_gate_grid:
                psh = p_sh_map[Tg][:, None]
                d_gated = psh * d_sh + (1.0 - psh) * d_sd
                for strength in (0.85, 0.95):
                    preds = [apply_box_delta(r["prop_box"], d, r["W"], r["H"], strength=strength) for r, d in zip(val_recs, d_gated)]
                    ious = np.asarray([bbox_iou(p, g) for p, g in zip(preds, gt)], dtype=np.float64)
                    m_all = float(ious.mean())
                    m_sh = float(ious[sh_idx].mean())
                    m_ss = float(ious[ss_idx].mean())
                    i50 = float(np.mean(ious >= 0.50))
                    row = {
                        "t_box": Tb, "t_side": Ts, "t_gate": Tg, "strength": strength,
                        "val_all_iou": round(m_all, 4), "val_iou50": round(i50, 4),
                        "val_sh_iou": round(m_sh, 4), "val_ss_iou": round(m_ss, 4),
                    }
                    sweep.append(row)
                    if m_all > best_iou:
                        best_iou = m_all
                        best_cfg = row

    sweep.sort(key=lambda x: x["val_all_iou"], reverse=True)
    default_row = next(x for x in sweep if x["t_box"] == 0.050 and x["t_side"] == 0.045 and x["t_gate"] == 0.060 and x["strength"] == 0.85)
    print(f"  Default  (Tb=0.050, Ts=0.045, Tg=0.060, s=0.85): VAL IoU={default_row['val_all_iou']:.4f} (>=.5:{default_row['val_iou50']*100:.1f}%, SH={default_row['val_sh_iou']:.4f}, SS={default_row['val_ss_iou']:.4f})", flush=True)
    print(f"  BEST VAL (Tb={best_cfg['t_box']:.3f}, Ts={best_cfg['t_side']:.3f}, Tg={best_cfg['t_gate']:.3f}, s={best_cfg['strength']:.2f}): VAL IoU={best_cfg['val_all_iou']:.4f} (>=.5:{best_cfg['val_iou50']*100:.1f}%, SH={best_cfg['val_sh_iou']:.4f}, SS={best_cfg['val_ss_iou']:.4f}) [{time.perf_counter()-t0:.1f}s]", flush=True)
    return {"default": default_row, "best": best_cfg, "top5": sweep[:5]}


def _collect_video_proposals_cache(
    entries_map: dict,
    video_keys: tuple[str, ...],
    model: Syn2PreSDDModel,
    refiner: ConvBBoxRefiner,
    best_t: dict,
    *,
    n_frames: int = 20,
    start_override: dict[str, int] | None = None,
) -> dict[str, dict]:
    """Extracts proposals, live Syn²Pre scores, OOD energy, and shadow_gated refined boxes for GUI + calibration."""
    out = {}
    for vk in video_keys:
        if vk not in entries_map:
            continue
        entry = entries_map[vk]
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        by_f = group_by_frame(rows, include_lost=False)
        sharp_eng = SharpChangeProposalEngine(
            work_max_dim=800,
            max_proposals=35,
            suppress_shadows=False,
            trim_shadow_tails=True,
            compute_flow=True,
        )
        with VideoReader(entry.video_path) as vr:
            W, H = vr.meta.width, vr.meta.height
            fps = float(vr.meta.fps or 30.0)
            total = int(vr.meta.frame_count)
            lag = default_sharp_lag(fps)
            s_start = (start_override or {}).get(vk, max(lag * 2, 120))
            avail = sorted(f for f in by_f if s_start <= f < total - lag * 2)
            if not avail:
                avail = sorted(f for f in by_f if lag <= f < total - lag)
            pick = [avail[i] for i in sorted(set(np.linspace(0, len(avail) - 1, min(n_frames, len(avail)), dtype=int).tolist()))]

            # Build flicker mask on up to 8 triplets
            fl_triplets = []
            for f in pick[::max(1, len(pick) // 8)][:8]:
                fm, fc, fp = vr.read_frame(max(0, f - lag)), vr.read_frame(f), vr.read_frame(min(total - 1, f + lag))
                if fm is not None and fc is not None and fp is not None:
                    fl_triplets.append((fm, fc, fp))
            if len(fl_triplets) >= 4:
                sharp_eng.fit_flicker_mask(fl_triplets)

            frames_data = []
            for f in pick:
                fm, fc, fp = vr.read_frame(max(0, f - lag)), vr.read_frame(f), vr.read_frame(min(total - 1, f + lag))
                if fm is None or fc is None or fp is None:
                    continue
                props, sres = sharp_eng.propose(fm, fc, fp)
                gts = [
                    {"box": [round(float(v), 1) for v in r.box], "label": r.label}
                    for r in by_f[f]
                    if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX
                ]
                p_list = []
                for prop in props:
                    wb = scale_box_to_work(prop.box, sres.scale, sres.tensor_u8.shape[:2])
                    pred, raw_feat = model.score_box(
                        fc, prop.box,
                        motion_features=prop.motion_features,
                        crop_source_rgb=sres.tensor_u8,
                        crop_box_override=wb,
                        orig_hw=(H, W),
                        return_raw_feat=True,
                    )
                    cues = compute_box_physical_cues(sres, wb)
                    p_gate, _, e_ratio = model.score_objectness_gate(raw_feat, cues)
                    # Compute calibrated shadow_gated refined box using best_t
                    b_raw = [round(float(v), 1) for v in pred.refined_box]
                    b_sg = _refine_with_temps(refiner, fc, pred.refined_box, best_t)
                    p_list.append({
                        "box_raw": b_raw,
                        "box_sg": [round(float(v), 1) for v in b_sg],
                        "p_obj": round(float(pred.p_object), 4),
                        "p_gate": round(float(p_gate), 4),
                        "e_ratio": round(float(e_ratio), 4),
                        "label": pred.label,
                    })
                frames_data.append({"frame": int(f), "gts": gts, "props": p_list})

        out[vk] = {
            "key": vk,
            "video_path": str(entry.video_path),
            "width": W,
            "height": H,
            "fps": round(fps, 2),
            "frames": frames_data,
        }
        print(f"  Cached {vk}: {len(frames_data)} frames, {sum(len(x['props']) for x in frames_data)} proposals", flush=True)
    return out


def _refine_with_temps(ref: ConvBBoxRefiner, fr: np.ndarray, box, cfg: dict) -> tuple[float, float, float, float]:
    H, W = fr.shape[:2]
    os_i, st = ref.os, ref.stats
    sides = _extract_canonical_4side_strips(os_i, fr, box)
    side_z = _l2_normalize_rows((sides - st["mu_side"]) / st["sd_side"])
    d_sides = np.array([
        float(os_i.execute("reg_conv_side", minus=side_z[i].tolist(), temperature=float(cfg["t_side"]), mode="exact")["plus"][0])
        for i in range(4)
    ])
    b_sd = _apply_side_deltas(box, d_sides, W, H, strength=0.85)
    d_side = compute_box_target(box, b_sd)

    cue = compute_border_shadow_cues(fr, box)
    sep = _extract_conv_sep(os_i, fr, box)
    hm = _extract_conv_heatmap(os_i, fr, box, st["hm_mu"], st["hm_sd"])
    w3 = 1.0 / np.sqrt(3.0)
    q_cue = _l2_normalize_rows((cue - st["mu_cue"]) / st["sd_cue"])
    q_sep = _l2_normalize_rows((sep - st["mu_sep"]) / st["sd_sep"])
    q_hm = _l2_normalize_rows((hm - st["mu_hm"]) / st["sd_hm"])
    q_3s = np.concatenate([w3 * q_cue, w3 * q_sep, w3 * q_hm])

    d_cue = np.asarray(os_i.execute("reg_cue", minus=q_cue.tolist(), temperature=float(cfg["t_box"]), mode="exact")["plus"])
    d_3s = np.asarray(os_i.execute("reg_3s", minus=q_3s.tolist(), temperature=float(cfg["t_box"]), mode="exact")["plus"])
    p_sh = float(np.clip(os_i.execute("clf_shadow_gate", minus=q_3s.tolist(), temperature=float(cfg["t_gate"]), mode="exact")["plus"][0], 0.0, 1.0))
    d_gated = p_sh * (0.55 * d_3s + 0.45 * d_cue) + (1.0 - p_sh) * d_side
    return apply_box_delta(box, d_gated, W, H, strength=float(cfg["strength"]))


def _eval_thresholds(vids_dict: dict, g_th: float, e_max: float, m_th: float, use_sg: bool = True, iou_th: float = 0.30, nms_th: float = 0.40) -> dict:
    tp = fp = fn = 0
    ious, cls_ok = [], 0
    for vd in vids_dict.values():
        for fd in vd["frames"]:
            # Filter + greedy NMS
            cands = [
                p for p in fd["props"]
                if p["p_gate"] >= g_th and p["e_ratio"] <= e_max and p["p_obj"] >= m_th
            ]
            cands.sort(key=lambda p: min(p["p_obj"], p["p_gate"]), reverse=True)
            keep = []
            for p in cands:
                bx = p["box_sg"] if use_sg else p["box_raw"]
                if all(bbox_iou(bx, (k["box_sg"] if use_sg else k["box_raw"])) < nms_th for k in keep):
                    keep.append(p)
            matched_gt = set()
            for p in keep:
                bx = p["box_sg"] if use_sg else p["box_raw"]
                best_i, best_ov = -1, iou_th
                for gi, g in enumerate(fd["gts"]):
                    if gi in matched_gt:
                        continue
                    ov = bbox_iou(bx, g["box"])
                    if ov >= best_ov:
                        best_ov = ov
                        best_i = gi
                if best_i >= 0:
                    matched_gt.add(best_i)
                    tp += 1
                    ious.append(best_ov)
                    if p["label"] == fd["gts"][best_i]["label"]:
                        cls_ok += 1
                else:
                    fp += 1
            fn += len(fd["gts"]) - len(matched_gt)
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1 = 2 * pr * rc / max(pr + rc, 1e-12)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "cls_acc": round(cls_ok / max(tp, 1), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    ref = ConvBBoxRefiner.load(ANN_DIR / "checkpoints" / "conv_bbox_refiner_sdd_24vid.json")
    model = Syn2PreSDDModel.load(ANN_DIR / "checkpoints" / "sdd_real_sharp_strict_24vid.json")

    # A. Calibrate ConvBBoxRefiner temperatures strictly on VAL
    ref_cal = calibrate_conv_refiner_on_val(entries_map, ref)
    best_t = ref_cal["best"]

    # B. Build real proposal cache on VAL + TEST (strictly separated!)
    print("\n=== [B] Estrazione Cache Proposte Reali su VAL e TEST (modelli 24VID) ===", flush=True)
    val_cache = _collect_video_proposals_cache(
        entries_map, VAL_DETECT_VIDEOS, model, ref, best_t, n_frames=20, start_override={"coupa/video2": 200, "gates/video1": 200}
    )
    test_cache = _collect_video_proposals_cache(
        entries_map, TEST_DETECT_VIDEOS, model, ref, best_t, n_frames=20, start_override={"coupa/video0": 1200, "nexus/video5": 480}
    )

    # Sweep thresholds strictly on VAL
    print("\n=== [C] Sweep Soglie Detection su VAL (coupa/video2 + gates/video1) ===", flush=True)
    best_det = None
    best_f1 = -1.0
    for g_th in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        for e_max in (1.60, 2.00, 2.50, 3.20):
            for m_th in (0.20, 0.30, 0.42):
                m = _eval_thresholds(val_cache, g_th, e_max, m_th, use_sg=True)
                if m["f1"] > best_f1:
                    best_f1 = m["f1"]
                    best_det = {"gate_thresh": g_th, "ood_energy_mult": e_max, "motion_obj_thresh": m_th, **m}

    old_val = _eval_thresholds(val_cache, 0.45, 1.80, 0.42, use_sg=True)
    old_test = _eval_thresholds(test_cache, 0.45, 1.80, 0.42, use_sg=True)
    new_test_raw = _eval_thresholds(test_cache, best_det["gate_thresh"], best_det["ood_energy_mult"], best_det["motion_obj_thresh"], use_sg=False)
    new_test_sg = _eval_thresholds(test_cache, best_det["gate_thresh"], best_det["ood_energy_mult"], best_det["motion_obj_thresh"], use_sg=True)

    print(f"  VAL  old strict (0.45, 1.80, 0.42): {old_val}", flush=True)
    print(f"  VAL  BEST calib ({best_det['gate_thresh']}, {best_det['ood_energy_mult']}, {best_det['motion_obj_thresh']}): {best_det}", flush=True)
    print(f"  TEST old strict (SG)              : {old_test}", flush=True)
    print(f"  TEST new calib  (RAW, SG OFF)     : {new_test_raw}", flush=True)
    print(f"  TEST new calib  (SG ON)           : {new_test_sg}", flush=True)

    res_dir = ANN_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "refiner_temp_calibration_val": ref_cal,
        "detector_default_strict": {"gate_thresh": 0.45, "ood_energy_mult": 1.80, "motion_obj_thresh": 0.42},
        "detector_calibrated_val": {
            "gate_thresh": best_det["gate_thresh"],
            "ood_energy_mult": best_det["ood_energy_mult"],
            "motion_obj_thresh": best_det["motion_obj_thresh"],
        },
        "val_old": old_val,
        "val_new": best_det,
        "test_old_sg": old_test,
        "test_new_raw": new_test_raw,
        "test_new_sg": new_test_sg,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (res_dir / "conv24_calibration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (res_dir / "conv24_calibration_cache.json").write_text(json.dumps({"val": val_cache, "test": test_cache}), encoding="utf-8")
    print(f"\n[COMPLETATO in {summary['elapsed_sec']}s] Salvati summary & cache in {res_dir}", flush=True)


if __name__ == "__main__":
    main()
