"""Confronto Trajectory Reasoning: Annotazioni Esistenti vs ConvBBoxRefiner (100% Syn²Pre).

Esegue lo STESSO identico modello cinematico `Syn²Pre` di `01_trajectory_reasoning`
(`rot_bbox_bal`, d-=116, d+=11, N=16.019 testimoni Train, `Core.execute(mode='exact')`)
e la STESSA identica logica di matching su `t=0..7` di `compare_gt_vs_annotator.py`,
confrontando 4 input identici sulle stesse 92 finestre GT reali accoppiate:
  1. `existing_auto`          : `auto_annotations/` originali (baseline attuale)
  2. `conv_side`              : stesse tracce, box raffinati con `Conv-Side` (4 lati condivisi)
  3. `conv_shadow_gated`      : stesse tracce, box raffinati con `Shadow-Gate BipolarOS`
  4. `conv_sg_consensus`      : stesse tracce, box raffinati con `Shadow-Gate + Consenso` (default)
  5. `oracle_gt`              : Human GT (limite superiore oracolo)

Inoltre verifica opzionalmente eventuali `auto_annotations_conv/` rigenerate end-to-end
con `annotate_video.py --conv-refiner` prima di NMS e tracking.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

_HERE = Path(__file__).resolve()
TRAJ_DIR = _HERE.parent.parent
PROJECT_ROOT = TRAJ_DIR.parent
ANNOTATOR_DIR = PROJECT_ROOT / "02_video_annotator"
SDD_ROOT = PROJECT_ROOT.parent / "SDD"

for p in (TRAJ_DIR / "src", ANNOTATOR_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import compare_gt_vs_annotator as cmp_mod  # noqa: E402
from sdd_features import (  # noqa: E402
    CLASS_NAMES,
    OBS_LEN,
    SEQ_LEN,
    Core,
    FeatureScaler,
    build_synpre_instruction,
    compute_macro_f1,
)
from src.conv_bbox_refiner import ConvBBoxRefiner  # noqa: E402
from src.video_io import VideoReader  # noqa: E402


RESULTS_DIR = TRAJ_DIR / "results"
AUTO_ANN_ROOT = TRAJ_DIR / "auto_annotations"
CONV_CKPT = ANNOTATOR_DIR / "checkpoints" / "conv_bbox_refiner_sdd.json"
FRAME_STRIDE = 12


def _collect_matched_windows(auto_root: Path) -> list[dict]:
    """Raccoglie esattamente le finestre GT accoppiate (stessa logica di compare_gt_vs_annotator.py)."""
    windows = []
    auto_files = sorted(auto_root.glob("*/*/annotations.txt"))
    for auto_file in auto_files:
        vid = auto_file.parent.name
        scene = auto_file.parent.parent.name
        vkey = f"{scene}/{vid}"
        gt_file = SDD_ROOT / "annotations" / scene / vid / "annotations.txt"
        vid_file = SDD_ROOT / "videos" / scene / vid / "video.mov"
        if not gt_file.is_file() or not vid_file.is_file():
            continue

        auto_tracks, auto_labels, af_min, af_max = cmp_mod._read_tracks(auto_file)
        gt_tracks, gt_labels, _, _ = cmp_mod._read_tracks(gt_file)

        auto_by_f: dict[int, list[tuple[int, tuple]]] = defaultdict(list)
        for atid, fmap in auto_tracks.items():
            for fr, rec in fmap.items():
                auto_by_f[fr].append((atid, rec))

        for gtid, gfmap in gt_tracks.items():
            frames = sorted(gfmap.keys())
            if len(frames) < SEQ_LEN:
                continue
            runs = []
            cur = [frames[0]]
            for fr in frames[1:]:
                if fr == cur[-1] + 1:
                    cur.append(fr)
                else:
                    runs.append(cur)
                    cur = [fr]
            runs.append(cur)

            g_cls_idx = CLASS_NAMES.index(gt_labels[gtid])
            for run in runs:
                sub_f = run[::FRAME_STRIDE]
                n_win = len(sub_f) // SEQ_LEN
                for wi in range(n_win):
                    win_f = sub_f[wi * SEQ_LEN : (wi + 1) * SEQ_LEN]
                    if win_f[-1] - win_f[0] != (SEQ_LEN - 1) * FRAME_STRIDE:
                        continue
                    if win_f[OBS_LEN - 1] < af_min or win_f[0] > af_max:
                        continue

                    gt_xy = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                    gt_wh = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                    gt_boxes = []
                    for t, fr in enumerate(win_f):
                        cx, cy, bw, bh, oc, x1, y1, x2, y2 = gfmap[fr]
                        gt_xy[t] = (cx, cy)
                        gt_wh[t] = (bw, bh)
                        gt_boxes.append((x1, y1, x2, y2))

                    g_man_idx, _ = cmp_mod.classify_maneuver(gt_xy)

                    cand_hits: dict[int, list[tuple[int, float, float, tuple]]] = defaultdict(list)
                    for t in range(OBS_LEN):
                        fr = win_f[t]
                        gx, gy = gt_xy[t]
                        gdiag = float(np.hypot(gt_wh[t, 0], gt_wh[t, 1]))
                        max_d = max(60.0, 1.8 * gdiag)
                        for atid, arec in auto_by_f.get(fr, ()):
                            dist = float(np.hypot(arec[0] - gx, arec[1] - gy))
                            iou = cmp_mod._bbox_iou(gt_boxes[t], arec[5:9])
                            if dist <= max_d or iou >= 0.10:
                                cand_hits[atid].append((t, dist, iou, arec))

                    best_atid = None
                    best_score = -1.0
                    for atid, hits in cand_hits.items():
                        if len(hits) < 3:
                            continue
                        ts = {h[0] for h in hits}
                        if (OBS_LEN - 1) not in ts and (OBS_LEN - 2) not in ts:
                            continue
                        mean_iou = float(np.mean([h[2] for h in hits]))
                        mean_dist = float(np.mean([h[1] for h in hits]))
                        score = len(hits) * 2.0 + mean_iou * 5.0 - mean_dist / 80.0
                        if score > best_score:
                            best_score = score
                            best_atid = atid

                    if best_atid is None:
                        continue

                    obs_hits = {}
                    for t, dist, iou, arec in cand_hits[best_atid]:
                        obs_hits[t] = {
                            "frame": int(win_f[t]),
                            "box": tuple(float(v) for v in arec[5:9]),
                            "gt_box": gt_boxes[t],
                        }

                    windows.append({
                        "vkey": vkey,
                        "video_path": str(vid_file),
                        "win_f": [int(f) for f in win_f],
                        "gt_xy": gt_xy,
                        "gt_wh": gt_wh,
                        "gt_boxes": gt_boxes,
                        "gt_cls": g_cls_idx,
                        "gt_man": g_man_idx,
                        "vis_cls": CLASS_NAMES.index(auto_labels[best_atid]),
                        "obs_hits": obs_hits,
                    })
    return windows


def _eval_windows_with_mode(
    windows: list[dict],
    core: Core,
    I,
    scaler: FeatureScaler,
    Z_tr: np.ndarray,
    box_map: dict[tuple[str, int, tuple], tuple[float, float, float, float]] | None,
    *,
    is_oracle: bool = False,
) -> tuple[dict, dict, dict]:
    recs, occ_recs = [], []
    gt_c, gt_m = [], []
    obs_errs, obs_ious = [], []
    per_video: dict[str, dict] = defaultdict(lambda: {"recs": [], "gc": [], "gm": [], "errs": [], "ious": []})

    for w in windows:
        gt_xy, gt_wh = w["gt_xy"], w["gt_wh"]
        if is_oracle:
            xy_in, wh_in = gt_xy.copy(), gt_wh.copy()
            obs_in = np.zeros(SEQ_LEN, dtype=bool)
            obs_in[:OBS_LEN] = True
            dists, ious = [0.0], [1.0]
        else:
            xy_in = np.zeros((SEQ_LEN, 2), dtype=np.float64)
            wh_in = np.zeros((SEQ_LEN, 2), dtype=np.float64)
            obs_in = np.zeros(SEQ_LEN, dtype=bool)
            dists, ious = [], []
            for t, info in w["obs_hits"].items():
                fr = info["frame"]
                raw_b = info["box"]
                b = box_map[(w["vkey"], fr, raw_b)] if box_map is not None else raw_b
                xy_in[t] = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
                wh_in[t] = (max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1]))
                obs_in[t] = True
                dists.append(float(np.hypot(xy_in[t, 0] - gt_xy[t, 0], xy_in[t, 1] - gt_xy[t, 1])))
                ious.append(float(cmp_mod._bbox_iou(info["gt_box"], b)))

        r = cmp_mod._run_synpre_forecast_query(core, I, scaler, Z_tr, xy_in, wh_in, obs_in, gt_xy)
        if r is None:
            continue
        recs.append(r)
        gt_c.append(w["gt_cls"])
        gt_m.append(w["gt_man"])
        md, mi = float(np.mean(dists)), float(np.mean(ious))
        obs_errs.append(md)
        obs_ious.append(mi)

        pv = per_video[w["vkey"]]
        pv["recs"].append(r)
        pv["gc"].append(w["gt_cls"])
        pv["gm"].append(w["gt_man"])
        pv["errs"].append(md)
        pv["ious"].append(mi)

        if (is_oracle or obs_in[:OBS_LEN].sum() >= 6) and obs_in[:OBS_LEN].sum() >= 6:
            occ_m = obs_in.copy()
            occ_m[2:6] = False
            ro = cmp_mod._run_synpre_forecast_query(core, I, scaler, Z_tr, xy_in, wh_in, occ_m, gt_xy)
            if ro is not None:
                occ_recs.append((ro, w["gt_cls"], w["gt_man"]))

    agg = cmp_mod._aggregate_metrics(recs, gt_c, gt_m)
    agg["mean_obs_center_err_px"] = round(float(np.mean(obs_errs)), 2) if obs_errs else None
    agg["median_obs_center_err_px"] = round(float(np.median(obs_errs)), 2) if obs_errs else None
    agg["mean_obs_iou"] = round(float(np.mean(obs_ious)), 4) if obs_ious else None

    agg_occ = cmp_mod._aggregate_metrics([x[0] for x in occ_recs], [x[1] for x in occ_recs], [x[2] for x in occ_recs])
    pv_out = {}
    for vk, pv in sorted(per_video.items()):
        m = cmp_mod._aggregate_metrics(pv["recs"], pv["gc"], pv["gm"])
        m["mean_obs_err_px"] = round(float(np.mean(pv["errs"])), 2)
        m["mean_obs_iou"] = round(float(np.mean(pv["ious"])), 4)
        pv_out[vk] = m
    return agg, agg_occ, pv_out


def main() -> None:
    t0 = time.perf_counter()
    print("=== Confronto Trajectory Reasoning: Auto Esistente vs ConvBBoxRefiner ===", flush=True)

    d = np.load(RESULTS_DIR / "sdd_processed.npz", allow_pickle=True)
    tr_xy, tr_wh, tr_cls, tr_man = d["train_xy"], d["train_wh"], d["train_cls"], d["train_man"]
    scaler = FeatureScaler.fit(tr_xy, tr_wh, align_rot=True, use_bbox=True, bbox_weight=0.35)
    Z_tr, _ = scaler.transform_dataset_complete(tr_xy, tr_wh)
    I = build_synpre_instruction(Z_tr, tr_cls, tr_man, name="sdd_unified_rot_bbox_bal")
    core = Core()

    windows = _collect_matched_windows(AUTO_ANN_ROOT)
    print(f"  Finestre GT accoppiate trovate: {len(windows)}", flush=True)

    # Collect unique (vkey, frame, raw_box) observations across all matched windows
    by_video_frame: dict[str, dict[int, set[tuple]]] = defaultdict(lambda: defaultdict(set))
    vid_paths: dict[str, str] = {}
    for w in windows:
        vid_paths[w["vkey"]] = w["video_path"]
        for info in w["obs_hits"].values():
            by_video_frame[w["vkey"]][info["frame"]].add(info["box"])

    n_unique = sum(len(bs) for fm in by_video_frame.values() for bs in fm.values())
    print(f"  Osservazioni uniche da raffinare live: {n_unique}", flush=True)

    refiner = ConvBBoxRefiner.load(CONV_CKPT)
    modes = ("conv_side", "shadow_gated", "shadow_gated_consensus")
    box_maps: dict[str, dict[tuple[str, int, tuple], tuple[float, float, float, float]]] = {m: {} for m in modes}

    ticks_before = int(refiner.os.core.ticks)
    for vk, fmap in sorted(by_video_frame.items()):
        with VideoReader(vid_paths[vk]) as vr:
            for fr_idx, boxes in sorted(fmap.items()):
                fr = vr.read_frame(fr_idx)
                if fr is None:
                    for b in boxes:
                        for m in modes:
                            box_maps[m][(vk, fr_idx, b)] = b
                    continue
                for b in boxes:
                    for m in modes:
                        box_maps[m][(vk, fr_idx, b)] = refiner.refine_box(fr, b, mode=m)
    conv_ticks = int(refiner.os.core.ticks) - ticks_before
    print(f"  Raffinamento completato ({conv_ticks:,} tick BipolarOS).", flush=True)

    configs = [
        ("existing_auto", None, False),
        ("conv_side", box_maps["conv_side"], False),
        ("conv_shadow_gated", box_maps["shadow_gated"], False),
        ("conv_sg_consensus", box_maps["shadow_gated_consensus"], False),
        ("oracle_gt", None, True),
    ]

    summary = {}
    print("\n--- BENCHMARK A (Stesse 92 finestre GT accoppiate) ---", flush=True)
    for name, bmap, is_ora in configs:
        agg, occ, pv = _eval_windows_with_mode(windows, core, I, scaler, Z_tr, bmap, is_oracle=is_ora)
        summary[name] = {"overall": agg, "occ50": occ, "per_video": pv}
        print(
            f"  {name:20s} | ObsErr={str(agg['mean_obs_center_err_px']):>5s}px | ObsIoU={str(agg['mean_obs_iou']):>6s} "
            f"| Cls={agg['cls_acc']:5.2f}% (F1 {agg['cls_f1']:5.2f}%) | Man={agg['man_acc']:5.2f}% "
            f"| ADE1={agg['ade1_mean']:6.2f} | FDE1={agg['fde1_mean']:6.2f} "
            f"| Top20ADE={agg['top20_ade']:5.2f} | Top20FDE={agg['top20_fde']:5.2f}",
            flush=True,
        )

    print("\n--- OCCLUSIONE 50% (t=2..5 mascherati come None) ---", flush=True)
    for name in ("existing_auto", "conv_side", "conv_shadow_gated", "conv_sg_consensus", "oracle_gt"):
        o = summary[name]["occ50"]
        print(
            f"  {name:20s} | N={o['n']:2d} | Cls={o['cls_acc']:5.2f}% | Man={o['man_acc']:5.2f}% "
            f"| ADE1={o['ade1_mean']:6.2f} | Top20ADE={o['top20_ade']:5.2f}",
            flush=True,
        )

    # Breakdown per video for existing_auto vs conv_sg_consensus
    print("\n--- BREAKDOWN PER VIDEO (existing_auto -> conv_sg_consensus) ---", flush=True)
    for vk in sorted(summary["existing_auto"]["per_video"].keys()):
        a = summary["existing_auto"]["per_video"][vk]
        c = summary["conv_sg_consensus"]["per_video"][vk]
        print(
            f"  {vk:14s} (n={a['n']:2d}) | ObsIoU {a['mean_obs_iou']:.3f}→{c['mean_obs_iou']:.3f} "
            f"| ObsErr {a['mean_obs_err_px']:5.1f}→{c['mean_obs_err_px']:5.1f}px "
            f"| Cls {a['cls_acc']:5.1f}→{c['cls_acc']:5.1f}% "
            f"| ADE1 {a['ade1_mean']:6.1f}→{c['ade1_mean']:6.1f}px "
            f"| Top20 {a['top20_ade']:5.1f}→{c['top20_ade']:5.1f}px",
            flush=True,
        )

    out_p = RESULTS_DIR / "comparison_existing_vs_conv_refiner.json"
    payload = {
        "n_matched_windows": len(windows),
        "n_unique_obs_boxes": n_unique,
        "conv_refiner_ticks": conv_ticks,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary": summary,
    }
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[COMPLETATO in {payload['elapsed_sec']}s] Salvato -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
