"""Calibration (Taratura) of `quad_sphere_shadow` Thresholds on Separate Validation Videos.

Strictly zero test leakage:
  - Validation videos (threshold selection): `bookstore/video1`, `gates/video0`
  - Unseen test videos (final evaluation): `little/video0`, `nexus/video5`, `quad/video2`

Caches every scored candidate proposal (BOTH `raw_box` before the Shadow-Tail Regressor AND
`refined_box` after it, along with `p_object`, `ood_ratio`, `label`, `class_probs`, `energy`)
so the online Web GUI can filter by `obj_thresh` / `ood_max_ratio` AND toggle the
Shadow-Tail Regressor ON/OFF at 60 FPS on actual video frames!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.color_preprocess import preprocess_frame  # noqa: E402
from src.sdd_format import CLASS_TO_IDX, bbox_iou, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.sharp_change import SharpChangeProposalEngine, compute_box_physical_cues, default_sharp_lag, scale_box_to_work  # noqa: E402
from src.spectral_syn2pre import SpectralSyn2PreModel, _neighbor_indices  # noqa: E402
from src.video_io import VideoReader  # noqa: E402

SDD_ROOT = PROJ_DIR.parents[1] / "SDD"
VAL_KEYS = ("bookstore/video1", "gates/video0")
TEST_KEYS = ("little/video0", "nexus/video5", "quad/video2")


def _score_video_candidates(
    model: SpectralSyn2PreModel,
    video_key: str,
    entry,
    *,
    frame_stride: int = 5,
    max_frames: int = 35,
) -> dict:
    t0 = time.perf_counter()
    gt_rows = read_annotations(entry.annotations_path, keep_lost=False)
    gt_by_f = group_by_frame(gt_rows, include_lost=False)

    with VideoReader(entry.video_path) as reader:
        W, H = reader.meta.width, reader.meta.height
        fps = float(reader.meta.fps or 30.0)
        total_v = int(reader.meta.frame_count)
        lag = default_sharp_lag(fps)
        target_frames = [
            k * frame_stride
            for k in range(max_frames)
            if total_v <= 0 or (k * frame_stride) < total_v
        ]

        sharp_eng = SharpChangeProposalEngine(
            work_max_dim=800,
            align=True,
            min_threshold=13.0,
            p99_mult=1.65,
            suppress_shadows=False,
            trim_shadow_tails=True,
            compute_flow=True,
            max_flicker_duty=0.45,
            max_proposals=38,
        )
        # Fit persistent flicker mask
        if len(target_frames) >= 6:
            fl_idx = [target_frames[i] for i in np.linspace(0, len(target_frames) - 1, min(14, len(target_frames)), dtype=int)]
            triplets = []
            for ff in fl_idx:
                fp_i, fn_i = _neighbor_indices(ff, lag, total_v)
                fm_f, fc_f, fp_f = reader.read_frame(fp_i), reader.read_frame(ff), reader.read_frame(fn_i)
                if fm_f is not None and fc_f is not None and fp_f is not None:
                    triplets.append((fm_f, fc_f, fp_f))
            if len(triplets) >= 4:
                sharp_eng.fit_flicker_mask(triplets)

        frames_data: dict[str, dict] = {}
        n_cands = 0
        for tf in target_frames:
            fp_i, fn_i = _neighbor_indices(tf, lag, total_v)
            fm_f, fc_f, fp_f = reader.read_frame(fp_i), reader.read_frame(tf), reader.read_frame(fn_i)
            if fm_f is None or fc_f is None or fp_f is None:
                continue
            can_c = preprocess_frame(fc_f, method="canonical_struct")
            props, sres = sharp_eng.propose(fm_f, fc_f, fp_f)

            dets = []
            for mp in props:
                wb = scale_box_to_work(mp.box, sres.scale, sres.tensor_u8.shape[:2])
                cues = compute_box_physical_cues(sres, wb)
                sc = model.score_box(
                    can_c, mp.box,
                    motion_features=mp.motion_features,
                    physical_cues=cues,
                    refine_box=True,
                    min_p_for_cls=0.0,
                )
                dets.append({
                    "raw_box": [round(float(v), 1) for v in mp.box],
                    "refined_box": [round(float(v), 1) for v in sc["refined_box"]],
                    "p_object": round(float(sc["p_object"]), 4),
                    "ood_ratio": round(float(sc["ood_ratio"]), 4),
                    "energy": round(float(sc["energy"]), 4),
                    "label": sc["label"],
                    "class_probs": [round(float(x), 4) for x in sc["class_probs"].tolist()],
                    "flow_coherence": round(float(cues[0]), 4) if len(cues) >= 1 else 0.65,
                })
                n_cands += 1

            gts = [
                {"box": [round(float(v), 1) for v in r.box], "label": r.label, "track_id": int(r.track_id)}
                for r in gt_by_f.get(tf, [])
                if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX
            ]
            frames_data[str(tf)] = {"dets": dets, "gts": gts}

    print(
        f"  [Cache] {video_key:18s}: {len(frames_data)} frames, {n_cands} candidates in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        "video_key": video_key,
        "video_path": str(entry.video_path),
        "annotations_path": str(entry.annotations_path),
        "width": W,
        "height": H,
        "fps": fps,
        "frames": target_frames,
        "data": frames_data,
    }


def _eval_cached_video(
    vdata: dict,
    *,
    obj_thresh: float,
    ood_max_ratio: float,
    nms_iou: float = 0.38,
    use_shadow_refiner: bool = True,
    iou_match_thresh: float = 0.25,
) -> dict:
    tp = fp = fn = 0
    matched_ious = []
    center_hits = 0
    total_gts = 0
    cls_ok = 0

    for tf_str, fobj in vdata["data"].items():
        gts = fobj["gts"]
        total_gts += len(gts)
        cands = [
            d for d in fobj["dets"]
            if d["p_object"] >= obj_thresh and d["ood_ratio"] <= ood_max_ratio
        ]
        # Greedy NMS by p_object
        cands.sort(key=lambda d: d["p_object"], reverse=True)
        kept = []
        for c in cands:
            cb = c["refined_box"] if use_shadow_refiner else c["raw_box"]
            if all(bbox_iou(cb, (k["refined_box"] if use_shadow_refiner else k["raw_box"])) < nms_iou for k in kept):
                kept.append(c)

        used_gt = [False] * len(gts)
        for c in kept:
            cb = c["refined_box"] if use_shadow_refiner else c["raw_box"]
            ccx, ccy = 0.5 * (cb[0] + cb[2]), 0.5 * (cb[1] + cb[3])
            best_gi, best_ov = -1, -1.0
            for gi, g in enumerate(gts):
                if used_gt[gi]:
                    continue
                ov = bbox_iou(cb, g["box"])
                if ov > best_ov:
                    best_ov = ov
                    best_gi = gi
            if best_gi >= 0:
                gb = gts[best_gi]["box"]
                if gb[0] <= ccx <= gb[2] and gb[1] <= ccy <= gb[3]:
                    center_hits += 1
            if best_gi >= 0 and best_ov >= iou_match_thresh:
                used_gt[best_gi] = True
                tp += 1
                matched_ious.append(best_ov)
                if c["label"] == gts[best_gi]["label"]:
                    cls_ok += 1
            else:
                fp += 1
        fn += sum(1 for u in used_gt if not u)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "gt_boxes": total_gts,
        "pred_boxes": tp + fp,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "center_hit_rate": round(center_hits / max(total_gts, 1), 4),
        "class_acc": round(cls_ok / max(tp, 1), 4),
    }


def main() -> None:
    ckpt_p = PROJ_DIR / "checkpoints" / "spectral_quad_sphere_shadow.json"
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint non trovato: {ckpt_p}")
    model = SpectralSyn2PreModel.load(ckpt_p)
    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}

    cache_p = PROJ_DIR / "results" / "quad_shadow_calibration_cache.json"
    if cache_p.is_file():
        print(f"[Calibration] Loading existing cache -> {cache_p.name}", flush=True)
        cache = json.loads(cache_p.read_text(encoding="utf-8"))
    else:
        print("[Calibration] Caching raw scored proposals for VAL + TEST videos...", flush=True)
        cache = {"val": {}, "test": {}}
        for vk in VAL_KEYS:
            if vk in entries_map:
                cache["val"][vk] = _score_video_candidates(model, vk, entries_map[vk], frame_stride=5, max_frames=35)
        for vk in TEST_KEYS:
            if vk in entries_map:
                cache["test"][vk] = _score_video_candidates(model, vk, entries_map[vk], frame_stride=5, max_frames=35)
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(cache), encoding="utf-8")

    # Grid search strictly on VAL_KEYS
    obj_grid = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    ood_grid = [1.0, 1.2, 1.4, 1.6, 1.9, 2.3]
    sweep = []
    best = None
    for ot in obj_grid:
        for om in ood_grid:
            f1s, ious, precs, recs = [], [], [], []
            for vk, vd in cache["val"].items():
                ev = _eval_cached_video(vd, obj_thresh=ot, ood_max_ratio=om, use_shadow_refiner=True)
                f1s.append(ev["f1"])
                ious.append(ev["mean_iou"])
                precs.append(ev["precision"])
                recs.append(ev["recall"])
            row = {
                "obj_thresh": ot,
                "ood_max_ratio": om,
                "val_mean_f1": round(float(np.mean(f1s)), 4),
                "val_mean_prec": round(float(np.mean(precs)), 4),
                "val_mean_rec": round(float(np.mean(recs)), 4),
                "val_mean_iou": round(float(np.mean(ious)), 4),
            }
            sweep.append(row)
            key_score = (row["val_mean_f1"], row["val_mean_iou"])
            if best is None or key_score > (best["val_mean_f1"], best["val_mean_iou"]):
                best = row

    print(
        f"\n[BEST ON VALIDATION] obj_thresh={best['obj_thresh']}, ood_max_ratio={best['ood_max_ratio']} "
        f"| Val F1={best['val_mean_f1']*100:.1f}% | Prec={best['val_mean_prec']*100:.1f}% "
        f"| Rec={best['val_mean_rec']*100:.1f}% | IoU={best['val_mean_iou']:.4f}",
        flush=True,
    )

    # Evaluate on UNSEEN TEST videos: (a) before calibration (0.45 / 2.30), (b) calibrated, (c) calibrated WITHOUT shadow refiner
    comparison = {"val_best": best, "val_keys": list(VAL_KEYS), "test_keys": list(TEST_KEYS), "val_sweep": sweep, "test_results": {}}
    print("\n=== Valutazione su Scene Test SDD Mai Viste ===", flush=True)
    for vk, vd in cache["test"].items():
        ev_def = _eval_cached_video(vd, obj_thresh=0.45, ood_max_ratio=2.30, use_shadow_refiner=True)
        ev_cal = _eval_cached_video(vd, obj_thresh=best["obj_thresh"], ood_max_ratio=best["ood_max_ratio"], use_shadow_refiner=True)
        ev_nosh = _eval_cached_video(vd, obj_thresh=best["obj_thresh"], ood_max_ratio=best["ood_max_ratio"], use_shadow_refiner=False)
        comparison["test_results"][vk] = {
            "default_045_230": ev_def,
            "calibrated_shadow_on": ev_cal,
            "calibrated_shadow_off": ev_nosh,
        }
        print(
            f"  [{vk:14s}] Default(0.45/2.3): F1={ev_def['f1']*100:5.1f}% P={ev_def['precision']*100:5.1f}% R={ev_def['recall']*100:5.1f}% IoU={ev_def['mean_iou']:.3f} | "
            f"Calibrato(Shadow ON): F1={ev_cal['f1']*100:5.1f}% P={ev_cal['precision']*100:5.1f}% R={ev_cal['recall']*100:5.1f}% IoU={ev_cal['mean_iou']:.3f} Cls={ev_cal['class_acc']*100:5.1f}% | "
            f"Shadow OFF: IoU={ev_nosh['mean_iou']:.3f}",
            flush=True,
        )

    out_p = PROJ_DIR / "results" / "quad_shadow_calibrated_summary.json"
    out_p.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Calibration summary -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
