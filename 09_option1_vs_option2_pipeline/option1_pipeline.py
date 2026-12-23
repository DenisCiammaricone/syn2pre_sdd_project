"""Option 1 — Hybrid Real-Software Pipeline:
  Pretrained Modern Detector (YOLO11n, either Zero-Shot COCO OR SDD Fine-Tuned)
  -> Shared ByteTrack-style Kalman + Hungarian IoU Tracker
  -> Standard 10-column SDD ``annotations.txt``

Note: Stage 2 (Syn²Pre ``01_trajectory_reasoning`` kinematic class rescue, zero-shot
``None`` occlusion infilling, Top-20 multimodal forecasting, and ``hard=True`` contradiction
audit) is executed identically for BOTH Option 1 and Option 2 inside ``run_comparison.py``.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
from ultralytics import YOLO

from common import (
    CLASS_NAMES,
    COCO_TO_SDD,
    EXP_DIR,
    FRAME_STEP,
    SDD_ROOT,
    TEST_CLIPS,
    ByteKalmanTracker,
    DetBox,
    nms_detections,
    write_sdd_annotations,
)


def run_yolo_pipeline(
    *,
    tag: str,
    weights_path: Path,
    is_coco_zeroshot: bool,
    imgsz: int = 960,
    conf_low: float = 0.12,
    conf_high: float = 0.30,
) -> dict:
    print(f"\n=== [{tag}] Loading YOLO weights: {weights_path} (coco_zs={is_coco_zeroshot}, imgsz={imgsz}) ===", flush=True)
    model = YOLO(str(weights_path))
    ann_root = EXP_DIR / "annotations" / tag
    per_video: dict[str, dict] = {}
    total_frames = 0
    total_det_ms = 0.0
    total_trk_ms = 0.0
    total_dets = 0

    for vkey, f_start, f_end in TEST_CLIPS:
        vpath = SDD_ROOT / "videos" / vkey / "video.mov"
        cap = cv2.VideoCapture(str(vpath))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        f_stop = min(f_end, total_v)

        tracker = ByteKalmanTracker(
            img_w=W,
            img_h=H,
            high_thresh=conf_high,
            low_thresh=conf_low,
            match_iou_high=0.15,
            match_iou_low=0.15,
            max_dist_px=80.0,
            max_missed=8,
            min_hits=2,
        )

        # Warm-up 1 frame so GPU init time doesn't skew FPS measurement
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
        ok_w, bgr_w = cap.read()
        if ok_w and bgr_w is not None:
            _ = model.predict(bgr_w, imgsz=imgsz, conf=conf_low, device=0, verbose=False)

        v_frames = 0
        v_det_ms = 0.0
        v_trk_ms = 0.0
        v_dets = 0
        sample_dets_f0: list[dict] = []

        for fi in range(f_start, f_stop, FRAME_STEP):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue

            t0 = time.perf_counter()
            preds = model.predict(bgr, imgsz=imgsz, conf=conf_low, iou=0.50, device=0, verbose=False)[0]
            dets: list[DetBox] = []
            if preds.boxes is not None and len(preds.boxes) > 0:
                xyxy = preds.boxes.xyxy.cpu().numpy()
                confs = preds.boxes.conf.cpu().numpy()
                clss = preds.boxes.cls.cpu().numpy().astype(int)
                for b, sc, cid in zip(xyxy, confs, clss):
                    probs = np.zeros(len(CLASS_NAMES), dtype=np.float64)
                    if is_coco_zeroshot:
                        if cid not in COCO_TO_SDD:
                            continue
                        probs[COCO_TO_SDD[cid]] = 1.0
                    else:
                        if 0 <= cid < len(CLASS_NAMES):
                            probs[cid] = 1.0
                        else:
                            continue
                    x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                    if x2 - x1 < 4 or y2 - y1 < 4:
                        continue
                    dets.append(DetBox(box=(x1, y1, x2, y2), score=float(sc), class_probs=probs, source=tag))
            dets = nms_detections(dets, iou_thresh=0.45)
            v_det_ms += (time.perf_counter() - t0) * 1000.0

            if fi == f_start:
                sample_dets_f0 = [
                    {"box": list(d.box), "score": round(d.score, 3), "label": d.label}
                    for d in dets
                ]

            t1 = time.perf_counter()
            tracker.update(fi, dets)
            v_trk_ms += (time.perf_counter() - t1) * 1000.0

            v_frames += 1
            v_dets += len(dets)

        cap.release()
        rows = tracker.finalize_rows()
        out_txt = ann_root / vkey / "annotations.txt"
        write_sdd_annotations(out_txt, rows)

        ms_pf = (v_det_ms + v_trk_ms) / max(v_frames, 1)
        per_video[vkey] = {
            "frames": v_frames,
            "total_dets": v_dets,
            "emitted_rows": len(rows),
            "det_ms_per_frame": round(v_det_ms / max(v_frames, 1), 2),
            "trk_ms_per_frame": round(v_trk_ms / max(v_frames, 1), 2),
            "total_ms_per_frame": round(ms_pf, 2),
            "fps": round(1000.0 / max(ms_pf, 1e-6), 2),
            "ann_path": str(out_txt),
            "sample_dets_first_frame": sample_dets_f0,
        }
        print(
            f"  {vkey:16s} | frames={v_frames} | dets={v_dets:5d} | rows={len(rows):5d} | "
            f"{ms_pf:5.1f} ms/fr ({1000.0/max(ms_pf,1e-6):5.1f} FPS)",
            flush=True,
        )
        total_frames += v_frames
        total_det_ms += v_det_ms
        total_trk_ms += v_trk_ms
        total_dets += v_dets

    avg_ms = (total_det_ms + total_trk_ms) / max(total_frames, 1)
    summary = {
        "tag": tag,
        "weights": str(weights_path),
        "is_coco_zeroshot": is_coco_zeroshot,
        "imgsz": imgsz,
        "total_frames": total_frames,
        "total_dets": total_dets,
        "avg_det_ms_per_frame": round(total_det_ms / max(total_frames, 1), 2),
        "avg_trk_ms_per_frame": round(total_trk_ms / max(total_frames, 1), 2),
        "avg_total_ms_per_frame": round(avg_ms, 2),
        "avg_fps": round(1000.0 / max(avg_ms, 1e-6), 2),
        "per_video": per_video,
    }
    meta_out = ann_root / "run_summary.json"
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    weights_dir = EXP_DIR / "weights"
    if mode in ("zeroshot", "both"):
        run_yolo_pipeline(
            tag="opt1_yolo_zeroshot",
            weights_path=weights_dir / "yolo11n.pt",
            is_coco_zeroshot=True,
            imgsz=960,
            conf_low=0.12,
            conf_high=0.30,
        )
    if mode in ("finetuned", "both"):
        run_yolo_pipeline(
            tag="opt1_yolo_finetuned",
            weights_path=weights_dir / "yolo11n_sdd4_best.pt",
            is_coco_zeroshot=False,
            imgsz=960,
            conf_low=0.15,
            conf_high=0.32,
        )


if __name__ == "__main__":
    main()
