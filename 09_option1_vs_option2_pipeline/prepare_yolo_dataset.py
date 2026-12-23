"""Prepare a ZERO-LEAKAGE YOLO-format dataset strictly from the 4 SDD training videos
(``bookstore/video0``, ``coupa/video2``, ``deathCircle/video0``, ``gates/video8``).

First ~80% of sampled timestamps per train video -> ``images/train`` & ``labels/train``.
Last  ~20% of sampled timestamps per train video -> ``images/val``   & ``labels/val``.
NONE of the 3 test videos (``little/video0``, ``nexus/video5``, ``quad/video2``) are ever touched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from common import CLASS_NAMES, CLASS_TO_IDX, EXP_DIR, SDD_ROOT, TRAIN_KEYS

DATASET_DIR = EXP_DIR / "yolo_sdd_dataset"


def _read_gt_by_frame(ann_path: Path) -> dict[int, list[tuple[int, float, float, float, float]]]:
    by_f: dict[int, list[tuple[int, float, float, float, float]]] = {}
    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 10 or int(p[6]) != 0:
                continue
            lbl = " ".join(p[9:]).strip('"')
            if lbl not in CLASS_TO_IDX:
                continue
            fr = int(p[5])
            x1, y1, x2, y2 = float(p[1]), float(p[2]), float(p[3]), float(p[4])
            if x2 <= x1 + 1 or y2 <= y1 + 1:
                continue
            by_f.setdefault(fr, []).append((CLASS_TO_IDX[lbl], x1, y1, x2, y2))
    return by_f


def main(n_frames_per_video: int = 50) -> Path:
    for split in ("train", "val"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    box_counts = {"train": 0, "val": 0}
    cls_counts = {c: 0 for c in CLASS_NAMES}

    for vkey in TRAIN_KEYS:
        vpath = SDD_ROOT / "videos" / vkey / "video.mov"
        apath = SDD_ROOT / "annotations" / vkey / "annotations.txt"
        gt_by_f = _read_gt_by_frame(apath)
        cap = cv2.VideoCapture(str(vpath))
        total_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        avail = sorted(f for f in gt_by_f.keys() if 0 <= f < total_v)
        pick_idx = np.linspace(0, len(avail) - 1, min(n_frames_per_video, len(avail)), dtype=int)
        picked = [avail[i] for i in sorted(set(pick_idx.tolist()))]
        split_at = max(1, int(round(len(picked) * 0.80)))

        safe_key = vkey.replace("/", "_")
        for idx_k, fi in enumerate(picked):
            split = "train" if idx_k < split_at else "val"
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            stem = f"{safe_key}_f{fi:06d}"
            img_out = DATASET_DIR / "images" / split / f"{stem}.jpg"
            lbl_out = DATASET_DIR / "labels" / split / f"{stem}.txt"
            cv2.imwrite(str(img_out), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            lines = []
            for cid, x1, y1, x2, y2 in gt_by_f[fi]:
                x1c = float(np.clip(x1, 0.0, W - 1.0))
                y1c = float(np.clip(y1, 0.0, H - 1.0))
                x2c = float(np.clip(x2, x1c + 1.0, W))
                y2c = float(np.clip(y2, y1c + 1.0, H))
                cx = 0.5 * (x1c + x2c) / W
                cy = 0.5 * (y1c + y2c) / H
                bw = (x2c - x1c) / W
                bh = (y2c - y1c) / H
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                box_counts[split] += 1
                cls_counts[CLASS_NAMES[cid]] += 1
            lbl_out.write_text("\n".join(lines), encoding="utf-8")
            counts[split] += 1
        cap.release()
        print(f"  {vkey:20s} -> {len(picked)} frames ({W}x{H})", flush=True)

    yaml_path = DATASET_DIR / "sdd4.yaml"
    yaml_lines = [
        f"path: {DATASET_DIR.as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for i, cname in enumerate(CLASS_NAMES):
        yaml_lines.append(f"  {i}: {cname}")
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Dataset -> {yaml_path} | imgs={counts} | boxes={box_counts} | cls={cls_counts}", flush=True)
    return yaml_path


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    main(n_frames_per_video=n)
