"""Shared constants, SDD I/O, ByteTrack-style Kalman+IoU tracker, and common utilities
for the Experiment 09 apples-to-apples comparison:
  - Option 1 (Hybrid): Modern YOLO detector (Zero-Shot COCO & SDD Fine-Tuned) + Tracker + Syn2Pre 01_trajectory_reasoning
  - Option 2 (Pure Syn2Pre, zero neural libs): SharpChange + Temporally-Filtered B6 (Hard Negatives)
             + ConvBBoxRefiner (Shadow-Gate) + RGB8+FM+WS+Fisher (L2 Multi-Sphere) + Tracker + Syn2Pre 01_trajectory_reasoning
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve()
EXP_DIR = HERE.parent
PROJECT_ROOT = EXP_DIR.parent
WORKSPACE_ROOT = next(
    (p for p in HERE.parents if (p / "synpre" / "core.py").is_file()),
    PROJECT_ROOT.parents[1],
)
SDD_ROOT = PROJECT_ROOT.parents[0] / "SDD"
ANNOTATOR_DIR = PROJECT_ROOT / "02_video_annotator"
TRAJ_DIR = PROJECT_ROOT / "01_trajectory_reasoning"
CONV_CHECKPOINT = ANNOTATOR_DIR / "checkpoints" / "conv_bbox_refiner_sdd.json"

# Exact same 4 training videos and 3 unseen test videos used in modules 06, 07, 08
TRAIN_KEYS: tuple[str, ...] = (
    "bookstore/video0",
    "coupa/video2",
    "deathCircle/video0",
    "gates/video8",
)

# 480 raw frames (16 s @ 30 FPS) per unseen video, processed at stride=3 (10 FPS -> 160 frames/vid).
# Since 12 % 3 == 0, every 2.5 Hz TrajNet timestep (dt = 12 frames = 0.4 s) is hit EXACTLY.
TEST_CLIPS: tuple[tuple[str, int, int], ...] = (
    ("little/video0", 0, 480),
    ("nexus/video5", 500, 980),
    ("quad/video2", 0, 480),
)
FRAME_STEP = 3

# Exact SDD 6 object classes (order matches 02_video_annotator/src/sdd_format.py)
CLASS_NAMES: tuple[str, ...] = ("Pedestrian", "Biker", "Skater", "Cart", "Car", "Bus")
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASS_NAMES)}

# COCO class ID -> SDD class index mapping for zero-shot YOLO evaluation
COCO_TO_SDD: dict[int, int] = {
    0: 0,  # person -> Pedestrian
    1: 1,  # bicycle -> Biker
    3: 1,  # motorcycle -> Biker
    2: 4,  # car -> Car
    7: 4,  # truck -> Car
    5: 5,  # bus -> Bus
}


@dataclass
class DetBox:
    """Single detection emitted by any front-end detector."""

    box: tuple[float, float, float, float]  # (x1, y1, x2, y2) in native pixel coords
    score: float
    class_probs: np.ndarray  # length 6, sums to 1 over CLASS_NAMES
    source: str = "det"

    @property
    def label(self) -> str:
        return CLASS_NAMES[int(np.argmax(self.class_probs))]


def iou_xyxy_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[None, :, 0], b[None, :, 1], b[None, :, 2], b[None, :, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 1e-9, inter / np.maximum(union, 1e-9), 0.0)


def nms_detections(dets: Sequence[DetBox], iou_thresh: float = 0.45) -> list[DetBox]:
    """Class-agnostic greedy NMS sorted by descending score."""
    if len(dets) <= 1:
        return list(dets)
    order = sorted(range(len(dets)), key=lambda i: dets[i].score, reverse=True)
    boxes = np.asarray([dets[i].box for i in order], dtype=np.float64)
    keep: list[DetBox] = []
    suppressed = np.zeros(len(order), dtype=bool)
    for k in range(len(order)):
        if suppressed[k]:
            continue
        keep.append(dets[order[k]])
        if k + 1 >= len(order):
            break
        ious = iou_xyxy_matrix(boxes[k : k + 1], boxes[k + 1 :])[0]
        suppressed[k + 1 :] |= ious >= iou_thresh
    return keep


def write_sdd_annotations(path: Path, rows: Sequence[tuple[int, float, float, float, float, int, int, int, int, str]]) -> None:
    """Write standard 10-column SDD ``annotations.txt``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_sorted = sorted(rows, key=lambda r: (r[5], r[0]))
    with open(path, "w", encoding="utf-8") as f:
        for tid, x1, y1, x2, y2, fr, lost, occ, gen, lbl in rows_sorted:
            f.write(
                f"{int(tid)} {int(round(x1))} {int(round(y1))} {int(round(x2))} {int(round(y2))} "
                f"{int(fr)} {int(lost)} {int(occ)} {int(gen)} \"{lbl}\"\n"
            )


def _kalman_init(cx: float, cy: float, w: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    # Constant-velocity state: [cx, cy, w, h, vx, vy]
    x = np.array([cx, cy, w, h, 0.0, 0.0], dtype=np.float64)
    P = np.diag([16.0, 16.0, 25.0, 25.0, 36.0, 36.0])
    return x, P


@dataclass
class _Track:
    track_id: int
    x: np.ndarray
    P: np.ndarray
    last_frame: int
    hits: int = 1
    age: int = 1
    missed: int = 0
    probs_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(CLASS_NAMES), dtype=np.float64))
    score_sum: float = 0.0
    history: list[tuple[int, tuple[float, float, float, float], int]] = field(default_factory=list)  # (frame, box, gen)

    def current_box(self, img_w: int, img_h: int) -> tuple[float, float, float, float]:
        cx, cy, w, h = self.x[0], self.x[1], max(4.0, self.x[2]), max(4.0, self.x[3])
        x1 = float(np.clip(cx - 0.5 * w, 0.0, max(0.0, img_w - 2.0)))
        y1 = float(np.clip(cy - 0.5 * h, 0.0, max(0.0, img_h - 2.0)))
        x2 = float(np.clip(cx + 0.5 * w, x1 + 2.0, float(img_w)))
        y2 = float(np.clip(cy + 0.5 * h, y1 + 2.0, float(img_h)))
        return (x1, y1, x2, y2)

    @property
    def label(self) -> str:
        s = float(self.probs_sum.sum())
        if s <= 1e-12:
            return "Pedestrian"
        return CLASS_NAMES[int(np.argmax(self.probs_sum))]


class ByteKalmanTracker:
    """Clean, shared ByteTrack-style 2-stage Kalman + Hungarian IoU/distance tracker.

    Using the EXACT SAME tracker for both Option 1 and Option 2 ensures an unbiased
    apples-to-apples comparison of perception/refinement quality.
    """

    def __init__(
        self,
        *,
        img_w: int,
        img_h: int,
        high_thresh: float = 0.35,
        low_thresh: float = 0.15,
        match_iou_high: float = 0.15,
        match_iou_low: float = 0.15,
        max_dist_px: float = 75.0,
        max_missed: int = 8,
        min_hits: int = 2,
    ) -> None:
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.match_iou_high = float(match_iou_high)
        self.match_iou_low = float(match_iou_low)
        self.max_dist_px = float(max_dist_px)
        self.max_missed = int(max_missed)
        self.min_hits = int(min_hits)
        self.next_id = 0
        self.active: list[_Track] = []
        self.finished: list[_Track] = []

    def _predict(self, tr: _Track) -> None:
        F = np.array([
            [1, 0, 0, 0, 1, 0],
            [0, 1, 0, 0, 0, 1],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0.90, 0],  # mild velocity damping avoids runaway drift
            [0, 0, 0, 0, 0, 0.90],
        ], dtype=np.float64)
        Q = np.diag([4.0, 4.0, 2.0, 2.0, 9.0, 9.0])
        tr.x = F @ tr.x
        tr.x[2] = max(4.0, tr.x[2])
        tr.x[3] = max(4.0, tr.x[3])
        tr.P = F @ tr.P @ F.T + Q

    def _correct(self, tr: _Track, box: tuple[float, float, float, float]) -> None:
        cx = 0.5 * (box[0] + box[2])
        cy = 0.5 * (box[1] + box[3])
        w = max(4.0, box[2] - box[0])
        h = max(4.0, box[3] - box[1])
        z = np.array([cx, cy, w, h], dtype=np.float64)
        H = np.zeros((4, 6), dtype=np.float64)
        H[:4, :4] = np.eye(4)
        R = np.diag([6.0, 6.0, 12.0, 12.0])
        S = H @ tr.P @ H.T + R
        K = tr.P @ H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ (z - H @ tr.x)
        tr.x[2] = max(4.0, tr.x[2])
        tr.x[3] = max(4.0, tr.x[3])
        tr.P = (np.eye(6) - K @ H) @ tr.P

    def _match(
        self,
        tracks: Sequence[_Track],
        dets: Sequence[DetBox],
        min_iou: float,
        allow_dist_fallback: bool,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        tb = np.asarray([t.current_box(self.img_w, self.img_h) for t in tracks], dtype=np.float64)
        db = np.asarray([d.box for d in dets], dtype=np.float64)
        ious = iou_xyxy_matrix(tb, db)
        tc = 0.5 * (tb[:, :2] + tb[:, 2:])
        dc = 0.5 * (db[:, :2] + db[:, 2:])
        dists = np.linalg.norm(tc[:, None, :] - dc[None, :, :], axis=2)

        # Cost combines (1 - IoU) and normalized center distance
        cost = 1.0 - ious + 0.35 * np.minimum(dists / max(self.max_dist_px, 1.0), 2.0)
        INF = 1e6
        valid = ious >= min_iou
        if allow_dist_fallback:
            valid |= dists <= (self.max_dist_px * 0.65)
        cost_m = np.where(valid, cost, INF)
        ri, ci = linear_sum_assignment(cost_m)
        matches, used_t, used_d = [], set(), set()
        for r, c in zip(ri.tolist(), ci.tolist()):
            if cost_m[r, c] < INF * 0.5:
                matches.append((r, c))
                used_t.add(r)
                used_d.add(c)
        unmatched_t = [i for i in range(len(tracks)) if i not in used_t]
        unmatched_d = [j for j in range(len(dets)) if j not in used_d]
        return matches, unmatched_t, unmatched_d

    def update(self, frame_idx: int, dets: Sequence[DetBox]) -> None:
        # 1) Kalman predict on all active tracks
        for tr in self.active:
            self._predict(tr)
            tr.age += 1

        det_high = [d for d in dets if d.score >= self.high_thresh]
        det_low = [d for d in dets if self.low_thresh <= d.score < self.high_thresh]

        # 2) Stage 1: match active tracks with high-confidence detections
        m1, un_t1, un_dh = self._match(self.active, det_high, self.match_iou_high, allow_dist_fallback=True)
        matched_tracks: set[int] = set()
        for ti, di in m1:
            tr = self.active[ti]
            d = det_high[di]
            self._correct(tr, d.box)
            tr.hits += 1
            tr.missed = 0
            tr.last_frame = int(frame_idx)
            tr.probs_sum += d.score * d.class_probs
            tr.score_sum += d.score
            tr.history.append((int(frame_idx), tr.current_box(self.img_w, self.img_h), 0))
            matched_tracks.add(ti)

        # 3) Stage 2 (ByteTrack): rescue remaining active tracks with low-confidence detections
        rem_tracks = [self.active[i] for i in un_t1]
        m2, un_t2_local, _ = self._match(rem_tracks, det_low, self.match_iou_low, allow_dist_fallback=False)
        for li, di in m2:
            ti = un_t1[li]
            tr = self.active[ti]
            d = det_low[di]
            self._correct(tr, d.box)
            tr.hits += 1
            tr.missed = 0
            tr.last_frame = int(frame_idx)
            tr.probs_sum += 0.5 * d.score * d.class_probs
            tr.score_sum += d.score
            tr.history.append((int(frame_idx), tr.current_box(self.img_w, self.img_h), 0))
            matched_tracks.add(ti)

        # 4) Handle unmatched active tracks (short coast / occlusion bridging)
        still_active: list[_Track] = []
        for ti, tr in enumerate(self.active):
            if ti in matched_tracks:
                still_active.append(tr)
            else:
                tr.missed += 1
                if tr.missed <= self.max_missed and tr.hits >= self.min_hits:
                    tr.history.append((int(frame_idx), tr.current_box(self.img_w, self.img_h), 1))
                    still_active.append(tr)
                elif tr.missed <= 1:
                    still_active.append(tr)
                else:
                    self.finished.append(tr)
        self.active = still_active

        # 5) Spawn new tracks from unmatched high-confidence detections
        for di in un_dh:
            d = det_high[di]
            cx = 0.5 * (d.box[0] + d.box[2])
            cy = 0.5 * (d.box[1] + d.box[3])
            w = max(4.0, d.box[2] - d.box[0])
            h = max(4.0, d.box[3] - d.box[1])
            x, P = _kalman_init(cx, cy, w, h)
            tr = _Track(
                track_id=self.next_id,
                x=x,
                P=P,
                last_frame=int(frame_idx),
                probs_sum=d.score * d.class_probs.copy(),
                score_sum=d.score,
                history=[(int(frame_idx), d.box, 0)],
            )
            self.next_id += 1
            self.active.append(tr)

    def finalize_rows(self) -> list[tuple[int, float, float, float, float, int, int, int, int, str]]:
        """Export confirmed tracks in exact SDD 10-column format, trimming trailing coasted frames."""
        all_tracks = self.finished + self.active
        out: list[tuple[int, float, float, float, float, int, int, int, int, str]] = []
        for tr in all_tracks:
            if tr.hits < self.min_hits:
                continue
            hist = list(tr.history)
            # Strip trailing generated (coasted) frames that were never re-observed
            while hist and hist[-1][2] == 1:
                hist.pop()
            if len(hist) < self.min_hits:
                continue
            lbl = tr.label
            for fr, (x1, y1, x2, y2), gen in hist:
                occ = 1 if gen == 1 else 0
                out.append((tr.track_id, x1, y1, x2, y2, fr, 0, occ, gen, lbl))
        return out
