"""Syn²Pre-Guided Multi-Object Tracker producing SDD 10-column ``annotations.txt``.

Uses the live Syn²Pre kernel for:
- Next-step kinematic trajectory prediction & occlusion bridging (``kinematic_tracker``)
- Candidate association selection (``Core.choose``)
- Targeted visual re-verification of stationary objects (``visual_detector``)
- Visual + kinematic posterior fusion for stable track-level SDD class labeling
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .sdd_format import CLASS_NAMES, AnnotationRow, bbox_iou
from .syn2pre_models import Syn2PreSDDModel


@dataclass(slots=True)
class Detection:
    """Single verified Syn²Pre object detection on one frame."""

    box: tuple[float, float, float, float]
    p_object: float
    class_probs: np.ndarray
    label: str
    source: str  # "motion", "single_frame", or "sharp_diff"
    chroma_contrast: float = 0.5
    flow_coherence: float = 0.65


@dataclass
class _TrackState:
    track_id: int
    box: tuple[float, float, float, float]
    last_frame: int
    hits: int = 1
    missed: int = 0
    is_closed: bool = False
    max_p_object: float = 0.0
    p_object_sum: float = 0.0
    chroma_sum: float = 0.0
    motion_hits: int = 0
    static_hits: int = 0
    visual_probs_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(CLASS_NAMES), dtype=np.float64))
    kinematic_probs_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(CLASS_NAMES), dtype=np.float64))
    kinematic_updates: int = 0
    # Matched (observed) history: list of (frame, cx, cy, w, h)
    obs_history: list[tuple[int, float, float, float, float]] = field(default_factory=list)
    # All emitted keyframe records: list of (frame, box, lost, occluded, generated)
    records: list[tuple[int, tuple[float, float, float, float], int, int, int]] = field(default_factory=list)
    trailing_occluded_count: int = 0
    predicted_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    last_p_moving: float = 0.5

    @property
    def is_currently_stationary(self) -> bool:
        if len(self.obs_history) < 2:
            return self.static_hits > self.motion_hits
        recent = self.obs_history[-min(len(self.obs_history), 6) :]
        pts = np.array([[h[1], h[2]] for h in recent], dtype=np.float64)
        disp = float(np.linalg.norm(pts[-1] - pts[0]))
        span_frames = max(1, recent[-1][0] - recent[0][0])
        speed_px_per_frame = disp / span_frames
        return speed_px_per_frame < 0.35 and disp < 8.0

    def mean_wh(self) -> tuple[float, float]:
        if not self.obs_history:
            return (max(1.0, self.box[2] - self.box[0]), max(1.0, self.box[3] - self.box[1]))
        recent = self.obs_history[-min(len(self.obs_history), 8) :]
        return (
            float(np.mean([h[3] for h in recent])),
            float(np.mean([h[4] for h in recent])),
        )

    def current_label(self) -> str:
        vis = self.visual_probs_sum
        vis_n = vis / max(float(vis.sum()), 1e-12)
        if self.kinematic_updates > 0 and float(self.kinematic_probs_sum.sum()) > 1e-12:
            kin_n = self.kinematic_probs_sum / float(self.kinematic_probs_sum.sum())
            w_kin = 0.22 if self.is_currently_stationary else 0.38
            fused = (1.0 - w_kin) * vis_n + w_kin * kin_n
        else:
            fused = vis_n
        return CLASS_NAMES[int(np.argmax(fused))]


def _box_center_wh(box: Sequence[float]) -> tuple[float, float, float, float]:
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    return cx, cy, w, h


def _center_wh_to_box(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    x1 = float(np.clip(cx - 0.5 * w, 0.0, max(0.0, img_w - 2.0)))
    y1 = float(np.clip(cy - 0.5 * h, 0.0, max(0.0, img_h - 2.0)))
    x2 = float(np.clip(cx + 0.5 * w, x1 + 2.0, float(img_w)))
    y2 = float(np.clip(cy + 0.5 * h, y1 + 2.0, float(img_h)))
    return (x1, y1, x2, y2)


class Syn2PreTracker:
    """Online multi-object tracker using Syn²Pre kinematic forecasting and visual re-verification."""

    def __init__(
        self,
        model: Syn2PreSDDModel,
        *,
        img_w: int,
        img_h: int,
        fps: float = 30.0,
        frame_stride: int = 1,
        max_occlusion_steps: int = 8,
        min_hits: int = 2,
        match_min_iou: float = 0.12,
        match_max_dist_px: float = 65.0,
        static_reverify_thresh: float = 0.46,
        border_exit_margin: float = 6.0,
    ) -> None:
        self.model = model
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.fps = float(max(fps, 1.0))
        self.frame_stride = max(1, int(frame_stride))
        self.step_dt = self.frame_stride / self.fps
        self.max_occlusion_steps = max(1, int(max_occlusion_steps))
        self.min_hits = max(1, int(min_hits))
        self.match_min_iou = float(match_min_iou)
        self.match_max_dist_px = float(match_max_dist_px)
        self.static_reverify_thresh = float(static_reverify_thresh)
        self.border_exit_margin = float(border_exit_margin)

        self._next_id = 0
        self._active: list[_TrackState] = []
        self._closed: list[_TrackState] = []

    def get_active_static_boxes(self) -> list[tuple[float, float, float, float]]:
        """Return boxes of currently active stationary tracks for cheap targeted re-verification."""
        return [t.box for t in self._active if t.is_currently_stationary and t.missed == 0]

    def get_active_moving_boxes(self) -> list[tuple[float, float, float, float]]:
        """Return predicted/current boxes of active moving tracks (including temporarily occluded ones)."""
        return [
            t.predicted_box if t.missed > 0 else t.box
            for t in self._active
            if not t.is_currently_stationary
        ]

    def _predict_track(self, trk: _TrackState, frame_idx: int) -> tuple[float, float, float, float]:
        w_m, h_m = trk.mean_wh()
        if trk.is_currently_stationary or len(trk.obs_history) < 2:
            trk.predicted_box = trk.box
            return trk.box

        pts = np.array([[h[1], h[2]] for h in trk.obs_history[-6:]], dtype=np.float64)
        dt_obs = max(
            1.0 / self.fps,
            (trk.obs_history[-1][0] - trk.obs_history[-2][0]) / self.fps,
        )
        future_xy, kin_cls, p_mov = self.model.predict_kinematics(pts, (w_m, h_m), dt=dt_obs)
        trk.kinematic_probs_sum += kin_cls
        trk.kinematic_updates += 1
        trk.last_p_moving = p_mov

        # How many steps ahead from the last matched observation?
        steps_ahead = max(1, int(round((frame_idx - trk.obs_history[-1][0]) / max(1, self.frame_stride))))
        if steps_ahead <= len(future_xy):
            pred_cx, pred_cy = float(future_xy[steps_ahead - 1, 0]), float(future_xy[steps_ahead - 1, 1])
        else:
            # Linear extrapolation from final predicted velocity beyond horizon
            v_end = future_xy[-1] - (future_xy[-2] if len(future_xy) >= 2 else pts[-1])
            extra = steps_ahead - len(future_xy)
            pred_cx = float(future_xy[-1, 0] + extra * v_end[0])
            pred_cy = float(future_xy[-1, 1] + extra * v_end[1])

        trk.predicted_box = _center_wh_to_box(pred_cx, pred_cy, w_m, h_m, self.img_w, self.img_h)
        return trk.predicted_box

    def _associate(
        self,
        tracks: list[_TrackState],
        detections: Sequence[Detection],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Associate active tracks to current detections using ``Core.choose``."""
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        # Build pairwise association loss matrix (lower is better; inf = incompatible)
        n_t, n_d = len(tracks), len(detections)
        costs = np.full((n_t, n_d), np.inf, dtype=np.float64)
        for ti, trk in enumerate(tracks):
            tcx, tcy, tw, th = _box_center_wh(trk.predicted_box)
            tdiag = max(12.0, float(np.hypot(tw, th)))
            # Stationary tracks should only associate with nearby overlapping boxes (no jumping to clutter!)
            if trk.is_currently_stationary:
                max_d = max(14.0, 0.55 * tdiag)
            else:
                max_d = max(self.match_max_dist_px, 2.2 * tdiag) * (1.0 + 0.35 * trk.missed)
            for di, det in enumerate(detections):
                # Do not let a moving occluded track get hijacked by a static background candidate
                if (not trk.is_currently_stationary) and trk.missed > 0 and det.source == "single_frame":
                    continue
                iou = bbox_iou(trk.predicted_box, det.box)
                dcx, dcy, dw, dh = _box_center_wh(det.box)
                dist = float(np.hypot(dcx - tcx, dcy - tcy))
                size_ratio = max(dw / max(tw, 1.0), tw / max(dw, 1.0), dh / max(th, 1.0), th / max(dh, 1.0))
                if (iou >= self.match_min_iou or dist <= max_d) and size_ratio <= 2.4:
                    # Combined geometric + size-consistency loss
                    norm_dist = dist / max(max_d, 1.0)
                    costs[ti, di] = 0.55 * (1.0 - iou) + 0.35 * norm_dist + 0.10 * min(size_ratio - 1.0, 1.5)

        # Iterative best-match assignment using Syn²Pre Core.choose
        matched: list[tuple[int, int]] = []
        used_t: set[int] = set()
        used_d: set[int] = set()

        while True:
            valid_pairs: list[tuple[int, int]] = []
            pair_losses: list[float] = []
            for ti in range(n_t):
                if ti in used_t:
                    continue
                for di in range(n_d):
                    if di in used_d:
                        continue
                    c = costs[ti, di]
                    if np.isfinite(c):
                        valid_pairs.append((ti, di))
                        pair_losses.append(float(c))
            if not valid_pairs:
                break
            win_idx = int(self.model.os.core.choose(list(range(len(valid_pairs))), pair_losses))
            ti, di = valid_pairs[win_idx]
            matched.append((ti, di))
            used_t.add(ti)
            used_d.add(di)

        unmatched_t = [i for i in range(n_t) if i not in used_t]
        unmatched_d = [j for j in range(n_d) if j not in used_d]
        return matched, unmatched_t, unmatched_d

    def _is_exiting_frame(self, box: Sequence[float]) -> bool:
        cx, cy, _, _ = _box_center_wh(box)
        m = self.border_exit_margin
        return cx <= m or cx >= self.img_w - m or cy <= m or cy >= self.img_h - m

    def update(
        self,
        frame_idx: int,
        detections: Sequence[Detection],
        frame_rgb: np.ndarray | None = None,
    ) -> None:
        """Advance all tracks to ``frame_idx`` given verified Syn²Pre detections."""
        for trk in self._active:
            self._predict_track(trk, frame_idx)

        matched, unmatched_t, unmatched_d = self._associate(self._active, detections)

        # 1. Update matched tracks
        for ti, di in matched:
            trk = self._active[ti]
            det = detections[di]
            # Smooth box coordinates slightly to reduce jitter (stronger smoothing for stationary)
            alpha = 0.40 if trk.is_currently_stationary else 0.78
            sm_box = tuple(
                alpha * float(det.box[k]) + (1.0 - alpha) * float(trk.box[k])
                for k in range(4)
            )
            trk.box = (sm_box[0], sm_box[1], sm_box[2], sm_box[3])
            trk.last_frame = frame_idx
            trk.hits += 1
            trk.missed = 0
            trk.trailing_occluded_count = 0
            trk.max_p_object = max(trk.max_p_object, det.p_object)
            trk.p_object_sum += det.p_object
            trk.chroma_sum += det.chroma_contrast
            if det.source in ("motion", "sharp_diff"):
                trk.motion_hits += 1
            else:
                trk.static_hits += 1
            trk.visual_probs_sum += det.class_probs * max(det.p_object, 0.25)
            cx, cy, w, h = _box_center_wh(trk.box)
            trk.obs_history.append((frame_idx, cx, cy, w, h))
            trk.records.append((frame_idx, trk.box, 0, 0, 0))

        # 2. Handle unmatched tracks (stationary re-verify, occlusion bridging, or exit)
        still_active: list[_TrackState] = []
        matched_set = {ti for ti, _ in matched}
        for ti, trk in enumerate(self._active):
            if ti in matched_set:
                still_active.append(trk)
                continue

            if self._is_exiting_frame(trk.predicted_box):
                # Clean exit from scene -> mark final lost=1 row and close
                trk.records.append((frame_idx, trk.predicted_box, 1, 0, 1))
                trk.is_closed = True
                self._closed.append(trk)
                continue

            # Targeted Syn²Pre visual re-verification for stationary tracks
            reverified = False
            if frame_rgb is not None and trk.is_currently_stationary and trk.missed <= 1:
                vpred = self.model.score_box(
                    frame_rgb,
                    trk.box,
                    motion_features=None,
                    refine_box=False,
                )
                if vpred.p_object >= self.static_reverify_thresh:
                    trk.last_frame = frame_idx
                    trk.missed = 0
                    trk.trailing_occluded_count = 0
                    trk.hits += 1
                    trk.static_hits += 1
                    trk.visual_probs_sum += vpred.class_probs * vpred.p_object
                    cx, cy, w, h = _box_center_wh(trk.box)
                    trk.obs_history.append((frame_idx, cx, cy, w, h))
                    trk.records.append((frame_idx, trk.box, 0, 0, 1))
                    reverified = True

            if reverified:
                still_active.append(trk)
                continue

            # Occlusion bridging via Syn²Pre kinematic prediction
            trk.missed += 1
            if trk.missed <= self.max_occlusion_steps:
                trk.box = trk.predicted_box
                trk.last_frame = frame_idx
                trk.trailing_occluded_count += 1
                trk.records.append((frame_idx, trk.box, 0, 1, 1))
                still_active.append(trk)
            else:
                # Track never reappeared: trim unrecovered occluded tail & retire
                if trk.trailing_occluded_count > 0:
                    trk.records = trk.records[: -trk.trailing_occluded_count]
                trk.is_closed = True
                self._closed.append(trk)

        self._active = still_active

        # 3. Spawn new tracks for unmatched detections
        for di in unmatched_d:
            det = detections[di]
            # Avoid duplicating an already-active occluded/visible track at the same spot
            if any(bbox_iou(det.box, trk.box) >= 0.45 for trk in self._active):
                continue
            cx, cy, w, h = _box_center_wh(det.box)
            trk = _TrackState(
                track_id=self._next_id,
                box=det.box,
                last_frame=frame_idx,
                hits=1,
                missed=0,
                max_p_object=det.p_object,
                p_object_sum=det.p_object,
                chroma_sum=det.chroma_contrast,
                motion_hits=1 if det.source in ("motion", "sharp_diff") else 0,
                static_hits=0 if det.source in ("motion", "sharp_diff") else 1,
                predicted_box=det.box,
            )
            trk.visual_probs_sum += det.class_probs * max(det.p_object, 0.25)
            trk.obs_history.append((frame_idx, cx, cy, w, h))
            trk.records.append((frame_idx, det.box, 0, 0, 0))
            self._next_id += 1
            self._active.append(trk)

    def finalize(
        self,
        *,
        interpolate_skipped_frames: bool = True,
        drop_motion_only_flicker: bool = False,
        strict_confirm: bool = False,
        max_occ_frac: float = 1.0,
        dedup_shadow_clones: bool = False,
    ) -> list[AnnotationRow]:
        """Close all tracks, filter ghosts/shadows, interpolate skipped frames, and emit SDD rows."""
        all_tracks = list(self._closed) + list(self._active)
        surviving: list[tuple[_TrackState, list[tuple[int, tuple[float, float, float, float], int, int, int]]]] = []

        for trk in all_tracks:
            # Trim unrecovered trailing occluded predictions on active tracks at video end
            recs = list(trk.records)
            if trk.trailing_occluded_count > 0 and len(recs) > trk.trailing_occluded_count:
                recs = recs[: -trk.trailing_occluded_count]

            # Filter short noise tracks
            required_hits = self.min_hits if trk.motion_hits > 0 else max(self.min_hits, 3)
            if strict_confirm:
                if trk.hits < required_hits:
                    continue
            else:
                if trk.hits < required_hits and trk.max_p_object < 0.88:
                    continue
            if not recs:
                continue

            # Anti-ghost occlusion fraction check: discard tracks that mostly coasted over empty space
            if max_occ_frac < 1.0:
                n_occ = sum(1 for r in recs if r[3] == 1)
                if (n_occ / max(len(recs), 1)) > max_occ_frac:
                    continue

            # In motion/hybrid/sharp_diff mode, reject purely motion-triggered flickering blobs
            if drop_motion_only_flicker and trk.motion_hits > 0 and trk.static_hits == 0 and len(trk.obs_history) >= 3:
                pts = np.array([[h[1], h[2]] for h in trk.obs_history], dtype=np.float64)
                net_disp = float(np.linalg.norm(pts[-1] - pts[0]))
                max_rad = float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).max())
                if net_disp < 16.0 and max_rad < 12.0:
                    continue

            surviving.append((trk, recs))

        # Optional Shadow-Clone Deduplication: if two moving tracks travel in lockstep
        # at a close fixed offset (< 75 px), suppress the darker/lower-chroma shadow clone!
        if dedup_shadow_clones and len(surviving) >= 2:
            drop_indices: set[int] = set()
            # Precompute frame -> (cx, cy) maps and mean quality scores
            fmaps = []
            scores = []
            chromas = []
            for trk, recs in surviving:
                fm = {r[0]: (0.5 * (r[1][0] + r[1][2]), 0.5 * (r[1][1] + r[1][3])) for r in recs if r[2] == 0}
                fmaps.append(fm)
                m_p = trk.p_object_sum / max(trk.hits, 1)
                m_c = trk.chroma_sum / max(trk.hits, 1)
                chromas.append(m_c)
                scores.append(0.60 * m_c + 0.40 * m_p)

            n_s = len(surviving)
            for i in range(n_s):
                if i in drop_indices:
                    continue
                for j in range(i + 1, n_s):
                    if j in drop_indices:
                        continue
                    common = sorted(set(fmaps[i].keys()) & set(fmaps[j].keys()))
                    if len(common) < 4:
                        continue
                    pa = np.array([fmaps[i][f] for f in common], dtype=np.float64)
                    pb = np.array([fmaps[j][f] for f in common], dtype=np.float64)
                    dists = np.linalg.norm(pa - pb, axis=1)
                    mean_dist = float(dists.mean())
                    dist_std = float(dists.std())
                    if mean_dist > 75.0 or dist_std > 22.0:
                        continue
                    dt_arr = np.maximum(np.diff(np.array(common, dtype=np.float64)), 1.0)
                    va = np.diff(pa, axis=0) / dt_arr[:, None]
                    vb = np.diff(pb, axis=0) / dt_arr[:, None]
                    spd_a = float(np.mean(np.linalg.norm(va, axis=1)))
                    spd_b = float(np.mean(np.linalg.norm(vb, axis=1)))
                    v_diff = float(np.mean(np.linalg.norm(va - vb, axis=1)))
                    if spd_a > 0.45 and spd_b > 0.45 and v_diff < 1.1:
                        # Lockstep pair: suppress the weaker lower-chroma clone if distinct
                        if scores[i] >= scores[j] and chromas[j] <= 0.92 * chromas[i]:
                            drop_indices.add(j)
                        elif scores[j] > scores[i] and chromas[i] <= 0.92 * chromas[j]:
                            drop_indices.add(i)
            surviving = [pair for idx, pair in enumerate(surviving) if idx not in drop_indices]

        rows: list[AnnotationRow] = []
        out_id = 0

        for trk, recs in surviving:
            label = trk.current_label()
            expanded: list[AnnotationRow] = []
            for idx, (f_cur, b_cur, lost_cur, occ_cur, gen_cur) in enumerate(recs):
                expanded.append(
                    AnnotationRow(
                        track_id=out_id,
                        xmin=int(round(np.clip(b_cur[0], 0, self.img_w - 1))),
                        ymin=int(round(np.clip(b_cur[1], 0, self.img_h - 1))),
                        xmax=int(round(np.clip(b_cur[2], 1, self.img_w))),
                        ymax=int(round(np.clip(b_cur[3], 1, self.img_h))),
                        frame=int(f_cur),
                        lost=int(lost_cur),
                        occluded=int(occ_cur),
                        generated=int(gen_cur),
                        label=label,
                    )
                )
                # Interpolate skipped intermediate frames when frame_stride > 1
                if interpolate_skipped_frames and idx + 1 < len(recs):
                    f_nxt, b_nxt, lost_nxt, occ_nxt, _ = recs[idx + 1]
                    gap = f_nxt - f_cur
                    if gap > 1 and lost_cur == 0 and lost_nxt == 0:
                        for f_mid in range(f_cur + 1, f_nxt):
                            t = (f_mid - f_cur) / float(gap)
                            b_mid = [
                                (1.0 - t) * b_cur[k] + t * b_nxt[k]
                                for k in range(4)
                            ]
                            expanded.append(
                                AnnotationRow(
                                    track_id=out_id,
                                    xmin=int(round(np.clip(b_mid[0], 0, self.img_w - 1))),
                                    ymin=int(round(np.clip(b_mid[1], 0, self.img_h - 1))),
                                    xmax=int(round(np.clip(b_mid[2], 1, self.img_w))),
                                    ymax=int(round(np.clip(b_mid[3], 1, self.img_h))),
                                    frame=int(f_mid),
                                    lost=0,
                                    occluded=1 if (occ_cur == 1 and occ_nxt == 1) else 0,
                                    generated=1,
                                    label=label,
                                )
                            )

            rows.extend(expanded)
            out_id += 1

        rows.sort(key=lambda r: (r.track_id, r.frame))
        return rows
