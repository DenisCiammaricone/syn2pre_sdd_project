"""Abrupt / Jerky Movement Scoring and Alpha-Filtering for SDD Annotations.

Defines a physically interpretable, scale- and steady-speed-invariant abruptness
index ``B in [0, 1]`` combining four kinematic irregularity signals:
1. ``accel`` — Normalized velocity change (acceleration / jerk relative to steady
   cruising speed and object scale, so fast smooth vehicles are NOT penalized).
2. ``spike`` — Instantaneous speed bursts / teleportations far above the track's
   own cruising speed.
3. ``turn``  — Macroscopic direction reversals (zig-zagging > scale-gated speed)
   plus path tortuosity on erratic wandering tracks.
4. ``scale`` — Sudden frame-to-frame bounding-box width/height instability caused
   by merged/splitting noise blobs.

Controlling via slider ``alpha in [0.0, 1.0]``:
- ``alpha = 0.00`` -> ``B_max = 1.00`` -> keeps 100% of annotated objects (no filter).
- Higher ``alpha`` -> stricter threshold ``B_max = 1.0 - alpha`` -> removes objects
  whose abruptness ``B > 1.0 - alpha``.
- ``alpha = 1.00`` -> ``B_max = 0.00`` -> keeps only perfectly zero-abruptness tracks.

Supports both ``mode='track'`` (filters entire abrupt tracks) and ``mode='local'``
(filters only abrupt sliding-window segments around each frame).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .sdd_format import AnnotationRow, group_by_track


@dataclass
class TrackAbruptnessStats:
    """Abruptness breakdown for a single SDD track."""

    track_id: int
    abruptness: float        # B in [0, 1] (0 = perfectly smooth/stationary, 1 = extremely abrupt)
    accel_score: float
    spike_score: float
    turn_score: float
    scale_score: float
    n_keyframes: int
    local_abruptness: dict[int, float] = field(default_factory=dict)  # frame -> local B in [0, 1]


def _compute_segment_abruptness(
    frames: np.ndarray,
    xy: np.ndarray,
    wh: np.ndarray,
    *,
    diag_override: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Compute ``(B, accel, spike, turn, scale)`` on an ordered sequence of observations."""
    n = len(frames)
    if n < 2:
        return 0.68, 0.0, 0.0, 0.0, 0.0
    if n == 2:
        # 2-point snippet: check instantaneous jump & box scale change only
        dt = max(float(frames[1] - frames[0]), 1.0)
        speed = float(np.linalg.norm(xy[1] - xy[0])) / dt
        diag = float(np.median(np.hypot(wh[:, 0], wh[:, 1]))) if diag_override is None else diag_override
        a_spike = max(0.0, speed - max(2.5, diag * 0.08)) / max(diag * 0.08, 2.5)
        dw = abs(np.log(max(wh[1, 0], 1.0) / max(wh[0, 0], 1.0)))
        dh = abs(np.log(max(wh[1, 1], 1.0) / max(wh[0, 1], 1.0)))
        a_scale = float(dw + dh) * 1.8
        raw = 0.55 * a_spike + 0.45 * a_scale + 0.35
        return float(1.0 - np.exp(-raw)), 0.0, float(a_spike), 0.0, float(a_scale)

    dt = np.maximum(np.diff(frames), 1.0)
    v = np.diff(xy, axis=0) / dt[:, None]
    s = np.linalg.norm(v, axis=1)
    diag = float(np.median(np.hypot(wh[:, 0], wh[:, 1]))) if diag_override is None else diag_override

    # 1. Relative Acceleration / Jerk (normalizing by steady speed keeps fast smooth cars smooth!)
    s_med = float(np.median(s))
    dv = np.linalg.norm(np.diff(v, axis=0), axis=1)
    a_acc = float(np.percentile(dv, 85)) / max(0.80 * s_med + 1.5, diag * 0.055)

    # 2. Speed spike / teleportation burst above cruising speed
    s_p95 = float(np.percentile(s, 95))
    excess_speed = max(0.0, s_p95 - 1.60 * s_med - 1.5)
    a_spike = excess_speed / max(diag * 0.07, 2.5)

    # 3. Macroscopic erratic direction reversals (scale-gated so ±1-2px hover jitter isn't a U-turn)
    s_gate = max(0.85, diag * 0.018)
    turns: list[float] = []
    for i in range(len(v) - 1):
        if s[i] > s_gate and s[i + 1] > s_gate:
            cos_a = float(np.clip(np.dot(v[i], v[i + 1]) / (s[i] * s[i + 1]), -1.0, 1.0))
            turns.append(float(np.arccos(cos_a)) / np.pi)
    path_len = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    net_disp = float(np.linalg.norm(xy[-1] - xy[0]))
    tort = (1.0 - net_disp / max(path_len, 1e-6)) if path_len > max(22.0, 0.75 * diag) else 0.0
    a_turn = (float(np.mean(turns)) if turns else 0.0) * 1.5 + tort * 0.75

    # 4. Bounding-box scale instability
    dw = np.abs(np.log(np.maximum(wh[1:, 0], 1.0) / np.maximum(wh[:-1, 0], 1.0)))
    dh = np.abs(np.log(np.maximum(wh[1:, 1], 1.0) / np.maximum(wh[:-1, 1], 1.0)))
    a_scale = float(np.percentile(dw + dh, 85)) * 1.8

    raw = 0.30 * a_acc + 0.25 * a_spike + 0.30 * a_turn + 0.15 * a_scale
    b_val = float(1.0 - np.exp(-max(0.0, raw)))
    return b_val, float(a_acc), float(a_spike), float(a_turn), float(a_scale)


def compute_track_abruptness(
    track_rows: Sequence[AnnotationRow],
    *,
    local_window_frames: int = 20,
) -> TrackAbruptnessStats:
    """Compute global and per-frame local abruptness scores for one SDD track."""
    vis = [r for r in track_rows if r.lost == 0]
    if not vis:
        tid = track_rows[0].track_id if track_rows else -1
        return TrackAbruptnessStats(tid, 1.0, 0.0, 0.0, 0.0, 0.0, 0, {})

    tid = vis[0].track_id
    # Prefer observed non-occluded keyframes when available so linear interpolation doesn't mask real jumps
    obs_kf = [r for r in vis if r.generated == 0 and r.occluded == 0]
    pts_rows = obs_kf if len(obs_kf) >= 3 else [r for r in vis if r.occluded == 0] or vis

    frames = np.array([r.frame for r in pts_rows], dtype=np.float64)
    xy = np.array([[r.cx, r.cy] for r in pts_rows], dtype=np.float64)
    wh = np.array([[r.width, r.height] for r in pts_rows], dtype=np.float64)
    diag = float(np.median(np.hypot(wh[:, 0], wh[:, 1])))

    b_glob, a_acc, a_spike, a_turn, a_scale = _compute_segment_abruptness(frames, xy, wh, diag_override=diag)

    # Compute local sliding-window abruptness at each keyframe, then map onto all visible frames
    kf_local: list[tuple[int, float]] = []
    half_w = max(5, int(local_window_frames))
    for i, f_cur in enumerate(frames):
        lo = np.searchsorted(frames, f_cur - half_w, side="left")
        hi = np.searchsorted(frames, f_cur + half_w, side="right")
        # Guarantee at least 3 points if track has >= 3 keyframes
        if hi - lo < 3 and len(frames) >= 3:
            lo = max(0, min(i - 1, len(frames) - 3))
            hi = min(len(frames), lo + 3)
        b_loc, _, _, _, _ = _compute_segment_abruptness(
            frames[lo:hi], xy[lo:hi], wh[lo:hi], diag_override=diag
        )
        kf_local.append((int(f_cur), b_loc))

    kf_f_arr = np.array([p[0] for p in kf_local], dtype=np.float64)
    kf_b_arr = np.array([p[1] for p in kf_local], dtype=np.float64)
    local_map: dict[int, float] = {}
    for r in vis:
        if len(kf_f_arr) == 1:
            local_map[r.frame] = float(kf_b_arr[0])
        else:
            local_map[r.frame] = float(np.interp(float(r.frame), kf_f_arr, kf_b_arr))

    return TrackAbruptnessStats(
        track_id=tid,
        abruptness=b_glob,
        accel_score=a_acc,
        spike_score=a_spike,
        turn_score=a_turn,
        scale_score=a_scale,
        n_keyframes=len(pts_rows),
        local_abruptness=local_map,
    )


def compute_abruptness_scores(
    rows: Sequence[AnnotationRow],
    *,
    local_window_frames: int = 20,
) -> dict[int, TrackAbruptnessStats]:
    """Compute ``TrackAbruptnessStats`` for every track present in ``rows``."""
    tracks = group_by_track(rows, include_lost=False)
    return {
        tid: compute_track_abruptness(trows, local_window_frames=local_window_frames)
        for tid, trows in tracks.items()
    }


def row_abruptness(
    row: AnnotationRow,
    stats: dict[int, TrackAbruptnessStats],
    *,
    mode: str = "track",
) -> float:
    """Return the abruptness score ``B in [0, 1]`` for a single annotation row."""
    st = stats.get(row.track_id)
    if st is None:
        return 0.0
    if mode == "local":
        return float(st.local_abruptness.get(row.frame, st.abruptness))
    return float(st.abruptness)


def filter_annotations_by_alpha(
    rows: Sequence[AnnotationRow],
    stats: dict[int, TrackAbruptnessStats],
    alpha: float,
    *,
    mode: str = "track",
) -> tuple[list[AnnotationRow], list[AnnotationRow]]:
    """Split ``rows`` into ``(kept, removed)`` using slider coefficient ``alpha in [0, 1]``.

    Threshold rule:
    - ``alpha <= 0.0``: keep all objects.
    - ``0 < alpha < 1``: keep objects with ``B <= 1.0 - alpha``; remove ``B > 1.0 - alpha``.
    - ``alpha >= 1.0``: keep only strictly zero-abruptness (``B <= 1e-6``) objects.
    """
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0:
        return list(rows), []
    b_max = max(0.0, 1.0 - a) if a < 1.0 else 1e-6
    kept: list[AnnotationRow] = []
    removed: list[AnnotationRow] = []
    for r in rows:
        if r.lost != 0:
            continue
        b = row_abruptness(r, stats, mode=mode)
        if b <= b_max:
            kept.append(r)
        else:
            removed.append(r)
    return kept, removed
