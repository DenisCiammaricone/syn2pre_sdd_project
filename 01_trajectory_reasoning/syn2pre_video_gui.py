"""Live Web GUI: progetti/esame Syn²Pre Forecaster on sdd_video_annotator vs Human GT.

Adapted copy of ``progetti/esame/syn2pre_video_gui.py`` for Windows + raw ``video.mov`` +
**Dual-Source Comparison**:
  - ``Auto (sdd_video_annotator)`` : 100% End-to-End Pure Syn²Pre (Raw Video ->
    ``sdd_video_annotator`` -> ``annotations.txt`` -> ``esame`` Syn²Pre Forecasting &
    Class/Maneuver Recognition), overlaid with matched TRUE Human GT future paths for
    real End-to-End Live ADE!
  - ``GT (Oracolo SDD)``           : Original ``progetti/esame`` Oracle input using
    human Ground-Truth ``annotations.txt`` for instant 1-click side-by-side comparison.

Usage:
  python progetti/esame_video_annotator/syn2pre_video_gui.py
  python progetti/esame_video_annotator/syn2pre_video_gui.py --port 8765 --witnesses 4000
  python progetti/esame_video_annotator/syn2pre_video_gui.py --self-test
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading
import time
import urllib.parse
import webbrowser
from collections import OrderedDict, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import resource
except ImportError:
    resource = None  # Windows

try:
    import psutil
    _PROC = psutil.Process(os.getpid())
except Exception:
    _PROC = None


def get_process_ram_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) cross-platform (Windows / macOS / Linux)."""
    peak_mb = 0.0
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024.0
    if _PROC is not None:
        rss_mb = _PROC.memory_info().rss / (1024 * 1024)
        peak_mb = max(peak_mb, rss_mb)
    else:
        rss_mb = peak_mb
    return round(float(rss_mb), 1), round(float(peak_mb), 1)


BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
ANNOTATOR_DIR = BASE_DIR.parent / "02_video_annotator"
for _p in (SRC_DIR, ANNOTATOR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sdd_features import (  # noqa: E402
    CLASS_NAMES,
    DT,
    MANEUVER_NAMES,
    N_CLASSES,
    N_MANEUVERS,
    OBS_LEN,
    SEQ_LEN,
    Core,
    FeatureScaler,
    build_synpre_instruction,
    query_to_boundary,
)
from src.video_io import VideoReader  # noqa: E402

SDD_ROOT = Path(os.environ.get("SDD_ROOT", str(BASE_DIR.parents[1] / "SDD")))
AUTO_ANN_ROOT = BASE_DIR / "auto_annotations"
DATA_PATH = BASE_DIR / "results" / "sdd_processed.npz"

TEST_VIDEOS = [
    ("little", "video0"),
    ("nexus", "video5"),
    ("gates", "video2"),
    ("coupa", "video0"),
    ("little", "video1"),
    ("coupa", "video1"),
    ("hyang", "video0"),
    ("hyang", "video1"),
    ("hyang", "video3"),
    ("hyang", "video8"),
    ("little", "video2"),
    ("little", "video3"),
    ("nexus", "video6"),
    ("quad", "video0"),
    ("quad", "video1"),
    ("quad", "video2"),
    ("quad", "video3"),
]

FRAME_STRIDE = 12  # 2.5 Hz (0.4 s)
T0_DEFAULT = 1.0


def find_video_path(scene: str, video: str) -> Path | None:
    for sub in ("videos", "video"):
        for fname in ("video.mov", "video.mp4", "video.avi"):
            cand = SDD_ROOT / sub / scene / video / fname
            if cand.is_file():
                return cand
    return None


def find_auto_ann_path(scene: str, video: str) -> Path | None:
    cand = AUTO_ANN_ROOT / scene / video / "annotations.txt"
    return cand if cand.is_file() else None


def stratified_subsample(cls_ids: np.ndarray, n_target: int, seed: int = 42) -> np.ndarray:
    if n_target >= len(cls_ids):
        return np.arange(len(cls_ids))
    rng = np.random.default_rng(seed)
    chosen = []
    n_tot = len(cls_ids)
    for c in range(N_CLASSES):
        ci = np.flatnonzero(cls_ids == c)
        if len(ci) == 0:
            continue
        k = min(len(ci), max(1, int(round(n_target * len(ci) / n_tot))))
        chosen.append(rng.choice(ci, size=k, replace=False))
    idx = np.concatenate(chosen)
    if len(idx) > n_target:
        idx = rng.choice(idx, size=n_target, replace=False)
    return np.sort(idx)


def _parse_sdd_file(ann_path: Path) -> tuple[dict[int, dict[int, tuple]], dict[int, str], int, int]:
    tracks: dict[int, dict[int, tuple]] = defaultdict(dict)
    track_cls: dict[int, str] = {}
    min_f, max_f = 10**9, 0
    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 10:
                continue
            if int(p[6]) != 0:
                continue
            tid = int(p[0])
            x1, y1, x2, y2 = float(p[1]), float(p[2]), float(p[3]), float(p[4])
            fr = int(p[5])
            occ = int(p[7])
            lbl = " ".join(p[9:]).strip('"')
            tracks[tid][fr] = (x1, y1, x2, y2, occ)
            track_cls[tid] = lbl
            if fr < min_f:
                min_f = fr
            if fr > max_f:
                max_f = fr
    if min_f > max_f:
        min_f = 0
    return tracks, track_cls, min_f, max_f


class _VideoFrameCache:
    """Thread-safe LRU cache serving clean raw JPEG frames from any .mov/.mp4 video."""

    def __init__(self, max_readers: int = 4, max_jpegs: int = 96):
        self._lock = threading.Lock()
        self._readers: OrderedDict[tuple[str, str], VideoReader] = OrderedDict()
        self._jpegs: OrderedDict[tuple[str, str, int, int], bytes] = OrderedDict()
        self._max_readers = max_readers
        self._max_jpegs = max_jpegs

    def get_jpeg(self, scene: str, video: str, frame: int, max_w: int = 1280) -> bytes | None:
        jk = (scene, video, int(frame), int(max_w))
        with self._lock:
            cached = self._jpegs.get(jk)
            if cached is not None:
                self._jpegs.move_to_end(jk)
                return cached
            rk = (scene, video)
            reader = self._readers.get(rk)
            if reader is None:
                vp = find_video_path(scene, video)
                if vp is None:
                    return None
                reader = VideoReader(vp)
                self._readers[rk] = reader
                if len(self._readers) > self._max_readers:
                    _, old = self._readers.popitem(last=False)
                    old.close()
            else:
                self._readers.move_to_end(rk)
            fr = reader.read_frame(int(frame))
            if fr is None:
                return None
            im = Image.fromarray(fr)
            if max_w > 0 and im.width > max_w:
                nh = max(1, int(round(im.height * float(max_w) / float(im.width))))
                im = im.resize((max_w, nh), Image.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=83)
            jpg = buf.getvalue()
            self._jpegs[jk] = jpg
            if len(self._jpegs) > self._max_jpegs:
                self._jpegs.popitem(last=False)
            return jpg

    def close(self) -> None:
        with self._lock:
            for r in self._readers.values():
                r.close()
            self._readers.clear()
            self._jpegs.clear()


class Syn2PreVideoEngine:
    """Loads the train-fitted unified Syn2Pre Instruction and runs live Core.execute()
    inference over SDD test videos using EITHER ``sdd_video_annotator`` OR human GT."""

    def __init__(self, n_witnesses: int = 4000, top_k_fan: int = 8):
        print(f"[Syn2Pre Engine] Loading train memory from {DATA_PATH} ...")
        t0 = time.perf_counter()
        d = np.load(DATA_PATH, allow_pickle=True)
        tr_xy, tr_wh, tr_cls, tr_man = d["train_xy"], d["train_wh"], d["train_cls"], d["train_man"]
        self.scaler = FeatureScaler.fit(tr_xy, tr_wh, align_rot=True, use_bbox=True, bbox_weight=0.35)
        Z_tr_full, _ = self.scaler.transform_dataset_complete(tr_xy, tr_wh)
        sub = stratified_subsample(tr_cls, n_witnesses, seed=42)
        self.Z_tr = Z_tr_full[sub]
        self.I = build_synpre_instruction(
            self.Z_tr, tr_cls[sub], tr_man[sub], name=f"sdd_gui_N{len(sub)}"
        )
        self.top_k_fan = top_k_fan
        self.cache: dict[tuple[str, str, str, bool], dict] = {}
        self.lock = threading.Lock()
        self.total_ticks = 0
        self.frame_cache = _VideoFrameCache()
        print(
            f"[Syn2Pre Engine] Ready in {time.perf_counter() - t0:.2f}s "
            f"(N={len(self.Z_tr):,} witnesses, d-={self.scaler.dim}, d+={N_CLASSES + N_MANEUVERS})."
        )

    def analyze_video(
        self,
        scene: str,
        video: str,
        *,
        source: str = "auto",
        simulate_occ: bool = False,
    ) -> dict:
        auto_path = find_auto_ann_path(scene, video)
        gt_path = SDD_ROOT / "annotations" / scene / video / "annotations.txt"
        eff_source = "auto" if (source == "auto" and auto_path is not None) else "gt"

        key = (scene, video, eff_source, simulate_occ)
        with self.lock:
            if key in self.cache:
                return self.cache[key]

        t0 = time.perf_counter()
        ann_path = auto_path if eff_source == "auto" else gt_path
        if ann_path is None or not ann_path.is_file():
            raise FileNotFoundError(f"Missing annotations: {ann_path}")

        ref_path = SDD_ROOT / "annotations" / scene / video / "reference.jpg"
        if ref_path.is_file():
            with Image.open(ref_path) as im:
                ref_w, ref_h = im.size
        else:
            vp = find_video_path(scene, video)
            assert vp is not None
            with VideoReader(vp) as vr:
                ref_w, ref_h = vr.meta.width, vr.meta.height

        tracks, track_src_cls, min_frame, max_frame = _parse_sdd_file(ann_path)

        # In Auto mode, also load TRUE Human GT purely for optional green GT future overlay & real ADE!
        gt_by_frame: dict[int, list[tuple[int, float, float, float, float, str]]] = defaultdict(list)
        gt_tracks: dict[int, dict[int, tuple]] = {}
        gt_cls_map: dict[int, str] = {}
        if eff_source == "auto" and gt_path.is_file():
            gt_tracks, gt_cls_map, _, _ = _parse_sdd_file(gt_path)
            for gtid, gfmap in gt_tracks.items():
                glbl = gt_cls_map[gtid]
                for gfr, (gx1, gy1, gx2, gy2, _) in gfmap.items():
                    gt_by_frame[gfr].append((gtid, 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2), max(gx2 - gx1, 1.0), max(gy2 - gy1, 1.0), glbl))

        core = Core()
        keyframes: dict[str, list[dict]] = {}
        # Align keyframes to stride 12 covering the active annotated range
        start_kf = (min_frame // FRAME_STRIDE) * FRAME_STRIDE
        keyframe_list = list(range(start_kf, max_frame + 1, FRAME_STRIDE))

        for fr in keyframe_list:
            agents_out = []
            for tid, fmap in tracks.items():
                if fr not in fmap:
                    continue
                xmin, ymin, xmax, ymax, occ_now = fmap[fr]
                cx = 0.5 * (xmin + xmax)
                cy = 0.5 * (ymin + ymax)
                bw = max(xmax - xmin, 1.0)
                bh = max(ymax - ymin, 1.0)

                past_frames = [fr - (OBS_LEN - 1 - k) * FRAME_STRIDE for k in range(OBS_LEN)]
                xy_win = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                wh_win = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                obs_t = np.zeros(SEQ_LEN, dtype=bool)
                past_pts = []

                for k, pf in enumerate(past_frames):
                    if pf in fmap:
                        x0, y0, x1, y1, oc = fmap[pf]
                        xy_win[k, 0] = 0.5 * (x0 + x1)
                        xy_win[k, 1] = 0.5 * (y0 + y1)
                        wh_win[k, 0] = max(x1 - x0, 1.0)
                        wh_win[k, 1] = max(y1 - y0, 1.0)
                        past_pts.append([round(xy_win[k, 0], 1), round(xy_win[k, 1], 1)])
                        if oc == 0:
                            obs_t[k] = True

                if simulate_occ and obs_t[:OBS_LEN].sum() >= 6:
                    obs_t[2:6] = False

                # True GT future path (direct in GT mode; closest real GT agent at frame fr in Auto mode!)
                gt_future = []
                matched_gt_lbl = track_src_cls[tid]
                if eff_source == "gt":
                    for fk in range(1, SEQ_LEN - OBS_LEN + 1):
                        ff = fr + fk * FRAME_STRIDE
                        if ff in fmap:
                            x0, y0, x1, y1, _ = fmap[ff]
                            gt_future.append([round(0.5 * (x0 + x1), 1), round(0.5 * (y0 + y1), 1)])
                        else:
                            break
                else:
                    # Match closest real GT agent at current frame solely for green GT visualization & ADE
                    best_gtid, best_d = None, max(65.0, 1.8 * float(np.hypot(bw, bh)))
                    for gtid, gcx, gcy, _, _, glbl in gt_by_frame.get(fr, ()):
                        dd = float(np.hypot(gcx - cx, gcy - cy))
                        if dd < best_d:
                            best_d = dd
                            best_gtid = gtid
                            matched_gt_lbl = glbl
                    if best_gtid is not None:
                        gfmap = gt_tracks[best_gtid]
                        for fk in range(1, SEQ_LEN - OBS_LEN + 1):
                            ff = fr + fk * FRAME_STRIDE
                            if ff in gfmap:
                                x0, y0, x1, y1, _ = gfmap[ff]
                                gt_future.append([round(0.5 * (x0 + x1), 1), round(0.5 * (y0 + y1), 1)])
                            else:
                                break
                    else:
                        matched_gt_lbl = "Unmatched"

                if len(past_pts) >= 2:
                    dx_s = past_pts[-1][0] - past_pts[-2][0]
                    dy_s = past_pts[-1][1] - past_pts[-2][1]
                    speed_px_s = round(float(np.hypot(dx_s, dy_s) / DT), 1)
                else:
                    speed_px_s = 0.0

                pred_cls = track_src_cls[tid]
                pred_cls_conf = 0.0
                pred_man = "tracking..."
                pred_man_conf = 0.0
                fut_mean = []
                fut_fan = []
                live_ade = None
                used_synpre = False

                valid_obs = np.flatnonzero(obs_t[:OBS_LEN])
                if len(valid_obs) >= 3:
                    if not obs_t[0]:
                        shift = int(valid_obs[0])
                        n_keep = OBS_LEN - shift
                        xy_q = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                        wh_q = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                        obs_q = np.zeros(SEQ_LEN, dtype=bool)
                        xy_q[:n_keep] = xy_win[shift:OBS_LEN]
                        wh_q[:n_keep] = wh_win[shift:OBS_LEN]
                        obs_q[:n_keep] = obs_t[shift:OBS_LEN]
                        anchor_idx = n_keep - 1
                    else:
                        xy_q, wh_q, obs_q = xy_win, wh_win, obs_t
                        anchor_idx = OBS_LEN - 1

                    z, fm, info = self.scaler.encode_query(xy_q, wh_q, obs_q)
                    if fm.sum() >= 4:
                        T_eff = max(T0_DEFAULT * float(fm.mean()), 1e-4)
                        q = query_to_boundary(z, fm)
                        res = core.execute(
                            self.I, minus=q, plus=None, temperature=T_eff, mode="exact", hard=False
                        )
                        used_synpre = True
                        plus_out = np.asarray(res["plus"], dtype=np.float64)
                        c_probs = plus_out[:N_CLASSES]
                        m_probs = plus_out[N_CLASSES:]
                        ci = int(np.argmax(c_probs))
                        mi = int(np.argmax(m_probs))
                        pred_cls = CLASS_NAMES[ci]
                        pred_cls_conf = round(100.0 * float(c_probs[ci]), 1)
                        pred_man = MANEUVER_NAMES[mi]
                        pred_man_conf = round(100.0 * float(m_probs[mi]), 1)

                        cur_pt = np.array([cx, cy], dtype=np.float64)
                        mean_z = np.asarray(res["minus"], dtype=np.float64)
                        rec_mean = self.scaler.decode_positions_to_pixels(
                            mean_z, info, anchor_shift_t=anchor_idx, true_xy_anchor=cur_pt
                        )
                        fut_slice = rec_mean[anchor_idx + 1 : min(anchor_idx + 13, SEQ_LEN)]
                        fut_mean = [[round(float(px), 1), round(float(py), 1)] for px, py in fut_slice]

                        w = np.asarray(res["weights"], dtype=np.float64)
                        k_fan = min(self.top_k_fan, len(w))
                        top_ids = np.argpartition(-w, k_fan - 1)[:k_fan]
                        top_ids = top_ids[np.argsort(-w[top_ids])]
                        for wi in top_ids:
                            rc = self.scaler.decode_positions_to_pixels(
                                self.Z_tr[wi], info, anchor_shift_t=anchor_idx, true_xy_anchor=cur_pt
                            )
                            f_s = rc[anchor_idx + 1 : min(anchor_idx + 13, SEQ_LEN)]
                            fut_fan.append([[round(float(px), 1), round(float(py), 1)] for px, py in f_s])

                        n_cmp = min(len(fut_mean), len(gt_future))
                        if n_cmp >= 3:
                            a = np.asarray(fut_mean[:n_cmp], dtype=np.float64)
                            b = np.asarray(gt_future[:n_cmp], dtype=np.float64)
                            live_ade = round(float(np.linalg.norm(a - b, axis=1).mean()), 1)

                agents_out.append(
                    {
                        "id": tid,
                        "box": [round(xmin, 1), round(ymin, 1), round(xmax, 1), round(ymax, 1)],
                        "c": [round(cx, 1), round(cy, 1)],
                        "occ": int(occ_now),
                        "src_cls": track_src_cls[tid],
                        "gt_cls": matched_gt_lbl,
                        "pred_cls": pred_cls,
                        "cls_conf": pred_cls_conf,
                        "pred_man": pred_man,
                        "man_conf": pred_man_conf,
                        "speed": speed_px_s,
                        "syn": used_synpre,
                        "past": past_pts,
                        "fut": fut_mean,
                        "fan": fut_fan,
                        "gt_fut": gt_future,
                        "ade": live_ade,
                    }
                )

            if agents_out:
                keyframes[str(fr)] = agents_out

        elapsed = round(time.perf_counter() - t0, 2)
        self.total_ticks += core.ticks
        payload = {
            "scene": scene,
            "video": video,
            "source": eff_source,
            "has_auto": auto_path is not None,
            "simulate_occ": simulate_occ,
            "ref_w": ref_w,
            "ref_h": ref_h,
            "fps": 30.0,
            "frame_stride": FRAME_STRIDE,
            "min_frame": min_frame,
            "max_frame": max_frame,
            "num_tracks": len(tracks),
            "core_ticks": core.ticks,
            "n_witnesses": len(self.Z_tr),
            "compute_sec": elapsed,
            "keyframes": keyframes,
        }
        with self.lock:
            self.cache[key] = payload
        print(
            f"[Syn2Pre Engine] Analyzed {scene}/{video} (source={eff_source}, sim_occ={simulate_occ}): "
            f"{len(keyframes)} keyframes, {core.ticks:,} Core.execute() ticks in {elapsed}s."
        )
        return payload

    def close(self) -> None:
        self.frame_cache.close()


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<title>Syn²Pre End-to-End Video Forecaster (sdd_video_annotator vs GT Oracle)</title>
<style>
  :root {
    --bg: #0b1120; --panel: #111827; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #3b82f6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    min-height: 54px; background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; padding: 6px 16px;
    gap: 12px; flex-shrink: 0; flex-wrap: wrap;
  }
  .brand { font-weight: 700; font-size: 0.98rem; display: flex; align-items: center; gap: 9px; }
  .badge {
    background: linear-gradient(135deg, #2563eb, #0891b2); color: #fff;
    font-size: 0.72rem; padding: 2px 8px; border-radius: 999px; font-weight: 700;
  }
  .top-controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  select, button {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 10px; font-size: 0.83rem; cursor: pointer;
  }
  button:hover, select:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  button.warn-on { background: #dc2626; border-color: #ef4444; color: #fff; font-weight: 600; }
  #srcSelect.auto-mode { border-color: #38bdf8; color: #bae6fd; font-weight: 600; }
  #srcSelect.gt-mode { border-color: #22c55e; color: #bbf7d0; font-weight: 600; }

  .main { flex: 1; display: flex; min-height: 0; overflow: hidden; }
  .stage-col {
    flex: 1; display: flex; flex-direction: column; padding: 12px; min-width: 0; min-height: 0;
  }
  .video-wrap {
    flex: 1; min-height: 0; position: relative; background: #04070d;
    border-radius: 10px; border: 1px solid var(--border);
    display: flex; align-items: center; justify-content: center; overflow: hidden;
  }
  #stageCanvas {
    max-width: 100%; max-height: 100%; display: block; cursor: crosshair;
  }
  .loader-overlay {
    position: absolute; inset: 0; background: rgba(11,17,32,0.86);
    display: none; flex-direction: column; align-items: center; justify-content: center;
    z-index: 15; gap: 10px; font-size: 0.95rem;
  }
  .loader-overlay.show { display: flex; }
  .spinner {
    width: 34px; height: 34px; border: 3px solid #334155; border-top-color: #3b82f6;
    border-radius: 50%; animation: spin 0.8s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .transport {
    margin-top: 10px; background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 8px 14px; display: flex; align-items: center; gap: 8px;
    flex-shrink: 0;
  }
  .transport input[type="range"] { flex: 1; accent-color: var(--accent); cursor: pointer; }
  .time-lbl { font-family: ui-monospace, Consolas, monospace; font-size: 0.82rem; color: var(--muted); min-width: 145px; text-align: right; }

  .sidebar {
    width: 400px; background: var(--panel); border-left: 1px solid var(--border);
    display: flex; flex-direction: column; min-height: 0; flex-shrink: 0;
  }
  .side-sec { padding: 11px 14px; border-bottom: 1px solid var(--border); }
  .side-title { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 700; margin-bottom: 7px; }
  .stats-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; }
  .stat-box { background: var(--card); border-radius: 7px; padding: 6px 8px; border: 1px solid var(--border); }
  .stat-v { font-size: 1.02rem; font-weight: 700; }
  .stat-k { font-size: 0.69rem; color: var(--muted); }
  .toggles { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; font-size: 0.8rem; }
  .toggles label { display: flex; align-items: center; gap: 6px; cursor: pointer; user-select: none; }

  .legend { display: flex; flex-wrap: wrap; gap: 8px; font-size: 0.74rem; margin-top: 4px; }
  .leg-item { display: flex; align-items: center; gap: 4px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

  .table-wrap { flex: 1; overflow-y: auto; padding: 0 10px 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.76rem; }
  th {
    position: sticky; top: 0; background: var(--panel); color: var(--muted);
    text-align: left; padding: 6px 4px; border-bottom: 1px solid var(--border); font-weight: 600;
  }
  td { padding: 5px 4px; border-bottom: 1px solid #1e293b; }
  tr.agent-row { cursor: pointer; }
  tr.agent-row:hover { background: #1e293b; }
  tr.agent-row.selected { background: #1e3a8a; }
  .pill {
    display: inline-block; padding: 1px 6px; border-radius: 999px;
    font-size: 0.69rem; font-weight: 700; color: #0f172a;
  }
  .occ-tag { background: #dc2626; color: #fff; font-size: 0.65rem; padding: 1px 4px; border-radius: 4px; margin-left: 3px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Syn²Pre End-to-End Forecaster</span>
    <span class="badge">sdd_video_annotator → esame</span>
  </div>
  <div class="top-controls">
    <select id="vidSelect" title="Seleziona video di test SDD"></select>
    <select id="srcSelect" class="auto-mode" title="Sorgente annotazioni in ingresso a esame">
      <option value="auto">Input: Auto (sdd_video_annotator)</option>
      <option value="gt">Input: GT (Oracolo SDD)</option>
    </select>
    <button id="simOccBtn" onclick="toggleSimOcc()">Occ 50%: OFF</button>
    <select id="speedSel" title="Velocità riproduzione">
      <option value="0.25">0.25x</option>
      <option value="0.5">0.5x</option>
      <option value="1" selected>1.0x</option>
      <option value="2">2.0x</option>
    </select>
  </div>
</header>

<div class="main">
  <div class="stage-col">
    <div class="video-wrap">
      <div class="loader-overlay show" id="loader">
        <div class="spinner"></div>
        <div id="loaderTxt">Esecuzione Syn²Pre Core.execute() sul video selezionato...</div>
      </div>
      <canvas id="stageCanvas"></canvas>
    </div>
    <div class="transport">
      <button class="primary" id="playBtn" onclick="togglePlay()">▶ Play</button>
      <button onclick="stepFrame(-12)" title="-0.4s">−0.4s</button>
      <button onclick="stepFrame(-2)" title="-2f">−2f</button>
      <button onclick="stepFrame(2)" title="+2f">+2f</button>
      <button onclick="stepFrame(12)" title="+0.4s">+0.4s</button>
      <input type="range" id="scrub" min="0" max="100" value="0">
      <span class="time-lbl" id="timeLbl">00:00.0 | F 0</span>
    </div>
  </div>

  <aside class="sidebar">
    <div class="side-sec">
      <div class="side-title">Telemetria Live Syn²Pre (<span id="srcBadge">AUTO</span>)</div>
      <div class="stats-grid">
        <div class="stat-box"><div class="stat-v" id="stActive">0</div><div class="stat-k">Oggetti attivi</div></div>
        <div class="stat-box"><div class="stat-v" id="stAde">—</div><div class="stat-k">ADE Live vs GT (px)</div></div>
        <div class="stat-box"><div class="stat-v" id="stTicks">—</div><div class="stat-k">Core ticks</div></div>
        <div class="stat-box"><div class="stat-v" id="stRam">—</div><div class="stat-k" id="stRamSub">RAM Processo</div></div>
      </div>
      <div class="legend" style="margin-top:8px;">
        <span class="leg-item"><span class="dot" style="background:#38bdf8"></span>Pedestrian</span>
        <span class="leg-item"><span class="dot" style="background:#f87171"></span>Biker</span>
        <span class="leg-item"><span class="dot" style="background:#fbbf24"></span>Skater</span>
        <span class="leg-item"><span class="dot" style="background:#34d399"></span>Cart</span>
        <span class="leg-item"><span class="dot" style="background:#94a3b8"></span>Car</span>
        <span class="leg-item"><span class="dot" style="background:#c084fc"></span>Bus</span>
      </div>
    </div>

    <div class="side-sec">
      <div class="side-title">Livelli Grafici</div>
      <div class="toggles">
        <label><input type="checkbox" id="tgBox" checked> Bounding Box</label>
        <label><input type="checkbox" id="tgPast" checked> Storia (3.2 s)</label>
        <label><input type="checkbox" id="tgFut" checked> Stima Futuro (4.8 s)</label>
        <label><input type="checkbox" id="tgFan" checked> Ventaglio Top-8</label>
        <label><input type="checkbox" id="tgGt" checked> Futuro Reale (GT)</label>
        <label><input type="checkbox" id="tgLbl" checked> Etichette Classe/Man.</label>
      </div>
    </div>

    <div class="side-sec" style="padding-bottom:6px; border-bottom:none;">
      <div class="side-title" style="display:flex; justify-content:space-between;">
        <span>Oggetti nel Frame</span>
        <span id="selInfo" style="color:#60a5fa; text-transform:none; cursor:pointer;" onclick="selectedId=null; drawCurrent();">(clicca per filtrare)</span>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>ID</th><th>Classe (Syn²Pre)</th><th>Manovra</th><th>GT</th><th>ADE</th></tr>
        </thead>
        <tbody id="agentTbody"></tbody>
      </table>
    </div>
  </aside>
</div>

<script>
const CLS_COLORS = {
  Pedestrian: "#38bdf8",
  Biker: "#f87171",
  Skater: "#fbbf24",
  Cart: "#34d399",
  Car: "#94a3b8",
  Bus: "#c084fc",
};

const canvas = document.getElementById("stageCanvas");
const ctx = canvas.getContext("2d");
const scrub = document.getElementById("scrub");
const playBtn = document.getElementById("playBtn");
const loader = document.getElementById("loader");
const loaderTxt = document.getElementById("loaderTxt");
const srcSel = document.getElementById("srcSelect");

let meta = null;
let keyframeNums = [];
let curFrame = 0;
let playing = false;
let playTimer = null;
let simOcc = false;
let selectedId = null;
let frameCache = new Map();
let curImg = null;
let curImgFrame = -1;

function loadRawFrame(scene, video, fr) {
  const ck = `${scene}/${video}:${fr}`;
  if (frameCache.has(ck)) return frameCache.get(ck);
  if (frameCache.size > 110) {
    frameCache.delete(frameCache.keys().next().value);
  }
  const p = new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error("frame fail"));
    im.src = `/api/frame.jpg?scene=${encodeURIComponent(scene)}&video=${encodeURIComponent(video)}&frame=${fr}&max_w=1280`;
  });
  frameCache.set(ck, p);
  return p;
}

function prefetch(step = 2, count = 3) {
  if (!meta) return;
  for (let k = 1; k <= count; k++) {
    let nf = curFrame + k * step;
    if (nf > meta.max_frame) nf = meta.min_frame;
    loadRawFrame(meta.scene, meta.video, nf).catch(() => {});
  }
}

async function init() {
  const res = await fetch("/api/videos");
  const vids = await res.json();
  const sel = document.getElementById("vidSelect");
  vids.forEach(v => {
    const opt = document.createElement("option");
    opt.value = `${v.scene}/${v.video}`;
    const tag = v.has_auto ? "[Auto + GT]" : "[Solo GT]";
    opt.textContent = `${v.scene}/${v.video} ${tag} (${v.size_mb} MB)`;
    sel.appendChild(opt);
  });
  sel.onchange = () => loadCurrentVideo(false);
  srcSel.onchange = () => loadCurrentVideo(true);
  ["tgBox","tgPast","tgFut","tgFan","tgGt","tgLbl"].forEach(id => {
    document.getElementById(id).onchange = () => drawCurrent();
  });
  pollRam();
  setInterval(pollRam, 2000);
  if (vids.length) await loadCurrentVideo(false);
}

async function pollRam() {
  try {
    const r = await fetch("/api/stats");
    const s = await r.json();
    document.getElementById("stRam").textContent = `${s.rss_mb} MB`;
    document.getElementById("stRamSub").textContent = `RAM (Syn²Pre: ${s.instr_mb} MB)`;
  } catch (e) {}
}

async function loadCurrentVideo(keepFrame = false) {
  stopPlay();
  const [scene, video] = document.getElementById("vidSelect").value.split("/");
  const source = srcSel.value;
  selectedId = null;
  loader.classList.add("show");
  loaderTxt.textContent = `Esecuzione Syn²Pre Core.execute() su ${scene}/${video} (${source.toUpperCase()}, occ=${simOcc})...`;

  const prevFrame = curFrame;
  const res = await fetch(`/api/analyze?scene=${encodeURIComponent(scene)}&video=${encodeURIComponent(video)}&source=${source}&sim_occ=${simOcc ? 1 : 0}`);
  meta = await res.json();
  keyframeNums = Object.keys(meta.keyframes).map(Number).sort((a, b) => a - b);

  srcSel.value = meta.source;
  srcSel.className = meta.source === "auto" ? "auto-mode" : "gt-mode";
  document.getElementById("srcBadge").textContent = meta.source === "auto" ? "AUTO (sdd_video_annotator)" : "GT (ORACOLO)";
  document.getElementById("stTicks").textContent = meta.core_ticks.toLocaleString();

  scrub.min = String(meta.min_frame);
  scrub.max = String(meta.max_frame);
  if (keepFrame && prevFrame >= meta.min_frame && prevFrame <= meta.max_frame) {
    curFrame = prevFrame;
  } else {
    curFrame = keyframeNums.length ? Math.max(meta.min_frame, keyframeNums[Math.min(4, keyframeNums.length - 1)]) : meta.min_frame;
  }
  scrub.value = String(curFrame);
  loader.classList.remove("show");
  await renderFrame(curFrame);
  prefetch(2, 4);
}

function togglePlay() {
  if (playing) { stopPlay(); return; }
  if (!meta) return;
  playing = true;
  playBtn.textContent = "⏸ Pausa";
  tickPlay();
}
function stopPlay() {
  playing = false;
  playBtn.textContent = "▶ Play";
  if (playTimer) { clearTimeout(playTimer); playTimer = null; }
}
async function tickPlay() {
  if (!playing || !meta) return;
  const t0 = performance.now();
  await renderFrame(curFrame);
  if (!playing) return;
  const spd = parseFloat(document.getElementById("speedSel").value) || 1.0;
  const stepF = spd >= 2.0 ? 4 : 2;
  curFrame += stepF;
  if (curFrame > meta.max_frame) curFrame = meta.min_frame;
  prefetch(stepF, 3);
  const targetMs = Math.max(25, (1000 * stepF / 30.0) / spd);
  playTimer = setTimeout(tickPlay, Math.max(5, targetMs - (performance.now() - t0)));
}

function stepFrame(df) {
  if (!meta) return;
  stopPlay();
  curFrame = Math.max(meta.min_frame, Math.min(meta.max_frame, curFrame + df));
  renderFrame(curFrame);
}
async function toggleSimOcc() {
  simOcc = !simOcc;
  const btn = document.getElementById("simOccBtn");
  btn.textContent = `Occ 50%: ${simOcc ? "ON" : "OFF"}`;
  btn.classList.toggle("warn-on", simOcc);
  await loadCurrentVideo(true);
}

scrub.addEventListener("input", () => {
  stopPlay();
  curFrame = parseInt(scrub.value, 10) || 0;
  renderFrame(curFrame);
});

canvas.addEventListener("click", (ev) => {
  if (!meta || !canvas.width) return;
  const rect = canvas.getBoundingClientRect();
  const mx = (ev.clientX - rect.left) * (canvas.width / rect.width);
  const my = (ev.clientY - rect.top) * (canvas.height / rect.height);
  const agents = getInterpolatedAgents(curFrame);
  const sx = canvas.width / meta.ref_w;
  const sy = canvas.height / meta.ref_h;
  let best = null, bestD = 40;
  for (const a of agents) {
    const d = Math.hypot(a.c[0] * sx - mx, a.c[1] * sy - my);
    if (d < bestD) { bestD = d; best = a.id; }
  }
  selectedId = (selectedId === best) ? null : best;
  drawCurrent();
});

function findBracketKeyframes(fr) {
  if (!keyframeNums.length) return [null, null, 0];
  let lo = 0, hi = keyframeNums.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (keyframeNums[mid] <= fr) lo = mid;
    else hi = mid - 1;
  }
  const f0 = keyframeNums[lo];
  const f1 = (lo + 1 < keyframeNums.length) ? keyframeNums[lo + 1] : f0;
  const alpha = (f1 > f0) ? Math.max(0, Math.min(1, (fr - f0) / (f1 - f0))) : 0;
  return [f0, f1, alpha];
}

function getInterpolatedAgents(fr) {
  if (!meta) return [];
  const [f0, f1, alpha] = findBracketKeyframes(fr);
  if (f0 === null) return [];
  const list0 = meta.keyframes[String(f0)] || [];
  if (f1 === f0 || alpha === 0) return list0;
  const map1 = new Map((meta.keyframes[String(f1)] || []).map(a => [a.id, a]));
  return list0.map(a0 => {
    const a1 = map1.get(a0.id);
    if (!a1) return a0;
    const box = [0,1,2,3].map(i => a0.box[i] + alpha * (a1.box[i] - a0.box[i]));
    const c = [a0.c[0] + alpha * (a1.c[0] - a0.c[0]), a0.c[1] + alpha * (a1.c[1] - a0.c[1])];
    return { ...a0, box, c };
  });
}

function drawPolyline(pts, sx, sy, color, lw, dash = [], alpha = 1.0) {
  if (!pts || pts.length < 2) return;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.setLineDash(dash);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(pts[0][0] * sx, pts[0][1] * sy);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0] * sx, pts[i][1] * sy);
  ctx.stroke();
  ctx.restore();
}

function drawArrowHead(pPrev, pLast, sx, sy, color) {
  const x1 = pPrev[0] * sx, y1 = pPrev[1] * sy;
  const x2 = pLast[0] * sx, y2 = pLast[1] * sy;
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const sz = 7;
  ctx.save();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - sz * Math.cos(ang - 0.45), y2 - sz * Math.sin(ang - 0.45));
  ctx.lineTo(x2 - sz * Math.cos(ang + 0.45), y2 - sz * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

async function renderFrame(fr) {
  if (!meta) return;
  scrub.value = String(fr);
  const sec = fr / 30.0;
  const mm = String(Math.floor(sec / 60)).padStart(2, "0");
  const ss = (sec % 60).toFixed(1).padStart(4, "0");
  document.getElementById("timeLbl").textContent = `${mm}:${ss} | F ${fr}`;
  try {
    const im = await loadRawFrame(meta.scene, meta.video, fr);
    if (curFrame !== fr) return;
    curImg = im;
    curImgFrame = fr;
    drawCurrent();
  } catch (_e) {}
}

function drawCurrent() {
  if (!meta || !curImg) return;
  const cw = curImg.naturalWidth || curImg.width;
  const ch = curImg.naturalHeight || curImg.height;
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }
  ctx.drawImage(curImg, 0, 0, cw, ch);
  const sx = cw / meta.ref_w;
  const sy = ch / meta.ref_h;

  const agents = getInterpolatedAgents(curImgFrame);
  const showBox = document.getElementById("tgBox").checked;
  const showPast = document.getElementById("tgPast").checked;
  const showFut = document.getElementById("tgFut").checked;
  const showFan = document.getElementById("tgFan").checked;
  const showGt = document.getElementById("tgGt").checked;
  const showLbl = document.getElementById("tgLbl").checked;

  let adeSum = 0, adeCnt = 0;

  for (const a of agents) {
    if (a.ade !== null) { adeSum += a.ade; adeCnt++; }
    const isSel = (selectedId === a.id);
    const dimOther = (selectedId !== null && !isSel);
    const baseAlpha = dimOther ? 0.16 : 1.0;
    const col = CLS_COLORS[a.pred_cls] || "#38bdf8";

    if (showFan && a.fan && a.fan.length) {
      for (const fpath of a.fan) {
        drawPolyline([a.c, ...fpath], sx, sy, col, isSel ? 1.8 : 1.1, [], baseAlpha * (isSel ? 0.45 : 0.25));
      }
    }
    if (showGt && a.gt_fut && a.gt_fut.length) {
      drawPolyline([a.c, ...a.gt_fut], sx, sy, "#22c55e", isSel ? 2.8 : 1.9, [3, 4], baseAlpha * 0.92);
    }
    if (showPast && a.past && a.past.length >= 2) {
      drawPolyline([...a.past, a.c], sx, sy, col, isSel ? 2.6 : 1.7, [], baseAlpha * 0.78);
    }
    if (showFut && a.fut && a.fut.length >= 1) {
      const fullFut = [a.c, ...a.fut];
      drawPolyline(fullFut, sx, sy, col, isSel ? 3.5 : 2.4, [7, 4], baseAlpha);
      if (fullFut.length >= 2) drawArrowHead(fullFut[fullFut.length - 2], fullFut[fullFut.length - 1], sx, sy, col);
    }
    if (showBox) {
      const [x0, y0, x1, y1] = a.box;
      ctx.save();
      ctx.globalAlpha = baseAlpha;
      ctx.strokeStyle = a.occ ? "#ef4444" : col;
      ctx.lineWidth = isSel ? 3.0 : (a.occ ? 2.4 : 1.9);
      if (a.occ) ctx.setLineDash([4, 3]);
      ctx.strokeRect(x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy);
      if (showLbl && (!dimOther || isSel)) {
        const tag = a.syn
          ? `#${a.id} ${a.pred_cls} ${Math.round(a.cls_conf)}% · ${a.pred_man}${a.occ ? " [OCC]" : ""}`
          : `#${a.id} ${a.src_cls} (init)`;
        ctx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";
        const tw = ctx.measureText(tag).width + 8;
        const bx = x0 * sx, by = Math.max(14, y0 * sy - 4);
        ctx.fillStyle = a.occ ? "rgba(220,38,38,0.88)" : "rgba(15,23,42,0.84)";
        ctx.fillRect(bx, by - 13, tw, 15);
        ctx.fillStyle = "#f8fafc";
        ctx.fillText(tag, bx + 4, by - 2);
      }
      ctx.restore();
    }
  }

  document.getElementById("stActive").textContent = agents.length;
  document.getElementById("stAde").textContent = adeCnt ? (adeSum / adeCnt).toFixed(1) : "—";
  document.getElementById("selInfo").textContent = selectedId !== null ? `Filtro: #${selectedId} (reset)` : "(clicca per filtrare)";
  const tbody = document.getElementById("agentTbody");
  tbody.innerHTML = agents.map(a => {
    const col = CLS_COLORS[a.pred_cls] || "#38bdf8";
    const clsTxt = a.syn ? `${a.pred_cls} ${Math.round(a.cls_conf)}%` : `${a.src_cls}`;
    const occBadge = a.occ ? `<span class="occ-tag">OCC</span>` : "";
    const selCls = (selectedId === a.id) ? "agent-row selected" : "agent-row";
    return `<tr class="${selCls}" onclick="selectedId = (selectedId === ${a.id}) ? null : ${a.id}; drawCurrent();">
      <td>#${a.id}${occBadge}</td>
      <td><span class="pill" style="background:${col};">${clsTxt}</span></td>
      <td>${a.pred_man}</td>
      <td style="color:#86efac;">${a.gt_cls}</td>
      <td>${a.ade !== null ? a.ade.toFixed(1) : "—"}</td>
    </tr>`;
  }).join("");
}

window.addEventListener("keydown", e => {
  if (e.target && (e.target.tagName === "SELECT" || e.target.tagName === "INPUT")) return;
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); stepFrame(-2); }
  else if (e.key === "ArrowRight") { e.preventDefault(); stepFrame(2); }
});

init();
</script>
</body>
</html>
"""


def make_handler(engine: Syn2PreVideoEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_bytes(self, code: int, ctype: str, body: bytes, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj, code=200):
            self._send_bytes(code, "application/json; charset=utf-8", json.dumps(obj).encode("utf-8"))

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path in ("/", "/index.html"):
                self._send_bytes(200, "text/html; charset=utf-8", INDEX_HTML.encode("utf-8"))
                return

            if parsed.path == "/api/stats":
                rss_mb, peak_mb = get_process_ram_mb()
                I = engine.I
                instr_bytes = I.minus.nbytes + I.plus.nbytes + I.mass.nbytes + I.cost.nbytes
                self._send_json(
                    {
                        "rss_mb": rss_mb,
                        "peak_mb": peak_mb,
                        "instr_mb": round(instr_bytes / (1024 * 1024), 2),
                        "n_witnesses": len(engine.Z_tr),
                        "total_ticks": engine.total_ticks,
                    }
                )
                return

            if parsed.path == "/api/videos":
                vlist = []
                for sc, vd in TEST_VIDEOS:
                    vp = find_video_path(sc, vd)
                    if vp is not None:
                        vlist.append(
                            {
                                "scene": sc,
                                "video": vd,
                                "has_auto": find_auto_ann_path(sc, vd) is not None,
                                "size_mb": round(vp.stat().st_size / 1e6, 1),
                            }
                        )
                vlist.sort(key=lambda x: (0 if x["has_auto"] else 1, x["scene"], x["video"]))
                self._send_json(vlist)
                return

            if parsed.path == "/api/analyze":
                scene = qs.get("scene", ["little"])[0]
                video = qs.get("video", ["video0"])[0]
                source = qs.get("source", ["auto"])[0]
                sim_occ = qs.get("sim_occ", ["0"])[0] == "1"
                if (scene, video) not in TEST_VIDEOS:
                    self._send_json({"error": "invalid video"}, code=400)
                    return
                data = engine.analyze_video(scene, video, source=source, simulate_occ=sim_occ)
                self._send_json(data)
                return

            if parsed.path == "/api/frame.jpg":
                scene = qs.get("scene", ["little"])[0]
                video = qs.get("video", ["video0"])[0]
                fr = int(qs.get("frame", ["0"])[0])
                max_w = int(qs.get("max_w", ["1280"])[0])
                if (scene, video) not in TEST_VIDEOS:
                    self.send_error(400)
                    return
                jpg = engine.frame_cache.get_jpeg(scene, video, fr, max_w=max_w)
                if jpg is None:
                    self.send_error(404)
                    return
                self._send_bytes(200, "image/jpeg", jpg, extra={"Cache-Control": "public, max-age=3600"})
                return

            self.send_error(404)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Syn2Pre End-to-End Live Video Forecaster (Auto Annotator vs GT Oracle)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--witnesses", type=int, default=4000, help="Witnesses in Syn2Pre memory (max 16019)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    ap.add_argument("--self-test", action="store_true", help="Run smoke test (Auto + GT) on nexus/video5 & exit")
    args = ap.parse_args()

    engine = Syn2PreVideoEngine(n_witnesses=args.witnesses, top_k_fan=8)
    if args.self_test:
        # Test whichever auto video is ready (prefer little/video0, else nexus/video5)
        sc, vd = ("little", "video0") if find_auto_ann_path("little", "video0") else ("nexus", "video5")
        for src in ("auto", "gt"):
            res = engine.analyze_video(sc, vd, source=src, simulate_occ=False)
            sk = next(iter(res["keyframes"].keys())) if res["keyframes"] else "-"
            print(
                f"[Self-Test OK] {sc}/{vd} ({src}): ref=({res['ref_w']}x{res['ref_h']}), "
                f"keyframes={len(res['keyframes'])}, core_ticks={res['core_ticks']:,}, sample_frame={sk}"
            )
        engine.close()
        return

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}/"
    print(f"\n  >>> Syn2Pre End-to-End Forecaster GUI attiva su: {url}")
    print("  >>> Premi Ctrl+C per fermare il server.\n")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer fermato.")
        server.server_close()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
