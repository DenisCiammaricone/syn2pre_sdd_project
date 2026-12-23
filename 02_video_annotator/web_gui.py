"""Interactive Web GUI for Syn²Pre SDD Video + Annotations with Real-Time Alpha Abruptness Slider.

Zero external web dependencies (pure Python stdlib ``ThreadingHTTPServer`` + HTML5 Canvas):
- Streams clean raw video frames (thread-safe LRU-cached JPEG) while rendering bounding boxes,
  dashed red Ghost View of alpha-removed objects, trajectory trails, GT overlay, category labels,
  and abruptness scores ``B`` client-side at **60 FPS** on an HTML5 ``<canvas>``.
- Real-time **Alpha Slider (0.00 -> 1.00)** with live **Abruptness ``B`` Histogram** and red cutoff
  line at ``1 - α``, plus ``Intera traccia`` / ``Finestra locale`` filter scopes.
- Live exact Ground-Truth metrics (Precision / Recall / F1 / CtrHit / IoU / ClsAcc / MOTA)
  computed via ``src.evaluation.evaluate_annotations``.
- One-click browser downloads for alpha-filtered 10-column SDD ``annotations.txt`` and native-res PNG.
- Built-in custom file loader drawer to open any local ``video.mov`` + ``annotations.txt`` (+ GT).

Usage:
  python progetti/sdd_video_annotator/annotator_gui.py
  python progetti/sdd_video_annotator/web_gui.py --port 8790 --alpha 0.25
"""
from __future__ import annotations

import io
import json
import sys
import threading
import urllib.parse
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.abruptness import (  # noqa: E402
    TrackAbruptnessStats,
    compute_abruptness_scores,
    filter_annotations_by_alpha,
)
from src.evaluation import evaluate_annotations  # noqa: E402
from src.sdd_format import (  # noqa: E402
    CLASS_COLORS,
    CLASS_NAMES,
    CLASS_TO_IDX,
    AnnotationRow,
    build_track_motion_map,
    group_by_frame,
    read_annotations,
)
from src.video_io import VideoReader  # noqa: E402
from visualize_results import DiscoveredRun, discover_results  # noqa: E402


def _format_sdd_annotations_text(rows: Sequence[AnnotationRow]) -> str:
    """Serialize AnnotationRows into exact 10-column SDD annotations.txt text."""
    ordered = sorted(rows, key=lambda r: (r.track_id, r.frame))
    return "".join(r.to_sdd_line() + "\n" for r in ordered)


def _sort_runs_priority(runs: Sequence[DiscoveredRun]) -> list[DiscoveredRun]:
    """Order discovered runs so newest high-precision strict_v2 / ablation_strict best stages appear first."""
    def _rank(r: DiscoveredRun) -> tuple[int, str, float, str]:
        en = r.experiment_name.lower()
        ev = r.summary.get("evaluation", {}).get("overall", {}) if isinstance(r.summary, dict) else {}
        f1 = float(ev.get("f1", 0.0)) if ev else 0.0
        if en.startswith("strict_v2"):
            return (0, en, -f1, r.key)
        if en.startswith("ablation_strict"):
            return (1, en, -f1, r.key)
        if "real_sdd" in en:
            return (2, en, -f1, r.key)
        return (3, en, -f1, r.key)
    return sorted(runs, key=_rank)


class _LoadedRunBundle:
    """Thread-safe loaded video + annotations + precomputed abruptness bundle for one run."""

    def __init__(
        self,
        key: str,
        video_path: Path,
        annotations_path: Path,
        gt_path: Path | None,
        frame_range: tuple[int, int] | None = None,
    ) -> None:
        self.key = key
        self.video_path = Path(video_path)
        self.annotations_path = Path(annotations_path)
        self.gt_path = Path(gt_path) if gt_path and Path(gt_path).is_file() else None
        self.lock = threading.Lock()
        self.reader = VideoReader(self.video_path)
        self.width = int(self.reader.meta.width)
        self.height = int(self.reader.meta.height)
        self.fps = float(self.reader.meta.fps or 30.0)
        self.total_frames = int(self.reader.meta.frame_count)

        self.all_rows: list[AnnotationRow] = read_annotations(self.annotations_path, keep_lost=False)
        self.by_frame: dict[int, list[AnnotationRow]] = group_by_frame(self.all_rows, include_lost=False)
        self.track_motion: dict[int, str] = build_track_motion_map(self.all_rows)
        self.abrupt_stats: dict[int, TrackAbruptnessStats] = compute_abruptness_scores(self.all_rows)

        if self.gt_path is not None:
            self.gt_rows: list[AnnotationRow] = read_annotations(self.gt_path, keep_lost=False)
            self.gt_by_frame: dict[int, list[AnnotationRow]] = group_by_frame(self.gt_rows, include_lost=False)
        else:
            self.gt_rows = []
            self.gt_by_frame = {}

        if frame_range is not None:
            s_f, e_f = int(frame_range[0]), int(frame_range[1])
        elif self.by_frame:
            s_f, e_f = min(self.by_frame.keys()), max(self.by_frame.keys())
        else:
            s_f, e_f = 0, max(0, min(self.total_frames - 1, 299))
        if self.total_frames > 0:
            s_f = max(0, min(s_f, self.total_frames - 1))
            e_f = max(s_f, min(e_f, self.total_frames - 1))
        self.frame_range = (s_f, e_f)
        self.frame_indices = list(range(s_f, e_f + 1))

        # Thread-safe LRU cache of encoded raw JPEG bytes: (fidx, max_w) -> bytes
        self._jpeg_cache: OrderedDict[tuple[int, int], bytes] = OrderedDict()
        self._jpeg_cache_max = 96
        # Cache of serialized /api/run_data JSON bytes
        self._run_data_json: bytes | None = None

    def get_raw_jpeg(self, fidx: int, max_w: int = 1280, quality: int = 84) -> bytes | None:
        ck = (int(fidx), int(max_w))
        with self.lock:
            cached = self._jpeg_cache.get(ck)
            if cached is not None:
                self._jpeg_cache.move_to_end(ck)
                return cached
            fr = self.reader.read_frame(int(fidx))
            if fr is None:
                return None
            im = Image.fromarray(fr)
            if max_w > 0 and im.width > max_w:
                nh = max(1, int(round(im.height * float(max_w) / float(im.width))))
                im = im.resize((max_w, nh), Image.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality)
            jpg = buf.getvalue()
            self._jpeg_cache[ck] = jpg
            if len(self._jpeg_cache) > self._jpeg_cache_max:
                self._jpeg_cache.popitem(last=False)
            return jpg

    def read_raw_rgb(self, fidx: int) -> np.ndarray | None:
        with self.lock:
            return self.reader.read_frame(int(fidx))

    def get_run_data_json(self) -> bytes:
        with self.lock:
            if self._run_data_json is not None:
                return self._run_data_json

            # Compact per-frame serialization for instant 60 FPS HTML5 canvas rendering
            # Each pred item: [tid, xmin, ymin, xmax, ymax, occ, cls_idx, b_track, b_local]
            by_f_out: dict[str, list[list]] = {}
            s_f, e_f = self.frame_range
            for f in range(s_f, e_f + 1):
                rows_f = self.by_frame.get(f)
                if not rows_f:
                    continue
                arr = []
                for r in rows_f:
                    st = self.abrupt_stats.get(r.track_id)
                    bt = round(float(st.abruptness), 4) if st is not None else 0.0
                    bl = round(float(st.local_abruptness.get(f, bt)), 4) if st is not None else 0.0
                    arr.append([
                        int(r.track_id),
                        int(r.xmin),
                        int(r.ymin),
                        int(r.xmax),
                        int(r.ymax),
                        int(r.occluded),
                        int(CLASS_TO_IDX.get(r.label, 0)),
                        bt,
                        bl,
                    ])
                by_f_out[str(f)] = arr

            # Compact GT per-frame: [xmin, ymin, xmax, ymax, cls_idx]
            gt_out: dict[str, list[list[int]]] = {}
            if self.gt_by_frame:
                for f in range(s_f, e_f + 1):
                    grows = self.gt_by_frame.get(f)
                    if not grows:
                        continue
                    gt_out[str(f)] = [
                        [int(g.xmin), int(g.ymin), int(g.xmax), int(g.ymax), int(CLASS_TO_IDX.get(g.label, 0))]
                        for g in grows
                        if g.lost == 0
                    ]

            track_meta: dict[str, dict] = {}
            for tid, st in self.abrupt_stats.items():
                track_meta[str(tid)] = {
                    "b": round(float(st.abruptness), 4),
                    "accel": round(float(st.accel_score), 3),
                    "spike": round(float(st.spike_score), 3),
                    "turn": round(float(st.turn_score), 3),
                    "scale": round(float(st.scale_score), 3),
                    "n_kf": int(st.n_keyframes),
                    "motion": self.track_motion.get(tid, "moving"),
                }

            payload = {
                "key": self.key,
                "width": self.width,
                "height": self.height,
                "fps": round(self.fps, 2),
                "total_frames": self.total_frames,
                "start_frame": s_f,
                "end_frame": e_f,
                "n_frames": len(self.frame_indices),
                "has_gt": self.gt_path is not None,
                "video_path": str(self.video_path),
                "annotations_path": str(self.annotations_path),
                "gt_path": str(self.gt_path) if self.gt_path else None,
                "class_names": list(CLASS_NAMES),
                "class_colors": [list(CLASS_COLORS[c]) for c in CLASS_NAMES],
                "total_rows": len(self.all_rows),
                "total_tracks": len(self.abrupt_stats),
                "track_meta": track_meta,
                "by_frame": by_f_out,
                "gt_by_frame": gt_out,
            }
            self._run_data_json = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            return self._run_data_json

    def compute_metrics(self, alpha: float, scope: str = "track") -> dict:
        scope_clean = "local" if scope == "local" else "track"
        a = float(np.clip(alpha, 0.0, 1.0))
        kept, removed = filter_annotations_by_alpha(self.all_rows, self.abrupt_stats, a, mode=scope_clean)
        kept_tids = {r.track_id for r in kept}
        out: dict = {
            "alpha": round(a, 4),
            "scope": scope_clean,
            "b_max": round(max(0.0, 1.0 - a), 4),
            "kept_rows": len(kept),
            "removed_rows": len(removed),
            "kept_tracks": len(kept_tids),
            "total_tracks": len(self.abrupt_stats),
            "has_gt": self.gt_path is not None and len(self.gt_rows) > 0,
            "gt": None,
        }
        if out["has_gt"]:
            ev = evaluate_annotations(
                self.gt_rows,
                kept,
                iou_thresh=0.30,
                frame_range=self.frame_range,
            )
            ov = ev["overall"]
            out["gt"] = {
                "precision": round(float(ov["precision"]) * 100.0, 2),
                "recall": round(float(ov["recall"]) * 100.0, 2),
                "f1": round(float(ov["f1"]) * 100.0, 2),
                "center_hit": round(float(ov.get("center_hit_recall", 0.0)) * 100.0, 2),
                "mean_iou": round(float(ov["mean_iou"]), 3),
                "class_acc": round(float(ov["class_accuracy_on_matched"]) * 100.0, 2),
                "mota": round(float(ov["mota"]) * 100.0, 2),
                "tp": int(ov["tp"]),
                "fp": int(ov["fp"]),
                "fn": int(ov["fn"]),
            }
        return out

    def export_annotations_text(self, alpha: float, scope: str = "track") -> str:
        scope_clean = "local" if scope == "local" else "track"
        kept, _ = filter_annotations_by_alpha(self.all_rows, self.abrupt_stats, float(alpha), mode=scope_clean)
        return _format_sdd_annotations_text(kept)

    def close(self) -> None:
        with self.lock:
            self.reader.close()
            self._jpeg_cache.clear()


class WebAnnotatorState:
    """Manages discovered + custom runs and lazily loaded thread-safe bundles."""

    def __init__(
        self,
        discovered_runs: Sequence[DiscoveredRun],
        *,
        initial_video: Path | None = None,
        initial_annotations: Path | None = None,
        initial_gt: Path | None = None,
        initial_run_key: str | None = None,
        initial_alpha: float = 0.0,
    ) -> None:
        self._lock = threading.Lock()
        self.runs: list[DiscoveredRun] = _sort_runs_priority(discovered_runs)
        self.run_map: dict[str, DiscoveredRun] = {r.key: r for r in self.runs}
        self._bundles: dict[str, _LoadedRunBundle] = {}
        self.initial_alpha = float(np.clip(initial_alpha, 0.0, 1.0))
        self.initial_run_key: str | None = None

        if initial_video and initial_annotations:
            ckey = self.register_custom(initial_video, initial_annotations, initial_gt)
            self.initial_run_key = ckey
        elif initial_run_key and initial_run_key in self.run_map:
            self.initial_run_key = initial_run_key
        elif self.runs:
            self.initial_run_key = self.runs[0].key

    def list_runs_payload(self) -> dict:
        with self._lock:
            items = []
            for r in self.runs:
                ev = r.summary.get("evaluation", {}).get("overall", {}) if isinstance(r.summary, dict) else {}
                badge = ""
                if ev:
                    badge = f"P={ev.get('precision', 0.0)*100:.1f}% F1={ev.get('f1', 0.0)*100:.1f}%"
                items.append(
                    {
                        "key": r.key,
                        "experiment_name": r.experiment_name,
                        "mode": r.mode,
                        "video_path": str(r.video_path),
                        "annotations_path": str(r.annotations_path),
                        "gt_path": str(r.gt_path) if r.gt_path else None,
                        "badge": badge,
                    }
                )
            return {
                "runs": items,
                "initial_run_key": self.initial_run_key,
                "initial_alpha": self.initial_alpha,
            }

    def register_custom(
        self,
        video_path: str | Path,
        annotations_path: str | Path,
        gt_path: str | Path | None = None,
    ) -> str:
        vp = Path(video_path).expanduser()
        ap = Path(annotations_path).expanduser()
        gp = Path(gt_path).expanduser() if gt_path and str(gt_path).strip() else None
        if not vp.exists():
            raise FileNotFoundError(f"Video non trovato: {vp}")
        if not ap.is_file():
            raise FileNotFoundError(f"File annotations.txt non trovato: {ap}")
        if gp is not None and not gp.is_file():
            raise FileNotFoundError(f"File Ground Truth non trovato: {gp}")

        base_key = f"custom/{vp.parent.name}_{ap.parent.name}"
        with self._lock:
            key = base_key
            idx = 2
            while key in self.run_map:
                if self.run_map[key].video_path == vp and self.run_map[key].annotations_path == ap:
                    # Update GT if changed and invalidate bundle
                    self.run_map[key].gt_path = gp
                    old = self._bundles.pop(key, None)
                    if old is not None:
                        old.close()
                    return key
                key = f"{base_key}_{idx}"
                idx += 1
            run = DiscoveredRun(
                key=key,
                experiment_name="custom",
                mode=ap.parent.name,
                video_path=vp,
                annotations_path=ap,
                gt_path=gp,
                frame_range=None,
                summary={},
            )
            self.runs.insert(0, run)
            self.run_map[key] = run
            return key

    def get_bundle(self, key: str) -> _LoadedRunBundle:
        with self._lock:
            if key in self._bundles:
                return self._bundles[key]
            run = self.run_map.get(key)
            if run is None:
                raise KeyError(f"Run non trovato: {key}")
            bundle = _LoadedRunBundle(
                key=run.key,
                video_path=run.video_path,
                annotations_path=run.annotations_path,
                gt_path=run.gt_path,
                frame_range=run.frame_range,
            )
            self._bundles[key] = bundle
            return bundle

    def close(self) -> None:
        with self._lock:
            for b in self._bundles.values():
                b.close()
            self._bundles.clear()


_WEB_GUI_HTML = r"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Syn²Pre SDD Video Annotator — Web GUI (Filtro α)</title>
<style>
  :root {
    --bg-dark: #0b1018;
    --bg-panel: #131a26;
    --bg-card: #1a2333;
    --bg-input: #0e1522;
    --border: #283449;
    --text: #e6edf3;
    --muted: #94a3b8;
    --accent: #3b82f6;
    --accent-hover: #2563eb;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: var(--bg-dark); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    overflow: hidden;
  }
  .app {
    display: flex; flex-direction: column; height: 100vh; width: 100vw;
  }
  /* ---- Top Toolbar ---- */
  .topbar {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 14px; background: var(--bg-panel);
    border-bottom: 1px solid var(--border); flex-shrink: 0;
    flex-wrap: wrap;
  }
  .brand {
    display: flex; align-items: center; gap: 8px;
    font-weight: 700; font-size: 14px; letter-spacing: 0.2px;
    margin-right: 6px; color: #f8fafc; white-space: nowrap;
  }
  .brand-pill {
    background: linear-gradient(135deg, #2563eb, #06b6d4);
    color: #fff; font-size: 10px; font-weight: 800;
    padding: 2px 7px; border-radius: 999px; letter-spacing: 0.5px;
  }
  select, input[type="text"] {
    background: var(--bg-input); color: var(--text);
    border: 1px solid var(--border); border-radius: 7px;
    padding: 6px 10px; font-size: 12.5px; outline: none;
  }
  select:focus, input[type="text"]:focus { border-color: var(--accent); }
  #runSel { min-width: 280px; max-width: 440px; flex: 1 1 280px; }
  .spacer { flex: 1 1 auto; }
  .btn {
    background: #233044; color: var(--text); border: 1px solid #32425c;
    border-radius: 7px; padding: 6px 11px; font-size: 12.5px; font-weight: 600;
    cursor: pointer; transition: background 0.12s, transform 0.06s;
    display: inline-flex; align-items: center; gap: 5px; white-space: nowrap;
  }
  .btn:hover { background: #2e3f59; }
  .btn:active { transform: translateY(1px); }
  .btn-primary { background: var(--accent); border-color: #60a5fa; color: #fff; }
  .btn-primary:hover { background: var(--accent-hover); }
  .btn-green { background: #15803d; border-color: #22c55e; color: #fff; }
  .btn-green:hover { background: #166534; }
  .btn-sm { padding: 4px 8px; font-size: 11.5px; }
  .btn-preset { flex: 1; justify-content: center; padding: 4px 0; font-size: 11.5px; }
  .btn-preset.active { background: var(--accent); border-color: #93c5fd; color: #fff; }

  /* ---- Main Workspace ---- */
  .main {
    display: flex; flex: 1 1 auto; min-height: 0; gap: 10px;
    padding: 10px 12px 6px 12px;
  }
  .stage-wrap {
    flex: 1 1 auto; min-width: 0; position: relative;
    background: #05080e; border: 1px solid var(--border); border-radius: 10px;
    display: flex; align-items: center; justify-content: center; overflow: hidden;
  }
  #videoCanvas {
    max-width: 100%; max-height: 100%; display: block;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.55);
  }
  .stage-hud {
    position: absolute; top: 10px; left: 10px; pointer-events: none;
    background: rgba(11, 16, 24, 0.78); backdrop-filter: blur(6px);
    border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 8px;
    padding: 6px 10px; font-size: 11.5px; font-family: ui-monospace, Consolas, monospace;
    line-height: 1.45; color: #e2e8f0;
  }
  .stage-empty {
    color: var(--muted); font-size: 14px; text-align: center; padding: 24px;
  }

  /* ---- Sidebar ---- */
  .sidebar {
    width: 356px; flex-shrink: 0; display: flex; flex-direction: column;
    gap: 10px; overflow-y: auto; padding-right: 2px;
  }
  .sidebar::-webkit-scrollbar { width: 6px; }
  .sidebar::-webkit-scrollbar-thumb { background: #2c394f; border-radius: 4px; }
  .card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 10px; padding: 11px 13px;
  }
  .card-alpha { border-color: rgba(59, 130, 246, 0.65); box-shadow: 0 0 0 1px rgba(59,130,246,0.18) inset; }
  .card-hdr {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 8px; font-weight: 700; font-size: 13px;
  }
  .alpha-readout {
    font-family: ui-monospace, Consolas, monospace; font-size: 15px;
    font-weight: 800; color: #60a5fa;
  }
  input[type="range"] {
    -webkit-appearance: none; appearance: none; width: 100%; height: 7px;
    background: #0d1420; border-radius: 999px; outline: none; border: 1px solid #2b3850;
  }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none; appearance: none; width: 17px; height: 17px;
    border-radius: 50%; background: var(--accent); border: 2px solid #dbeafe;
    cursor: pointer; box-shadow: 0 0 8px rgba(59, 130, 246, 0.65);
  }
  .ticks {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11px; color: var(--muted); margin-top: 5px;
  }
  .ticks .bmax { font-family: ui-monospace, Consolas, monospace; color: #cbd5e1; font-weight: 600; }
  .hist-wrap {
    margin-top: 8px; background: #0d1420; border: 1px solid #223047;
    border-radius: 7px; padding: 5px 6px 3px 6px;
  }
  .hist-cap {
    display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); margin-bottom: 2px;
  }
  #histCanvas { width: 100%; height: 48px; display: block; }
  .preset-row { display: flex; gap: 5px; margin-top: 8px; }
  .scope-row {
    display: flex; align-items: center; gap: 12px; margin-top: 9px;
    font-size: 12px; color: var(--text);
  }
  .scope-row label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }
  .formula {
    margin-top: 8px; font-size: 10.5px; color: var(--muted); line-height: 1.4;
    background: rgba(11, 16, 24, 0.55); padding: 6px 8px; border-radius: 6px;
    font-family: ui-monospace, Consolas, monospace;
  }
  .row-between {
    display: flex; align-items: center; justify-content: space-between; margin-bottom: 7px; font-size: 12.5px;
  }
  .chk-list { display: flex; flex-direction: column; gap: 5px; font-size: 12.5px; }
  .chk-list label { display: flex; align-items: center; gap: 8px; cursor: pointer; user-select: none; }
  .chk-list input[type="checkbox"] { accent-color: var(--accent); width: 14px; height: 14px; cursor: pointer; }
  .stat-line {
    font-family: ui-monospace, Consolas, monospace; font-size: 11.8px;
    line-height: 1.55; color: #cbd5e1;
  }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 8px;
  }
  .kpi {
    background: #101827; border: 1px solid #26344b; border-radius: 7px;
    padding: 5px 6px; text-align: center;
  }
  .kpi .k-lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi .k-val { font-family: ui-monospace, Consolas, monospace; font-size: 13px; font-weight: 800; color: #86efac; margin-top: 1px; }
  .legend-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px 10px; font-size: 12px; }
  .leg-item { display: flex; align-items: center; gap: 7px; }
  .swatch { width: 13px; height: 13px; border-radius: 3px; flex-shrink: 0; }

  /* ---- Bottom Playback Bar ---- */
  .playbar {
    display: flex; align-items: center; gap: 8px;
    padding: 8px 14px; background: var(--bg-panel);
    border-top: 1px solid var(--border); flex-shrink: 0;
  }
  .timeline-wrap { flex: 1 1 auto; display: flex; align-items: center; gap: 10px; }
  #frameLbl {
    font-family: ui-monospace, Consolas, monospace; font-size: 12.5px;
    min-width: 126px; text-align: right; color: #e2e8f0;
  }
  .kbd-hint { font-size: 11px; color: var(--muted); margin-left: 4px; white-space: nowrap; }

  /* ---- Custom File Loader Modal ---- */
  .modal-bg {
    position: fixed; inset: 0; background: rgba(5, 8, 14, 0.75);
    backdrop-filter: blur(4px); display: none; align-items: center; justify-content: center;
    z-index: 999;
  }
  .modal-bg.open { display: flex; }
  .modal {
    width: min(560px, 92vw); background: var(--bg-panel);
    border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px;
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.65);
  }
  .modal h3 { margin: 0 0 12px 0; font-size: 15px; }
  .field { display: flex; flex-direction: column; gap: 4px; margin-bottom: 10px; }
  .field label { font-size: 12px; color: var(--muted); }
  .field input { width: 100%; font-family: ui-monospace, Consolas, monospace; font-size: 12px; }
  .modal-err { color: #fca5a5; font-size: 12px; min-height: 16px; margin-bottom: 8px; }
  .modal-actions { display: flex; justify-content: flex-end; gap: 8px; }

  @media (max-width: 980px) {
    .main { flex-direction: column; overflow-y: auto; }
    .sidebar { width: 100%; overflow: visible; }
    .stage-wrap { min-height: 46vh; }
    .kbd-hint { display: none; }
  }
</style>
</head>
<body>
<div class="app">
  <!-- Top Toolbar -->
  <header class="topbar">
    <div class="brand">
      <span>Syn²Pre SDD Annotator</span>
      <span class="brand-pill">WEB GUI</span>
    </div>
    <select id="runSel" title="Seleziona esperimento / video"></select>
    <button class="btn" id="openCustomBtn" title="Carica video e annotations.txt locali">📂 Carica file...</button>
    <div class="spacer"></div>
    <button class="btn" id="savePngBtn" title="Scarica frame corrente in risoluzione nativa PNG">📷 Salva PNG</button>
    <button class="btn btn-primary" id="exportTxtBtn" title="Scarica annotations.txt filtrato con il valore corrente di α">⬇ Esporta annotations.txt (α)</button>
  </header>

  <!-- Main Area -->
  <main class="main">
    <section class="stage-wrap" id="stageWrap">
      <div class="stage-empty" id="stageEmpty">Caricamento esperimenti Syn²Pre SDD...</div>
      <canvas id="videoCanvas" style="display:none;"></canvas>
      <div class="stage-hud" id="stageHud" style="display:none;"></div>
    </section>

    <aside class="sidebar">
      <!-- Alpha Abruptness Filter Card -->
      <div class="card card-alpha">
        <div class="card-hdr">
          <span>Filtro Movimenti Bruschi (α)</span>
          <span class="alpha-readout" id="alphaValLbl">α = 0.00</span>
        </div>
        <input type="range" id="alphaSlider" min="0" max="1" step="0.01" value="0" />
        <div class="ticks">
          <span>0.00 (tutto)</span>
          <span class="bmax" id="bmaxLbl">Soglia B ≤ 1.00</span>
          <span>1.00 (rigido)</span>
        </div>
        <div class="hist-wrap">
          <div class="hist-cap">
            <span>Distribuzione bruscheria tracce (B)</span>
            <span id="histCountLbl">-</span>
          </div>
          <canvas id="histCanvas" width="300" height="48"></canvas>
        </div>
        <div class="preset-row" id="presetRow">
          <button class="btn btn-preset" data-alpha="0">Off</button>
          <button class="btn btn-preset" data-alpha="0.25">0.25</button>
          <button class="btn btn-preset" data-alpha="0.45">0.45</button>
          <button class="btn btn-preset" data-alpha="0.65">0.65</button>
          <button class="btn btn-preset" data-alpha="0.8">0.80</button>
        </div>
        <div class="scope-row">
          <span style="color:var(--muted);">Ambito:</span>
          <label><input type="radio" name="scope" value="track" checked /> Intera traccia</label>
          <label><input type="radio" name="scope" value="local" /> Finestra locale</label>
        </div>
        <div class="formula">
          B = 1 - exp(-(0.30·Accel + 0.25·Spike + 0.30·Turn + 0.15·Scale))<br/>
          Rimuove oggetti con bruscheria <b>B &gt; 1 - α</b> (in tempo reale).
        </div>
      </div>

      <!-- Visual Options Card -->
      <div class="card">
        <div class="card-hdr"><span>Visualizzazione &amp; Filtri</span></div>
        <div class="row-between">
          <span style="color:var(--muted);">Categoria:</span>
          <select id="catSel" style="width:165px;"></select>
        </div>
        <div class="chk-list">
          <label><input type="checkbox" id="chkGhost" checked /> Mostra rimossi da α (tratteggiati rossi)</label>
          <label><input type="checkbox" id="chkGt" /> Mostra Ground Truth (riquadri bianchi)</label>
          <label><input type="checkbox" id="chkTrails" checked /> Mostra scie traiettorie</label>
          <label><input type="checkbox" id="chkLabels" checked /> Mostra etichette categoria &amp; ID</label>
          <label><input type="checkbox" id="chkScores" checked /> Mostra indice bruscheria B sui box</label>
        </div>
      </div>

      <!-- Live Statistics Card -->
      <div class="card">
        <div class="card-hdr">
          <span>Statistiche Live (Filtro α)</span>
          <span id="gtStatusBadge" style="font-size:11px; color:var(--muted);"></span>
        </div>
        <div class="stat-line" id="frameStatsLbl">Frame: -</div>
        <div class="stat-line" id="trackStatsLbl" style="color:#93c5fd;">Tracce: -</div>
        <div class="kpi-grid" id="kpiGrid" style="display:none;">
          <div class="kpi"><div class="k-lbl">Precision</div><div class="k-val" id="kpiPrec">-</div></div>
          <div class="kpi"><div class="k-lbl">Recall</div><div class="k-val" id="kpiRec">-</div></div>
          <div class="kpi"><div class="k-lbl">F1</div><div class="k-val" id="kpiF1">-</div></div>
          <div class="kpi"><div class="k-lbl">CtrHit</div><div class="k-val" id="kpiCtr">-</div></div>
          <div class="kpi"><div class="k-lbl">IoU</div><div class="k-val" id="kpiIou">-</div></div>
          <div class="kpi"><div class="k-lbl">MOTA</div><div class="k-val" id="kpiMota">-</div></div>
        </div>
      </div>

      <!-- Category Legend -->
      <div class="card">
        <div class="card-hdr" style="margin-bottom:6px;"><span>Legenda Categorie SDD</span></div>
        <div class="legend-grid" id="legendGrid"></div>
      </div>
    </aside>
  </main>

  <!-- Bottom Playback Bar -->
  <footer class="playbar">
    <button class="btn btn-green" id="playBtn" style="min-width:86px; justify-content:center;">▶ Play</button>
    <button class="btn btn-sm" id="prev15Btn">⏮ -15</button>
    <button class="btn btn-sm" id="prev1Btn">◀ -1</button>
    <button class="btn btn-sm" id="next1Btn">+1 ▶</button>
    <button class="btn btn-sm" id="next15Btn">+15 ⏭</button>
    <div class="timeline-wrap">
      <input type="range" id="timelineSlider" min="0" max="0" step="1" value="0" />
      <span id="frameLbl">Frame 0 / 0</span>
    </div>
    <span style="font-size:12px; color:var(--muted);">Vel:</span>
    <select id="speedSel" style="width:74px;">
      <option value="0.25">0.25x</option>
      <option value="0.5">0.5x</option>
      <option value="1" selected>1.0x</option>
      <option value="2">2.0x</option>
      <option value="4">4.0x</option>
    </select>
    <span class="kbd-hint" title="Scorciatoie tastiera">Spazio: Play · ←/→: ±1 · B/F: ±15</span>
  </footer>
</div>

<!-- Custom File Loader Modal -->
<div class="modal-bg" id="customModal">
  <div class="modal">
    <h3>Carica video e annotations.txt personalizzati</h3>
    <div class="field">
      <label>Percorso video (.mov / .mp4 / .avi / .gif / .npz)</label>
      <input type="text" id="custVideo" placeholder="es. progetti/SDD/videos/little/video0/video.mov" />
    </div>
    <div class="field">
      <label>Percorso file annotations.txt (formato SDD 10 colonne)</label>
      <input type="text" id="custAnn" placeholder="es. progetti/sdd_video_annotator/results/.../annotations.txt" />
    </div>
    <div class="field">
      <label>Percorso Ground Truth annotations.txt (opzionale)</label>
      <input type="text" id="custGt" placeholder="es. progetti/SDD/annotations/little/video0/annotations.txt" />
    </div>
    <div class="modal-err" id="custErr"></div>
    <div class="modal-actions">
      <button class="btn" id="custCancelBtn">Annulla</button>
      <button class="btn btn-primary" id="custLoadBtn">Carica</button>
    </div>
  </div>
</div>

<script>
(() => {
  const MAX_W = 1280;
  let runsList = [];
  let curKey = null;
  let runData = null;          // JSON from /api/run_data
  let curPos = 0;              // index inside [0 .. runData.n_frames - 1]
  let playing = false;
  let playTimer = null;
  let metricsTimer = null;
  let frameImgCache = new Map(); // fidx -> Promise<HTMLImageElement>
  let curLoadedImg = null;
  let curLoadedFrame = -1;

  const $ = id => document.getElementById(id);
  const canvas = $('videoCanvas');
  const ctx = canvas.getContext('2d');
  const histCanvas = $('histCanvas');
  const hctx = histCanvas.getContext('2d');

  function getAlpha() { return parseFloat($('alphaSlider').value) || 0; }
  function getScope() {
    const el = document.querySelector('input[name="scope"]:checked');
    return el ? el.value : 'track';
  }
  function getBMax(alpha) {
    if (alpha <= 0) return 1.0;
    return alpha >= 1.0 ? 1e-6 : Math.max(0.0, 1.0 - alpha);
  }
  function currentFrameIdx() {
    if (!runData) return 0;
    return runData.start_frame + curPos;
  }

  function rgbStr(rgb, a = 1) {
    return a >= 1 ? `rgb(${rgb[0]},${rgb[1]},${rgb[2]})` : `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a})`;
  }

  function loadRawFrame(key, fidx) {
    const ck = key + ':' + fidx;
    if (frameImgCache.has(ck)) return frameImgCache.get(ck);
    if (frameImgCache.size > 110) {
      const firstKey = frameImgCache.keys().next().value;
      frameImgCache.delete(firstKey);
    }
    const p = new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Frame load failed'));
      const q = new URLSearchParams({ key, frame: String(fidx), max_w: String(MAX_W) });
      img.src = '/api/raw_frame.jpg?' + q.toString();
    });
    frameImgCache.set(ck, p);
    return p;
  }

  function prefetchNext(count = 3) {
    if (!runData || !curKey) return;
    for (let k = 1; k <= count; k++) {
      const nxtPos = (curPos + k) % runData.n_frames;
      loadRawFrame(curKey, runData.start_frame + nxtPos).catch(() => {});
    }
  }

  function splitRowByAlpha(row, alpha, scope) {
    // row = [tid, x1, y1, x2, y2, occ, cls_idx, b_track, b_local]
    const bVal = scope === 'local' ? row[8] : row[7];
    if (alpha <= 0) return { kept: true, bVal };
    const bMax = getBMax(alpha);
    return { kept: bVal <= bMax, bVal };
  }

  function buildTrailsUpTo(fidx, activeKeptIds) {
    const trails = new Map();
    if (!runData || activeKeptIds.size === 0) return trails;
    const lo = Math.max(runData.start_frame, fidx - 35);
    for (let f = lo; f <= fidx; f++) {
      const rows = runData.by_frame[String(f)];
      if (!rows) continue;
      for (const r of rows) {
        const tid = r[0];
        if (!activeKeptIds.has(tid)) continue;
        let pts = trails.get(tid);
        if (!pts) { pts = []; trails.set(tid, pts); }
        pts.push([0.5 * (r[1] + r[3]), 0.5 * (r[2] + r[4])]);
      }
    }
    return trails;
  }

  function drawHistogram() {
    const W = histCanvas.width, H = histCanvas.height;
    hctx.clearRect(0, 0, W, H);
    hctx.fillStyle = '#0b1220';
    hctx.fillRect(0, 0, W, H);
    if (!runData) return;

    const alpha = getAlpha();
    const bMax = getBMax(alpha);
    const tracks = Object.values(runData.track_meta);
    const nBins = 25;
    const bins = new Array(nBins).fill(0);
    let keptT = 0;
    for (const t of tracks) {
      const bi = Math.min(nBins - 1, Math.max(0, Math.floor(t.b * nBins)));
      bins[bi]++;
      if (alpha <= 0 || t.b <= bMax) keptT++;
    }
    const maxC = Math.max(1, ...bins);
    const bw = W / nBins;
    for (let i = 0; i < nBins; i++) {
      const binCenter = (i + 0.5) / nBins;
      const barH = Math.round((bins[i] / maxC) * (H - 8));
      const isKept = alpha <= 0 || binCenter <= bMax;
      hctx.fillStyle = isKept ? '#3b82f6' : 'rgba(239, 68, 68, 0.55)';
      hctx.fillRect(i * bw + 1, H - barH - 2, Math.max(2, bw - 2), barH);
    }
    // Draw vertical threshold line at 1 - alpha
    const xCut = Math.max(1, Math.min(W - 2, (1.0 - alpha) * W));
    hctx.strokeStyle = '#f87171';
    hctx.lineWidth = 2;
    hctx.beginPath();
    hctx.moveTo(xCut, 0);
    hctx.lineTo(xCut, H);
    hctx.stroke();

    $('histCountLbl').textContent = `${keptT}/${tracks.length} tracce`;
  }

  function drawOverlayOnly() {
    if (!runData || !curLoadedImg) return;
    const img = curLoadedImg;
    const fidx = curLoadedFrame;
    const cw = img.naturalWidth || img.width;
    const ch = img.naturalHeight || img.height;
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const sx = cw / Math.max(1, runData.width);
    const sy = ch / Math.max(1, runData.height);
    const sFac = Math.max(0.65, Math.min(1.25, Math.max(cw, ch) / 1100));

    ctx.drawImage(img, 0, 0, cw, ch);

    const alpha = getAlpha();
    const scope = getScope();
    const catFilter = $('catSel').value;
    const showGhost = $('chkGhost').checked;
    const showGt = $('chkGt').checked;
    const showTrails = $('chkTrails').checked;
    const showLabels = $('chkLabels').checked;
    const showScores = $('chkScores').checked;

    const rows = runData.by_frame[String(fidx)] || [];
    const kept = [];
    const removed = [];
    for (const r of rows) {
      const cname = runData.class_names[r[6]] || 'Pedestrian';
      if (catFilter !== 'ALL' && cname !== catFilter) continue;
      const sp = splitRowByAlpha(r, alpha, scope);
      if (sp.kept) kept.push({ r, bVal: sp.bVal, cname });
      else removed.push({ r, bVal: sp.bVal, cname });
    }

    // 1. Optional GT Overlay (crisp thin white boxes)
    if (showGt && runData.has_gt) {
      const grows = runData.gt_by_frame[String(fidx)] || [];
      ctx.save();
      ctx.strokeStyle = 'rgba(255,255,255,0.92)';
      ctx.lineWidth = Math.max(1.2, 1.6 * sFac);
      ctx.font = `600 ${Math.round(10 * sFac)}px ui-monospace, Consolas, monospace`;
      for (const g of grows) {
        const gname = runData.class_names[g[4]] || '';
        if (catFilter !== 'ALL' && gname !== catFilter) continue;
        const x1 = g[0] * sx, y1 = g[1] * sy, w = (g[2] - g[0]) * sx, h = (g[3] - g[1]) * sy;
        ctx.strokeRect(x1, y1, w, h);
        ctx.fillStyle = 'rgba(255,255,255,0.85)';
        ctx.fillText('GT:' + gname.slice(0, 3), x1 + 2, y1 + h - 3);
      }
      ctx.restore();
    }

    // 2. Optional Ghost Overlay (dashed crimson boxes removed by alpha)
    if (showGhost && removed.length) {
      ctx.save();
      ctx.setLineDash([6 * sFac, 5 * sFac]);
      ctx.lineWidth = Math.max(1.2, 1.5 * sFac);
      ctx.font = `600 ${Math.round(10.5 * sFac)}px ui-monospace, Consolas, monospace`;
      for (const item of removed) {
        const r = item.r;
        const x1 = r[1] * sx, y1 = r[2] * sy, w = (r[3] - r[1]) * sx, h = (r[4] - r[2]) * sy;
        ctx.fillStyle = 'rgba(190, 45, 60, 0.16)';
        ctx.fillRect(x1, y1, w, h);
        ctx.strokeStyle = 'rgba(235, 95, 110, 0.92)';
        ctx.strokeRect(x1, y1, w, h);
        if (showLabels && showScores) {
          ctx.fillStyle = 'rgba(252, 165, 165, 0.95)';
          ctx.fillText(`✕ #${r[0]} B=${item.bVal.toFixed(2)}`, x1 + 2, Math.max(12, y1 - 3));
        }
      }
      ctx.restore();
    }

    // 3. Trajectory Trails for kept objects
    if (showTrails && kept.length) {
      const keptIds = new Set(kept.map(it => it.r[0]));
      const trails = buildTrailsUpTo(fidx, keptIds);
      ctx.save();
      ctx.lineWidth = Math.max(1.5, 2.0 * sFac);
      ctx.lineJoin = 'round';
      for (const item of kept) {
        const pts = trails.get(item.r[0]);
        if (!pts || pts.length < 2) continue;
        const rgb = runData.class_colors[item.r[6]] || [255, 255, 255];
        ctx.strokeStyle = rgbStr(rgb, 0.85);
        ctx.beginPath();
        ctx.moveTo(pts[0][0] * sx, pts[0][1] * sy);
        for (let i = 1; i < pts.length; i++) {
          ctx.lineTo(pts[i][0] * sx, pts[i][1] * sy);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    // 4. Kept Object Boxes & Labels
    ctx.save();
    const boxThick = Math.max(1.8, 2.4 * sFac);
    const fontSize = Math.max(10, Math.round(11.5 * sFac));
    ctx.font = `700 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    for (const item of kept) {
      const r = item.r;
      const isOcc = r[5] !== 0;
      const rgb = isOcc ? [255, 195, 0] : (runData.class_colors[r[6]] || [255, 255, 255]);
      const x1 = r[1] * sx, y1 = r[2] * sy, w = (r[3] - r[1]) * sx, h = (r[4] - r[2]) * sy;

      ctx.fillStyle = rgbStr(rgb, 0.16);
      ctx.fillRect(x1, y1, w, h);
      ctx.strokeStyle = rgbStr(rgb, 0.98);
      ctx.lineWidth = boxThick;
      ctx.strokeRect(x1, y1, w, h);

      if (showLabels) {
        const tm = runData.track_meta[String(r[0])];
        const mtag = tm && tm.motion === 'stationary' ? 'S' : 'M';
        const occPart = isOcc ? ' OCC' : '';
        const scPart = showScores ? ` B=${item.bVal.toFixed(2)}` : '';
        const tag = `#${r[0]} ${item.cname} [${mtag}${occPart}]${scPart}`;
        const tw = ctx.measureText(tag).width;
        const padX = 5, th = fontSize + 5;
        const tx = Math.max(1, Math.min(x1, cw - tw - padX * 2 - 2));
        const ty = Math.max(th + 2, y1 - 2);
        ctx.fillStyle = 'rgba(12, 16, 24, 0.86)';
        ctx.fillRect(tx, ty - th, tw + padX * 2, th);
        ctx.strokeStyle = rgbStr(rgb, 0.9);
        ctx.lineWidth = 1;
        ctx.strokeRect(tx, ty - th, tw + padX * 2, th);
        ctx.fillStyle = rgbStr(rgb, 1);
        ctx.fillText(tag, tx + padX, ty - 4);
      }
    }
    ctx.restore();

    // Update HUD & instant frame/track stats
    $('stageHud').textContent = `${runData.key} | Frame ${fidx} (${curPos + 1}/${runData.n_frames}) | Visibili: ${kept.length} · Rimossi(α): ${removed.length}`;
    $('frameStatsLbl').textContent = `Frame ${fidx}: ${kept.length} visibili · ${removed.length} rimossi da α`;

    // Instant client-side track/row summary
    let keptTracks = 0;
    const bMax = getBMax(alpha);
    const allTracks = Object.values(runData.track_meta);
    for (const tm of allTracks) {
      if (alpha <= 0 || tm.b <= bMax) keptTracks++;
    }
    $('trackStatsLbl').textContent = `Tracce attive: ${keptTracks} / ${allTracks.length} (totale righe: ${runData.total_rows})`;
  }

  async function renderCurrentFrame() {
    if (!runData || !curKey) return;
    const fidx = currentFrameIdx();
    $('frameLbl').textContent = `Frame ${fidx} / ${runData.end_frame}`;
    $('timelineSlider').value = String(curPos);
    try {
      const img = await loadRawFrame(curKey, fidx);
      // Ignore stale frame if user scrubbed quickly
      if (currentFrameIdx() !== fidx) return;
      curLoadedImg = img;
      curLoadedFrame = fidx;
      $('stageEmpty').style.display = 'none';
      canvas.style.display = 'block';
      $('stageHud').style.display = 'block';
      drawOverlayOnly();
      if (playing) prefetchNext(3);
    } catch (_e) {
      // Transient fetch error while scrubbing
    }
  }

  function scheduleMetricsRefresh(immediate = false) {
    if (metricsTimer) clearTimeout(metricsTimer);
    if (!curKey) return;
    metricsTimer = setTimeout(async () => {
      try {
        const q = new URLSearchParams({
          key: curKey,
          alpha: getAlpha().toFixed(2),
          scope: getScope(),
        });
        const res = await fetch('/api/metrics?' + q.toString());
        if (!res.ok) return;
        const m = await res.json();
        $('trackStatsLbl').textContent = `Tracce: ${m.kept_tracks}/${m.total_tracks} · Righe: ${m.kept_rows} (−${m.removed_rows})`;
        if (m.has_gt && m.gt) {
          $('gtStatusBadge').textContent = `GT IoU≥0.3 · FP=${m.gt.fp}`;
          $('kpiGrid').style.display = 'grid';
          $('kpiPrec').textContent = m.gt.precision.toFixed(1) + '%';
          $('kpiRec').textContent = m.gt.recall.toFixed(1) + '%';
          $('kpiF1').textContent = m.gt.f1.toFixed(1) + '%';
          $('kpiCtr').textContent = m.gt.center_hit.toFixed(1) + '%';
          $('kpiIou').textContent = m.gt.mean_iou.toFixed(3);
          $('kpiMota').textContent = (m.gt.mota >= 0 ? '+' : '') + m.gt.mota.toFixed(1) + '%';
        } else {
          $('gtStatusBadge').textContent = 'GT non caricato';
          $('kpiGrid').style.display = 'none';
        }
      } catch (_e) {}
    }, immediate ? 10 : 140);
  }

  function updateAlphaUI(val, triggerMetrics = true) {
    const a = Math.max(0, Math.min(1, parseFloat(val) || 0));
    $('alphaSlider').value = a.toFixed(2);
    $('alphaValLbl').textContent = `α = ${a.toFixed(2)}`;
    $('bmaxLbl').textContent = `Soglia B ≤ ${Math.max(0, 1 - a).toFixed(2)}`;
    document.querySelectorAll('.btn-preset').forEach(b => {
      b.classList.toggle('active', Math.abs(parseFloat(b.dataset.alpha) - a) < 0.005);
    });
    drawHistogram();
    drawOverlayOnly();
    if (triggerMetrics) scheduleMetricsRefresh(false);
  }

  async function selectRun(key) {
    stopPlay();
    curKey = key;
    curLoadedImg = null;
    curLoadedFrame = -1;
    $('stageEmpty').textContent = `Caricamento ${key}...`;
    $('stageEmpty').style.display = 'block';
    canvas.style.display = 'none';
    $('stageHud').style.display = 'none';

    const res = await fetch('/api/run_data?' + new URLSearchParams({ key }).toString());
    if (!res.ok) {
      $('stageEmpty').textContent = `Errore caricamento run: ${key}`;
      return;
    }
    runData = await res.json();
    curPos = 0;

    // Populate timeline
    const tl = $('timelineSlider');
    tl.min = '0';
    tl.max = String(Math.max(0, runData.n_frames - 1));
    tl.value = '0';

    // Populate category dropdown & legend once
    const catSel = $('catSel');
    const prevCat = catSel.value || 'ALL';
    catSel.innerHTML = '<option value="ALL">ALL (tutte)</option>';
    runData.class_names.forEach(c => {
      const opt = document.createElement('option');
      opt.value = c; opt.textContent = c;
      catSel.appendChild(opt);
    });
    catSel.value = runData.class_names.includes(prevCat) ? prevCat : 'ALL';

    const leg = $('legendGrid');
    leg.innerHTML = '';
    runData.class_names.forEach((c, i) => {
      const div = document.createElement('div');
      div.className = 'leg-item';
      div.innerHTML = `<span class="swatch" style="background:${rgbStr(runData.class_colors[i])};"></span><span>${c}</span>`;
      leg.appendChild(div);
    });

    drawHistogram();
    await renderCurrentFrame();
    prefetchNext(4);
    scheduleMetricsRefresh(true);
  }

  function step(delta) {
    if (!runData) return;
    stopPlay();
    curPos = Math.max(0, Math.min(runData.n_frames - 1, curPos + delta));
    renderCurrentFrame();
  }

  function togglePlay() {
    if (playing) { stopPlay(); return; }
    if (!runData) return;
    playing = true;
    $('playBtn').textContent = '⏸ Pause';
    $('playBtn').style.background = '#b45309';
    tickPlay();
  }

  function stopPlay() {
    playing = false;
    $('playBtn').textContent = '▶ Play';
    $('playBtn').style.background = '#15803d';
    if (playTimer) { clearTimeout(playTimer); playTimer = null; }
  }

  async function tickPlay() {
    if (!playing || !runData) return;
    const t0 = performance.now();
    await renderCurrentFrame();
    if (!playing) return;
    const spd = parseFloat($('speedSel').value) || 1.0;
    const targetMs = Math.max(16, (1000 / Math.max(5, runData.fps)) / spd);
    curPos = (curPos + 1) % runData.n_frames;
    const wait = Math.max(4, targetMs - (performance.now() - t0));
    playTimer = setTimeout(tickPlay, wait);
  }

  function populateRunDropdown(selectKey) {
    const sel = $('runSel');
    sel.innerHTML = '';
    for (const r of runsList) {
      const opt = document.createElement('option');
      opt.value = r.key;
      opt.textContent = r.badge ? `${r.key}  [${r.badge}]` : r.key;
      sel.appendChild(opt);
    }
    if (selectKey && runsList.some(r => r.key === selectKey)) {
      sel.value = selectKey;
    }
  }

  async function init() {
    const res = await fetch('/api/runs');
    const data = await res.json();
    runsList = data.runs || [];
    populateRunDropdown(data.initial_run_key);
    updateAlphaUI(data.initial_alpha || 0, false);

    // Event wiring
    $('runSel').onchange = () => selectRun($('runSel').value);
    $('alphaSlider').oninput = () => updateAlphaUI($('alphaSlider').value, true);
    document.querySelectorAll('.btn-preset').forEach(btn => {
      btn.onclick = () => updateAlphaUI(btn.dataset.alpha, true);
    });
    document.querySelectorAll('input[name="scope"]').forEach(rb => {
      rb.onchange = () => { drawOverlayOnly(); scheduleMetricsRefresh(true); };
    });
    ['catSel', 'chkGhost', 'chkGt', 'chkTrails', 'chkLabels', 'chkScores'].forEach(id => {
      $(id).onchange = () => drawOverlayOnly();
    });
    $('timelineSlider').oninput = () => {
      stopPlay();
      curPos = parseInt($('timelineSlider').value, 10) || 0;
      renderCurrentFrame();
    };
    $('playBtn').onclick = togglePlay;
    $('prev1Btn').onclick = () => step(-1);
    $('next1Btn').onclick = () => step(1);
    $('prev15Btn').onclick = () => step(-15);
    $('next15Btn').onclick = () => step(15);

    $('exportTxtBtn').onclick = () => {
      if (!curKey) return;
      const q = new URLSearchParams({
        key: curKey,
        alpha: getAlpha().toFixed(2),
        scope: getScope(),
      });
      window.location.href = '/api/export_annotations?' + q.toString();
    };
    $('savePngBtn').onclick = () => {
      if (!curKey || !runData) return;
      const q = new URLSearchParams({
        key: curKey,
        frame: String(currentFrameIdx()),
        alpha: getAlpha().toFixed(2),
        scope: getScope(),
        cat: $('catSel').value,
        ghost: $('chkGhost').checked ? '1' : '0',
        gt: $('chkGt').checked ? '1' : '0',
        trails: $('chkTrails').checked ? '1' : '0',
        labels: $('chkLabels').checked ? '1' : '0',
        scores: $('chkScores').checked ? '1' : '0',
      });
      window.location.href = '/api/export_png?' + q.toString();
    };

    // Custom file loader modal
    $('openCustomBtn').onclick = () => {
      $('custErr').textContent = '';
      if (runData) {
        $('custVideo').value = runData.video_path || '';
        $('custAnn').value = runData.annotations_path || '';
        $('custGt').value = runData.gt_path || '';
      }
      $('customModal').classList.add('open');
    };
    $('custCancelBtn').onclick = () => $('customModal').classList.remove('open');
    $('customModal').onclick = e => { if (e.target === $('customModal')) $('customModal').classList.remove('open'); };
    $('custLoadBtn').onclick = async () => {
      $('custErr').textContent = '';
      const payload = {
        video: $('custVideo').value.trim(),
        annotations: $('custAnn').value.trim(),
        gt: $('custGt').value.trim(),
      };
      try {
        const r = await fetch('/api/load_custom', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const j = await r.json();
        if (!r.ok) { $('custErr').textContent = j.error || 'Errore caricamento'; return; }
        runsList = j.runs || runsList;
        populateRunDropdown(j.key);
        $('customModal').classList.remove('open');
        await selectRun(j.key);
      } catch (err) {
        $('custErr').textContent = String(err);
      }
    };

    // Keyboard shortcuts
    window.addEventListener('keydown', e => {
      if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT')) return;
      if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
      else if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') { e.preventDefault(); step(-1); }
      else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') { e.preventDefault(); step(1); }
      else if (e.key === 'b' || e.key === 'B') { e.preventDefault(); step(-15); }
      else if (e.key === 'f' || e.key === 'F') { e.preventDefault(); step(15); }
      else if (e.key === 'g' || e.key === 'G') { $('chkGhost').checked = !$('chkGhost').checked; drawOverlayOnly(); }
      else if (e.key === 't' || e.key === 'T') { $('chkGt').checked = !$('chkGt').checked; drawOverlayOnly(); }
    });

    if (runsList.length) {
      await selectRun($('runSel').value || runsList[0].key);
    } else {
      $('stageEmpty').textContent = 'Nessun risultato trovato in results/. Usa "Carica file..." in alto.';
    }
  }

  init();
})();
</script>
</body>
</html>
"""


def create_web_server(
    discovered_runs: Sequence[DiscoveredRun],
    *,
    host: str = "127.0.0.1",
    port: int = 8790,
    initial_video: Path | None = None,
    initial_annotations: Path | None = None,
    initial_gt: Path | None = None,
    initial_run_key: str | None = None,
    initial_alpha: float = 0.0,
) -> tuple[ThreadingHTTPServer, WebAnnotatorState]:
    """Create the HTTP server and state object for the interactive Web GUI."""
    from annotator_gui import render_gui_frame

    state = WebAnnotatorState(
        discovered_runs,
        initial_video=initial_video,
        initial_annotations=initial_annotations,
        initial_gt=initial_gt,
        initial_run_key=initial_run_key,
        initial_alpha=initial_alpha,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_bytes(
            self,
            code: int,
            content_type: str,
            data: bytes,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, code: int, obj: dict) -> None:
            self._send_bytes(code, "application/json; charset=utf-8", json.dumps(obj).encode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._send_bytes(200, "text/html; charset=utf-8", _WEB_GUI_HTML.encode("utf-8"))
                return

            if path == "/api/runs":
                self._send_json(200, state.list_runs_payload())
                return

            if path == "/api/run_data":
                key = qs.get("key", [""])[0]
                try:
                    bundle = state.get_bundle(key)
                    self._send_bytes(200, "application/json; charset=utf-8", bundle.get_run_data_json())
                except KeyError:
                    self._send_json(404, {"error": f"Run non trovato: {key}"})
                return

            if path == "/api/raw_frame.jpg":
                key = qs.get("key", [""])[0]
                fidx = int(qs.get("frame", ["0"])[0])
                max_w = int(qs.get("max_w", ["1280"])[0])
                try:
                    bundle = state.get_bundle(key)
                except KeyError:
                    self._send_json(404, {"error": f"Run non trovato: {key}"})
                    return
                jpg = bundle.get_raw_jpeg(fidx, max_w=max_w)
                if jpg is None:
                    self._send_json(404, {"error": f"Frame {fidx} non leggibile"})
                    return
                self._send_bytes(
                    200,
                    "image/jpeg",
                    jpg,
                    extra_headers={"Cache-Control": "public, max-age=3600"},
                )
                return

            if path == "/api/metrics":
                key = qs.get("key", [""])[0]
                alpha = float(qs.get("alpha", ["0.0"])[0])
                scope = qs.get("scope", ["track"])[0]
                try:
                    bundle = state.get_bundle(key)
                    self._send_json(200, bundle.compute_metrics(alpha, scope))
                except KeyError:
                    self._send_json(404, {"error": f"Run non trovato: {key}"})
                return

            if path == "/api/export_annotations":
                key = qs.get("key", [""])[0]
                alpha = float(qs.get("alpha", ["0.0"])[0])
                scope = qs.get("scope", ["track"])[0]
                try:
                    bundle = state.get_bundle(key)
                except KeyError:
                    self._send_json(404, {"error": f"Run non trovato: {key}"})
                    return
                txt = bundle.export_annotations_text(alpha, scope).encode("utf-8")
                fname = f"annotations_alpha_{alpha:.2f}_{scope}.txt"
                self._send_bytes(
                    200,
                    "text/plain; charset=utf-8",
                    txt,
                    extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'},
                )
                return

            if path == "/api/export_png":
                key = qs.get("key", [""])[0]
                fidx = int(qs.get("frame", ["0"])[0])
                alpha = float(qs.get("alpha", ["0.0"])[0])
                scope = "local" if qs.get("scope", ["track"])[0] == "local" else "track"
                cat = qs.get("cat", ["ALL"])[0]
                show_ghost = qs.get("ghost", ["1"])[0] == "1"
                show_gt = qs.get("gt", ["0"])[0] == "1"
                show_trails = qs.get("trails", ["1"])[0] == "1"
                show_labels = qs.get("labels", ["1"])[0] == "1"
                show_scores = qs.get("scores", ["1"])[0] == "1"
                try:
                    bundle = state.get_bundle(key)
                except KeyError:
                    self._send_json(404, {"error": f"Run non trovato: {key}"})
                    return
                fr = bundle.read_raw_rgb(fidx)
                if fr is None:
                    self._send_json(404, {"error": f"Frame {fidx} non leggibile"})
                    return
                rows_f = bundle.by_frame.get(fidx, [])
                kept, removed = filter_annotations_by_alpha(rows_f, bundle.abrupt_stats, alpha, mode=scope)
                trails: dict[int, list[tuple[float, float]]] = {}
                if show_trails and kept:
                    kept_ids = {r.track_id for r in kept}
                    lo = max(bundle.frame_range[0], fidx - 35)
                    for f_prev in range(lo, fidx + 1):
                        for rp in bundle.by_frame.get(f_prev, ()):
                            if rp.track_id in kept_ids:
                                trails.setdefault(rp.track_id, []).append((rp.cx, rp.cy))
                rendered = render_gui_frame(
                    fr,
                    kept,
                    removed,
                    stats=bundle.abrupt_stats,
                    track_motion=bundle.track_motion,
                    trails=trails if show_trails else None,
                    gt_rows=bundle.gt_by_frame.get(fidx, ()) if show_gt else None,
                    alpha=alpha,
                    filter_mode=scope,
                    show_ghost=show_ghost,
                    show_gt=show_gt,
                    show_trails=show_trails,
                    show_labels=show_labels,
                    show_scores=show_scores,
                    category_filter=cat,
                )
                buf = io.BytesIO()
                Image.fromarray(rendered).save(buf, format="PNG")
                png = buf.getvalue()
                fname = f"frame_{fidx:06d}_alpha_{alpha:.2f}.png"
                self._send_bytes(
                    200,
                    "image/png",
                    png,
                    extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'},
                )
                return

            self._send_json(404, {"error": "Endpoint non trovato"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/load_custom":
                self._send_json(404, {"error": "Endpoint non trovato"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                key = state.register_custom(
                    body.get("video", ""),
                    body.get("annotations", ""),
                    body.get("gt") or None,
                )
                payload = state.list_runs_payload()
                payload["key"] = key
                self._send_json(200, payload)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    server = ThreadingHTTPServer((host, int(port)), Handler)
    return server, state


def run_web_gui(
    discovered_runs: Sequence[DiscoveredRun],
    *,
    host: str = "127.0.0.1",
    port: int = 8790,
    open_browser: bool = True,
    initial_video: Path | None = None,
    initial_annotations: Path | None = None,
    initial_gt: Path | None = None,
    initial_run_key: str | None = None,
    initial_alpha: float = 0.0,
) -> None:
    """Start the local Web GUI server and open it in the default web browser."""
    server, state = create_web_server(
        discovered_runs,
        host=host,
        port=port,
        initial_video=initial_video,
        initial_annotations=initial_annotations,
        initial_gt=initial_gt,
        initial_run_key=initial_run_key,
        initial_alpha=initial_alpha,
    )
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"[Syn2Pre Web GUI] Server attivo su {url} ({len(state.runs)} risultati trovati) — Ctrl+C per fermare")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Syn2Pre Web GUI] Chiusura server...")
    finally:
        server.server_close()
        state.close()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Avvia la Web GUI interattiva di Syn²Pre SDD Annotator.")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--result", type=str, default=None)
    p.add_argument("--mode", type=str, default=None)
    p.add_argument("--video", type=str, default=None)
    p.add_argument("--annotations", type=str, default=None)
    p.add_argument("--gt", type=str, default=None)
    p.add_argument("--alpha", type=float, default=0.0)
    args = p.parse_args()

    runs = discover_results()
    init_key = None
    if args.result:
        rname = Path(args.result).name
        if args.mode:
            cand = f"{rname}/{args.mode}"
            if any(r.key == cand for r in runs):
                init_key = cand
        if init_key is None:
            match = next((r for r in runs if r.experiment_name == rname), None)
            if match is not None:
                init_key = match.key

    run_web_gui(
        runs,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        initial_video=Path(args.video) if args.video else None,
        initial_annotations=Path(args.annotations) if args.annotations else None,
        initial_gt=Path(args.gt) if args.gt else None,
        initial_run_key=init_key,
        initial_alpha=args.alpha,
    )
