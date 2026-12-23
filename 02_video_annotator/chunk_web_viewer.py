"""Interactive Web Viewer for Parallel Chunk-Based & Color-Invariant Syn²Pre SDD Annotations.

Zero external web dependencies (pure Python stdlib ``ThreadingHTTPServer`` + HTML5 Canvas):
- Auto-discovers all chunk benchmarks (32x32, 64x64, 96x96, 128x128, 256x256, multi-scale),
  color-invariance benchmarks, and custom ``annotate_chunked.py`` outputs.
- **Interactive Uncertainty Filter Slider (``U_max`` in ``0.00 -> 1.00``)**:
  * Computes native Syn²Pre Epistemic (OOD ``res["energy"]``), Aleatoric (``1 - p_object`` +
    Shannon class entropy), and Temporal (occlusion + abruptness + fragility) uncertainty.
  * Real-time 60 FPS removal of uncertain objects on canvas, dashed red **Ghost View** of
    removed objects, live uncertainty distribution histogram with cutoff bar, certainty-scaled
    opacity, live recomputed exact SDD Ground-Truth metrics, and filtered ``annotations.txt``
    export!
- Live client-side HTML5 Canvas rendering of predicted boxes, Ground Truth overlay,
  exact overlapping **Chunk Grid Overlay**, and **Live Color-Invariance Split-Screen**.

Usage:
  python progetti/sdd_video_annotator/chunk_web_viewer.py --port 8795
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import urllib.parse
import webbrowser
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.color_preprocess import (  # noqa: E402
    PERTURBATION_MODES,
    PREPROCESS_METHODS,
    apply_color_perturbation,
    preprocess_frame,
)
from src.evaluation import evaluate_annotations  # noqa: E402
from src.sdd_format import (  # noqa: E402
    CLASS_COLORS,
    CLASS_NAMES,
    CLASS_TO_IDX,
    AnnotationRow,
    build_track_motion_map,
    discover_sdd_videos,
    group_by_frame,
    read_annotations,
)
from src.spectral_syn2pre import compute_object_spectrum_preview  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402
from src.uncertainty import (  # noqa: E402
    UNCERTAINTY_MODES,
    TrackUncertainty,
    compute_track_uncertainties,
    filter_rows_by_uncertainty,
)
from src.video_io import VideoReader  # noqa: E402


# ---------------------------------------------------------------------------
# Discovery of Chunk & Color-Invariance Annotated Runs
# ---------------------------------------------------------------------------

@dataclass
class ChunkRunEntry:
    """Metadata for one discovered chunked or color-invariance annotated run."""

    key: str
    group: str
    label: str
    video_key: str
    video_path: Path
    annotations_path: Path
    gt_path: Path | None
    mp4_path: Path | None
    model_path: Path | None
    chunk_sizes: list[int]
    overlap_frac: float
    preprocess_method: str
    perturbation: str
    scan_mode: str
    parallel_backend: str
    n_workers: int
    frame_range: tuple[int, int] | None
    run_stats: dict[str, Any]
    evaluation: dict[str, Any]


def _resolve_gt_for_video(video_path: Path, sdd_map: dict[str, Path]) -> tuple[str, Path | None]:
    parts = video_path.parts
    for i in range(len(parts) - 2):
        cand_key = f"{parts[i]}/{parts[i + 1]}"
        if cand_key in sdd_map:
            return cand_key, sdd_map[cand_key]
    return video_path.parent.name, None


def _resolve_path_maybe_rel(p_str: str | None) -> Path | None:
    if not p_str:
        return None
    p = Path(p_str)
    if p.exists():
        return p
    norm = p_str.replace("\\", "/")
    if "progetti/sdd_video_annotator/" in norm:
        tail = norm.split("progetti/sdd_video_annotator/", 1)[1]
        cand = PROJ_DIR / tail
        if cand.exists():
            return cand
    ws_root = PROJ_DIR.parents[2]
    p2 = ws_root / p_str
    if p2.exists():
        return p2
    p3 = PROJ_DIR / p_str
    if p3.exists():
        return p3
    return None


def discover_chunk_runs(
    results_dir: Path | None = None,
    sdd_root: Path | None = None,
) -> list[ChunkRunEntry]:
    """Discover all chunked & color-invariance annotated runs under ``results_dir``."""
    res_dir = results_dir or (PROJ_DIR / "results")
    sdd_dir = sdd_root or (PROJ_DIR.parents[1] / "SDD")

    sdd_gt_map: dict[str, Path] = {}
    if sdd_dir.exists():
        try:
            for e in discover_sdd_videos(sdd_dir):
                if e.annotations_path is not None and e.annotations_path.is_file():
                    sdd_gt_map[e.key] = e.annotations_path
        except Exception:
            pass

    entries: list[ChunkRunEntry] = []
    seen_keys: set[str] = set()
    if not res_dir.exists():
        return entries

    def _add_from_bundle(
        *,
        group: str,
        label: str,
        run_d: dict[str, Any],
        ev_d: dict[str, Any],
        test_video_hint: str | None = None,
        model_path_hint: str | None = None,
    ) -> None:
        ann_p = _resolve_path_maybe_rel(run_d.get("annotations_path"))
        vid_p = _resolve_path_maybe_rel(run_d.get("video_source"))
        if ann_p is None or vid_p is None:
            return
        key = f"{group}/{label}"
        if key in seen_keys:
            return
        seen_keys.add(key)

        vkey, gt_p = _resolve_gt_for_video(vid_p, sdd_gt_map)
        if test_video_hint and test_video_hint in sdd_gt_map:
            vkey = test_video_hint
            gt_p = sdd_gt_map[test_video_hint]

        mp4_p = _resolve_path_maybe_rel(run_d.get("annotated_video_path"))
        if mp4_p is None:
            mp4s = sorted(ann_p.parent.glob("*.mp4"))
            mp4_p = mp4s[0] if mp4s else None

        mod_p = _resolve_path_maybe_rel(model_path_hint)
        if mod_p is None and run_d.get("input_domain") == "sharp_diff":
            cand = PROJ_DIR / "checkpoints" / "sdd_real_sharp_strict.json"
            if cand.is_file():
                mod_p = cand

        fr = run_d.get("frame_range")
        fr_t = (int(fr[0]), int(fr[1])) if isinstance(fr, list) and len(fr) == 2 else None
        cs_raw = run_d.get("chunk_sizes")
        chunk_sizes = [int(c) for c in cs_raw] if isinstance(cs_raw, list) and cs_raw else []

        entries.append(
            ChunkRunEntry(
                key=key,
                group=group,
                label=label,
                video_key=vkey,
                video_path=vid_p,
                annotations_path=ann_p,
                gt_path=gt_p,
                mp4_path=mp4_p,
                model_path=mod_p,
                chunk_sizes=chunk_sizes,
                overlap_frac=float(run_d.get("overlap_frac", 0.25)),
                preprocess_method=str(run_d.get("preprocess_method", "raw_rgb")),
                perturbation=str(run_d.get("test_color_perturbation", "none")),
                scan_mode=str(run_d.get("scan_mode", run_d.get("mode", "chunk_sharp"))),
                parallel_backend=str(run_d.get("parallel_backend", "sequential")),
                n_workers=int(run_d.get("n_workers", 1)),
                frame_range=fr_t,
                run_stats=run_d,
                evaluation=ev_d or {},
            )
        )

    for exp_json in sorted(res_dir.glob("*/experiment_results.json")):
        group = exp_json.parent.name
        gl = group.lower()
        if not ("spectral" in gl or "chunk" in gl or "color" in gl):
            continue
        try:
            data = json.loads(exp_json.read_text(encoding="utf-8"))
        except Exception:
            continue

        test_vid = data.get("test_video")
        model_hint = data.get("model")
        if isinstance(data.get("modes"), dict):
            for mname, bundle in data["modes"].items():
                if isinstance(bundle, dict) and "run" in bundle:
                    _add_from_bundle(
                        group=group,
                        label=mname,
                        run_d=bundle["run"],
                        ev_d=bundle.get("evaluation", {}),
                        test_video_hint=test_vid,
                        model_path_hint=model_hint,
                    )
        if isinstance(data.get("parallel_benchmark"), dict):
            for pname, bundle in data["parallel_benchmark"].items():
                if isinstance(bundle, dict) and "run" in bundle:
                    _add_from_bundle(
                        group=f"{group} (parallel)",
                        label=pname,
                        run_d=bundle["run"],
                        ev_d=bundle.get("evaluation", {}),
                        test_video_hint=test_vid,
                        model_path_hint=model_hint,
                    )
        if isinstance(data.get("real_sdd_benchmark"), dict):
            for method, mdict in data["real_sdd_benchmark"].items():
                cve = mdict.get("chunk_video_eval", {}) if isinstance(mdict, dict) else {}
                ckpt_hint = mdict.get("checkpoint") if isinstance(mdict, dict) else None
                for pert, bundle in cve.items():
                    if isinstance(bundle, dict) and "run" in bundle:
                        _add_from_bundle(
                            group=group,
                            label=f"{method} | {pert}",
                            run_d=bundle["run"],
                            ev_d=bundle.get("evaluation", {}),
                            test_video_hint=test_vid,
                            model_path_hint=ckpt_hint,
                        )

    for sum_json in sorted(res_dir.glob("*/run_summary.json")):
        group = sum_json.parent.name
        try:
            data = json.loads(sum_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data.get("run"), dict) and "chunk_sizes" in data["run"]:
            _add_from_bundle(
                group=group,
                label="chunk_run",
                run_d=data["run"],
                ev_d=data.get("evaluation", {}),
            )

    def _sort_key(e: ChunkRunEntry) -> tuple[int, str, float, str]:
        g = e.group.lower()
        ov = e.evaluation.get("overall", {}) if isinstance(e.evaluation, dict) else {}
        f1 = float(ov.get("f1", 0.0)) if ov else 0.0
        is_best_spec = 0 if "harmonic_fisher" in e.label.lower() and "cool" not in e.label.lower() and "hue" not in e.label.lower() else 1
        if "spectral_benchmark" in g:
            pri = 0
        elif "chunk_benchmark_little" in g and "parallel" not in g:
            pri = 1
        elif "chunk_benchmark_quad" in g and "parallel" not in g:
            pri = 2
        elif "color_invariance" in g:
            pri = 3
        else:
            pri = 4
        return (pri, e.group, is_best_spec, -f1, e.label)

    entries.sort(key=_sort_key)
    return entries


# ---------------------------------------------------------------------------
# Thread-Safe Loaded Run Bundle (Frames + Preprocessed Views + Uncertainty)
# ---------------------------------------------------------------------------

class _LoadedChunkRun:
    """Thread-safe video reader, LRU frame cache, annotations, and Syn²Pre uncertainty."""

    def __init__(self, entry: ChunkRunEntry, model: Syn2PreSDDModel | None = None) -> None:
        self.entry = entry
        self.lock = threading.Lock()
        self.reader = VideoReader(entry.video_path)
        self.width = int(self.reader.meta.width)
        self.height = int(self.reader.meta.height)
        self.fps = float(self.reader.meta.fps or 30.0)
        self.total_frames = int(self.reader.meta.frame_count)

        self.rows: list[AnnotationRow] = read_annotations(entry.annotations_path, keep_lost=False)
        self.by_frame: dict[int, list[AnnotationRow]] = group_by_frame(self.rows, include_lost=False)
        self.track_motion: dict[int, str] = build_track_motion_map(self.rows)

        if entry.gt_path is not None and entry.gt_path.is_file():
            self.gt_rows: list[AnnotationRow] = read_annotations(entry.gt_path, keep_lost=False)
            self.gt_by_frame: dict[int, list[AnnotationRow]] = group_by_frame(self.gt_rows, include_lost=False)
        else:
            self.gt_rows = []
            self.gt_by_frame = {}

        if entry.frame_range is not None:
            s_f, e_f = entry.frame_range
        elif self.by_frame:
            s_f, e_f = min(self.by_frame.keys()), max(self.by_frame.keys())
        else:
            s_f, e_f = 0, max(0, min(self.total_frames - 1, 200))
        if self.total_frames > 0:
            s_f = max(0, min(s_f, self.total_frames - 1))
            e_f = max(s_f, min(e_f, self.total_frames - 1))
        self.frame_range = (s_f, e_f)

        # Load cached or compute live Syn²Pre epistemic/aleatoric/temporal uncertainty per track
        self.uncertainties: dict[int, TrackUncertainty] = self._load_or_compute_uncertainties(model)

        self._raw_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._jpeg_cache: OrderedDict[tuple[int, str, str, int], bytes] = OrderedDict()
        self._run_data_bytes: bytes | None = None

    def _load_or_compute_uncertainties(self, model: Syn2PreSDDModel | None) -> dict[int, TrackUncertainty]:
        cache_p = self.entry.annotations_path.parent / "uncertainty_syn2pre.json"
        if cache_p.is_file():
            try:
                raw = json.loads(cache_p.read_text(encoding="utf-8"))
                if raw.get("n_rows") == len(self.rows) and isinstance(raw.get("tracks"), dict):
                    return {int(k): TrackUncertainty.from_dict(v) for k, v in raw["tracks"].items()}
            except Exception:
                pass

        prep_for_u = (
            "canonical_struct"
            if self.entry.preprocess_method.startswith("spectral:")
            else (self.entry.preprocess_method if self.entry.preprocess_method in PREPROCESS_METHODS else "raw_rgb")
        )
        umap = compute_track_uncertainties(
            self.rows,
            video_path=self.entry.video_path,
            model=model,
            preprocess_method=prep_for_u,
            perturbation=self.entry.perturbation,
            max_eval_frames=8,
        )
        try:
            payload = {
                "n_rows": len(self.rows),
                "has_syn2pre": any(u.has_syn2pre for u in umap.values()),
                "tracks": {str(k): v.to_dict() for k, v in umap.items()},
            }
            cache_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass
        return umap

    def _read_raw_frame(self, fidx: int) -> np.ndarray | None:
        cached = self._raw_cache.get(fidx)
        if cached is not None:
            self._raw_cache.move_to_end(fidx)
            return cached
        fr = self.reader.read_frame(int(fidx))
        if fr is None:
            return None
        self._raw_cache[fidx] = fr
        if len(self._raw_cache) > 32:
            self._raw_cache.popitem(last=False)
        return fr

    def get_frame_jpeg(
        self,
        fidx: int,
        *,
        view: str = "raw_rgb",
        perturb: str = "none",
        max_w: int = 1280,
        quality: int = 84,
    ) -> bytes | None:
        v = view if view in PREPROCESS_METHODS else "raw_rgb"
        p = perturb if perturb in PERTURBATION_MODES else "none"
        ck = (int(fidx), v, p, int(max_w))
        with self.lock:
            cached = self._jpeg_cache.get(ck)
            if cached is not None:
                self._jpeg_cache.move_to_end(ck)
                return cached
            fr = self._read_raw_frame(int(fidx))
            if fr is None:
                return None
            arr = fr
            if max_w > 0 and arr.shape[1] > max_w:
                nh = max(1, int(round(arr.shape[0] * float(max_w) / float(arr.shape[1]))))
                arr = np.asarray(Image.fromarray(arr).resize((max_w, nh), Image.BILINEAR), dtype=np.uint8)
            if p != "none":
                arr = apply_color_perturbation(arr, p)
            if v != "raw_rgb":
                arr = preprocess_frame(arr, method=v)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
            jpg = buf.getvalue()
            self._jpeg_cache[ck] = jpg
            if len(self._jpeg_cache) > 128:
                self._jpeg_cache.popitem(last=False)
            return jpg

    def get_box_spectrum(
        self,
        fidx: int,
        box: tuple[float, float, float, float],
        *,
        perturb: str = "none",
    ) -> dict[str, Any] | None:
        p = perturb if perturb in PERTURBATION_MODES else "none"
        with self.lock:
            fr = self._read_raw_frame(int(fidx))
            if fr is None:
                return None
            arr = apply_color_perturbation(fr, p) if p != "none" else fr
        return compute_object_spectrum_preview(arr, box)

    def compute_filtered_metrics(self, u_max: float = 1.0, u_mode: str = "combined") -> dict[str, Any]:
        mode_clean = u_mode if u_mode in UNCERTAINTY_MODES else "combined"
        thr = float(np.clip(u_max, 0.0, 1.0))
        kept, removed = filter_rows_by_uncertainty(self.rows, self.uncertainties, u_max=thr, mode=mode_clean)
        kept_tids = {r.track_id for r in kept}
        total_tracks = len(self.uncertainties)
        out: dict[str, Any] = {
            "u_max": round(thr, 4),
            "u_mode": mode_clean,
            "kept_rows": len(kept),
            "removed_rows": len(removed),
            "kept_tracks": len(kept_tids),
            "removed_tracks": max(0, total_tracks - len(kept_tids)),
            "total_tracks": total_tracks,
            "has_gt": len(self.gt_rows) > 0,
        }
        if self.gt_rows:
            ev = evaluate_annotations(
                self.gt_rows,
                kept,
                iou_thresh=0.30,
                frame_range=self.frame_range,
            )
            out["overall"] = ev["overall"]
        return out

    def format_filtered_sdd_text(self, u_max: float = 1.0, u_mode: str = "combined") -> bytes:
        mode_clean = u_mode if u_mode in UNCERTAINTY_MODES else "combined"
        kept, _ = filter_rows_by_uncertainty(self.rows, self.uncertainties, u_max=u_max, mode=mode_clean)
        kept.sort(key=lambda r: (r.track_id, r.frame))
        txt = "".join(r.to_sdd_line() + "\n" for r in kept)
        return txt.encode("utf-8")

    def get_run_data_json(self) -> bytes:
        with self.lock:
            if self._run_data_bytes is not None:
                return self._run_data_bytes
            s_f, e_f = self.frame_range
            by_f_out: dict[str, list[list[int]]] = {}
            for f in range(s_f, e_f + 1):
                rows_f = self.by_frame.get(f)
                if not rows_f:
                    continue
                by_f_out[str(f)] = [
                    [
                        int(r.track_id),
                        int(r.xmin),
                        int(r.ymin),
                        int(r.xmax),
                        int(r.ymax),
                        int(r.occluded),
                        int(CLASS_TO_IDX.get(r.label, 0)),
                    ]
                    for r in rows_f
                ]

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

            track_info: dict[str, dict[str, Any]] = {}
            for r in self.rows:
                tk = str(r.track_id)
                if tk not in track_info:
                    track_info[tk] = {
                        "id": int(r.track_id),
                        "label": r.label,
                        "motion": self.track_motion.get(r.track_id, "moving"),
                        "start": int(r.frame),
                        "end": int(r.frame),
                        "count": 1,
                    }
                else:
                    ti = track_info[tk]
                    ti["start"] = min(ti["start"], int(r.frame))
                    ti["end"] = max(ti["end"], int(r.frame))
                    ti["count"] += 1

            unc_out = {str(tid): u.to_dict() for tid, u in self.uncertainties.items()}
            has_syn2pre_u = any(u.has_syn2pre for u in self.uncertainties.values())

            payload = {
                "key": self.entry.key,
                "group": self.entry.group,
                "label": self.entry.label,
                "video_key": self.entry.video_key,
                "width": self.width,
                "height": self.height,
                "fps": round(self.fps, 2),
                "start_frame": s_f,
                "end_frame": e_f,
                "n_frames": e_f - s_f + 1,
                "has_gt": self.entry.gt_path is not None,
                "has_mp4": self.entry.mp4_path is not None and self.entry.mp4_path.is_file(),
                "has_syn2pre_uncertainty": has_syn2pre_u,
                "chunk_sizes": self.entry.chunk_sizes,
                "overlap_frac": self.entry.overlap_frac,
                "preprocess_method": self.entry.preprocess_method,
                "perturbation": self.entry.perturbation,
                "scan_mode": self.entry.scan_mode,
                "parallel_backend": self.entry.parallel_backend,
                "n_workers": self.entry.n_workers,
                "video_path": str(self.entry.video_path),
                "annotations_path": str(self.entry.annotations_path),
                "gt_path": str(self.entry.gt_path) if self.entry.gt_path else None,
                "class_names": list(CLASS_NAMES),
                "class_colors": [list(CLASS_COLORS[c]) for c in CLASS_NAMES],
                "total_rows": len(self.rows),
                "total_tracks": len(track_info),
                "tracks": track_info,
                "track_uncertainty": unc_out,
                "by_frame": by_f_out,
                "gt_by_frame": gt_out,
                "run_stats": self.entry.run_stats,
                "evaluation": self.entry.evaluation,
            }
            self._run_data_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            return self._run_data_bytes

    def close(self) -> None:
        with self.lock:
            self.reader.close()


# ---------------------------------------------------------------------------
# Server State Manager
# ---------------------------------------------------------------------------

class ChunkViewerState:
    """Manages discovered runs, cached models & open video bundles, custom uploads, and charts."""

    def __init__(self, results_dir: Path | None = None, sdd_root: Path | None = None) -> None:
        self.results_dir = results_dir or (PROJ_DIR / "results")
        self.sdd_root = sdd_root or (PROJ_DIR.parents[1] / "SDD")
        self.lock = threading.Lock()
        self.entries: list[ChunkRunEntry] = discover_chunk_runs(self.results_dir, self.sdd_root)
        self.entry_map: dict[str, ChunkRunEntry] = {e.key: e for e in self.entries}
        self._loaded: OrderedDict[str, _LoadedChunkRun] = OrderedDict()
        self._model_cache: dict[str, Syn2PreSDDModel] = {}

    def _get_model(self, model_path: Path | None) -> Syn2PreSDDModel | None:
        if model_path is None or not model_path.is_file():
            return None
        key = str(model_path.resolve())
        if key not in self._model_cache:
            try:
                self._model_cache[key] = Syn2PreSDDModel.load(model_path)
            except Exception:
                return None
        return self._model_cache[key]

    def list_runs_json(self) -> list[dict[str, Any]]:
        out = []
        for e in self.entries:
            ov = e.evaluation.get("overall", {}) if isinstance(e.evaluation, dict) else {}
            out.append(
                {
                    "key": e.key,
                    "group": e.group,
                    "label": e.label,
                    "video_key": e.video_key,
                    "chunk_sizes": e.chunk_sizes,
                    "overlap_frac": e.overlap_frac,
                    "preprocess_method": e.preprocess_method,
                    "perturbation": e.perturbation,
                    "scan_mode": e.scan_mode,
                    "parallel_backend": e.parallel_backend,
                    "n_workers": e.n_workers,
                    "has_gt": e.gt_path is not None,
                    "has_mp4": e.mp4_path is not None and e.mp4_path.is_file(),
                    "f1": ov.get("f1"),
                    "precision": ov.get("precision"),
                    "recall": ov.get("recall"),
                    "center_hit_recall": ov.get("center_hit_recall"),
                    "mean_iou": ov.get("mean_iou"),
                    "cls_acc": ov.get("class_accuracy_on_matched"),
                    "mota": ov.get("mota"),
                    "tracks_total": e.run_stats.get("tracks_total"),
                    "total_chunks_per_frame": e.run_stats.get("total_chunks_per_frame"),
                    "total_stitched_groups": e.run_stats.get("total_stitched_groups"),
                    "ms_per_frame": e.run_stats.get("ms_per_processed_frame"),
                    "syn2pre_ticks": e.run_stats.get("syn2pre_ticks_run"),
                }
            )
        return out

    def get_bundle(self, key: str) -> _LoadedChunkRun | None:
        with self.lock:
            b = self._loaded.get(key)
            if b is not None:
                self._loaded.move_to_end(key)
                return b
            entry = self.entry_map.get(key)
            if entry is None:
                return None
            model = self._get_model(entry.model_path)
            b = _LoadedChunkRun(entry, model=model)
            self._loaded[key] = b
            if len(self._loaded) > 4:
                _, old = self._loaded.popitem(last=False)
                old.close()
            return b

    def register_custom(
        self,
        *,
        video_path: str,
        annotations_path: str,
        gt_path: str | None = None,
        chunk_size: int = 64,
        preprocess_method: str = "raw_rgb",
    ) -> dict[str, Any]:
        vp = Path(video_path.strip().strip('"'))
        ap = Path(annotations_path.strip().strip('"'))
        gp = Path(gt_path.strip().strip('"')) if gt_path and gt_path.strip() else None
        if not vp.exists():
            raise FileNotFoundError(f"Video non trovato: {vp}")
        if not ap.is_file():
            raise FileNotFoundError(f"annotations.txt non trovato: {ap}")
        if gp is not None and not gp.is_file():
            gp = None
        label = f"{ap.parent.name}/{ap.name}"
        key = f"Custom/{label}"
        entry = ChunkRunEntry(
            key=key,
            group="Custom",
            label=label,
            video_key=vp.parent.name,
            video_path=vp,
            annotations_path=ap,
            gt_path=gp,
            mp4_path=None,
            model_path=None,
            chunk_sizes=[int(chunk_size)] if chunk_size > 0 else [],
            overlap_frac=0.25,
            preprocess_method=preprocess_method if preprocess_method in PREPROCESS_METHODS else "raw_rgb",
            perturbation="none",
            scan_mode="custom",
            parallel_backend="custom",
            n_workers=1,
            frame_range=None,
            run_stats={},
            evaluation={},
        )
        with self.lock:
            if key in self._loaded:
                self._loaded.pop(key).close()
            if key not in self.entry_map:
                self.entries.insert(0, entry)
            else:
                self.entries = [entry if e.key == key else e for e in self.entries]
            self.entry_map[key] = entry
        return {"key": key, "label": label}

    def available_charts(self) -> dict[str, Path]:
        charts: dict[str, Path] = {}
        cs = self.results_dir / "spectral_annotations_comparison.png"
        if cs.is_file():
            charts["spectral_annotations"] = cs
        cs_diag = PROJ_DIR.parent / "03_vision_limits_diagnostics" / "figures" / "fig07_spectral_harmonic_spaces.png"
        if cs_diag.is_file():
            charts["spectral_spaces_diagnostic"] = cs_diag
        c1 = self.results_dir / "chunk_benchmark_comparison.png"
        if c1.is_file():
            charts["chunk_benchmark"] = c1
        c2 = self.results_dir / "color_invariance_benchmark" / "color_invariance_comparison.png"
        if c2.is_file():
            charts["color_invariance"] = c2
        c3 = self.results_dir / "color_invariance_synthetic" / "color_invariance_comparison.png"
        if c3.is_file() and "color_invariance" not in charts:
            charts["color_invariance"] = c3
        return charts

    def close_all(self) -> None:
        with self.lock:
            for b in self._loaded.values():
                b.close()
            self._loaded.clear()


# ---------------------------------------------------------------------------
# Modern Single-Page HTML5 Application with Live Uncertainty Slider
# ---------------------------------------------------------------------------

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Syn²Pre Spectral, Chunk &amp; Color-Invariant SDD Viewer</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a27;
    --panel-2: #192234;
    --border: #263248;
    --text: #e6edf7;
    --muted: #8ea0bc;
    --accent: #38bdf8;
    --accent-2: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: linear-gradient(90deg, #0f172a, #131c31);
    border-bottom: 1px solid var(--border);
    gap: 12px;
    flex-shrink: 0;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-badge {
    background: linear-gradient(135deg, #0284c7, #10b981);
    color: #fff; font-weight: 800; font-size: 13px;
    padding: 4px 9px; border-radius: 7px; letter-spacing: 0.4px;
  }
  .brand h1 { margin: 0; font-size: 15.5px; font-weight: 700; }
  .brand small { color: var(--muted); font-size: 11.5px; display: block; }
  .header-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .btn {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 11px; font-size: 12.5px; font-weight: 600;
    cursor: pointer; transition: 0.14s ease; display: inline-flex; align-items: center; gap: 5px;
    text-decoration: none;
  }
  .btn:hover { border-color: var(--accent); background: #1e2a40; }
  .btn-xs { padding: 3px 7px; font-size: 11px; border-radius: 5px; }
  .btn-primary { background: #0284c7; border-color: #0ea5e9; color: #fff; }
  .btn-primary:hover { background: #0369a1; }
  .btn-green { background: #15803d; border-color: #22c55e; color: #fff; }
  .btn-green:hover { background: #166534; }

  .layout {
    flex: 1;
    display: grid;
    grid-template-columns: 300px 1fr 365px;
    min-height: 0;
  }
  aside, .right-panel {
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }
  .right-panel { border-right: none; border-left: 1px solid var(--border); }
  .panel-header {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px;
    color: var(--muted); display: flex; justify-content: space-between; align-items: center;
  }
  .run-search { padding: 8px 10px; border-bottom: 1px solid var(--border); }
  .run-search input, select, .input-text {
    width: 100%; background: var(--bg); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px; padding: 6px 9px; font-size: 12.5px;
  }
  .run-list { flex: 1; overflow-y: auto; padding: 8px; }
  .group-title {
    font-size: 11px; font-weight: 700; color: var(--accent);
    text-transform: uppercase; letter-spacing: 0.5px;
    margin: 10px 4px 5px; display: flex; justify-content: space-between;
  }
  .run-card {
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; margin-bottom: 6px;
    cursor: pointer; transition: 0.13s ease;
  }
  .run-card:hover { border-color: #475d82; background: #1d293e; }
  .run-card.active { border-color: var(--accent); background: #162a45; box-shadow: 0 0 0 1px var(--accent) inset; }
  .run-card-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .run-name { font-weight: 700; font-size: 12.5px; word-break: break-word; }
  .pill {
    font-size: 10.5px; font-weight: 700; padding: 2px 6px; border-radius: 99px;
    background: #24324a; color: var(--text); white-space: nowrap;
  }
  .pill.good { background: rgba(34,197,94,0.18); color: #4ade80; }
  .pill.mid  { background: rgba(245,158,11,0.18); color: #fbbf24; }
  .pill.bad  { background: rgba(239,68,68,0.20); color: #f87171; }
  .pill.blue { background: rgba(56,189,248,0.18); color: #38bdf8; }
  .pill.purp { background: rgba(167,139,250,0.18); color: #c4b5fd; }
  .run-meta { margin-top: 4px; font-size: 11px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 6px; }

  main { display: flex; flex-direction: column; min-width: 0; min-height: 0; background: #070a10; }
  .view-tabs {
    display: flex; gap: 4px; padding: 8px 12px 0; background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .tab-btn {
    padding: 7px 13px; font-size: 12.5px; font-weight: 600; color: var(--muted);
    background: transparent; border: 1px solid transparent; border-bottom: none;
    border-radius: 7px 7px 0 0; cursor: pointer;
  }
  .tab-btn.active { color: var(--text); background: #070a10; border-color: var(--border); position: relative; top: 1px; }
  .tab-pane { display: none; flex: 1; min-height: 0; flex-direction: column; }
  .tab-pane.active { display: flex; }

  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    padding: 8px 12px; background: var(--panel-2); border-bottom: 1px solid var(--border);
    font-size: 12px;
  }
  .toolbar label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; color: var(--text); }
  .toolbar select { width: auto; padding: 4px 7px; font-size: 12px; }
  .sep { width: 1px; height: 20px; background: var(--border); margin: 0 2px; }

  .canvas-stage {
    flex: 1; min-height: 0; position: relative;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden; padding: 8px;
    background: radial-gradient(circle at center, #111827 0%, #06090f 100%);
  }
  #videoCanvas {
    max-width: 100%; max-height: 100%;
    border-radius: 6px; box-shadow: 0 10px 34px rgba(0,0,0,0.65);
    cursor: crosshair; background: #000;
  }
  .canvas-hud {
    position: absolute; top: 14px; left: 16px;
    background: rgba(11, 15, 23, 0.82); backdrop-filter: blur(6px);
    border: 1px solid rgba(56,189,248,0.3); border-radius: 7px;
    padding: 6px 10px; font-size: 11.5px; pointer-events: none; line-height: 1.45;
  }
  .split-badge {
    position: absolute; bottom: 16px; left: 50%; transform: translateX(-50%);
    background: rgba(11,15,23,0.88); border: 1px solid var(--accent);
    border-radius: 99px; padding: 4px 12px; font-size: 11.5px;
    display: none; align-items: center; gap: 10px;
  }
  .split-badge.show { display: flex; }

  .player-bar {
    padding: 9px 14px; background: var(--panel); border-top: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 6px;
  }
  .timeline-row { display: flex; align-items: center; gap: 10px; }
  .timeline-row input[type=range] { flex: 1; accent-color: var(--accent); cursor: pointer; }
  .controls-row { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .class-pills { display: flex; gap: 5px; flex-wrap: wrap; }
  .cls-pill {
    font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 99px;
    border: 1px solid var(--border); cursor: pointer; opacity: 1; transition: 0.12s;
    display: inline-flex; align-items: center; gap: 5px;
  }
  .cls-pill.off { opacity: 0.35; text-decoration: line-through; }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

  .right-scroll { flex: 1; overflow-y: auto; padding: 10px 12px; }
  .unc-card {
    background: linear-gradient(180deg, #162236, #141c2c);
    border: 1px solid rgba(56,189,248,0.45);
    border-radius: 10px; padding: 10px 11px; margin-bottom: 11px;
  }
  .unc-head {
    display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px;
  }
  .unc-head h3 { margin: 0; font-size: 12px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.5px; }
  .unc-slider-row { display: flex; align-items: center; gap: 8px; margin: 7px 0 4px; }
  .unc-slider-row input[type=range] { flex: 1; accent-color: #ef4444; cursor: pointer; }
  .unc-val-badge {
    font-family: ui-monospace, Consolas, monospace; font-size: 13px; font-weight: 800;
    background: #0b111d; border: 1px solid var(--border); border-radius: 6px;
    padding: 3px 8px; min-width: 62px; text-align: center; color: #fbbf24;
  }
  #uncHistCanvas {
    width: 100%; height: 64px; display: block; margin: 6px 0;
    background: #090d16; border: 1px solid var(--border); border-radius: 6px;
  }
  .unc-stats-row {
    display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-bottom: 7px;
  }
  .unc-presets { display: flex; gap: 5px; flex-wrap: wrap; margin-bottom: 7px; }
  .unc-toggles { display: flex; gap: 12px; flex-wrap: wrap; font-size: 11.5px; }
  .unc-toggles label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }

  .kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; margin-bottom: 11px; }
  .kpi {
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 9px;
  }
  .kpi .k-lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi .k-val { font-size: 16px; font-weight: 800; margin-top: 2px; }
  .kpi.accent .k-val { color: var(--accent); }
  .kpi.green .k-val { color: var(--accent-2); }

  .info-box {
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 10px; margin-bottom: 10px; font-size: 12px;
  }
  .info-box h3 { margin: 0 0 6px; font-size: 11.5px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.4px; }
  .kv { display: flex; justify-content: space-between; gap: 8px; padding: 2px 0; border-bottom: 1px dashed rgba(255,255,255,0.06); }
  .kv:last-child { border-bottom: none; }
  .kv span:first-child { color: var(--muted); }
  .kv span:last-child { font-weight: 600; text-align: right; word-break: break-all; }

  .ann-list {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 11px; line-height: 1.5; max-height: 200px; overflow-y: auto;
    background: #0a0e16; border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px;
  }
  .ann-line { padding: 1px 4px; border-radius: 4px; cursor: pointer; white-space: pre; display: flex; justify-content: space-between; }
  .ann-line:hover { background: #1c2940; }
  .ann-line.sel { background: rgba(56,189,248,0.22); color: #fff; }
  .ann-line.removed { color: #f87171; opacity: 0.65; text-decoration: line-through; }

  .bench-scroll { flex: 1; overflow: auto; padding: 16px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-bottom: 18px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  th { background: var(--panel-2); color: var(--muted); position: sticky; top: 0; font-size: 11.5px; text-transform: uppercase; }
  tr.click-row { cursor: pointer; }
  tr.click-row:hover { background: #162238; }
  tr.click-row.active-row { background: #172e4d; }
  .chart-card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 16px; }
  .chart-card h3 { margin: 0 0 10px; font-size: 14px; color: var(--accent); }
  .chart-card img { width: 100%; border-radius: 6px; background: #fff; }

  .modal-bg {
    position: fixed; inset: 0; background: rgba(0,0,0,0.68);
    display: none; align-items: center; justify-content: center; z-index: 99;
  }
  .modal-bg.show { display: flex; }
  .modal {
    width: 480px; max-width: 94vw; background: var(--panel);
    border: 1px solid var(--border); border-radius: 12px; padding: 18px;
    box-shadow: 0 20px 60px rgba(0,0,0,0.75);
  }
  .modal h2 { margin: 0 0 12px; font-size: 16px; }
  .form-group { margin-bottom: 10px; }
  .form-group label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .modal-foot { display: flex; justify-content: flex-end; gap: 8px; margin-top: 14px; }

  @media (max-width: 1120px) {
    .layout { grid-template-columns: 240px 1fr 310px; }
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="brand-badge">SYN²PRE</div>
    <div>
      <h1>Spectral, Chunk &amp; Color-Invariant SDD Video Viewer</h1>
      <small>100% Pure Syn²Pre · Spazio Spettrale (Fourier–Mellin + Wavelet Fisher) · Parallel Chunks · Filtro Incertezza Live</small>
    </div>
  </div>
  <div class="header-actions">
    <button class="btn" id="btnCustomModal">+ Apri File Locale</button>
    <a class="btn btn-green" id="btnDownloadAnn" href="#" download="annotations.txt">⬇ Scarica annotations.txt</a>
    <a class="btn" id="btnDownloadMp4" href="#" download style="display:none">⬇ Scarica MP4</a>
    <button class="btn" id="btnSnapshot">📷 Salva Frame PNG</button>
  </div>
</header>

<div class="layout">
  <!-- LEFT SIDEBAR: DISCOVERED RUNS -->
  <aside>
    <div class="panel-header">
      <span>Run Annotati</span>
      <span id="runCountBadge" class="pill blue">0</span>
    </div>
    <div class="run-search">
      <input type="text" id="runFilterInput" placeholder="Filtra per video, spectral, chunk, metodo..." />
      <div style="display:flex;gap:4px;margin-top:6px;flex-wrap:wrap">
        <button class="btn btn-xs" onclick="setRunQuickFilter('')">Tutti</button>
        <button class="btn btn-xs" onclick="setRunQuickFilter('spectral')">✨ Spettrali</button>
        <button class="btn btn-xs" onclick="setRunQuickFilter('harmonic_fisher')">🏆 Harmonic Fisher</button>
        <button class="btn btn-xs" onclick="setRunQuickFilter('chunk')">🧩 Chunk</button>
        <button class="btn btn-xs" onclick="setRunQuickFilter('color')">🎨 Colori</button>
      </div>
    </div>
    <div class="run-list" id="runList"></div>
  </aside>

  <!-- CENTER: VIDEO CANVAS + BENCHMARK + ANNOTATIONS TABS -->
  <main>
    <div class="view-tabs">
      <button class="tab-btn active" data-tab="player">🎬 Video &amp; Overlay Interattivo</button>
      <button class="tab-btn" data-tab="benchmark">📊 Confronto Spettrale, Chunk &amp; Colori</button>
      <button class="tab-btn" data-tab="rawtxt">📄 File annotations.txt (SDD)</button>
    </div>

    <!-- TAB 1: INTERACTIVE CANVAS PLAYER -->
    <section class="tab-pane active" id="tab-player">
      <div class="toolbar">
        <label><input type="checkbox" id="chkPred" checked /> Box Predetti</label>
        <label><input type="checkbox" id="chkGt" checked /> Ground Truth</label>
        <label><input type="checkbox" id="chkTrails" checked /> Traiettorie</label>
        <label><input type="checkbox" id="chkLabels" checked /> Etichette</label>
        <label><input type="checkbox" id="chkGrid" checked /> Griglia Chunk</label>
        <span class="sep"></span>
        <span>Vista:</span>
        <select id="selView">
          <option value="raw_rgb">Originale RGB</option>
          <option value="canonical_struct">Preproc: canonical_struct</option>
          <option value="opponent_invariant">Preproc: opponent_invariant</option>
          <option value="luma_clahe">Preproc: luma_clahe</option>
          <option value="retinex_gray_world">Preproc: retinex_gray_world</option>
          <option value="lab_chroma_invariant">Preproc: lab_chroma_invariant</option>
        </select>
        <span>Perturbazione:</span>
        <select id="selPerturb">
          <option value="none">Nessuna</option>
          <option value="hue_shift_120">hue_shift_120</option>
          <option value="hue_shift_180">hue_shift_180</option>
          <option value="channel_swap_gbr">channel_swap_gbr</option>
          <option value="cool_tint">cool_tint</option>
          <option value="warm_tint">warm_tint</option>
          <option value="gamma_dark">gamma_dark</option>
        </select>
        <label title="Confronta Originale/Perturbato a sinistra vs Pre-elaborato canonical_struct a destra">
          <input type="checkbox" id="chkSplit" /> Split-Screen
        </label>
      </div>

      <div class="canvas-stage" id="canvasStage">
        <canvas id="videoCanvas"></canvas>
        <div class="canvas-hud" id="canvasHud">Caricamento...</div>
        <div class="split-badge" id="splitBadge">
          <span>⬅ Sinistra: <b>Originale/Perturbato</b></span>
          <input type="range" id="splitSlider" min="5" max="95" value="50" style="width:140px" />
          <span>Destra: <b id="splitRightLbl">canonical_struct</b> ➡</span>
        </div>
      </div>

      <div class="player-bar">
        <div class="timeline-row">
          <button class="btn btn-primary" id="btnPlay">▶ Play</button>
          <button class="btn" id="btnPrev" title="Frame precedente (←)">⏮</button>
          <button class="btn" id="btnNext" title="Frame successivo (→)">⏭</button>
          <input type="range" id="frameSlider" min="0" max="100" value="0" />
          <span id="frameLabel" style="font-family:monospace;font-size:12.5px;min-width:110px;text-align:right">0 / 0</span>
        </div>
        <div class="controls-row">
          <div class="class-pills" id="classPills"></div>
          <div style="display:flex;align-items:center;gap:8px;font-size:12px;color:var(--muted)">
            <span>Velocità:</span>
            <select id="selSpeed">
              <option value="0.25">0.25×</option>
              <option value="0.5">0.5×</option>
              <option value="1" selected>1×</option>
              <option value="2">2×</option>
            </select>
            <span><b>Space</b> Play · <b>←/→</b> Frame · <b>Click box</b> Ispetta</span>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: BENCHMARK COMPARISON & CHARTS -->
    <section class="tab-pane" id="tab-benchmark">
      <div class="bench-scroll">
        <h2 style="margin:0 0 10px;font-size:16px">Tabella Comparativa di Tutti i Run Scoperti (clicca una riga per aprirla)</h2>
        <div style="overflow-x:auto">
          <table id="benchTable">
            <thead>
              <tr>
                <th>Esperimento</th>
                <th>Configurazione</th>
                <th>Chunk</th>
                <th>Preprocess</th>
                <th>Perturb.</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>IoU</th>
                <th>Cls Acc</th>
                <th>Stitched</th>
                <th>ms/fr</th>
              </tr>
            </thead>
            <tbody id="benchTbody"></tbody>
          </table>
        </div>
        <div id="chartsContainer"></div>
      </div>
    </section>

    <!-- TAB 3: RAW SDD ANNOTATIONS.TXT -->
    <section class="tab-pane" id="tab-rawtxt">
      <div class="toolbar">
        <span>Mostra righe SDD filtrate (U ≤ <b id="txtUMaxLbl">1.00</b>):</span>
        <select id="selTxtScope">
          <option value="frame">Solo frame corrente</option>
          <option value="track">Solo traccia selezionata</option>
          <option value="all">Prime 500 righe del file filtrato</option>
        </select>
        <input type="text" id="txtSearch" class="input-text" style="width:220px" placeholder="Filtra testo (es. Pedestrian, Car, id)..." />
        <span id="txtCount" style="color:var(--muted);margin-left:auto"></span>
      </div>
      <div class="bench-scroll" style="padding:12px">
        <pre id="rawTxtPre" style="margin:0;font-family:ui-monospace,Consolas,monospace;font-size:12px;line-height:1.55;color:#cbd5e1"></pre>
      </div>
    </section>
  </main>

  <!-- RIGHT PANEL: UNCERTAINTY SLIDER + METRICS + INSPECTOR -->
  <section class="right-panel">
    <div class="panel-header">
      <span>Incertezza &amp; Metriche Live</span>
      <span id="activeVideoBadge" class="pill purp">-</span>
    </div>
    <div class="right-scroll">
      <!-- LIVE UNCERTAINTY SLIDER CONTROL -->
      <div class="unc-card">
        <div class="unc-head">
          <h3>🎛️ Filtro Incertezza (U_max)</h3>
          <span id="uncSourceBadge" class="pill blue">Syn²Pre</span>
        </div>
        <select id="selUncMode" style="margin-bottom:4px">
          <option value="combined">Combinata (Syn²Pre + Temporale)</option>
          <option value="syn2pre">Syn²Pre Totale (Epistemica + Aleatoria)</option>
          <option value="epistemic">Epistemica (OOD Residual Energy)</option>
          <option value="aleatoric">Aleatoria (1 - p_obj + Entropia Classe)</option>
          <option value="temporal">Temporale (Occlusione + Bruscheria)</option>
        </select>
        <div class="unc-slider-row">
          <span style="font-size:11px;color:var(--muted)">0.00</span>
          <input type="range" id="uncSlider" min="0" max="1" step="0.01" value="1" />
          <div class="unc-val-badge" id="uncValBadge">≤ 1.00</div>
        </div>
        <canvas id="uncHistCanvas" width="320" height="64"></canvas>
        <div class="unc-stats-row">
          <span>Mantenute: <b id="uncKeptCnt" style="color:#4ade80">0</b> / <span id="uncTotCnt">0</span> tracce</span>
          <span>Rimosse: <b id="uncRemCnt" style="color:#f87171">0</b></span>
        </div>
        <div class="unc-presets">
          <button class="btn btn-xs" onclick="setUncPreset(1.00)">Tutte (1.00)</button>
          <button class="btn btn-xs" onclick="setUncPreset(0.75)">Soft (0.75)</button>
          <button class="btn btn-xs" onclick="setUncPreset(0.55)">Media (0.55)</button>
          <button class="btn btn-xs" onclick="setUncPreset(0.40)">Rigida (0.40)</button>
        </div>
        <div class="unc-toggles">
          <label title="Mostra in rosso tratteggiato gli oggetti rimossi dallo slider"><input type="checkbox" id="chkGhost" checked /> Ghost Rimossi</label>
          <label title="Riduce l'opacità dei box più incerti"><input type="checkbox" id="chkCertOpacity" /> Opacità = Certezza</label>
        </div>
      </div>

      <div class="kpi-grid" id="kpiGrid"></div>

      <div class="info-box">
        <h3>Traccia Selezionata (clicca un box)</h3>
        <div id="trackInspector" style="color:var(--muted)">Nessuna traccia selezionata. Clicca su una bounding box nel video.</div>
      </div>

      <div class="info-box" style="border-color:rgba(167,139,250,0.45);background:linear-gradient(180deg,#171b30,#141b2b)">
        <h3 style="color:#c4b5fd;display:flex;justify-content:space-between;align-items:center">
          <span>🔬 Impronta Spettrale 2D Live</span>
          <span class="pill purp" id="specBoxBadge">|FFT2| + Wavelet</span>
        </h3>
        <div id="specHint" style="font-size:11px;color:var(--muted);margin-bottom:6px">
          Clicca un oggetto nel video per vedere la sua trasformata 2D (invariante ai colori).
        </div>
        <div id="specCanvasRow" style="display:none;gap:8px;align-items:center">
          <div style="text-align:center">
            <canvas id="specFftCanvas" width="116" height="116" style="border-radius:6px;border:1px solid var(--border);background:#050811;display:block"></canvas>
            <div style="font-size:10px;color:var(--muted);margin-top:3px">log |FFT 2D| (32×32)</div>
          </div>
          <div style="flex:1;text-align:center">
            <canvas id="specBarsCanvas" width="192" height="116" style="width:100%;height:116px;border-radius:6px;border:1px solid var(--border);background:#050811;display:block"></canvas>
            <div style="font-size:10px;color:var(--muted);margin-top:3px">Ottave Radiali &amp; Angoli Wavelet</div>
          </div>
        </div>
      </div>

      <div class="info-box">
        <h3>Oggetti nel Frame Corrente (<span id="curFrameObjCount">0</span>)</h3>
        <div class="ann-list" id="frameAnnList"></div>
      </div>

      <div class="info-box">
        <h3>Configurazione Chunk &amp; Syn²Pre</h3>
        <div id="configDetails"></div>
      </div>
    </div>
  </section>
</div>

<!-- CUSTOM FILE LOADER MODAL -->
<div class="modal-bg" id="customModal">
  <div class="modal">
    <h2>Apri Video + annotations.txt Locale</h2>
    <div class="form-group">
      <label>Percorso Video (.mov / .mp4)</label>
      <input type="text" class="input-text" id="inCustomVideo" placeholder="es. progetti\SDD\videos\quad\video2\video.mov" />
    </div>
    <div class="form-group">
      <label>Percorso annotations.txt (SDD 10 colonne)</label>
      <input type="text" class="input-text" id="inCustomAnn" placeholder="es. progetti\sdd_video_annotator\results\...\annotations.txt" />
    </div>
    <div class="form-group">
      <label>Percorso Ground Truth annotations.txt (opzionale)</label>
      <input type="text" class="input-text" id="inCustomGt" placeholder="es. progetti\SDD\annotations\quad\video2\annotations.txt" />
    </div>
    <div class="form-group" style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
      <div>
        <label>Dimensione Chunk (px, per griglia)</label>
        <input type="number" class="input-text" id="inCustomChunk" value="128" />
      </div>
      <div>
        <label>Pre-elaborazione predefinita</label>
        <select id="inCustomPrep" class="input-text">
          <option value="raw_rgb">raw_rgb</option>
          <option value="canonical_struct">canonical_struct</option>
          <option value="opponent_invariant">opponent_invariant</option>
          <option value="luma_clahe">luma_clahe</option>
        </select>
      </div>
    </div>
    <div id="customErr" style="color:var(--danger);font-size:12px;min-height:16px"></div>
    <div class="modal-foot">
      <button class="btn" id="btnCloseModal">Annulla</button>
      <button class="btn btn-primary" id="btnSubmitCustom">Carica nel Viewer</button>
    </div>
  </div>
</div>

<script>
const state = {
  runs: [],
  activeKey: null,
  runData: null,
  curFrame: 0,
  playing: false,
  timer: null,
  selectedTrackId: null,
  enabledClasses: new Set([0,1,2,3,4,5]),
  uMax: 1.0,
  uMode: "combined",
  liveMetrics: null,
  metricsTimer: null,
  imgCache: new Map(),
  rawLinesCacheKey: null,
  rawLinesCache: null,
  curRenderedBoxes: [],
};

const canvas = document.getElementById("videoCanvas");
const ctx = canvas.getContext("2d");

function fmtPct(v) { return (v === null || v === undefined) ? "n/d" : (v * 100).toFixed(1) + "%"; }
function fmtNum(v, d=3) { return (v === null || v === undefined) ? "n/d" : Number(v).toFixed(d); }

async function apiJson(url, opts) {
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function getTrackU(tid) {
  if (!state.runData || !state.runData.track_uncertainty) return 0.0;
  const u = state.runData.track_uncertainty[String(tid)];
  if (!u) return 0.0;
  const m = state.uMode;
  if (m === "syn2pre") return Number(u.u_syn2pre ?? 0);
  if (m === "epistemic") return Number(u.u_epistemic ?? 0);
  if (m === "aleatoric") return Number(u.u_aleatoric ?? 0);
  if (m === "temporal") return Number(u.u_temporal ?? 0);
  return Number(u.u_combined ?? 0);
}

function isTrackKept(tid) {
  return state.uMax >= 0.9999 || getTrackU(tid) <= state.uMax + 1e-6;
}

function updateDownloadLink() {
  if (!state.activeKey) return;
  const uq = `&u_max=${state.uMax.toFixed(2)}&u_mode=${encodeURIComponent(state.uMode)}`;
  document.getElementById("btnDownloadAnn").href =
    "/api/annotations_text?key=" + encodeURIComponent(state.activeKey) + uq + "&download=1";
  document.getElementById("txtUMaxLbl").textContent = state.uMax.toFixed(2);
}

function drawUncertaintyHistogram() {
  const hc = document.getElementById("uncHistCanvas");
  const hctx = hc.getContext("2d");
  const W = hc.width, H = hc.height;
  hctx.clearRect(0, 0, W, H);
  if (!state.runData || !state.runData.track_uncertainty) return;

  const vals = Object.keys(state.runData.track_uncertainty).map(tid => getTrackU(Number(tid)));
  const tot = vals.length;
  const kept = vals.filter(v => state.uMax >= 0.9999 || v <= state.uMax + 1e-6).length;
  document.getElementById("uncTotCnt").textContent = tot;
  document.getElementById("uncKeptCnt").textContent = kept;
  document.getElementById("uncRemCnt").textContent = Math.max(0, tot - kept);

  const bins = 20;
  const counts = new Array(bins).fill(0);
  for (const v of vals) {
    const b = Math.min(bins - 1, Math.max(0, Math.floor(v * bins)));
    counts[b]++;
  }
  const maxC = Math.max(1, ...counts);
  const bw = W / bins;

  for (let i = 0; i < bins; i++) {
    const c = counts[i];
    if (!c) continue;
    const bh = Math.max(2, Math.round((c / maxC) * (H - 12)));
    const binMid = (i + 0.5) / bins;
    const isRemoved = state.uMax < 0.9999 && binMid > state.uMax;
    hctx.fillStyle = isRemoved ? "rgba(239, 68, 68, 0.72)" : "rgba(56, 189, 248, 0.80)";
    hctx.fillRect(i * bw + 1, H - bh - 2, Math.max(2, bw - 2), bh);
  }

  // Cutoff vertical line at U_max
  const cutX = Math.round(state.uMax * (W - 2)) + 1;
  hctx.strokeStyle = "#ef4444";
  hctx.lineWidth = 2;
  hctx.beginPath();
  hctx.moveTo(cutX, 0);
  hctx.lineTo(cutX, H);
  hctx.stroke();
}

function scheduleLiveMetrics() {
  if (!state.activeKey) return;
  if (state.metricsTimer) clearTimeout(state.metricsTimer);
  state.metricsTimer = setTimeout(async () => {
    const reqKey = state.activeKey;
    const reqU = state.uMax;
    const reqM = state.uMode;
    try {
      const m = await apiJson(
        `/api/metrics?key=${encodeURIComponent(reqKey)}&u_max=${reqU.toFixed(3)}&u_mode=${encodeURIComponent(reqM)}`
      );
      if (state.activeKey === reqKey && Math.abs(state.uMax - reqU) < 1e-4 && state.uMode === reqM) {
        state.liveMetrics = m;
        renderKpis();
      }
    } catch (e) {}
  }, 140);
}

function onUncertaintyChanged() {
  state.uMax = Number(document.getElementById("uncSlider").value);
  state.uMode = document.getElementById("selUncMode").value;
  document.getElementById("uncValBadge").textContent = "≤ " + state.uMax.toFixed(2);
  state.rawLinesCacheKey = null;
  updateDownloadLink();
  drawUncertaintyHistogram();
  drawCurrentFrame();
  scheduleLiveMetrics();
  if (state.selectedTrackId !== null) renderTrackInspector(state.selectedTrackId);
  if (document.getElementById("tab-rawtxt").classList.contains("active")) updateRawTxtView();
}

function setUncPreset(v) {
  document.getElementById("uncSlider").value = v.toFixed(2);
  onUncertaintyChanged();
}

function setRunQuickFilter(q) {
  document.getElementById("runFilterInput").value = q;
  renderRunList();
}

function renderRunList() {
  const q = document.getElementById("runFilterInput").value.trim().toLowerCase();
  const listEl = document.getElementById("runList");
  listEl.innerHTML = "";
  const filtered = state.runs.filter(r =>
    !q || (r.group + " " + r.label + " " + r.video_key + " " + r.preprocess_method + " " + r.perturbation + " " + (r.chunk_sizes||[]).join(" ")).toLowerCase().includes(q)
  );
  document.getElementById("runCountBadge").textContent = filtered.length;

  const groups = new Map();
  for (const r of filtered) {
    if (!groups.has(r.group)) groups.set(r.group, []);
    groups.get(r.group).push(r);
  }
  for (const [gName, items] of groups.entries()) {
    const gt = document.createElement("div");
    gt.className = "group-title";
    gt.innerHTML = `<span>${gName}</span><span>${items.length}</span>`;
    listEl.appendChild(gt);
    for (const r of items) {
      const card = document.createElement("div");
      card.className = "run-card" + (r.key === state.activeKey ? " active" : "");
      const f1 = r.f1 !== null && r.f1 !== undefined ? (r.f1 * 100).toFixed(1) + "%" : "—";
      const f1Cls = (r.f1 || 0) >= 0.25 ? "good" : ((r.f1 || 0) >= 0.10 ? "mid" : "");
      const csTxt = r.chunk_sizes && r.chunk_sizes.length ? r.chunk_sizes.map(c => c + "px").join("+") : "whole";
      const isSpec = String(r.preprocess_method || "").startsWith("spectral:") || String(r.label || "").includes("spectral");
      card.innerHTML = `
        <div class="run-card-top">
          <div class="run-name">${isSpec ? "✨ " : ""}${r.label}</div>
          <span class="pill ${f1Cls}">F1 ${f1}</span>
        </div>
        <div class="run-meta">
          <span>📹 ${r.video_key}</span>
          <span>🧩 ${csTxt}</span>
          <span style="${isSpec ? 'color:#34d399;font-weight:700' : ''}">🎨 ${r.preprocess_method}</span>
          ${r.cls_acc !== null && r.cls_acc !== undefined ? `<span style="color:#c4b5fd">🎯 Cls ${(r.cls_acc*100).toFixed(0)}%</span>` : ""}
          ${r.perturbation && r.perturbation !== "none" ? `<span style="color:#fbbf24">⚡ ${r.perturbation}</span>` : ""}
        </div>`;
      card.onclick = () => selectRun(r.key);
      listEl.appendChild(card);
    }
  }
}

function renderBenchmarkTable() {
  const tb = document.getElementById("benchTbody");
  tb.innerHTML = "";
  for (const r of state.runs) {
    const tr = document.createElement("tr");
    tr.className = "click-row" + (r.key === state.activeKey ? " active-row" : "");
    const csTxt = r.chunk_sizes && r.chunk_sizes.length ? r.chunk_sizes.map(c => c + "×" + c).join("+") : "Whole";
    tr.innerHTML = `
      <td>${r.group}</td>
      <td><b>${r.label}</b></td>
      <td>${csTxt}</td>
      <td>${r.preprocess_method}</td>
      <td>${r.perturbation}</td>
      <td>${fmtPct(r.precision)}</td>
      <td>${fmtPct(r.recall)}</td>
      <td><b>${fmtPct(r.f1)}</b></td>
      <td>${fmtNum(r.mean_iou, 3)}</td>
      <td>${fmtPct(r.cls_acc)}</td>
      <td>${r.total_stitched_groups ?? 0}</td>
      <td>${r.ms_per_frame ? r.ms_per_frame.toFixed(0) : "—"}</td>`;
    tr.onclick = () => { selectRun(r.key); switchTab("player"); };
    tb.appendChild(tr);
  }
}

async function loadCharts() {
  const box = document.getElementById("chartsContainer");
  box.innerHTML = "";
  try {
    const charts = await apiJson("/api/charts");
    const titles = {
      spectral_annotations: "Nuovo Benchmark Annotazioni SDD: Spazio Spettrale (Fourier–Mellin / Wavelet / Harmonic Fisher) vs Pixel",
      spectral_spaces_diagnostic: "Diagnostica Spazi Spettrali 2D: Invarianza 9 Perturbazioni e Separabilità 6 Classi",
      chunk_benchmark: "Confronto Chunk Size (32×32 → 256×256), Stitching e Speedup Parallelo",
      color_invariance: "Invarianza ai Colori Non Visti (Sintetico, SDD Reale e Deriva Energetica Syn²Pre)",
    };
    for (const name of charts.charts || []) {
      const card = document.createElement("div");
      card.className = "chart-card";
      card.innerHTML = `<h3>${titles[name] || name}</h3><img src="/api/chart?name=${encodeURIComponent(name)}" alt="${name}" />`;
      box.appendChild(card);
    }
  } catch (e) {}
}

async function selectRun(key) {
  stopPlayback();
  state.activeKey = key;
  state.selectedTrackId = null;
  state.liveMetrics = null;
  state.rawLinesCacheKey = null;
  state.imgCache.clear();
  renderRunList();
  renderBenchmarkTable();

  document.getElementById("canvasHud").textContent = "Calcolo incertezze Syn²Pre e caricamento annotazioni...";
  const data = await apiJson("/api/run_data?key=" + encodeURIComponent(key));
  state.runData = data;
  state.curFrame = data.start_frame;

  const selP = document.getElementById("selPerturb");
  selP.value = [...selP.options].some(o => o.value === data.perturbation) ? data.perturbation : "none";
  document.getElementById("selView").value = "raw_rgb";

  const slider = document.getElementById("frameSlider");
  slider.min = data.start_frame;
  slider.max = data.end_frame;
  slider.value = data.start_frame;

  document.getElementById("activeVideoBadge").textContent = data.video_key;
  document.getElementById("uncSourceBadge").textContent = data.has_syn2pre_uncertainty ? "Live Syn²Pre" : "Temporale";
  updateDownloadLink();

  const mp4Btn = document.getElementById("btnDownloadMp4");
  if (data.has_mp4) {
    mp4Btn.style.display = "inline-flex";
    mp4Btn.href = "/api/mp4?key=" + encodeURIComponent(key);
  } else {
    mp4Btn.style.display = "none";
  }

  buildClassPills();
  drawUncertaintyHistogram();
  renderKpis();
  renderConfigDetails();
  renderTrackInspector(null);
  await drawCurrentFrame();
  if (state.uMax < 0.9999) scheduleLiveMetrics();
  updateRawTxtView();
}

function buildClassPills() {
  const el = document.getElementById("classPills");
  el.innerHTML = "";
  const names = state.runData.class_names;
  const cols = state.runData.class_colors;
  names.forEach((name, idx) => {
    const pill = document.createElement("span");
    pill.className = "cls-pill" + (state.enabledClasses.has(idx) ? "" : " off");
    const rgb = cols[idx];
    pill.innerHTML = `<span class="dot" style="background:rgb(${rgb[0]},${rgb[1]},${rgb[2]})"></span>${name}`;
    pill.onclick = () => {
      if (state.enabledClasses.has(idx)) state.enabledClasses.delete(idx);
      else state.enabledClasses.add(idx);
      buildClassPills();
      drawCurrentFrame();
    };
    el.appendChild(pill);
  });
}

function renderKpis() {
  const d = state.runData;
  if (!d) return;
  const ov = (state.liveMetrics && state.liveMetrics.overall)
    ? state.liveMetrics.overall
    : ((d.evaluation && d.evaluation.overall) ? d.evaluation.overall : {});
  const keptTrk = state.liveMetrics ? state.liveMetrics.kept_tracks : d.total_tracks;
  const kpis = [
    ["F1 Score (Live)", fmtPct(ov.f1), "accent"],
    ["Precision (Live)", fmtPct(ov.precision), "green"],
    ["Recall (IoU≥0.3)", fmtPct(ov.recall), ""],
    ["Center-Hit Rec", fmtPct(ov.center_hit_recall), ""],
    ["Mean IoU", fmtNum(ov.mean_iou, 3), ""],
    ["Class Accuracy", fmtPct(ov.class_accuracy_on_matched), ""],
    ["MOTA", ov.mota !== undefined ? (ov.mota * 100).toFixed(1) + "%" : "n/d", ""],
    ["Tracce Attive", `${keptTrk} / ${d.total_tracks}`, "accent"],
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(([l, v, c]) =>
    `<div class="kpi ${c}"><div class="k-lbl">${l}</div><div class="k-val">${v}</div></div>`
  ).join("");
}

function renderConfigDetails() {
  const d = state.runData;
  const rs = d.run_stats || {};
  const csTxt = d.chunk_sizes && d.chunk_sizes.length ? d.chunk_sizes.map(c => c + "×" + c + " px").join(" + ") : "Whole-frame";
  const rows = [
    ["Risoluzione", `${d.width} × ${d.height} px (${d.fps} fps)`],
    ["Intervallo Frame", `${d.start_frame} → ${d.end_frame} (${d.n_frames} fr)`],
    ["Modalità Scan", d.scan_mode],
    ["Chunk Size", csTxt],
    ["Chunk / Frame", rs.total_chunks_per_frame ? `${rs.total_chunks_per_frame} (attivi: ${rs.avg_active_chunks_per_frame})` : "1"],
    ["Gruppi Stitched", rs.total_stitched_groups ?? 0],
    ["Parallelismo", `${d.parallel_backend} × ${d.n_workers} worker`],
    ["Pre-elaborazione", d.preprocess_method],
    ["Perturbazione Test", d.perturbation],
    ["Velocità Scan", rs.ms_per_processed_frame ? `${rs.ms_per_processed_frame} ms/frame` : "n/d"],
    ["Syn²Pre Core Ticks", rs.syn2pre_ticks_run ? Number(rs.syn2pre_ticks_run).toLocaleString("it-IT") : "n/d"],
  ];
  document.getElementById("configDetails").innerHTML = rows.map(([k, v]) =>
    `<div class="kv"><span>${k}</span><span>${v}</span></div>`
  ).join("");
}

function loadFrameImage(key, frame, view, perturb) {
  const ck = `${key}|${frame}|${view}|${perturb}`;
  if (state.imgCache.has(ck)) return Promise.resolve(state.imgCache.get(ck));
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      state.imgCache.set(ck, img);
      if (state.imgCache.size > 90) {
        const firstKey = state.imgCache.keys().next().value;
        state.imgCache.delete(firstKey);
      }
      resolve(img);
    };
    img.onerror = reject;
    img.src = `/api/frame?key=${encodeURIComponent(key)}&frame=${frame}&view=${encodeURIComponent(view)}&perturb=${encodeURIComponent(perturb)}&max_w=1280`;
  });
}

function drawChunkGridOverlay(W, H, sx, sy) {
  const d = state.runData;
  if (!d || !d.chunk_sizes || !d.chunk_sizes.length) return;
  const ov = d.overlap_frac || 0.25;
  ctx.save();
  d.chunk_sizes.forEach((cs, idx) => {
    const stride = Math.max(8, Math.round(cs * (1 - ov)));
    ctx.strokeStyle = idx === 0 ? "rgba(56, 189, 248, 0.24)" : "rgba(250, 204, 21, 0.24)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = 0; x < W; x += stride) {
      const px = Math.round(x * sx) + 0.5;
      ctx.moveTo(px, 0); ctx.lineTo(px, H * sy);
    }
    for (let y = 0; y < H; y += stride) {
      const py = Math.round(y * sy) + 0.5;
      ctx.moveTo(0, py); ctx.lineTo(W * sx, py);
    }
    ctx.stroke();
  });
  ctx.restore();
}

async function drawCurrentFrame() {
  const d = state.runData;
  if (!d) return;
  const f = state.curFrame;
  const view = document.getElementById("selView").value;
  const perturb = document.getElementById("selPerturb").value;
  const split = document.getElementById("chkSplit").checked;
  const splitPct = Number(document.getElementById("splitSlider").value) / 100.0;
  document.getElementById("splitBadge").classList.toggle("show", split);

  let imgMain, imgRight = null;
  if (split) {
    const rightView = view === "raw_rgb" ? "canonical_struct" : view;
    document.getElementById("splitRightLbl").textContent = rightView;
    [imgMain, imgRight] = await Promise.all([
      loadFrameImage(d.key, f, "raw_rgb", perturb),
      loadFrameImage(d.key, f, rightView, perturb),
    ]);
  } else {
    imgMain = await loadFrameImage(d.key, f, view, perturb);
  }
  if (!imgMain || state.curFrame !== f || state.activeKey !== d.key) return;

  canvas.width = imgMain.naturalWidth;
  canvas.height = imgMain.naturalHeight;
  const sx = canvas.width / d.width;
  const sy = canvas.height / d.height;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(imgMain, 0, 0);

  if (split && imgRight) {
    const cutX = Math.round(canvas.width * splitPct);
    ctx.save();
    ctx.beginPath();
    ctx.rect(cutX, 0, canvas.width - cutX, canvas.height);
    ctx.clip();
    ctx.drawImage(imgRight, 0, 0);
    ctx.restore();
    ctx.save();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(cutX, 0); ctx.lineTo(cutX, canvas.height);
    ctx.stroke();
    ctx.restore();
  }

  if (document.getElementById("chkGrid").checked) {
    drawChunkGridOverlay(d.width, d.height, sx, sy);
  }

  const gts = d.gt_by_frame[String(f)] || [];
  if (document.getElementById("chkGt").checked && gts.length) {
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
    for (const g of gts) {
      ctx.strokeRect(g[0]*sx, g[1]*sy, (g[2]-g[0])*sx, (g[3]-g[1])*sy);
    }
    ctx.restore();
  }

  // Trajectory trails (only kept tracks)
  const preds = d.by_frame[String(f)] || [];
  const activeKeptTids = new Set(preds.filter(p => isTrackKept(p[0])).map(p => p[0]));
  if (document.getElementById("chkTrails").checked && activeKeptTids.size) {
    const trailPts = new Map();
    const fStart = Math.max(d.start_frame, f - 25);
    for (let tf = fStart; tf <= f; tf++) {
      const rows = d.by_frame[String(tf)] || [];
      for (const r of rows) {
        if (!activeKeptTids.has(r[0]) || !state.enabledClasses.has(r[6])) continue;
        if (!trailPts.has(r[0])) trailPts.set(r[0], { cls: r[6], pts: [] });
        trailPts.get(r[0]).pts.push([0.5*(r[1]+r[3])*sx, 0.5*(r[2]+r[4])*sy]);
      }
    }
    for (const [tid, obj] of trailPts.entries()) {
      if (obj.pts.length < 2) continue;
      const col = d.class_colors[obj.cls] || [56,189,248];
      ctx.save();
      ctx.strokeStyle = `rgba(${col[0]},${col[1]},${col[2]},${tid === state.selectedTrackId ? 1.0 : 0.72})`;
      ctx.lineWidth = tid === state.selectedTrackId ? 3.0 : 1.8;
      ctx.beginPath();
      obj.pts.forEach((pt, idx) => idx === 0 ? ctx.moveTo(pt[0], pt[1]) : ctx.lineTo(pt[0], pt[1]));
      ctx.stroke();
      ctx.restore();
    }
  }

  // Predicted Bounding Boxes + Ghost View for removed uncertain boxes
  const showPred = document.getElementById("chkPred").checked;
  const showLabels = document.getElementById("chkLabels").checked;
  const showGhost = document.getElementById("chkGhost").checked;
  const certOpacity = document.getElementById("chkCertOpacity").checked;
  state.curRenderedBoxes = [];
  let keptVis = 0, remVis = 0;

  if (showPred) {
    for (const p of preds) {
      const [tid, x1, y1, x2, y2, occ, cidx] = p;
      if (!state.enabledClasses.has(cidx)) continue;
      const uVal = getTrackU(tid);
      const kept = isTrackKept(tid);
      if (kept) keptVis++; else remVis++;
      if (!kept && !showGhost) continue;

      const col = d.class_colors[cidx] || [56,189,248];
      const rx = x1 * sx, ry = y1 * sy, rw = (x2 - x1) * sx, rh = (y2 - y1) * sy;
      const isSel = tid === state.selectedTrackId;
      state.curRenderedBoxes.push({ tid, x1: rx, y1: ry, x2: rx+rw, y2: ry+rh, raw: p });

      ctx.save();
      if (!kept) {
        // Dashed red Ghost View for uncertainty-removed object
        ctx.strokeStyle = isSel ? "#ffffff" : "rgba(239, 68, 68, 0.80)";
        ctx.lineWidth = isSel ? 2.8 : 1.7;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(rx, ry, rw, rh);
        ctx.fillStyle = "rgba(239, 68, 68, 0.10)";
        ctx.fillRect(rx, ry, rw, rh);
        if (showLabels) {
          const lbl = `✕ #${tid} U=${uVal.toFixed(2)}`;
          ctx.font = "bold 10.5px -apple-system, Segoe UI, sans-serif";
          const tw = ctx.measureText(lbl).width + 7;
          const ty = Math.max(14, ry - 3);
          ctx.fillStyle = "rgba(239, 68, 68, 0.85)";
          ctx.fillRect(rx, ty - 13, tw, 14);
          ctx.fillStyle = "#fff";
          ctx.fillText(lbl, rx + 3, ty - 2);
        }
      } else {
        const alpha = certOpacity ? Math.max(0.25, 1.0 - 0.72 * uVal) : 1.0;
        ctx.globalAlpha = isSel ? 1.0 : alpha;
        ctx.strokeStyle = isSel ? "#ffffff" : `rgb(${col[0]},${col[1]},${col[2]})`;
        ctx.lineWidth = isSel ? 3.2 : 2.1;
        if (occ) ctx.setLineDash([4, 3]);
        ctx.strokeRect(rx, ry, rw, rh);
        if (isSel) {
          ctx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},0.22)`;
          ctx.fillRect(rx, ry, rw, rh);
        }
        if (showLabels) {
          const lbl = `#${tid} ${d.class_names[cidx]} (U=${uVal.toFixed(2)})${occ ? " [occ]" : ""}`;
          ctx.font = "bold 11px -apple-system, Segoe UI, sans-serif";
          const tw = ctx.measureText(lbl).width + 8;
          const ty = Math.max(15, ry - 3);
          ctx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},0.92)`;
          ctx.fillRect(rx, ty - 14, tw, 15);
          ctx.fillStyle = "#081018";
          ctx.fillText(lbl, rx + 4, ty - 3);
        }
      }
      ctx.restore();
    }
  }

  document.getElementById("frameSlider").value = f;
  document.getElementById("frameLabel").textContent = `Frame ${f} / ${d.end_frame}`;
  const csBadge = d.chunk_sizes && d.chunk_sizes.length ? d.chunk_sizes.join("+") + "px" : "whole";
  document.getElementById("canvasHud").innerHTML =
    `<b>${d.label}</b> · ${d.video_key} · Chunk <b>${csBadge}</b> · U_max ≤ <b>${state.uMax.toFixed(2)}</b><br>` +
    `Frame <b>${f}</b> | Attivi: <b style="color:#4ade80">${keptVis}</b> · Rimossi: <b style="color:#f87171">${remVis}</b> · GT: <b>${gts.length}</b>`;

  renderCurrentFrameSidebarList(preds);
  updateSpectrumWidget(preds);
  if (document.getElementById("tab-rawtxt").classList.contains("active")) updateRawTxtView();
}

function _magmaColor(v255) {
  const t = Math.max(0, Math.min(1, v255 / 255.0));
  if (t < 0.33) {
    const u = t / 0.33;
    return [Math.round(12 + 85*u), Math.round(10 + 18*u), Math.round(38 + 110*u)];
  } else if (t < 0.68) {
    const u = (t - 0.33) / 0.35;
    return [Math.round(97 + 135*u), Math.round(28 + 68*u), Math.round(148 - 30*u)];
  } else {
    const u = (t - 0.68) / 0.32;
    return [Math.round(232 + 23*u), Math.round(96 + 150*u), Math.round(118 + 95*u)];
  }
}

async function updateSpectrumWidget(preds) {
  const d = state.runData;
  const rowEl = document.getElementById("specCanvasRow");
  const hintEl = document.getElementById("specHint");
  const badgeEl = document.getElementById("specBoxBadge");
  if (!d || !preds || !preds.length) {
    rowEl.style.display = "none";
    hintEl.textContent = "Nessun oggetto visibile in questo frame.";
    return;
  }
  let target = null;
  if (state.selectedTrackId !== null) {
    target = preds.find(p => p[0] === state.selectedTrackId) || null;
  }
  if (!target) {
    const keptP = preds.filter(p => isTrackKept(p[0]));
    target = (keptP.length ? keptP : preds)[0];
  }
  if (!target) return;

  const [tid, x1, y1, x2, y2, , cidx] = target;
  const perturb = document.getElementById("selPerturb").value;
  const reqFrame = state.curFrame;
  const reqKey = d.key;
  badgeEl.textContent = `#${tid} ${d.class_names[cidx]}`;
  hintEl.textContent = `Spettro 2D su canonical_struct [${x1},${y1},${x2},${y2}] (pert: ${perturb})`;

  try {
    const sp = await apiJson(
      `/api/spectrum?key=${encodeURIComponent(reqKey)}&frame=${reqFrame}&x1=${x1}&y1=${y1}&x2=${x2}&y2=${y2}&perturb=${encodeURIComponent(perturb)}`
    );
    if (state.activeKey !== reqKey || state.curFrame !== reqFrame) return;
    rowEl.style.display = "flex";

    // 1) Draw 32x32 2D Log-FFT heatmap scaled to 116x116
    const fc = document.getElementById("specFftCanvas");
    const fctx = fc.getContext("2d");
    const off = document.createElement("canvas");
    off.width = 32; off.height = 32;
    const octx = off.getContext("2d");
    const imgD = octx.createImageData(32, 32);
    const grid = sp.fft2_grid_32 || [];
    for (let r = 0; r < 32; r++) {
      const row = grid[r] || [];
      for (let c = 0; c < 32; c++) {
        const [cr, cg, cb] = _magmaColor(row[c] || 0);
        const idx = (r * 32 + c) * 4;
        imgD.data[idx] = cr; imgD.data[idx+1] = cg; imgD.data[idx+2] = cb; imgD.data[idx+3] = 255;
      }
    }
    octx.putImageData(imgD, 0, 0);
    fctx.imageSmoothingEnabled = false;
    fctx.clearRect(0, 0, fc.width, fc.height);
    fctx.drawImage(off, 0, 0, fc.width, fc.height);

    // 2) Draw Radial Octaves (top) & 6 Wavelet Orientation Energies (bottom)
    const bc = document.getElementById("specBarsCanvas");
    const bctx = bc.getContext("2d");
    const BW = bc.width, BH = bc.height;
    bctx.clearRect(0, 0, BW, BH);

    const rad = sp.radial_bands || [];
    const maxR = Math.max(0.01, ...rad);
    bctx.fillStyle = "#94a3b8";
    bctx.font = "9.5px sans-serif";
    bctx.fillText("Fourier–Mellin Ottave (r1..r6)", 6, 11);
    const rw = (BW - 16) / Math.max(1, rad.length);
    rad.forEach((v, i) => {
      const h = Math.max(2, Math.round((v / maxR) * 34));
      bctx.fillStyle = "#38bdf8";
      bctx.fillRect(8 + i * rw + 2, 50 - h, Math.max(4, rw - 5), h);
    });

    const angObj = sp.orientation_energy_deg || {};
    const angKeys = ["0", "30", "60", "90", "120", "150"];
    const angVals = angKeys.map(k => Number(angObj[k] || 0));
    const maxA = Math.max(0.01, ...angVals);
    bctx.fillStyle = "#94a3b8";
    bctx.fillText("Wavelet Morlet Angoli (0°..150°)", 6, 65);
    const aw = (BW - 16) / angKeys.length;
    angVals.forEach((v, i) => {
      const h = Math.max(2, Math.round((v / maxA) * 33));
      bctx.fillStyle = "#34d399";
      bctx.fillRect(8 + i * aw + 2, 103 - h, Math.max(4, aw - 5), h);
      bctx.fillStyle = "#64748b";
      bctx.font = "8.5px monospace";
      bctx.fillText(angKeys[i] + "°", 8 + i * aw + 2, 113);
    });
  } catch (e) {}
}

function renderCurrentFrameSidebarList(preds) {
  const d = state.runData;
  const keptCnt = preds.filter(p => isTrackKept(p[0])).length;
  document.getElementById("curFrameObjCount").textContent = `${keptCnt}/${preds.length}`;
  const el = document.getElementById("frameAnnList");
  if (!preds.length) {
    el.innerHTML = `<div style="color:var(--muted);padding:4px">Nessun oggetto rilevato in questo frame.</div>`;
    return;
  }
  el.innerHTML = preds.map(p => {
    const [tid, x1, y1, x2, y2, occ, cidx] = p;
    const uVal = getTrackU(tid);
    const kept = isTrackKept(tid);
    const cls = (tid === state.selectedTrackId ? " sel" : "") + (kept ? "" : " removed");
    return `<div class="ann-line${cls}" data-tid="${tid}"><span>#${tid} ${d.class_names[cidx]} [${x1},${y1}]</span><span>U=${uVal.toFixed(2)}</span></div>`;
  }).join("");
  el.querySelectorAll(".ann-line").forEach(node => {
    node.onclick = () => selectTrack(Number(node.dataset.tid));
  });
}

function renderTrackInspector(tid) {
  const box = document.getElementById("trackInspector");
  if (tid === null || !state.runData || !state.runData.tracks || !state.runData.tracks[String(tid)]) {
    box.innerHTML = `<span style="color:var(--muted)">Nessuna traccia selezionata. Clicca su una bounding box nel video.</span>`;
    return;
  }
  const ti = state.runData.tracks[String(tid)];
  const u = (state.runData.track_uncertainty || {})[String(tid)];
  const kept = isTrackKept(tid);
  const statusPill = kept ? `<span class="pill good">MANTENUTA</span>` : `<span class="pill bad">RIMOSSA (U > ${state.uMax.toFixed(2)})</span>`;
  let uHtml = "";
  if (u) {
    uHtml = `
      <div class="kv"><span>Incertezza Combinata</span><span><b>${Number(u.u_combined).toFixed(3)}</b></span></div>
      <div class="kv"><span>Epistemica (OOD Energy)</span><span>${Number(u.u_epistemic).toFixed(3)} (E=${Number(u.ood_energy).toFixed(1)})</span></div>
      <div class="kv"><span>Aleatoria (1-p_obj + H)</span><span>${Number(u.u_aleatoric).toFixed(3)} (p=${Number(u.p_object).toFixed(2)}, H=${Number(u.class_entropy).toFixed(2)})</span></div>
      <div class="kv"><span>Temporale (Occ + B)</span><span>${Number(u.u_temporal).toFixed(3)} (occ=${(u.occ_frac*100).toFixed(0)}%, B=${Number(u.abruptness_b).toFixed(2)})</span></div>`;
  }
  box.innerHTML = `
    <div style="margin-bottom:6px;display:flex;justify-content:space-between;align-items:center">
      <b>#${ti.id} · ${ti.label}</b> ${statusPill}
    </div>
    <div class="kv"><span>Regime Moto</span><span>${ti.motion} (${ti.start} → ${ti.end}, ${ti.count} fr)</span></div>
    ${uHtml}
    <div style="margin-top:7px;display:flex;gap:6px">
      <button class="btn btn-xs" onclick="jumpToFrame(${ti.start})">Vai a inizio</button>
      <button class="btn btn-xs" onclick="jumpToFrame(${ti.end})">Vai a fine</button>
    </div>`;
}

function selectTrack(tid) {
  state.selectedTrackId = tid;
  renderTrackInspector(tid);
  drawCurrentFrame();
}

function jumpToFrame(f) {
  if (!state.runData) return;
  state.curFrame = Math.max(state.runData.start_frame, Math.min(state.runData.end_frame, f));
  drawCurrentFrame();
}

async function updateRawTxtView() {
  const d = state.runData;
  if (!d) return;
  const scope = document.getElementById("selTxtScope").value;
  const q = document.getElementById("txtSearch").value.trim().toLowerCase();
  const pre = document.getElementById("rawTxtPre");
  let lines = [];

  if (scope === "frame") {
    const preds = (d.by_frame[String(state.curFrame)] || []).filter(p => isTrackKept(p[0]));
    lines = preds.map(p => `${p[0]} ${p[1]} ${p[2]} ${p[3]} ${p[4]} ${state.curFrame} 0 ${p[5]} 0 "${d.class_names[p[6]]}"`);
  } else {
    const cacheKey = `${d.key}|${state.uMax.toFixed(2)}|${state.uMode}`;
    if (state.rawLinesCacheKey !== cacheKey) {
      const url = `/api/annotations_text?key=${encodeURIComponent(d.key)}&u_max=${state.uMax.toFixed(2)}&u_mode=${encodeURIComponent(state.uMode)}`;
      const txt = await (await fetch(url)).text();
      state.rawLinesCache = txt.trim() ? txt.trim().split("\n") : [];
      state.rawLinesCacheKey = cacheKey;
    }
    if (scope === "track" && state.selectedTrackId !== null) {
      const pref = String(state.selectedTrackId) + " ";
      lines = state.rawLinesCache.filter(ln => ln.startsWith(pref));
    } else {
      lines = state.rawLinesCache.slice(0, 500);
    }
  }
  if (q) lines = lines.filter(ln => ln.toLowerCase().includes(q));
  document.getElementById("txtCount").textContent = `${lines.length} righe visualizzate`;
  pre.textContent = lines.length ? lines.join("\n") : "(nessuna riga trovata)";
}

function stopPlayback() {
  state.playing = false;
  if (state.timer) clearTimeout(state.timer);
  state.timer = null;
  document.getElementById("btnPlay").textContent = "▶ Play";
}

function tickPlay() {
  if (!state.playing || !state.runData) return;
  const fps = (state.runData.fps || 30) * Number(document.getElementById("selSpeed").value);
  const delay = Math.max(25, Math.round(1000 / Math.max(fps, 1)));
  state.curFrame++;
  if (state.curFrame > state.runData.end_frame) state.curFrame = state.runData.start_frame;
  drawCurrentFrame().finally(() => {
    if (state.playing) state.timer = setTimeout(tickPlay, delay);
  });
}

function switchTab(name) {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-pane").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
  if (name === "rawtxt") updateRawTxtView();
}

// Event bindings
document.querySelectorAll(".tab-btn").forEach(b => b.onclick = () => switchTab(b.dataset.tab));
document.getElementById("runFilterInput").oninput = renderRunList;
document.getElementById("btnPlay").onclick = () => {
  if (state.playing) stopPlayback();
  else {
    state.playing = true;
    document.getElementById("btnPlay").textContent = "⏸ Pausa";
    tickPlay();
  }
};
document.getElementById("btnPrev").onclick = () => { stopPlayback(); jumpToFrame(state.curFrame - 1); };
document.getElementById("btnNext").onclick = () => { stopPlayback(); jumpToFrame(state.curFrame + 1); };
document.getElementById("frameSlider").oninput = e => { stopPlayback(); jumpToFrame(Number(e.target.value)); };
document.getElementById("uncSlider").oninput = onUncertaintyChanged;
document.getElementById("selUncMode").onchange = onUncertaintyChanged;
["chkPred","chkGt","chkTrails","chkLabels","chkGrid","chkSplit","chkGhost","chkCertOpacity","selView","selPerturb","splitSlider"].forEach(id => {
  document.getElementById(id).oninput = () => drawCurrentFrame();
});
document.getElementById("selTxtScope").onchange = updateRawTxtView;
document.getElementById("txtSearch").oninput = updateRawTxtView;

canvas.onclick = ev => {
  const rect = canvas.getBoundingClientRect();
  const cx = (ev.clientX - rect.left) * (canvas.width / rect.width);
  const cy = (ev.clientY - rect.top) * (canvas.height / rect.height);
  for (const b of state.curRenderedBoxes) {
    if (cx >= b.x1 && cx <= b.x2 && cy >= b.y1 && cy <= b.y2) {
      selectTrack(b.tid);
      return;
    }
  }
};

document.getElementById("btnSnapshot").onclick = () => {
  const a = document.createElement("a");
  a.download = `syn2pre_frame_${state.curFrame}_u${state.uMax.toFixed(2)}.png`;
  a.href = canvas.toDataURL("image/png");
  a.click();
};

document.addEventListener("keydown", ev => {
  if (["INPUT","TEXTAREA","SELECT"].includes(document.activeElement.tagName)) return;
  if (ev.code === "Space") { ev.preventDefault(); document.getElementById("btnPlay").click(); }
  else if (ev.code === "ArrowRight") { ev.preventDefault(); document.getElementById("btnNext").click(); }
  else if (ev.code === "ArrowLeft") { ev.preventDefault(); document.getElementById("btnPrev").click(); }
});

// Custom file loader modal
const modal = document.getElementById("customModal");
document.getElementById("btnCustomModal").onclick = () => { modal.classList.add("show"); document.getElementById("customErr").textContent = ""; };
document.getElementById("btnCloseModal").onclick = () => modal.classList.remove("show");
document.getElementById("btnSubmitCustom").onclick = async () => {
  try {
    const resp = await apiJson("/api/load_custom", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_path: document.getElementById("inCustomVideo").value,
        annotations_path: document.getElementById("inCustomAnn").value,
        gt_path: document.getElementById("inCustomGt").value,
        chunk_size: Number(document.getElementById("inCustomChunk").value || 0),
        preprocess_method: document.getElementById("inCustomPrep").value,
      }),
    });
    modal.classList.remove("show");
    state.runs = (await apiJson("/api/runs")).runs;
    renderRunList();
    renderBenchmarkTable();
    selectRun(resp.key);
  } catch (err) {
    document.getElementById("customErr").textContent = err.message;
  }
};

// Bootstrap
(async function init() {
  const res = await apiJson("/api/runs");
  state.runs = res.runs || [];
  renderRunList();
  renderBenchmarkTable();
  loadCharts();
  if (state.runs.length > 0) {
    selectRun(state.runs[0].key);
  } else {
    document.getElementById("canvasHud").textContent = "Nessun run trovato in results/. Usa '+ Apri File Locale'.";
  }
})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# HTTP Request Handler & Server Launcher
# ---------------------------------------------------------------------------

def make_handler_class(viewer_state: ChunkViewerState):
    class ChunkViewerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_bytes(
            self,
            data: bytes,
            *,
            content_type: str,
            status: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            self._send_bytes(json.dumps(obj).encode("utf-8"), content_type="application/json; charset=utf-8", status=status)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._send_bytes(INDEX_HTML.encode("utf-8"), content_type="text/html; charset=utf-8")
                return

            if path == "/api/runs":
                self._send_json({"runs": viewer_state.list_runs_json()})
                return

            if path == "/api/charts":
                self._send_json({"charts": list(viewer_state.available_charts().keys())})
                return

            if path == "/api/chart":
                name = qs.get("name", [""])[0]
                p = viewer_state.available_charts().get(name)
                if p is None or not p.is_file():
                    self._send_json({"error": "Chart not found"}, status=404)
                    return
                self._send_bytes(p.read_bytes(), content_type="image/png")
                return

            if path == "/api/run_data":
                key = qs.get("key", [""])[0]
                bundle = viewer_state.get_bundle(key)
                if bundle is None:
                    self._send_json({"error": f"Run not found: {key}"}, status=404)
                    return
                self._send_bytes(bundle.get_run_data_json(), content_type="application/json; charset=utf-8")
                return

            if path == "/api/metrics":
                key = qs.get("key", [""])[0]
                u_max = float(qs.get("u_max", ["1.0"])[0])
                u_mode = qs.get("u_mode", ["combined"])[0]
                bundle = viewer_state.get_bundle(key)
                if bundle is None:
                    self._send_json({"error": f"Run not found: {key}"}, status=404)
                    return
                self._send_json(bundle.compute_filtered_metrics(u_max=u_max, u_mode=u_mode))
                return

            if path == "/api/frame":
                key = qs.get("key", [""])[0]
                fidx = int(qs.get("frame", ["0"])[0])
                view = qs.get("view", ["raw_rgb"])[0]
                perturb = qs.get("perturb", ["none"])[0]
                max_w = int(qs.get("max_w", ["1280"])[0])
                bundle = viewer_state.get_bundle(key)
                if bundle is None:
                    self._send_json({"error": "Run not found"}, status=404)
                    return
                jpg = bundle.get_frame_jpeg(fidx, view=view, perturb=perturb, max_w=max_w)
                if jpg is None:
                    self._send_json({"error": f"Frame {fidx} unavailable"}, status=404)
                    return
                self._send_bytes(jpg, content_type="image/jpeg")
                return

            if path == "/api/spectrum":
                key = qs.get("key", [""])[0]
                fidx = int(qs.get("frame", ["0"])[0])
                x1 = float(qs.get("x1", ["0"])[0])
                y1 = float(qs.get("y1", ["0"])[0])
                x2 = float(qs.get("x2", ["32"])[0])
                y2 = float(qs.get("y2", ["32"])[0])
                perturb = qs.get("perturb", ["none"])[0]
                bundle = viewer_state.get_bundle(key)
                if bundle is None:
                    self._send_json({"error": "Run not found"}, status=404)
                    return
                sp = bundle.get_box_spectrum(fidx, (x1, y1, x2, y2), perturb=perturb)
                if sp is None:
                    self._send_json({"error": f"Frame {fidx} unavailable"}, status=404)
                    return
                self._send_json(sp)
                return

            if path == "/api/annotations_text":
                key = qs.get("key", [""])[0]
                dl = qs.get("download", ["0"])[0] == "1"
                u_max = float(qs.get("u_max", ["1.0"])[0])
                u_mode = qs.get("u_mode", ["combined"])[0]
                bundle = viewer_state.get_bundle(key)
                if bundle is None:
                    self._send_json({"error": "Run not found"}, status=404)
                    return
                raw = (
                    bundle.entry.annotations_path.read_bytes()
                    if u_max >= 0.9999
                    else bundle.format_filtered_sdd_text(u_max=u_max, u_mode=u_mode)
                )
                fname = "annotations.txt" if u_max >= 0.9999 else f"annotations_u{u_max:.2f}_{u_mode}.txt"
                hdr = {"Content-Disposition": f'attachment; filename="{fname}"'} if dl else None
                self._send_bytes(raw, content_type="text/plain; charset=utf-8", extra_headers=hdr)
                return

            if path == "/api/mp4":
                key = qs.get("key", [""])[0]
                bundle = viewer_state.get_bundle(key)
                if bundle is None or bundle.entry.mp4_path is None or not bundle.entry.mp4_path.is_file():
                    self._send_json({"error": "MP4 not available for this run"}, status=404)
                    return
                mp4_p = bundle.entry.mp4_path
                self._send_bytes(
                    mp4_p.read_bytes(),
                    content_type="video/mp4",
                    extra_headers={"Content-Disposition": f'attachment; filename="{mp4_p.name}"'},
                )
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/load_custom":
                self._send_json({"error": "Not found"}, status=404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(body.decode("utf-8"))
                out = viewer_state.register_custom(
                    video_path=req.get("video_path", ""),
                    annotations_path=req.get("annotations_path", ""),
                    gt_path=req.get("gt_path"),
                    chunk_size=int(req.get("chunk_size", 64)),
                    preprocess_method=req.get("preprocess_method", "raw_rgb"),
                )
                self._send_json(out, status=200)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return ChunkViewerHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8795,
    *,
    results_dir: Path | None = None,
    sdd_root: Path | None = None,
) -> tuple[ThreadingHTTPServer, ChunkViewerState]:
    state = ChunkViewerState(results_dir=results_dir, sdd_root=sdd_root)
    server = ThreadingHTTPServer((host, int(port)), make_handler_class(state))
    return server, state


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive Web Viewer for Syn²Pre Chunked & Color-Invariant SDD Annotations.")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8795)
    p.add_argument("--results-dir", type=str, default=str(PROJ_DIR / "results"))
    p.add_argument("--sdd-root", type=str, default=str(PROJ_DIR.parents[1] / "SDD"))
    p.add_argument("--open-browser", action="store_true", help="Automatically open default browser.")
    args = p.parse_args()

    server, state = create_server(
        args.host,
        args.port,
        results_dir=Path(args.results_dir),
        sdd_root=Path(args.sdd_root),
    )
    url = f"http://{args.host}:{args.port}"
    print(f"[Syn2Pre Chunk Web Viewer] Discovered {len(state.entries)} annotated runs.")
    print(f"[Syn2Pre Chunk Web Viewer] Serving at {url}  (Ctrl+C to stop)", flush=True)
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.close_all()


if __name__ == "__main__":
    main()
