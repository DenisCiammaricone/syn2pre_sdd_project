"""Interactive Viewer for Syn²Pre SDD Video Annotator Results (Video + Boxes + Category).

Visualizes ANY raw video paired with an SDD 10-column ``annotations.txt`` (predicted or GT),
with colored bounding boxes by category, track IDs, motion badges (MOV/STAT), occlusion tags,
trajectory trails, category/motion filters, and optional Ground-Truth overlay.

Quick Start:
  # 1. List all available experiment results automatically
  python progetti/sdd_video_annotator/visualize_results.py --list

  # 2. Open interactive desktop player (OpenCV window with play/pause/scrub/filters)
  python progetti/sdd_video_annotator/visualize_results.py --result progetti/sdd_video_annotator/results/real_sdd_nexus_video5 --mode single_frame

  # 3. Open interactive local Web UI in your browser (switches between all scenes & modes!)
  python progetti/sdd_video_annotator/visualize_results.py --web

  # 4. Visualize any custom video + annotations.txt directly
  python progetti/sdd_video_annotator/visualize_results.py --video path/to/video.mov --annotations path/to/annotations.txt --gt path/to/gt_annotations.txt

  # 5. Export a clean filtered snapshot PNG or MP4 (headless)
  python progetti/sdd_video_annotator/visualize_results.py --result progetti/sdd_video_annotator/results/real_sdd_nexus_video5 --mode single_frame --save-frame 550 preview.png
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.parse
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.sdd_format import (  # noqa: E402
    CLASS_COLORS,
    CLASS_NAMES,
    AnnotationRow,
    build_track_motion_map,
    group_by_frame,
    read_annotations,
)
from src.video_io import VideoReader, VideoWriter  # noqa: E402


@dataclass
class DiscoveredRun:
    key: str
    experiment_name: str
    mode: str
    video_path: Path
    annotations_path: Path
    gt_path: Path | None
    frame_range: tuple[int, int] | None
    summary: dict


def _resolve_path(p_str: str | None) -> Path:
    """Resolve possibly relocated legacy paths after moving to syn2pre_sdd_project/02_video_annotator."""
    if not p_str:
        return Path("")
    p = Path(p_str)
    if p.exists():
        return p
    norm = p_str.replace("\\", "/")
    for old_prefix in (
        "progetti/sdd_video_annotator/",
        "progetti/esame_video_annotator/",
        "progetti/syn2pre_vision_limits/",
    ):
        if old_prefix in norm:
            tail = norm.split(old_prefix, 1)[1]
            cand = (PROJ_DIR / tail) if "sdd_video_annotator" in old_prefix else (
                PROJ_DIR.parent / ("01_trajectory_reasoning" if "esame" in old_prefix else "03_vision_limits_diagnostics") / tail
            )
            if cand.exists():
                return cand
    if len(PROJ_DIR.parents) > 2:
        cand_ws = PROJ_DIR.parents[2] / p_str
        if cand_ws.exists():
            return cand_ws
    return p


def discover_results(results_root: Path | None = None) -> list[DiscoveredRun]:
    """Automatically discover all generated experiment runs under ``results/``."""
    root = results_root or (PROJ_DIR / "results")
    if not root.is_dir():
        return []
    runs: list[DiscoveredRun] = []

    for exp_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        exp_json = exp_dir / "experiment_results.json"
        if exp_json.is_file():
            try:
                data = json.loads(exp_json.read_text(encoding="utf-8"))
            except Exception:
                continue
            dataset_str = data.get("dataset", "")
            test_key = data.get("test_video", "")
            # Locate GT annotations.txt if present
            gt_path: Path | None = None
            if test_key and "/" in test_key:
                sc, vn = test_key.split("/", 1)
                if dataset_str == "synthetic_sdd":
                    cand = exp_dir / "synthetic_sdd" / "annotations" / sc / vn / "annotations.txt"
                else:
                    cand = Path(dataset_str) / "annotations" / sc / vn / "annotations.txt"
                if cand.is_file():
                    gt_path = cand

            for mode, bundle in data.get("modes", {}).items():
                run_d = bundle.get("run", {})
                vpath = _resolve_path(run_d.get("video_source", ""))
                apath = _resolve_path(run_d.get("annotations_path", ""))
                if not apath.is_file():
                    cand_a = exp_dir / f"mode_{mode}" / "annotations.txt"
                    if cand_a.is_file():
                        apath = cand_a
                if not vpath.exists() or not apath.is_file():
                    continue
                fr = run_d.get("frame_range")
                fr_t = (int(fr[0]), int(fr[1])) if fr and len(fr) == 2 else None
                runs.append(
                    DiscoveredRun(
                        key=f"{exp_dir.name}/{mode}",
                        experiment_name=exp_dir.name,
                        mode=mode,
                        video_path=vpath,
                        annotations_path=apath,
                        gt_path=gt_path,
                        frame_range=fr_t,
                        summary={
                            "test_video": test_key,
                            "evaluation": bundle.get("evaluation", {}),
                            "run": run_d,
                        },
                    )
                )
        else:
            # Also support single annotate_video.py run directories with run_report.json
            rep = exp_dir / "run_report.json"
            if rep.is_file():
                try:
                    data = json.loads(rep.read_text(encoding="utf-8"))
                except Exception:
                    continue
                run_d = data.get("run", {})
                vpath = _resolve_path(run_d.get("video_source", ""))
                apath = _resolve_path(run_d.get("annotations_path", ""))
                if not apath.is_file():
                    cand_a = exp_dir / "annotations.txt"
                    if cand_a.is_file():
                        apath = cand_a
                if vpath.exists() and apath.is_file():
                    fr = run_d.get("frame_range")
                    fr_t = (int(fr[0]), int(fr[1])) if fr and len(fr) == 2 else None
                    mode = run_d.get("mode", "custom")
                    runs.append(
                        DiscoveredRun(
                            key=f"{exp_dir.name}/{mode}",
                            experiment_name=exp_dir.name,
                            mode=mode,
                            video_path=vpath,
                            annotations_path=apath,
                            gt_path=None,
                            frame_range=fr_t,
                            summary=data,
                        )
                    )
    return runs


def draw_visualization_frame(
    frame_rgb: np.ndarray,
    rows: Sequence[AnnotationRow],
    *,
    frame_idx: int,
    total_frames: int,
    track_motion: dict[int, str],
    trails: dict[int, list[tuple[float, float]]] | None = None,
    gt_rows: Sequence[AnnotationRow] | None = None,
    show_gt: bool = False,
    show_trails: bool = True,
    show_labels: bool = True,
    category_filter: str = "ALL",
    motion_filter: str = "ALL",
    title: str = "Syn2Pre SDD Viewer",
    speed: float = 1.0,
    paused: bool = False,
) -> np.ndarray:
    """Draw video frame + category-colored boxes + labels + legend HUD (fast OpenCV with PIL fallback)."""
    filtered = [
        r for r in rows
        if r.lost == 0
        and (category_filter == "ALL" or r.label == category_filter)
        and (motion_filter == "ALL" or track_motion.get(r.track_id, "moving") == motion_filter.lower())
    ]

    # Count visible detections per category on current frame
    counts: dict[str, int] = {}
    for r in filtered:
        counts[r.label] = counts.get(r.label, 0) + 1

    try:
        import cv2

        canvas = np.asarray(frame_rgb, dtype=np.uint8).copy()
        H, W = canvas.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        # Scale strokes & fonts cleanly for high-res SDD (1400-2000 px) vs small clips (640 px)
        s_fac = max(0.55, min(1.35, max(H, W) / 1400.0))
        box_thick = max(2, int(round(2.4 * s_fac)))
        f_scale = 0.52 * s_fac

        # Optional GT boxes (clean crisp dashed-style thin white border + "GT" corner dot)
        if show_gt and gt_rows:
            for gt in gt_rows:
                if gt.lost != 0:
                    continue
                if category_filter != "ALL" and gt.label != category_filter:
                    continue
                cv2.rectangle(canvas, (gt.xmin, gt.ymin), (gt.xmax, gt.ymax), (255, 255, 255), max(1, box_thick - 1))
                cv2.putText(
                    canvas,
                    f"GT:{gt.label[:3]}",
                    (gt.xmin + 2, min(H - 4, gt.ymax - 3)),
                    font,
                    0.38 * s_fac,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Trajectory trails
        if show_trails and trails:
            active_map = {r.track_id: r for r in filtered}
            for tid, r in active_map.items():
                pts = trails.get(tid)
                if not pts or len(pts) < 2:
                    continue
                rgb = CLASS_COLORS.get(r.label, (255, 255, 255))
                arr_pts = np.array(pts[-35:], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [arr_pts], False, rgb, max(1, box_thick - 1), lineType=cv2.LINE_AA)

        # Predicted boxes + category badges
        for r in filtered:
            rgb = CLASS_COLORS.get(r.label, (255, 255, 255))
            is_occ = r.occluded != 0
            col = (255, 195, 0) if is_occ else rgb

            # Subtle translucent fill on box interior
            x1 = max(0, min(W - 1, r.xmin))
            y1 = max(0, min(H - 1, r.ymin))
            x2 = max(x1 + 1, min(W, r.xmax))
            y2 = max(y1 + 1, min(H, r.ymax))
            roi = canvas[y1:y2, x1:x2]
            if roi.size > 0:
                tint = np.empty_like(roi)
                tint[:] = col
                cv2.addWeighted(tint, 0.16, roi, 0.84, 0.0, roi)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), col, box_thick)

            if show_labels:
                mtag = "STAT" if track_motion.get(r.track_id) == "stationary" else "MOV"
                extra = " OCC" if is_occ else ""
                tag = f"#{r.track_id} {r.label} [{mtag}{extra}]"
                (tw, th), _ = cv2.getTextSize(tag, font, f_scale, max(1, int(round(s_fac))))
                tx = max(0, min(x1, W - tw - 8))
                ty = max(th + 8, y1 - 3)
                cv2.rectangle(canvas, (tx, ty - th - 6), (tx + tw + 8, ty + 2), (14, 18, 26), -1)
                cv2.rectangle(canvas, (tx, ty - th - 6), (tx + tw + 8, ty + 2), col, 1)
                cv2.putText(
                    canvas,
                    tag,
                    (tx + 4, ty - 2),
                    font,
                    f_scale,
                    col,
                    max(1, int(round(s_fac))),
                    cv2.LINE_AA,
                )

        # Top-left HUD
        status = "PAUSED" if paused else f"PLAY {speed:g}x"
        hud = [
            f"{title} | {status}",
            f"Frame {frame_idx}/{max(0, total_frames - 1)} | Visible: {len(filtered)} | Cat: {category_filter} | Motion: {motion_filter}",
            f"GT Overlay: {'ON' if (show_gt and gt_rows is not None) else 'OFF'} | Trails: {'ON' if show_trails else 'OFF'}",
        ]
        if counts:
            cnt_str = "  ".join(f"{k}:{v}" for k, v in sorted(counts.items()))
            hud.append(f"Counts: {cnt_str}")

        hf_scale = 0.56 * s_fac
        hthick = max(1, int(round(1.2 * s_fac)))
        sizes = [cv2.getTextSize(ln, font, hf_scale, hthick)[0] for ln in hud]
        hud_w = max((s[0] for s in sizes), default=200) + 24
        line_h = max((s[1] for s in sizes), default=16) + int(10 * s_fac)
        hud_h = line_h * len(hud) + 16

        # Semi-transparent HUD backdrop
        hy2 = min(H, 10 + hud_h)
        hx2 = min(W, 10 + hud_w)
        hroi = canvas[10:hy2, 10:hx2]
        if hroi.size > 0:
            dark = np.full_like(hroi, (14, 18, 26))
            cv2.addWeighted(dark, 0.78, hroi, 0.22, 0.0, hroi)
        cv2.rectangle(canvas, (10, 10), (hx2, hy2), (75, 145, 230), 1)
        yc = 10 + line_h
        for ln in hud:
            cv2.putText(canvas, ln, (20, yc), font, hf_scale, (240, 246, 255), hthick, cv2.LINE_AA)
            yc += line_h

        # Top-right compact Category Color Legend
        leg_x = max(10, W - int(195 * s_fac) - 12)
        leg_w = min(W - leg_x - 10, int(195 * s_fac))
        leg_h = int((len(CLASS_NAMES) + 1) * (18 * s_fac)) + 14
        if leg_x > hx2 + 20 and leg_h < H - 20:
            lroi = canvas[10 : 10 + leg_h, leg_x : leg_x + leg_w]
            if lroi.size > 0:
                dark = np.full_like(lroi, (14, 18, 26))
                cv2.addWeighted(dark, 0.78, lroi, 0.22, 0.0, lroi)
            cv2.rectangle(canvas, (leg_x, 10), (leg_x + leg_w, 10 + leg_h), (75, 145, 230), 1)
            ly = 10 + int(20 * s_fac)
            cv2.putText(canvas, "Categories", (leg_x + 10, ly), font, 0.50 * s_fac, (240, 246, 255), hthick, cv2.LINE_AA)
            for cname in CLASS_NAMES:
                ly += int(18 * s_fac)
                col = CLASS_COLORS[cname]
                sw = int(11 * s_fac)
                cv2.rectangle(canvas, (leg_x + 10, ly - sw), (leg_x + 10 + sw, ly), col, -1)
                cv2.putText(
                    canvas,
                    f"{cname} ({counts.get(cname, 0)})",
                    (leg_x + 16 + sw, ly),
                    font,
                    0.46 * s_fac,
                    (230, 236, 245),
                    1,
                    cv2.LINE_AA,
                )

        return canvas
    except Exception:
        # Pure PIL fallback if OpenCV is unavailable
        from src.video_io import render_annotated_frame

        return render_annotated_frame(
            frame_rgb,
            filtered,
            frame_idx=frame_idx,
            trails=trails if show_trails else None,
            track_motion=track_motion,
            gt_rows=gt_rows if show_gt else None,
            hud_lines=[f"{title} | Frame {frame_idx} | Objects: {len(filtered)}"],
        )


def _build_trails_up_to(
    by_frame: dict[int, list[AnnotationRow]],
    frame_indices: Sequence[int],
    cur_pos: int,
    max_len: int = 35,
) -> dict[int, list[tuple[float, float]]]:
    start = max(0, cur_pos - max_len + 1)
    trails: dict[int, list[tuple[float, float]]] = {}
    for pos in range(start, cur_pos + 1):
        fidx = frame_indices[pos]
        for r in by_frame.get(fidx, ()):
            if r.lost == 0:
                trails.setdefault(r.track_id, []).append((r.cx, r.cy))
    return trails


def run_opencv_viewer(
    video_path: Path,
    annotations_path: Path,
    *,
    gt_path: Path | None = None,
    title: str = "Syn2Pre SDD Viewer",
    start_frame: int | None = None,
    end_frame: int | None = None,
    max_w: int = 1360,
    max_h: int = 820,
    initial_gt: bool = False,
) -> None:
    """Launch an interactive OpenCV player window with trackbar and keyboard controls."""
    import cv2

    pred_rows = read_annotations(annotations_path, keep_lost=False)
    by_frame = group_by_frame(pred_rows, include_lost=False)
    track_motion = build_track_motion_map(pred_rows)
    gt_by_frame = group_by_frame(read_annotations(gt_path, keep_lost=False)) if (gt_path and gt_path.is_file()) else None

    with VideoReader(video_path) as reader:
        total_v = reader.meta.frame_count
        fps = max(reader.meta.fps, 1.0)
        if start_frame is None:
            start_frame = min(by_frame.keys()) if by_frame else 0
        if end_frame is None:
            end_frame = max(by_frame.keys()) if by_frame else max(0, total_v - 1)
        if total_v > 0:
            end_frame = min(end_frame, total_v - 1)
        frame_indices = list(range(start_frame, end_frame + 1))
        if not frame_indices:
            raise SystemExit("No frames available to visualize.")

        win_name = f"{title} — [Space] Play/Pause | [A/D] Step | [C] Cat | [M] Motion | [G] GT | [Q] Quit"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

        state = {
            "pos": 0,
            "paused": False,
            "show_gt": bool(initial_gt and gt_by_frame is not None),
            "show_trails": True,
            "show_labels": True,
            "cat_idx": 0,
            "mot_idx": 0,
            "speed_idx": 2,  # 1.0x
        }
        cats = ["ALL"] + list(CLASS_NAMES)
        mots = ["ALL", "MOVING", "STATIONARY"]
        speeds = [0.25, 0.5, 1.0, 2.0, 4.0]
        skip_cb = [False]

        def _on_trackbar(val: int) -> None:
            if not skip_cb[0]:
                state["pos"] = max(0, min(len(frame_indices) - 1, int(val)))

        cv2.createTrackbar("Frame", win_name, 0, max(1, len(frame_indices) - 1), _on_trackbar)

        print(f"[Viewer] Opened {video_path.name} ({len(frame_indices)} frames: {frame_indices[0]}..{frame_indices[-1]})")
        print(f"[Viewer] Annotations: {annotations_path} ({len(pred_rows)} visible rows, {len(track_motion)} tracks)")
        print("[Viewer] Keys: Space=Play/Pause | A/D=Prev/Next | B/F=-/+15f | C=Category | M=Moving/Stat | G=GT | T=Trails | L=Labels | +/-=Speed | S=Screenshot | Q/Esc=Quit")

        frame_cache: dict[int, np.ndarray] = {}
        window_sized = False

        while True:
            pos = state["pos"]
            fidx = frame_indices[pos]
            if fidx not in frame_cache:
                fr = reader.read_frame(fidx)
                if fr is None:
                    break
                if len(frame_cache) > 90:
                    frame_cache.pop(next(iter(frame_cache)))
                frame_cache[fidx] = fr
            fr_rgb = frame_cache[fidx]

            trails = _build_trails_up_to(by_frame, frame_indices, pos) if state["show_trails"] else None
            rendered = draw_visualization_frame(
                fr_rgb,
                by_frame.get(fidx, ()),
                frame_idx=fidx,
                total_frames=max(total_v, frame_indices[-1] + 1),
                track_motion=track_motion,
                trails=trails,
                gt_rows=gt_by_frame.get(fidx, ()) if gt_by_frame is not None else None,
                show_gt=state["show_gt"],
                show_trails=state["show_trails"],
                show_labels=state["show_labels"],
                category_filter=cats[state["cat_idx"]],
                motion_filter=mots[state["mot_idx"]],
                title=title,
                speed=speeds[state["speed_idx"]],
                paused=state["paused"],
            )

            # Resize display frame to fit screen cleanly
            rh, rw = rendered.shape[:2]
            scale = min(1.0, max_w / float(rw), max_h / float(rh))
            disp = cv2.resize(rendered, (int(rw * scale), int(rh * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else rendered
            if not window_sized:
                cv2.resizeWindow(win_name, disp.shape[1], disp.shape[0])
                window_sized = True

            skip_cb[0] = True
            cv2.setTrackbarPos("Frame", win_name, pos)
            skip_cb[0] = False

            cv2.imshow(win_name, cv2.cvtColor(disp, cv2.COLOR_RGB2BGR))

            delay_ms = 30 if state["paused"] else max(1, int(round(1000.0 / (fps * speeds[state["speed_idx"]]))))
            key = cv2.waitKey(delay_ms) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                state["paused"] = not state["paused"]
            elif key in (ord("d"), ord("D"), 83):
                state["paused"] = True
                state["pos"] = min(len(frame_indices) - 1, pos + 1)
            elif key in (ord("a"), ord("A"), 81):
                state["paused"] = True
                state["pos"] = max(0, pos - 1)
            elif key in (ord("f"), ord("F")):
                state["paused"] = True
                state["pos"] = min(len(frame_indices) - 1, pos + 15)
            elif key in (ord("b"), ord("B")):
                state["paused"] = True
                state["pos"] = max(0, pos - 15)
            elif key in (ord("g"), ord("G")):
                if gt_by_frame is not None:
                    state["show_gt"] = not state["show_gt"]
            elif key in (ord("t"), ord("T")):
                state["show_trails"] = not state["show_trails"]
            elif key in (ord("l"), ord("L")):
                state["show_labels"] = not state["show_labels"]
            elif key in (ord("c"), ord("C")):
                state["cat_idx"] = (state["cat_idx"] + 1) % len(cats)
            elif key in (ord("m"), ord("M")):
                state["mot_idx"] = (state["mot_idx"] + 1) % len(mots)
            elif key in (ord("+"), ord("=")):
                state["speed_idx"] = min(len(speeds) - 1, state["speed_idx"] + 1)
            elif key in (ord("-"), ord("_")):
                state["speed_idx"] = max(0, state["speed_idx"] - 1)
            elif key in (ord("s"), ord("S")):
                shot = annotations_path.parent / f"screenshot_frame_{fidx:06d}.png"
                Image.fromarray(rendered).save(shot)
                print(f"[Viewer] Saved screenshot -> {shot}")
            elif not state["paused"]:
                state["pos"] = (pos + 1) % len(frame_indices)

            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break

        cv2.destroyAllWindows()


def export_snapshot_or_video(
    video_path: Path,
    annotations_path: Path,
    *,
    gt_path: Path | None = None,
    title: str = "Syn2Pre SDD Viewer",
    save_frame: tuple[int, Path] | None = None,
    export_mp4: Path | None = None,
    start_frame: int | None = None,
    end_frame: int | None = None,
    category_filter: str = "ALL",
    motion_filter: str = "ALL",
    show_gt: bool = False,
) -> Path:
    """Headless export of a single annotated PNG frame or a filtered annotated MP4 video."""
    pred_rows = read_annotations(annotations_path, keep_lost=False)
    by_frame = group_by_frame(pred_rows, include_lost=False)
    track_motion = build_track_motion_map(pred_rows)
    gt_by_frame = group_by_frame(read_annotations(gt_path, keep_lost=False)) if (gt_path and gt_path.is_file()) else None

    with VideoReader(video_path) as reader:
        total_v = reader.meta.frame_count
        if save_frame is not None:
            fidx, out_png = save_frame
            fr = reader.read_frame(fidx)
            if fr is None:
                raise RuntimeError(f"Frame {fidx} out of range for {video_path}")
            lo = max(0, fidx - 35)
            seq = list(range(lo, fidx + 1))
            trails = _build_trails_up_to(by_frame, seq, len(seq) - 1)
            rendered = draw_visualization_frame(
                fr,
                by_frame.get(fidx, ()),
                frame_idx=fidx,
                total_frames=max(total_v, fidx + 1),
                track_motion=track_motion,
                trails=trails,
                gt_rows=gt_by_frame.get(fidx, ()) if gt_by_frame is not None else None,
                show_gt=show_gt,
                category_filter=category_filter,
                motion_filter=motion_filter,
                title=title,
            )
            out_png.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rendered).save(out_png)
            return out_png

        assert export_mp4 is not None
        s_f = start_frame if start_frame is not None else (min(by_frame.keys()) if by_frame else 0)
        e_f = end_frame if end_frame is not None else (max(by_frame.keys()) if by_frame else max(0, total_v - 1))
        if total_v > 0:
            e_f = min(e_f, total_v - 1)
        seq = list(range(s_f, e_f + 1))
        with VideoWriter(export_mp4, reader.meta.width, reader.meta.height, fps=reader.meta.fps) as writer:
            for pos, fidx in enumerate(seq):
                fr = reader.read_frame(fidx)
                if fr is None:
                    break
                trails = _build_trails_up_to(by_frame, seq, pos)
                rendered = draw_visualization_frame(
                    fr,
                    by_frame.get(fidx, ()),
                    frame_idx=fidx,
                    total_frames=max(total_v, e_f + 1),
                    track_motion=track_motion,
                    trails=trails,
                    gt_rows=gt_by_frame.get(fidx, ()) if gt_by_frame is not None else None,
                    show_gt=show_gt,
                    category_filter=category_filter,
                    motion_filter=motion_filter,
                    title=title,
                )
                writer.write(rendered)
            return writer.close()


_WEB_HTML = """<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8" />
<title>Syn2Pre SDD Results Viewer</title>
<style>
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: #0d1117; color: #e6edf3; }
  header { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; padding: 10px 16px; background: #161b22; border-bottom: 1px solid #30363d; }
  select, button, input[type=range] { background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 6px 10px; font-size: 13px; }
  button:hover { background: #30363d; cursor: pointer; }
  label { font-size: 13px; display: inline-flex; align-items: center; gap: 4px; }
  .stage { display: flex; justify-content: center; align-items: center; padding: 12px; min-height: 70vh; }
  #frameImg { max-width: 96vw; max-height: 78vh; border: 1px solid #30363d; border-radius: 8px; background: #000; }
  .bar { display: flex; align-items: center; gap: 10px; padding: 8px 16px; background: #161b22; border-top: 1px solid #30363d; }
  #slider { flex: 1; }
  .meta { font-size: 12px; color: #8b949e; padding: 6px 16px; }
</style>
</head>
<body>
<header>
  <strong>Syn²Pre SDD Viewer</strong>
  <select id="runSel"></select>
  <select id="catSel">
    <option value="ALL">Category: ALL</option>
    <option value="Pedestrian">Pedestrian</option>
    <option value="Biker">Biker</option>
    <option value="Skater">Skater</option>
    <option value="Cart">Cart</option>
    <option value="Car">Car</option>
    <option value="Bus">Bus</option>
  </select>
  <select id="motSel">
    <option value="ALL">Motion: ALL</option>
    <option value="MOVING">Moving only</option>
    <option value="STATIONARY">Stationary only</option>
  </select>
  <label><input type="checkbox" id="gtChk" checked /> GT overlay</label>
  <label><input type="checkbox" id="trailChk" checked /> Trails</label>
  <label><input type="checkbox" id="lblChk" checked /> Labels</label>
</header>
<div class="meta" id="metaBox">Loading runs...</div>
<div class="stage"><img id="frameImg" alt="Annotated Frame" /></div>
<div class="bar">
  <button id="playBtn">Play</button>
  <button id="prevBtn">-1</button>
  <button id="nextBtn">+1</button>
  <button id="prev10Btn">-10</button>
  <button id="next10Btn">+10</button>
  <input type="range" id="slider" min="0" max="0" value="0" />
  <span id="frameLbl">Frame 0</span>
</div>
<script>
let runs = [];
let curRun = null;
let playing = false;
let timer = null;
let loading = false;

async function init() {
  const res = await fetch('/api/runs');
  runs = await res.json();
  const sel = document.getElementById('runSel');
  sel.innerHTML = '';
  runs.forEach((r, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = r.key + ' (' + r.n_frames + 'f)';
    sel.appendChild(opt);
  });
  sel.onchange = () => selectRun(parseInt(sel.value, 10));
  ['catSel','motSel','gtChk','trailChk','lblChk'].forEach(id => {
    document.getElementById(id).onchange = () => renderFrame();
  });
  document.getElementById('slider').oninput = () => renderFrame();
  document.getElementById('playBtn').onclick = togglePlay;
  document.getElementById('prevBtn').onclick = () => step(-1);
  document.getElementById('nextBtn').onclick = () => step(1);
  document.getElementById('prev10Btn').onclick = () => step(-10);
  document.getElementById('next10Btn').onclick = () => step(10);
  if (runs.length) selectRun(0);
}

function selectRun(idx) {
  stopPlay();
  curRun = runs[idx];
  const sl = document.getElementById('slider');
  sl.min = curRun.start_frame;
  sl.max = curRun.end_frame;
  sl.value = curRun.start_frame;
  document.getElementById('metaBox').textContent = curRun.meta_line;
  renderFrame();
}

function step(delta) {
  stopPlay();
  const sl = document.getElementById('slider');
  const v = Math.max(parseInt(sl.min,10), Math.min(parseInt(sl.max,10), parseInt(sl.value,10) + delta));
  sl.value = v;
  renderFrame();
}

function togglePlay() {
  if (playing) { stopPlay(); return; }
  playing = true;
  document.getElementById('playBtn').textContent = 'Pause';
  tick();
}

function stopPlay() {
  playing = false;
  document.getElementById('playBtn').textContent = 'Play';
  if (timer) { clearTimeout(timer); timer = null; }
}

async function tick() {
  if (!playing || !curRun) return;
  await renderFrame();
  const sl = document.getElementById('slider');
  let nxt = parseInt(sl.value, 10) + 1;
  if (nxt > parseInt(sl.max, 10)) nxt = parseInt(sl.min, 10);
  sl.value = nxt;
  if (playing) timer = setTimeout(tick, 90);
}

function renderFrame() {
  if (!curRun) return Promise.resolve();
  const f = document.getElementById('slider').value;
  document.getElementById('frameLbl').textContent = 'Frame ' + f + ' / ' + curRun.end_frame;
  const q = new URLSearchParams({
    key: curRun.key,
    frame: f,
    cat: document.getElementById('catSel').value,
    mot: document.getElementById('motSel').value,
    gt: document.getElementById('gtChk').checked ? '1' : '0',
    trails: document.getElementById('trailChk').checked ? '1' : '0',
    labels: document.getElementById('lblChk').checked ? '1' : '0',
  });
  return new Promise(resolve => {
    const img = document.getElementById('frameImg');
    img.onload = () => resolve();
    img.onerror = () => resolve();
    img.src = '/api/frame.jpg?' + q.toString();
  });
}

init();
</script>
</body>
</html>
"""


def run_web_viewer(runs: Sequence[DiscoveredRun], *, port: int = 8789, open_browser: bool = True) -> None:
    """Serve an interactive browser viewer switching across all discovered SDD results."""
    if not runs:
        raise SystemExit(f"No results found under {PROJ_DIR / 'results'}.")

    loaded_cache: dict[str, dict] = {}
    run_map = {r.key: r for r in runs}

    def _get_loaded(key: str) -> dict:
        if key not in loaded_cache:
            r = run_map[key]
            pred_rows = read_annotations(r.annotations_path, keep_lost=False)
            by_f = group_by_frame(pred_rows, include_lost=False)
            tm = build_track_motion_map(pred_rows)
            gt_by_f = group_by_frame(read_annotations(r.gt_path, keep_lost=False)) if (r.gt_path and r.gt_path.is_file()) else None
            reader = VideoReader(r.video_path)
            s_f = r.frame_range[0] if r.frame_range else (min(by_f.keys()) if by_f else 0)
            e_f = r.frame_range[1] if r.frame_range else (max(by_f.keys()) if by_f else max(0, reader.meta.frame_count - 1))
            loaded_cache[key] = {
                "run": r,
                "by_frame": by_f,
                "track_motion": tm,
                "gt_by_frame": gt_by_f,
                "reader": reader,
                "start_frame": s_f,
                "end_frame": e_f,
            }
        return loaded_cache[key]

    runs_meta = []
    for r in runs:
        ev = r.summary.get("evaluation", {}).get("overall", {})
        s_f = r.frame_range[0] if r.frame_range else 0
        e_f = r.frame_range[1] if r.frame_range else 0
        f1_s = f"F1={ev['f1']*100:.1f}% P={ev['precision']*100:.1f}% R={ev['recall']*100:.1f}% IoU={ev['mean_iou']:.3f} ClsAcc={ev['class_accuracy_on_matched']*100:.1f}%" if ev else ""
        runs_meta.append(
            {
                "key": r.key,
                "start_frame": s_f,
                "end_frame": e_f,
                "n_frames": max(1, e_f - s_f + 1),
                "meta_line": f"{r.key} | video={r.video_path.name} | {f1_s}",
            }
        )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = _WEB_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/runs":
                body = json.dumps(runs_meta).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/frame.jpg":
                qs = urllib.parse.parse_qs(parsed.query)
                key = qs.get("key", [runs[0].key])[0]
                if key not in run_map:
                    self.send_error(404)
                    return
                fidx = int(qs.get("frame", ["0"])[0])
                cat = qs.get("cat", ["ALL"])[0]
                mot = qs.get("mot", ["ALL"])[0]
                show_gt = qs.get("gt", ["1"])[0] == "1"
                show_trails = qs.get("trails", ["1"])[0] == "1"
                show_labels = qs.get("labels", ["1"])[0] == "1"

                bundle = _get_loaded(key)
                fr = bundle["reader"].read_frame(fidx)
                if fr is None:
                    self.send_error(404)
                    return
                lo = max(bundle["start_frame"], fidx - 35)
                seq = list(range(lo, fidx + 1))
                trails = _build_trails_up_to(bundle["by_frame"], seq, len(seq) - 1) if show_trails else None
                rendered = draw_visualization_frame(
                    fr,
                    bundle["by_frame"].get(fidx, ()),
                    frame_idx=fidx,
                    total_frames=max(bundle["reader"].meta.frame_count, bundle["end_frame"] + 1),
                    track_motion=bundle["track_motion"],
                    trails=trails,
                    gt_rows=bundle["gt_by_frame"].get(fidx, ()) if bundle["gt_by_frame"] is not None else None,
                    show_gt=show_gt,
                    show_trails=show_trails,
                    show_labels=show_labels,
                    category_filter=cat,
                    motion_filter=mot,
                    title=key,
                )
                # Resize large frames to <=1280px wide for snappy browser streaming
                im = Image.fromarray(rendered)
                if im.width > 1280:
                    nh = int(round(im.height * 1280.0 / im.width))
                    im = im.resize((1280, nh), Image.BILINEAR)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=84)
                jpg = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            self.send_error(404)

    url = f"http://127.0.0.1:{port}/"
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[Web Viewer] Serving {len(runs)} runs at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        for b in loaded_cache.values():
            b["reader"].close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize Syn²Pre SDD results (Video + Boxes + Category).")
    p.add_argument("--list", action="store_true", help="List all auto-discovered results under results/ and exit.")
    p.add_argument("--web", action="store_true", help="Launch interactive browser viewer at http://127.0.0.1:<port>.")
    p.add_argument("--port", type=int, default=8789, help="Port for --web server.")
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser in --web mode.")
    p.add_argument("--result", type=str, default=None, help="Experiment folder under results/ (e.g. progetti/sdd_video_annotator/results/real_sdd_nexus_video5).")
    p.add_argument("--mode", type=str, default="hybrid", help="Mode/stage inside --result folder (e.g. sharp_diff, E4_strict_gate, E5_strict_alpha).")
    p.add_argument("--video", type=str, default=None, help="Explicit video path (.mov/.mp4/.npz/frames dir).")
    p.add_argument("--annotations", type=str, default=None, help="Explicit SDD annotations.txt path.")
    p.add_argument("--gt", type=str, default=None, help="Optional ground-truth SDD annotations.txt path.")
    p.add_argument("--start-frame", type=int, default=None)
    p.add_argument("--end-frame", type=int, default=None)
    p.add_argument("--category", type=str, default="ALL", help="Initial category filter (ALL or SDD class name).")
    p.add_argument("--motion", type=str, default="ALL", help="Initial motion filter (ALL, MOVING, STATIONARY).")
    p.add_argument("--show-gt", action="store_true", help="Show white GT overlay boxes on startup/export.")
    p.add_argument("--save-frame", nargs=2, metavar=("FRAME_IDX", "OUT_PNG"), default=None, help="Export one annotated frame as PNG (headless).")
    p.add_argument("--export-mp4", type=str, default=None, help="Export filtered annotated video to MP4 (headless).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs = discover_results()

    if args.list:
        if not runs:
            print(f"No discovered results under {PROJ_DIR / 'results'}.")
            return
        print(f"Discovered {len(runs)} runs:")
        for r in runs:
            ev = r.summary.get("evaluation", {}).get("overall", {})
            ev_s = f"F1={ev['f1']*100:.1f}% ClsAcc={ev['class_accuracy_on_matched']*100:.1f}%" if ev else ""
            print(f"  - {r.key:38s} | frames={r.frame_range} | {ev_s}")
        return

    if args.web:
        run_web_viewer(runs, port=args.port, open_browser=not args.no_browser)
        return

    # Resolve video + annotations + optional GT
    vpath: Path
    apath: Path
    gt_path: Path | None = Path(args.gt) if args.gt else None
    title = "Syn2Pre SDD Viewer"
    s_f = args.start_frame
    e_f = args.end_frame

    if args.video and args.annotations:
        vpath = Path(args.video)
        apath = Path(args.annotations)
        title = f"{vpath.parent.name}/{vpath.name}"
    elif args.result:
        res_dir = Path(args.result)
        match = next(
            (r for r in runs if r.experiment_name == res_dir.name and r.mode == args.mode),
            None,
        )
        if match is None:
            # Try direct mode_<mode>/annotations.txt
            cand_ann = res_dir / f"mode_{args.mode}" / "annotations.txt"
            if not cand_ann.is_file():
                raise SystemExit(f"Could not find mode '{args.mode}' inside {res_dir}. Use --list to inspect available runs.")
            raise SystemExit(f"Found {cand_ann} but missing experiment_results.json; pass --video and --annotations explicitly.")
        vpath = match.video_path
        apath = match.annotations_path
        if gt_path is None:
            gt_path = match.gt_path
        title = match.key
        if s_f is None and match.frame_range:
            s_f = match.frame_range[0]
        if e_f is None and match.frame_range:
            e_f = match.frame_range[1]
    else:
        if not runs:
            raise SystemExit("No results found. Pass --video and --annotations, or run run_experiments.py first.")
        # Default to first real SDD run if available, else first discovered run
        pick = next((r for r in runs if "real_sdd" in r.experiment_name), runs[0])
        vpath = pick.video_path
        apath = pick.annotations_path
        gt_path = pick.gt_path
        title = pick.key
        if s_f is None and pick.frame_range:
            s_f = pick.frame_range[0]
        if e_f is None and pick.frame_range:
            e_f = pick.frame_range[1]

    if args.save_frame:
        out_p = export_snapshot_or_video(
            vpath,
            apath,
            gt_path=gt_path,
            title=title,
            save_frame=(int(args.save_frame[0]), Path(args.save_frame[1])),
            category_filter=args.category,
            motion_filter=args.motion,
            show_gt=args.show_gt,
        )
        print(f"[Viewer] Saved annotated snapshot -> {out_p}")
        return

    if args.export_mp4:
        out_p = export_snapshot_or_video(
            vpath,
            apath,
            gt_path=gt_path,
            title=title,
            export_mp4=Path(args.export_mp4),
            start_frame=s_f,
            end_frame=e_f,
            category_filter=args.category,
            motion_filter=args.motion,
            show_gt=args.show_gt,
        )
        print(f"[Viewer] Exported annotated video -> {out_p}")
        return

    run_opencv_viewer(
        vpath,
        apath,
        gt_path=gt_path,
        title=title,
        start_frame=s_f,
        end_frame=e_f,
        initial_gt=args.show_gt,
    )


if __name__ == "__main__":
    main()
