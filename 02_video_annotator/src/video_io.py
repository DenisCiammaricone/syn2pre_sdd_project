"""Multi-backend Video Reader, Writer, and Pure-PIL SDD Annotated Frame Renderer.

Reading backends (auto-selected in priority order):
1. Directory of images (``.png``, ``.jpg``, ``.jpeg``) — zero extra dependencies.
2. ``.npz`` frame archive (``frames`` uint8 array of shape ``(T, H, W, 3)``).
3. ``.gif`` via Pillow.
4. ``cv2.VideoCapture`` (OpenCV) for ``.mov``, ``.mp4``, ``.avi``, ``.mkv``.
5. ``imageio`` + ``imageio_ffmpeg`` for ``.mov``, ``.mp4``, ``.avi``.
6. ``ffmpeg`` CLI subprocess pipe (if installed on PATH).

Writing backends:
- ``.mp4`` / ``.avi`` via OpenCV, imageio-ffmpeg, or ffmpeg subprocess.
- ``.gif`` via Pillow (always available).
- Frame folder (if output path has no extension or ``.frames``).
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .sdd_format import CLASS_COLORS, AnnotationRow

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv", ".webm", ".m4v"}


def available_video_backends() -> dict[str, bool]:
    """Report which video codec backends are available in the current Python env."""
    backends = {"cv2": False, "imageio_ffmpeg": False, "ffmpeg_cli": False, "pil_frames": True}
    try:
        import cv2  # noqa: F401
        backends["cv2"] = True
    except Exception:
        pass
    try:
        import imageio  # noqa: F401
        import imageio_ffmpeg  # noqa: F401
        backends["imageio_ffmpeg"] = True
    except Exception:
        pass
    backends["ffmpeg_cli"] = shutil.which("ffmpeg") is not None
    return backends


@dataclass(slots=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int
    backend: str


class VideoReader:
    """Unified random-access and streaming RGB uint8 ``(H, W, 3)`` video reader."""

    def __init__(self, source: str | Path, *, default_fps: float = 30.0) -> None:
        self.source = Path(source)
        self._default_fps = float(default_fps)
        self._backend = ""
        self._cap = None
        self._frame_files: list[Path] = []
        self._frames_arr: np.ndarray | None = None
        self._imageio_reader = None
        self._ffmpeg_frames: np.ndarray | None = None
        self.meta: VideoMetadata = self._open()

    def _open(self) -> VideoMetadata:
        if self.source.is_dir():
            files = sorted(
                p for p in self.source.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if not files:
                raise FileNotFoundError(f"No image frames found in directory: {self.source}")
            self._frame_files = files
            self._backend = "image_dir"
            with Image.open(files[0]) as im:
                w, h = im.size
            return VideoMetadata(w, h, self._default_fps, len(files), self._backend)

        if not self.source.exists():
            raise FileNotFoundError(f"Video source not found: {self.source}")

        ext = self.source.suffix.lower()
        if ext == ".npz":
            data = np.load(self.source)
            frames = data["frames"]
            fps = float(data["fps"]) if "fps" in data else self._default_fps
            self._frames_arr = np.asarray(frames, dtype=np.uint8)
            self._backend = "npz"
            t, h, w = self._frames_arr.shape[:3]
            return VideoMetadata(int(w), int(h), fps, int(t), self._backend)

        if ext == ".gif":
            frames_list: list[np.ndarray] = []
            with Image.open(self.source) as im:
                duration_ms = im.info.get("duration", 1000.0 / self._default_fps)
                fps = 1000.0 / max(float(duration_ms), 1.0)
                n_frames = getattr(im, "n_frames", 1)
                for idx in range(n_frames):
                    im.seek(idx)
                    frames_list.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
            self._frames_arr = np.stack(frames_list, axis=0)
            self._backend = "gif"
            t, h, w = self._frames_arr.shape[:3]
            return VideoMetadata(int(w), int(h), fps, int(t), self._backend)

        # Standard compressed video (.mov, .mp4, .avi, ...)
        try:
            import cv2

            cap = cv2.VideoCapture(str(self.source))
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(cap.get(cv2.CAP_PROP_FPS)) or self._default_fps
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self._cap = cap
                self._backend = "cv2"
                return VideoMetadata(w, h, fps, max(n, 0), self._backend)
            cap.release()
        except Exception:
            pass

        try:
            import imageio.v2 as iio
            import imageio_ffmpeg  # noqa: F401

            reader = iio.get_reader(str(self.source), "ffmpeg")
            meta = reader.get_meta_data()
            w, h = meta.get("size", (0, 0))
            fps = float(meta.get("fps", self._default_fps))
            n = int(reader.count_frames())
            self._imageio_reader = reader
            self._backend = "imageio_ffmpeg"
            return VideoMetadata(int(w), int(h), fps, n, self._backend)
        except Exception:
            pass

        if shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None:
            return self._open_ffmpeg_probe()

        raise RuntimeError(
            f"Cannot decode compressed video '{self.source.name}': no codec backend found.\n"
            "Install OpenCV or imageio-ffmpeg in your Python environment:\n"
            "    pip install opencv-python\n"
            "or:\n"
            "    pip install imageio-ffmpeg\n"
            "(Alternatively, extract frames to a PNG/JPG folder and pass the folder path.)"
        )

    def _open_ffmpeg_probe(self) -> VideoMetadata:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(self.source),
        ]
        out = subprocess.check_output(cmd, text=True).strip().splitlines()
        w = int(out[0])
        h = int(out[1])
        fps_str = out[2]
        if "/" in fps_str:
            num, den = fps_str.split("/")
            fps = float(num) / max(float(den), 1.0)
        else:
            fps = float(fps_str)
        n = int(out[3]) if len(out) > 3 and out[3].isdigit() else 0
        self._backend = "ffmpeg_cli"
        return VideoMetadata(w, h, fps, n, self._backend)

    def read_frame(self, frame_idx: int) -> np.ndarray | None:
        """Read a single RGB uint8 frame ``(H, W, 3)`` by zero-based index."""
        if frame_idx < 0:
            return None
        if self._backend == "image_dir":
            if frame_idx >= len(self._frame_files):
                return None
            with Image.open(self._frame_files[frame_idx]) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        if self._backend in ("npz", "gif"):
            assert self._frames_arr is not None
            if frame_idx >= len(self._frames_arr):
                return None
            return self._frames_arr[frame_idx].copy()
        if self._backend == "cv2":
            import cv2

            assert self._cap is not None
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                return None
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self._backend == "imageio_ffmpeg":
            assert self._imageio_reader is not None
            try:
                frame = self._imageio_reader.get_data(int(frame_idx))
                return np.asarray(frame, dtype=np.uint8)[..., :3]
            except Exception:
                return None
        if self._backend == "ffmpeg_cli":
            if self._ffmpeg_frames is None:
                self._ffmpeg_frames = np.stack([f for _, f in self.iter_frames()], axis=0)
            if frame_idx >= len(self._ffmpeg_frames):
                return None
            return self._ffmpeg_frames[frame_idx].copy()
        return None

    def iter_frames(
        self,
        *,
        start_frame: int = 0,
        max_frames: int | None = None,
        step: int = 1,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(frame_idx, rgb_uint8_array)`` sequentially."""
        step = max(1, int(step))
        start_frame = max(0, int(start_frame))
        end_frame = None if max_frames is None else start_frame + int(max_frames) * step

        if self._backend == "image_dir":
            limit = len(self._frame_files) if end_frame is None else min(len(self._frame_files), end_frame)
            for idx in range(start_frame, limit, step):
                with Image.open(self._frame_files[idx]) as im:
                    yield idx, np.asarray(im.convert("RGB"), dtype=np.uint8)
            return

        if self._backend in ("npz", "gif"):
            assert self._frames_arr is not None
            limit = len(self._frames_arr) if end_frame is None else min(len(self._frames_arr), end_frame)
            for idx in range(start_frame, limit, step):
                yield idx, self._frames_arr[idx].copy()
            return

        if self._backend == "cv2":
            import cv2

            assert self._cap is not None
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            idx = start_frame
            yielded = 0
            while True:
                if max_frames is not None and yielded >= max_frames:
                    break
                ok, bgr = self._cap.read()
                if not ok or bgr is None:
                    break
                if (idx - start_frame) % step == 0:
                    yield idx, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    yielded += 1
                idx += 1
            return

        if self._backend == "imageio_ffmpeg":
            assert self._imageio_reader is not None
            yielded = 0
            for idx, frame in enumerate(self._imageio_reader):
                if idx < start_frame:
                    continue
                if (idx - start_frame) % step != 0:
                    continue
                if max_frames is not None and yielded >= max_frames:
                    break
                yield idx, np.asarray(frame, dtype=np.uint8)[..., :3]
                yielded += 1
            return

        if self._backend == "ffmpeg_cli":
            w, h = self.meta.width, self.meta.height
            cmd = [
                "ffmpeg", "-v", "error", "-i", str(self.source),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
            frame_bytes = w * h * 3
            idx = 0
            yielded = 0
            try:
                assert proc.stdout is not None
                while True:
                    raw = proc.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    if idx >= start_frame and (idx - start_frame) % step == 0:
                        if max_frames is not None and yielded >= max_frames:
                            break
                        arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy()
                        yield idx, arr
                        yielded += 1
                    idx += 1
            finally:
                proc.terminate()
                proc.wait()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._imageio_reader is not None:
            self._imageio_reader.close()
            self._imageio_reader = None

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class VideoWriter:
    """Unified annotated video writer supporting ``.mp4``, ``.avi``, ``.gif``, or frame folders."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float = 30.0,
    ) -> None:
        self.requested_path = Path(output_path)
        self.actual_path = self.requested_path
        self.width = int(width)
        self.height = int(height)
        self.fps = float(max(fps, 1.0))
        self._backend = ""
        self._cv_writer = None
        self._iio_writer = None
        self._ffmpeg_proc = None
        self._gif_frames: list[Image.Image] = []
        self._frame_counter = 0
        self._setup()

    def _setup(self) -> None:
        ext = self.requested_path.suffix.lower()
        if ext == "" or ext == ".frames":
            self.actual_path.mkdir(parents=True, exist_ok=True)
            self._backend = "image_dir"
            return

        self.requested_path.parent.mkdir(parents=True, exist_ok=True)
        if ext == ".gif":
            self._backend = "gif"
            return

        # Try OpenCV for .mp4 / .avi
        try:
            import cv2

            fourcc = cv2.VideoWriter_fourcc(*("mp4v" if ext == ".mp4" else "XVID"))
            writer = cv2.VideoWriter(str(self.requested_path), fourcc, self.fps, (self.width, self.height))
            if writer.isOpened():
                self._cv_writer = writer
                self._backend = "cv2"
                return
            writer.release()
        except Exception:
            pass

        # Try imageio-ffmpeg
        try:
            import imageio.v2 as iio
            import imageio_ffmpeg  # noqa: F401

            self._iio_writer = iio.get_writer(str(self.requested_path), fps=self.fps, codec="libx264")
            self._backend = "imageio_ffmpeg"
            return
        except Exception:
            pass

        # Try ffmpeg CLI
        if shutil.which("ffmpeg") is not None:
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{self.width}x{self.height}",
                "-r", f"{self.fps:.3f}",
                "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(self.requested_path),
            ]
            self._ffmpeg_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self._backend = "ffmpeg_cli"
            return

        # Graceful fallback to animated GIF so pipeline ALWAYS produces a viewable annotated video
        self.actual_path = self.requested_path.with_suffix(".gif")
        self._backend = "gif"

    @property
    def backend(self) -> str:
        return self._backend

    def write(self, rgb_frame: np.ndarray) -> None:
        frame = np.asarray(rgb_frame, dtype=np.uint8)
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            frame = np.asarray(
                Image.fromarray(frame).resize((self.width, self.height), Image.BILINEAR),
                dtype=np.uint8,
            )
        if self._backend == "cv2":
            import cv2

            assert self._cv_writer is not None
            self._cv_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        elif self._backend == "imageio_ffmpeg":
            assert self._iio_writer is not None
            self._iio_writer.append_data(frame)
        elif self._backend == "ffmpeg_cli":
            assert self._ffmpeg_proc is not None and self._ffmpeg_proc.stdin is not None
            self._ffmpeg_proc.stdin.write(frame.tobytes())
        elif self._backend == "gif":
            self._gif_frames.append(Image.fromarray(frame))
        elif self._backend == "image_dir":
            Image.fromarray(frame).save(self.actual_path / f"frame_{self._frame_counter:06d}.png")
        self._frame_counter += 1

    def close(self) -> Path:
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None
        if self._iio_writer is not None:
            self._iio_writer.close()
            self._iio_writer = None
        if self._ffmpeg_proc is not None:
            if self._ffmpeg_proc.stdin is not None:
                self._ffmpeg_proc.stdin.close()
            self._ffmpeg_proc.wait()
            self._ffmpeg_proc = None
        if self._backend == "gif" and self._gif_frames:
            duration_ms = max(int(round(1000.0 / min(self.fps, 25.0))), 40)
            self._gif_frames[0].save(
                self.actual_path,
                save_all=True,
                append_images=self._gif_frames[1:],
                duration=duration_ms,
                loop=0,
            )
            self._gif_frames.clear()
        return self.actual_path

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def _load_font(size: int = 12) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def render_annotated_frame(
    frame_rgb: np.ndarray,
    rows: Sequence[AnnotationRow],
    *,
    frame_idx: int,
    trails: dict[int, list[tuple[float, float]]] | None = None,
    track_motion: dict[int, str] | None = None,
    gt_rows: Sequence[AnnotationRow] | None = None,
    hud_lines: Sequence[str] | None = None,
) -> np.ndarray:
    """Render SDD bounding boxes, track IDs, trails, and HUD onto an RGB frame.

    Uses fast OpenCV vector drawing when available (~3 ms/frame on 1080p+),
    falling back to pure Pillow when ``cv2`` is not installed.
    """
    try:
        import cv2

        canvas = np.asarray(frame_rgb, dtype=np.uint8).copy()
        H, W = canvas.shape[:2]

        # Optional GT reference boxes (thin white outline)
        if gt_rows:
            for gt in gt_rows:
                if gt.lost != 0:
                    continue
                cv2.rectangle(canvas, (gt.xmin, gt.ymin), (gt.xmax, gt.ymax), (245, 245, 245), 1)

        # Trails
        if trails:
            active_ids = {r.track_id for r in rows if r.lost == 0}
            for tid in active_ids:
                pts = trails.get(tid)
                if not pts or len(pts) < 2:
                    continue
                row_match = next((r for r in rows if r.track_id == tid), None)
                rgb = CLASS_COLORS.get(row_match.label if row_match else "Pedestrian", (255, 255, 255))
                arr_pts = np.array(pts[-30:], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [arr_pts], False, rgb, 2, lineType=cv2.LINE_AA)

        # Predicted bounding boxes
        font = cv2.FONT_HERSHEY_SIMPLEX
        for r in rows:
            if r.lost != 0:
                continue
            rgb = CLASS_COLORS.get(r.label, (255, 255, 255))
            is_occ = r.occluded != 0
            col = (255, 195, 0) if is_occ else rgb
            cv2.rectangle(canvas, (r.xmin, r.ymin), (r.xmax, r.ymax), col, 2)

            flags = []
            if track_motion and r.track_id in track_motion:
                flags.append("STAT" if track_motion[r.track_id] == "stationary" else "MOV")
            if is_occ:
                flags.append("OCC")
            elif r.generated != 0:
                flags.append("GEN")
            suffix = f" [{' '.join(flags)}]" if flags else ""
            tag = f"#{r.track_id} {r.label}{suffix}"

            (tw, th), _ = cv2.getTextSize(tag, font, 0.42, 1)
            tx = max(0, min(r.xmin, W - tw - 6))
            ty = max(th + 6, r.ymin - 2)
            cv2.rectangle(canvas, (tx, ty - th - 4), (tx + tw + 6, ty + 2), (16, 20, 28), -1)
            cv2.putText(canvas, tag, (tx + 3, ty - 2), font, 0.42, col, 1, cv2.LINE_AA)

        # HUD top-left
        lines = list(hud_lines) if hud_lines else [f"Frame {frame_idx} | Objects: {sum(r.lost == 0 for r in rows)}"]
        sizes = [cv2.getTextSize(ln, font, 0.50, 1)[0] for ln in lines]
        max_w = max((s[0] for s in sizes), default=120)
        line_h = max((s[1] for s in sizes), default=14) + 6
        hud_w = max_w + 18
        hud_h = line_h * len(lines) + 14
        cv2.rectangle(canvas, (8, 8), (8 + hud_w, 8 + hud_h), (14, 18, 26), -1)
        cv2.rectangle(canvas, (8, 8), (8 + hud_w, 8 + hud_h), (80, 140, 220), 1)
        y_cur = 8 + line_h
        for ln in lines:
            cv2.putText(canvas, ln, (16, y_cur), font, 0.50, (240, 245, 255), 1, cv2.LINE_AA)
            y_cur += line_h
        return canvas
    except Exception:
        pass

    im = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).convert("RGBA")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(12)
    font_small = _load_font(10)

    # Optional GT boxes (dashed/thin white-cyan reference)
    if gt_rows:
        for gt in gt_rows:
            if gt.lost != 0:
                continue
            draw.rectangle(
                [gt.xmin, gt.ymin, gt.xmax, gt.ymax],
                outline=(255, 255, 255, 130),
                width=1,
            )

    # Draw trails first
    if trails:
        active_ids = {r.track_id for r in rows if r.lost == 0}
        for tid in active_ids:
            pts = trails.get(tid)
            if not pts or len(pts) < 2:
                continue
            # Match track color from first matching row
            row_match = next((r for r in rows if r.track_id == tid), None)
            rgb = CLASS_COLORS.get(row_match.label if row_match else "Pedestrian", (255, 255, 255))
            flat_pts = [(float(x), float(y)) for x, y in pts[-30:]]
            draw.line(flat_pts, fill=(*rgb, 185), width=2)

    # Draw predicted bounding boxes
    for r in rows:
        if r.lost != 0:
            continue
        rgb = CLASS_COLORS.get(r.label, (255, 255, 255))
        is_occ = r.occluded != 0
        box_fill = (*rgb, 35 if not is_occ else 18)
        box_outline = (255, 195, 0, 240) if is_occ else (*rgb, 245)
        width = 2

        draw.rectangle([r.xmin, r.ymin, r.xmax, r.ymax], fill=box_fill, outline=box_outline, width=width)

        # Label pill
        flags = []
        if track_motion and r.track_id in track_motion:
            flags.append("STAT" if track_motion[r.track_id] == "stationary" else "MOV")
        if is_occ:
            flags.append("OCC")
        elif r.generated != 0:
            flags.append("GEN")
        suffix = f" [{' '.join(flags)}]" if flags else ""
        tag = f"#{r.track_id} {r.label}{suffix}"

        tb = draw.textbbox((0, 0), tag, font=font_small)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = max(0, min(r.xmin, im.width - tw - 6))
        ty = max(0, r.ymin - th - 5)
        draw.rectangle([tx, ty, tx + tw + 6, ty + th + 4], fill=(15, 18, 24, 200))
        draw.text((tx + 3, ty + 1), tag, fill=(*rgb, 255) if not is_occ else (255, 215, 64, 255), font=font_small)

    # HUD panel top-left
    lines = list(hud_lines) if hud_lines else [f"Frame {frame_idx} | Objects: {sum(r.lost == 0 for r in rows)}"]
    line_heights = []
    max_w = 0
    for ln in lines:
        tb = draw.textbbox((0, 0), ln, font=font)
        max_w = max(max_w, tb[2] - tb[0])
        line_heights.append(tb[3] - tb[1])
    pad = 8
    hud_h = sum(line_heights) + pad * 2 + max(0, len(lines) - 1) * 4
    hud_w = max_w + pad * 2
    draw.rectangle([8, 8, 8 + hud_w, 8 + hud_h], fill=(12, 16, 22, 195), outline=(80, 140, 220, 180), width=1)
    y_cur = 8 + pad
    for ln, lh in zip(lines, line_heights):
        draw.text((8 + pad, y_cur), ln, fill=(240, 245, 255, 255), font=font)
        y_cur += lh + 4

    out = Image.alpha_composite(im, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)
