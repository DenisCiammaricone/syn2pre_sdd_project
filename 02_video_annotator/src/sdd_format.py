"""Stanford Drone Dataset (SDD) 10-column annotations.txt I/O and discovery.

Exact SDD format per line:
    track_id xmin ymin xmax ymax frame lost occluded generated "label"
Example:
    0 213 1038 241 1072 10000 1 0 0 "Biker"
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

CLASS_NAMES: tuple[str, ...] = (
    "Pedestrian",
    "Biker",
    "Skater",
    "Cart",
    "Car",
    "Bus",
)
BACKGROUND_CLASS: str = "Background"
ALL_DETECTOR_CLASSES: tuple[str, ...] = (BACKGROUND_CLASS,) + CLASS_NAMES

CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASS_NAMES)}
DETECTOR_CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(ALL_DETECTOR_CLASSES)}

# Canonical SDD RGB colors per class for annotated video rendering
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "Pedestrian": (46, 204, 113),   # green
    "Biker": (52, 152, 219),        # blue
    "Skater": (155, 89, 182),       # purple
    "Cart": (241, 196, 15),         # yellow
    "Car": (231, 76, 60),           # red
    "Bus": (230, 126, 34),          # orange
    "Background": (149, 165, 166),  # gray
}


@dataclass(slots=True)
class AnnotationRow:
    """Single row in SDD annotations.txt."""

    track_id: int
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    frame: int
    lost: int = 0
    occluded: int = 0
    generated: int = 0
    label: str = "Pedestrian"

    @property
    def width(self) -> int:
        return max(1, self.xmax - self.xmin)

    @property
    def height(self) -> int:
        return max(1, self.ymax - self.ymin)

    @property
    def cx(self) -> float:
        return 0.5 * (self.xmin + self.xmax)

    @property
    def cy(self) -> float:
        return 0.5 * (self.ymin + self.ymax)

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (float(self.xmin), float(self.ymin), float(self.xmax), float(self.ymax))

    def to_sdd_line(self) -> str:
        clean_label = self.label.strip().strip('"')
        return (
            f"{int(self.track_id)} {int(self.xmin)} {int(self.ymin)} "
            f"{int(self.xmax)} {int(self.ymax)} {int(self.frame)} "
            f"{int(self.lost)} {int(self.occluded)} {int(self.generated)} "
            f'"{clean_label}"'
        )


def parse_sdd_line(line: str) -> AnnotationRow | None:
    """Parse one line of SDD annotations.txt."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    parts = stripped.split()
    if len(parts) < 10:
        raise ValueError(f"Expected 10 SDD columns, got {len(parts)}: {line!r}")
    label = " ".join(parts[9:]).strip().strip('"')
    return AnnotationRow(
        track_id=int(parts[0]),
        xmin=int(round(float(parts[1]))),
        ymin=int(round(float(parts[2]))),
        xmax=int(round(float(parts[3]))),
        ymax=int(round(float(parts[4]))),
        frame=int(parts[5]),
        lost=int(parts[6]),
        occluded=int(parts[7]),
        generated=int(parts[8]),
        label=label,
    )


def read_annotations(path: str | Path, *, keep_lost: bool = True) -> list[AnnotationRow]:
    """Read an SDD annotations.txt file into a list of AnnotationRow objects."""
    rows: list[AnnotationRow] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = parse_sdd_line(line)
            if row is None:
                continue
            if not keep_lost and row.lost != 0:
                continue
            rows.append(row)
    return rows


def write_annotations(
    path: str | Path,
    rows: Iterable[AnnotationRow],
    *,
    sort_rows: bool = True,
) -> Path:
    """Write rows in exact 10-column SDD annotations.txt format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_list = list(rows)
    if sort_rows:
        row_list.sort(key=lambda r: (r.track_id, r.frame))
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for r in row_list:
            f.write(r.to_sdd_line() + "\n")
    return out_path


def group_by_frame(
    rows: Iterable[AnnotationRow], *, include_lost: bool = False
) -> dict[int, list[AnnotationRow]]:
    """Index annotation rows by frame number."""
    by_frame: dict[int, list[AnnotationRow]] = defaultdict(list)
    for r in rows:
        if not include_lost and r.lost != 0:
            continue
        by_frame[r.frame].append(r)
    return dict(by_frame)


def group_by_track(
    rows: Iterable[AnnotationRow], *, include_lost: bool = False
) -> dict[int, list[AnnotationRow]]:
    """Index annotation rows by track_id sorted by frame."""
    by_track: dict[int, list[AnnotationRow]] = defaultdict(list)
    for r in rows:
        if not include_lost and r.lost != 0:
            continue
        by_track[r.track_id].append(r)
    for tid in by_track:
        by_track[tid].sort(key=lambda r: r.frame)
    return dict(by_track)


def classify_track_motion(
    track_rows: Sequence[AnnotationRow],
    *,
    net_disp_thresh_px: float = 18.0,
    path_len_thresh_px: float = 28.0,
    max_radius_thresh_px: float = 14.0,
) -> str:
    """Classify a track as ``'stationary'`` or ``'moving'`` from its visible trajectory.

    Using both net displacement, bounding radius from centroid, and total path length
    robustly separates parked cars / standing pedestrians (even with small annotation
    jitter) from moving agents (including agents that make U-turns).
    """
    vis = [r for r in track_rows if r.lost == 0]
    if len(vis) <= 1:
        return "stationary"
    pts = np.array([[r.cx, r.cy] for r in vis], dtype=np.float64)
    net_disp = float(np.linalg.norm(pts[-1] - pts[0]))
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    path_len = float(steps.sum())
    centroid = pts.mean(axis=0)
    max_radius = float(np.linalg.norm(pts - centroid, axis=1).max())
    if (
        net_disp < net_disp_thresh_px
        and max_radius < max_radius_thresh_px
        and path_len < path_len_thresh_px
    ):
        return "stationary"
    return "moving"


def build_track_motion_map(
    rows: Iterable[AnnotationRow],
    *,
    net_disp_thresh_px: float = 18.0,
    path_len_thresh_px: float = 28.0,
    max_radius_thresh_px: float = 14.0,
) -> dict[int, str]:
    """Return ``{track_id: 'moving' | 'stationary'}`` for every track in rows."""
    tracks = group_by_track(rows, include_lost=False)
    return {
        tid: classify_track_motion(
            trows,
            net_disp_thresh_px=net_disp_thresh_px,
            path_len_thresh_px=path_len_thresh_px,
            max_radius_thresh_px=max_radius_thresh_px,
        )
        for tid, trows in tracks.items()
    }


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union between two ``(xmin, ymin, xmax, ymax)`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def bbox_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized IoU matrix of shape ``(len(boxes_a), len(boxes_b))``."""
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    denom = area_a[:, None] + area_b[None, :] - inter
    return np.where(denom > 0.0, inter / np.maximum(denom, 1e-12), 0.0)


@dataclass(slots=True)
class SDDVideoEntry:
    """Discovered SDD scene/video entry pairing a video source with annotations."""

    scene: str
    video_name: str
    video_path: Path
    annotations_path: Path | None
    reference_path: Path | None = None

    @property
    def key(self) -> str:
        return f"{self.scene}/{self.video_name}"


def _find_video_source(video_dir: Path) -> Path | None:
    """Locate a video file or frame folder inside an SDD video directory."""
    for fname in ("video.mov", "video.mp4", "video.avi", "video.mkv", "video.gif", "frames.npz"):
        p = video_dir / fname
        if p.exists():
            return p
    frames_dir = video_dir / "frames"
    if frames_dir.is_dir() and any(frames_dir.iterdir()):
        return frames_dir
    for ext in ("*.mov", "*.mp4", "*.avi", "*.gif"):
        matches = sorted(video_dir.glob(ext))
        if matches:
            return matches[0]
    return None


def discover_sdd_videos(sdd_root: str | Path) -> list[SDDVideoEntry]:
    """Discover all SDD video/annotation pairs under ``sdd_root``.

    Supports both:
    - Official/Kaggle layout: ``videos/<scene>/<video>/video.mov`` (or ``video/...``)
      paired with ``annotations/<scene>/<video>/annotations.txt``.
    - Co-located layout: ``<scene>/<video>/video.mov`` + ``annotations.txt``.
    """
    root = Path(sdd_root)
    if not root.exists():
        raise FileNotFoundError(f"SDD root not found: {root}")

    entries: list[SDDVideoEntry] = []
    seen: set[tuple[str, str]] = set()

    # Pattern 1: split video(s)/ and annotations/ subtrees
    video_base = None
    for candidate in ("videos", "video"):
        if (root / candidate).is_dir():
            video_base = root / candidate
            break
    ann_base = root / "annotations" if (root / "annotations").is_dir() else None

    if video_base is not None:
        for scene_dir in sorted(p for p in video_base.iterdir() if p.is_dir()):
            for vid_dir in sorted(p for p in scene_dir.iterdir() if p.is_dir()):
                vsrc = _find_video_source(vid_dir)
                if vsrc is None:
                    continue
                ann_path = None
                ref_path = None
                if ann_base is not None:
                    cand_ann = ann_base / scene_dir.name / vid_dir.name / "annotations.txt"
                    if cand_ann.is_file():
                        ann_path = cand_ann
                    cand_ref = ann_base / scene_dir.name / vid_dir.name / "reference.jpg"
                    if cand_ref.is_file():
                        ref_path = cand_ref
                key = (scene_dir.name, vid_dir.name)
                if key not in seen:
                    seen.add(key)
                    entries.append(
                        SDDVideoEntry(
                            scene=scene_dir.name,
                            video_name=vid_dir.name,
                            video_path=vsrc,
                            annotations_path=ann_path,
                            reference_path=ref_path,
                        )
                    )

    # Pattern 2: co-located <scene>/<video>/
    if not entries:
        for scene_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            if scene_dir.name in ("annotations", "videos", "video"):
                continue
            for vid_dir in sorted(p for p in scene_dir.iterdir() if p.is_dir()):
                vsrc = _find_video_source(vid_dir)
                if vsrc is None:
                    continue
                ann_path = vid_dir / "annotations.txt"
                ref_path = vid_dir / "reference.jpg"
                key = (scene_dir.name, vid_dir.name)
                if key not in seen:
                    seen.add(key)
                    entries.append(
                        SDDVideoEntry(
                            scene=scene_dir.name,
                            video_name=vid_dir.name,
                            video_path=vsrc,
                            annotations_path=ann_path if ann_path.is_file() else None,
                            reference_path=ref_path if ref_path.is_file() else None,
                        )
                    )

    return entries


# Standard TrajNet/PECNet test split video keys (17 videos)
TRAJNET_TEST_KEYS: frozenset[str] = frozenset(
    {
        "coupa/video0",
        "coupa/video1",
        "gates/video2",
        "hyang/video0",
        "hyang/video1",
        "hyang/video3",
        "hyang/video8",
        "little/video0",
        "little/video1",
        "little/video2",
        "little/video3",
        "nexus/video5",
        "nexus/video6",
        "quad/video0",
        "quad/video1",
        "quad/video2",
        "quad/video3",
    }
)
