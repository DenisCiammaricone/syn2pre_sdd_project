"""Synthetic Bird's-Eye Stanford Drone Dataset Generator for Offline Verification.

Generates a mini SDD-compatible dataset (exact 10-column ``annotations.txt``,
``reference.jpg``, and ``frames.npz`` video sequences) containing:
- Textured campus background (asphalt road, sidewalk, lawn, crosswalk, roof).
- Moving objects: Pedestrians (walking & turning), Bikers, Skaters, Car, Bus.
- Stationary objects: Parked Cars, standing Pedestrians, stationary Cart.
- A green tree canopy that naturally occludes moving agents (``occluded=1`` in GT).
- Optional subtle drone hovering jitter (``±1 px``).

Produces TWO disjoint scenes (``synth_train/video0`` and ``synth_test/video0``) so
education and evaluation have zero data leakage while the real SDD dataset downloads.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .sdd_format import AnnotationRow, write_annotations


@dataclass
class _SyntheticAgent:
    track_id: int
    label: str
    start_xy: tuple[float, float]
    vel_xy: tuple[float, float]
    size_wh: tuple[float, float]
    body_rgb: tuple[int, int, int]
    accent_rgb: tuple[int, int, int]
    start_frame: int = 0
    end_frame: int = 9999
    turn_frame: int | None = None
    turn_vel_xy: tuple[float, float] | None = None


def _build_campus_background(
    width: int,
    height: int,
    *,
    variant: int = 0,
    seed: int = 0,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Render an aerial campus background and return ``(bg_rgb, tree_canopy_bbox)``."""
    rng = np.random.default_rng(seed + variant * 101)
    # Grass / park base with subtle organic texture
    base = np.zeros((height, width, 3), dtype=np.float32)
    if variant == 0:
        base[..., 0] = 108.0
        base[..., 1] = 136.0
        base[..., 2] = 92.0
    else:
        base[..., 0] = 118.0
        base[..., 1] = 132.0
        base[..., 2] = 98.0
    noise = rng.normal(0.0, 5.5, size=(height, width, 1))
    bg = np.clip(base + noise, 0, 255).astype(np.uint8)
    im = Image.fromarray(bg)
    draw = ImageDraw.Draw(im)

    # Horizontal asphalt road
    road_y1 = int(height * (0.28 if variant == 0 else 0.34))
    road_y2 = int(height * (0.56 if variant == 0 else 0.62))
    road_col = (78, 82, 88) if variant == 0 else (84, 86, 92)
    draw.rectangle([0, road_y1, width, road_y2], fill=road_col)

    # Dashed center lane markings
    mid_y = (road_y1 + road_y2) // 2
    for x in range(12, width, 36):
        draw.rectangle([x, mid_y - 2, min(width, x + 18), mid_y + 2], fill=(205, 200, 175))

    # Sidewalk strips above and below road
    sw_col = (182, 178, 168) if variant == 0 else (175, 172, 164)
    draw.rectangle([0, road_y1 - 36, width, road_y1], fill=sw_col)
    draw.rectangle([0, road_y2, width, road_y2 + 44], fill=sw_col)

    # Vertical walkway
    vx = int(width * (0.36 if variant == 0 else 0.62))
    draw.rectangle([vx - 22, 0, vx + 22, height], fill=sw_col)

    # Small campus parking bay at bottom
    draw.rectangle([int(width * 0.08), int(height * 0.74), int(width * 0.56), int(height * 0.94)], fill=(96, 98, 104))

    # Add subtle pixel grain back over drawn shapes
    arr = np.asarray(im, dtype=np.float32) + rng.normal(0.0, 3.0, size=(height, width, 3))
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    # Tree canopy rectangle (drawn ON TOP of agents to create natural occlusions!)
    tx1 = int(width * (0.56 if variant == 0 else 0.24))
    ty1 = road_y2 - 6
    tx2 = tx1 + 64
    ty2 = ty1 + 54
    return arr, (tx1, ty1, tx2, ty2)


def _draw_agent(
    draw: ImageDraw.ImageDraw,
    agent: _SyntheticAgent,
    cx: float,
    cy: float,
) -> tuple[int, int, int, int]:
    """Draw a top-down drone agent with drop shadow & visual class cues."""
    w, h = agent.size_wh
    x1 = int(round(cx - 0.5 * w))
    y1 = int(round(cy - 0.5 * h))
    x2 = int(round(cx + 0.5 * w))
    y2 = int(round(cy + 0.5 * h))

    # Subtle ground shadow offset
    draw.ellipse([x1 + 3, y1 + 3, x2 + 4, y2 + 4], fill=(42, 46, 44))

    if agent.label == "Pedestrian":
        # Shoulders + head
        draw.ellipse([x1, y1, x2, y2], fill=agent.body_rgb, outline=(30, 30, 30))
        r = max(2, int(min(w, h) * 0.24))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=agent.accent_rgb)
    elif agent.label == "Biker":
        # Elongated frame + rider
        draw.rounded_rectangle([x1, y1 + h * 0.15, x2, y2 - h * 0.15], radius=4, fill=agent.accent_rgb, outline=(25, 25, 25))
        draw.ellipse([cx - w * 0.28, cy - h * 0.28, cx + w * 0.28, cy + h * 0.28], fill=agent.body_rgb)
    elif agent.label == "Skater":
        draw.rounded_rectangle([x1 + 2, y1 + 2, x2 - 2, y2 - 2], radius=3, fill=agent.accent_rgb)
        draw.ellipse([cx - w * 0.25, cy - h * 0.25, cx + w * 0.25, cy + h * 0.25], fill=agent.body_rgb)
    elif agent.label == "Cart":
        draw.rounded_rectangle([x1, y1, x2, y2], radius=5, fill=agent.body_rgb, outline=(50, 50, 50), width=2)
        draw.rectangle([x1 + 6, y1 + 5, x2 - 6, y2 - 5], fill=agent.accent_rgb)
    elif agent.label == "Car":
        draw.rounded_rectangle([x1, y1, x2, y2], radius=7, fill=agent.body_rgb, outline=(25, 25, 30), width=2)
        # Windshield + roof
        draw.rectangle([x1 + int(w * 0.18), y1 + 4, x2 - int(w * 0.18), y2 - 4], fill=agent.accent_rgb)
    elif agent.label == "Bus":
        draw.rounded_rectangle([x1, y1, x2, y2], radius=6, fill=agent.body_rgb, outline=(30, 30, 30), width=2)
        # Roof AC units
        draw.rectangle([x1 + 14, y1 + 7, x1 + int(w * 0.42), y2 - 7], fill=agent.accent_rgb)
        draw.rectangle([x1 + int(w * 0.56), y1 + 7, x2 - 14, y2 - 7], fill=agent.accent_rgb)
    else:
        draw.rectangle([x1, y1, x2, y2], fill=agent.body_rgb)
    return x1, y1, x2, y2


def _draw_tree_canopy(draw: ImageDraw.ImageDraw, canopy_box: tuple[int, int, int, int]) -> None:
    tx1, ty1, tx2, ty2 = canopy_box
    draw.ellipse([tx1, ty1, tx2, ty2], fill=(42, 92, 46), outline=(28, 66, 32), width=2)
    draw.ellipse([tx1 + 10, ty1 + 8, tx2 - 14, ty2 - 12], fill=(56, 114, 54))


def _default_agents(width: int, height: int, *, variant: int = 0) -> list[_SyntheticAgent]:
    """Create a balanced cast of BOTH moving and stationary agents across SDD classes."""
    road_y1 = int(height * (0.28 if variant == 0 else 0.34))
    road_y2 = int(height * (0.56 if variant == 0 else 0.62))

    if variant == 0:
        return [
            # MOVING Pedestrian crossing under tree canopy (triggers occluded=1!)
            _SyntheticAgent(0, "Pedestrian", (110, road_y2 + 20), (3.1, 0.0), (18, 18), (220, 65, 65), (45, 35, 30)),
            # MOVING Pedestrian turning vertically along sidewalk
            _SyntheticAgent(1, "Pedestrian", (230, 40), (0.0, 2.4), (17, 17), (50, 120, 225), (240, 210, 180), turn_frame=40, turn_vel_xy=(2.2, 0.4)),
            # MOVING Biker fast on road
            _SyntheticAgent(2, "Biker", (40, road_y1 + 22), (5.8, 0.1), (28, 20), (240, 170, 35), (40, 40, 45)),
            # MOVING Skater
            _SyntheticAgent(3, "Skater", (580, road_y1 - 18), (-4.2, 0.0), (22, 18), (165, 70, 210), (235, 220, 80)),
            # MOVING Car on road
            _SyntheticAgent(4, "Car", (590, road_y2 - 24), (-5.2, 0.0), (68, 36), (200, 42, 48), (140, 175, 205)),
            # MOVING Bus on road
            _SyntheticAgent(5, "Bus", (50, road_y1 + 52), (3.6, 0.0), (112, 46), (235, 195, 55), (245, 245, 240)),
            # STATIONARY Parked Car #1 in parking bay
            _SyntheticAgent(6, "Car", (115, int(height * 0.84)), (0.0, 0.0), (66, 36), (48, 92, 195), (155, 185, 215)),
            # STATIONARY Parked Car #2 in parking bay
            _SyntheticAgent(7, "Car", (235, int(height * 0.84)), (0.0, 0.0), (66, 36), (225, 225, 232), (120, 145, 170)),
            # STATIONARY Standing Pedestrian on upper sidewalk
            _SyntheticAgent(8, "Pedestrian", (460, road_y1 - 18), (0.0, 0.0), (18, 18), (230, 80, 165), (40, 30, 30)),
            # STATIONARY Golf Cart near walkway
            _SyntheticAgent(9, "Cart", (485, int(height * 0.82)), (0.0, 0.0), (42, 28), (242, 242, 235), (70, 150, 95)),
        ]
    else:
        # Unseen test scene layout with different colors, speeds, and locations
        return [
            # MOVING Pedestrian walking right through canopy occlusion
            _SyntheticAgent(0, "Pedestrian", (70, road_y2 + 20), (3.0, 0.0), (18, 18), (235, 95, 55), (35, 30, 28)),
            # MOVING Pedestrian walking left on upper sidewalk
            _SyntheticAgent(1, "Pedestrian", (560, road_y1 - 18), (-2.5, 0.0), (18, 18), (60, 185, 215), (235, 205, 175)),
            # MOVING Biker
            _SyntheticAgent(2, "Biker", (580, road_y1 + 20), (-5.4, 0.0), (28, 20), (230, 150, 30), (35, 35, 40)),
            # MOVING Car
            _SyntheticAgent(3, "Car", (60, road_y2 - 24), (5.0, 0.0), (68, 36), (185, 48, 52), (135, 168, 198)),
            # MOVING Bus
            _SyntheticAgent(4, "Bus", (560, road_y1 + 50), (-3.2, 0.0), (110, 44), (230, 185, 48), (240, 240, 235)),
            # STATIONARY Parked Car in parking bay
            _SyntheticAgent(5, "Car", (140, int(height * 0.84)), (0.0, 0.0), (68, 36), (52, 102, 188), (150, 178, 208)),
            # STATIONARY Standing Pedestrian
            _SyntheticAgent(6, "Pedestrian", (470, road_y1 - 18), (0.0, 0.0), (18, 18), (218, 70, 150), (42, 32, 30)),
            # STATIONARY Cart
            _SyntheticAgent(7, "Cart", (290, int(height * 0.84)), (0.0, 0.0), (42, 28), (238, 238, 232), (65, 145, 90)),
        ]


def generate_synthetic_sdd_dataset(
    output_root: str | Path,
    *,
    width: int = 640,
    height: int = 440,
    n_frames: int = 80,
    fps: float = 15.0,
    camera_jitter_px: float = 0.0,
    seed: int = 42,
) -> Path:
    """Generate a two-scene synthetic SDD dataset (``synth_train/video0`` & ``synth_test/video0``)."""
    root = Path(output_root)
    for variant, scene in ((0, "synth_train"), (1, "synth_test")):
        vid_dir = root / "videos" / scene / "video0"
        ann_dir = root / "annotations" / scene / "video0"
        vid_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)

        bg, canopy = _build_campus_background(width, height, variant=variant, seed=seed)
        agents = _default_agents(width, height, variant=variant)
        positions = {a.track_id: [float(a.start_xy[0]), float(a.start_xy[1])] for a in agents}
        vels = {a.track_id: [float(a.vel_xy[0]), float(a.vel_xy[1])] for a in agents}

        frames = np.empty((n_frames, height, width, 3), dtype=np.uint8)
        rows: list[AnnotationRow] = []

        for f in range(n_frames):
            im = Image.fromarray(bg.copy())
            draw = ImageDraw.Draw(im)

            for a in agents:
                if f < a.start_frame or f > a.end_frame:
                    continue
                if a.turn_frame is not None and f == a.turn_frame and a.turn_vel_xy is not None:
                    vels[a.track_id] = [float(a.turn_vel_xy[0]), float(a.turn_vel_xy[1])]
                cx, cy = positions[a.track_id]
                w, h = a.size_wh
                # Check if inside frame
                in_bounds = (-w * 0.35 <= cx <= width + w * 0.35) and (-h * 0.35 <= cy <= height + h * 0.35)
                if in_bounds:
                    x1, y1, x2, y2 = _draw_agent(draw, a, cx, cy)
                    cx1, cy1, cx2, cy2 = canopy
                    # Occluded if center lies inside the tree canopy
                    is_occ = int(cx1 + 4 <= cx <= cx2 - 4 and cy1 + 4 <= cy <= cy2 - 4)
                    rows.append(
                        AnnotationRow(
                            track_id=a.track_id,
                            xmin=max(0, x1),
                            ymin=max(0, y1),
                            xmax=min(width - 1, max(max(0, x1) + 1, x2)),
                            ymax=min(height - 1, max(max(0, y1) + 1, y2)),
                            frame=f,
                            lost=0,
                            occluded=is_occ,
                            generated=0,
                            label=a.label,
                        )
                    )
                # Advance position for next frame
                positions[a.track_id][0] += vels[a.track_id][0]
                positions[a.track_id][1] += vels[a.track_id][1]

            # Draw canopy OVER agents to create realistic visual occlusion
            _draw_tree_canopy(draw, canopy)

            arr = np.asarray(im, dtype=np.uint8)
            if camera_jitter_px > 0.0:
                dx = int(round(camera_jitter_px * np.sin(f * 0.25)))
                dy = int(round(camera_jitter_px * np.cos(f * 0.19)))
                if dx != 0 or dy != 0:
                    arr = np.roll(arr, shift=(dy, dx), axis=(0, 1))
            frames[f] = arr

        # Save exact SDD annotations.txt, reference.jpg, and frames.npz
        write_annotations(ann_dir / "annotations.txt", rows)
        Image.fromarray(frames[0]).save(ann_dir / "reference.jpg", quality=92)
        np.savez_compressed(vid_dir / "frames.npz", frames=frames, fps=np.float64(fps))

    return root
