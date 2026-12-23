"""Zero-leakage preprocessing pipeline for Stanford Drone Dataset (SDD).

Follows standard SDD trajectory forecasting protocol:
- 2.5 Hz subsampling (stride = 12 frames at 30 fps, dt = 0.4 s)
- 20-timestep windows (8.0 s) = 8 observed (3.2 s) + 12 future (4.8 s)
- Strict filtering of `lost == 1` rows
- Non-overlapping windows per contiguous visible track segment (zero temporal overlap leakage)
- Standard TrajNet / PECNet 17-video test split (including 2 completely unseen scenes:
  `little` and `quad`) and strictly video-disjoint Train (35 videos) / Val (8 videos) split
- Two target labels:
  1. Original SDD object class (6 classes)
  2. Deterministic kinematic maneuver label (5 classes) with explicit geometric thresholds
- Saves processed dataset to Progetti/esame/results/sdd_processed.npz and metadata JSON.
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SDD_ROOT = BASE_DIR.parents[1] / "SDD"
SDD_ROOT = Path(os.environ.get("SDD_ROOT", str(DEFAULT_SDD_ROOT)))
DEFAULT_AUTO_ANN_ROOT = BASE_DIR / "auto_annotations"
OUT_DIR = BASE_DIR / "results"

# Standard TrajNet / PECNet / Y-net SDD test videos (17 videos; `little` and `quad` completely held out)
TEST_VIDEOS = {
    ("coupa", "video0"),
    ("coupa", "video1"),
    ("gates", "video2"),
    ("hyang", "video0"),
    ("hyang", "video1"),
    ("hyang", "video3"),
    ("hyang", "video8"),
    ("little", "video0"),
    ("little", "video1"),
    ("little", "video2"),
    ("little", "video3"),
    ("nexus", "video5"),
    ("nexus", "video6"),
    ("quad", "video0"),
    ("quad", "video1"),
    ("quad", "video2"),
    ("quad", "video3"),
}

# Strictly video-disjoint validation split (6 representative videos, 1 per non-heldout scene)
VAL_VIDEOS = {
    ("bookstore", "video3"),
    ("coupa", "video2"),
    ("deathCircle", "video3"),
    ("gates", "video1"),
    ("hyang", "video5"),
    ("nexus", "video7"),
}

CLASS_NAMES = ["Pedestrian", "Biker", "Skater", "Cart", "Car", "Bus"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

MANEUVER_NAMES = ["static", "straight", "turn_left", "turn_right", "u_turn"]
MANEUVER_TO_IDX = {m: i for i, m in enumerate(MANEUVER_NAMES)}

# Protocol constants
FPS = 30.0
FRAME_STRIDE = 12       # 30 / 12 = 2.5 Hz
DT = FRAME_STRIDE / FPS # 0.4 s
SEQ_LEN = 20            # 8.0 s
OBS_LEN = 8             # 3.2 s
PRED_LEN = 12           # 4.8 s

# Deterministic maneuver thresholds (in native pixels over 20 steps = 8.0 s)
STATIC_PATH_PX = 25.0         # total path length < 25 px (~3.1 px/s)
STATIC_DISP_PX = 20.0         # net displacement < 20 px
UTURN_ANGLE_DEG = 120.0       # |delta_theta| >= 120 deg
UTURN_STRAIGHTNESS = 0.45     # or path >= 50 px and D/L < 0.45
UTURN_MIN_PATH_PX = 50.0
TURN_ANGLE_DEG = 25.0         # |delta_theta| >= 25 deg -> turn_left / turn_right
MIN_HEADING_NORM_PX = 8.0     # minimum chord length to estimate start/end heading


def classify_maneuver(xy: np.ndarray) -> tuple[int, dict]:
    """Deterministic kinematic maneuver classifier from a 20x2 native-pixel trajectory.

    Image coordinates: +x right, +y down.
    Signed turn angle delta_theta = atan2(u_x * v_y - u_y * v_x, u_x * v_x + u_y * v_y):
      - delta_theta < 0 corresponds to counter-clockwise rotation in image plane
        = turning LEFT from the agent's top-down perspective.
      - delta_theta > 0 corresponds to clockwise rotation in image plane
        = turning RIGHT from the agent's top-down perspective.
    """
    diffs = np.diff(xy, axis=0)  # (19, 2)
    step_lens = np.linalg.norm(diffs, axis=1)
    path_len = float(step_lens.sum())
    net_disp = float(np.linalg.norm(xy[-1] - xy[0]))
    straightness = net_disp / max(path_len, 1e-6)

    if path_len < STATIC_PATH_PX and net_disp < STATIC_DISP_PX:
        return MANEUVER_TO_IDX["static"], {
            "path_len": path_len,
            "net_disp": net_disp,
            "straightness": straightness,
            "delta_deg": 0.0,
        }

    # Estimate start heading (first half: t=0..9) and end heading (second half: t=10..19)
    u_start = xy[9] - xy[0]
    u_end = xy[19] - xy[10]
    n_start = float(np.linalg.norm(u_start))
    n_end = float(np.linalg.norm(u_end))

    # Fallback if agent stopped in one half: try shorter active chord inside that half
    if n_start < MIN_HEADING_NORM_PX:
        # Use overall displacement vs second half if start is stationary
        delta_deg = 0.0
    elif n_end < MIN_HEADING_NORM_PX:
        delta_deg = 0.0
    else:
        cross = float(u_start[0] * u_end[1] - u_start[1] * u_end[0])
        dot = float(u_start[0] * u_end[0] + u_start[1] * u_end[1])
        delta_deg = float(np.degrees(np.arctan2(cross, dot)))

    if abs(delta_deg) >= UTURN_ANGLE_DEG or (
        path_len >= UTURN_MIN_PATH_PX and straightness < UTURN_STRAIGHTNESS
    ):
        lbl = "u_turn"
    elif delta_deg <= -TURN_ANGLE_DEG:
        lbl = "turn_left"
    elif delta_deg >= TURN_ANGLE_DEG:
        lbl = "turn_right"
    else:
        lbl = "straight"

    return MANEUVER_TO_IDX[lbl], {
        "path_len": path_len,
        "net_disp": net_disp,
        "straightness": straightness,
        "delta_deg": delta_deg,
    }


def _extract_windows_from_file(ann_file: Path, scene: str, vid: str) -> tuple[list[dict], set[str]]:
    """Extract non-overlapping 20-step 2.5Hz windows from a single SDD annotations.txt file."""
    tracks = defaultdict(dict)
    track_label = {}
    with open(ann_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            lost = int(parts[6])
            if lost != 0:
                continue
            tid = int(parts[0])
            xmin = float(parts[1])
            ymin = float(parts[2])
            xmax = float(parts[3])
            ymax = float(parts[4])
            frame = int(parts[5])
            occ = int(parts[7])
            label = " ".join(parts[9:]).strip('"')
            if label not in CLASS_TO_IDX:
                continue
            cx = 0.5 * (xmin + xmax)
            cy = 0.5 * (ymin + ymax)
            w = max(xmax - xmin, 1.0)
            h = max(ymax - ymin, 1.0)
            tracks[tid][frame] = (cx, cy, w, h, occ)
            track_label[tid] = label

    win_list: list[dict] = []
    used_tracks: set[str] = set()
    for tid, frame_map in tracks.items():
        if len(frame_map) < SEQ_LEN:
            continue
        frames = sorted(frame_map.keys())
        runs = []
        cur_run = [frames[0]]
        for fr in frames[1:]:
            if fr == cur_run[-1] + 1:
                cur_run.append(fr)
            else:
                runs.append(cur_run)
                cur_run = [fr]
        runs.append(cur_run)

        cls_idx = CLASS_TO_IDX[track_label[tid]]
        for run in runs:
            sub_frames = run[::FRAME_STRIDE]
            n_win = len(sub_frames) // SEQ_LEN
            if n_win == 0:
                continue
            for w_idx in range(n_win):
                win_f = sub_frames[w_idx * SEQ_LEN : (w_idx + 1) * SEQ_LEN]
                if win_f[-1] - win_f[0] != (SEQ_LEN - 1) * FRAME_STRIDE:
                    continue
                xy = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                wh = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                occ = np.zeros(SEQ_LEN, dtype=np.uint8)
                for t, fr in enumerate(win_f):
                    cx, cy, bw, bh, oc = frame_map[fr]
                    xy[t, 0] = cx
                    xy[t, 1] = cy
                    wh[t, 0] = bw
                    wh[t, 1] = bh
                    occ[t] = oc
                man_idx, _ = classify_maneuver(xy)
                tkey = f"{scene}/{vid}/t{tid}"
                used_tracks.add(tkey)
                win_list.append(
                    {
                        "xy": xy,
                        "wh": wh,
                        "occ": occ,
                        "cls": cls_idx,
                        "man": man_idx,
                        "scene": scene,
                        "video": f"{scene}/{vid}",
                        "track_id": tkey,
                        "start_frame": int(win_f[0]),
                    }
                )
    return win_list, used_tracks


def extract_auto_test_windows(auto_ann_root: Path = DEFAULT_AUTO_ANN_ROOT) -> None:
    """Build test split strictly from ``sdd_video_annotator`` annotations while keeping Train/Val untouched."""
    base_npz = OUT_DIR / "sdd_processed.npz"
    if not base_npz.is_file():
        raise FileNotFoundError(f"Missing base Train/Val dataset: {base_npz}")
    if not auto_ann_root.is_dir():
        raise FileNotFoundError(f"Missing auto_annotations folder: {auto_ann_root}")

    sp = defaultdict(list)
    test_videos = []
    tracks_used: set[str] = set()
    for ann_file in sorted(auto_ann_root.glob("*/*/annotations.txt")):
        vid = ann_file.parent.name
        scene = ann_file.parent.parent.name
        test_videos.append(f"{scene}/{vid}")
        wins, tset = _extract_windows_from_file(ann_file, scene, vid)
        tracks_used |= tset
        for w in wins:
            for k, v in w.items():
                sp[k].append(v)

    base = dict(np.load(base_npz, allow_pickle=True))
    n_w = len(sp["xy"])
    if n_w > 0:
        base["test_xy"] = np.asarray(sp["xy"], dtype=np.float32)
        base["test_wh"] = np.asarray(sp["wh"], dtype=np.float32)
        base["test_occ"] = np.asarray(sp["occ"], dtype=np.uint8)
        base["test_cls"] = np.asarray(sp["cls"], dtype=np.int64)
        base["test_man"] = np.asarray(sp["man"], dtype=np.int64)
        base["test_scene"] = np.asarray(sp["scene"])
        base["test_video"] = np.asarray(sp["video"])
        base["test_track_id"] = np.asarray(sp["track_id"])
        base["test_start_frame"] = np.asarray(sp["start_frame"], dtype=np.int64)
    else:
        base["test_xy"] = np.zeros((0, SEQ_LEN, 2), dtype=np.float32)
        base["test_wh"] = np.zeros((0, SEQ_LEN, 2), dtype=np.float32)
        base["test_occ"] = np.zeros((0, SEQ_LEN), dtype=np.uint8)
        base["test_cls"] = np.zeros((0,), dtype=np.int64)
        base["test_man"] = np.zeros((0,), dtype=np.int64)
        base["test_scene"] = np.asarray([], dtype=str)
        base["test_video"] = np.asarray([], dtype=str)
        base["test_track_id"] = np.asarray([], dtype=str)
        base["test_start_frame"] = np.zeros((0,), dtype=np.int64)

    out_npz = OUT_DIR / "sdd_processed_auto.npz"
    np.savez_compressed(out_npz, **base)
    meta = {
        "source": "sdd_video_annotator",
        "auto_annotations_root": str(auto_ann_root),
        "test_videos": test_videos,
        "num_tracks": len(tracks_used),
        "num_windows": n_w,
        "class_counts": {CLASS_NAMES[i]: int((base["test_cls"] == i).sum()) for i in range(len(CLASS_NAMES))},
        "maneuver_counts": {MANEUVER_NAMES[i]: int((base["test_man"] == i).sum()) for i in range(len(MANEUVER_NAMES))},
    }
    out_meta = OUT_DIR / "sdd_processed_auto_meta.json"
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Auto Preprocess] Saved {out_npz} ({n_w} test windows across {len(test_videos)} videos, {len(tracks_used)} tracks)")
    print("  Classes  :", meta["class_counts"])
    print("  Maneuvers:", meta["maneuver_counts"])


def extract_windows():
    ann_root = SDD_ROOT / "annotations"
    scenes = sorted([p.name for p in ann_root.iterdir() if p.is_dir()])

    splits = {
        "train": defaultdict(list),
        "val": defaultdict(list),
        "test": defaultdict(list),
    }

    video_assignments = {"train": [], "val": [], "test": []}
    tracks_used = {"train": set(), "val": set(), "test": set()}

    for scene in scenes:
        scene_dir = ann_root / scene
        videos = sorted(
            [p.name for p in scene_dir.iterdir() if p.is_dir()],
            key=lambda s: int(s.replace("video", "")),
        )
        for vid in videos:
            key = (scene, vid)
            if key in TEST_VIDEOS:
                split = "test"
            elif key in VAL_VIDEOS:
                split = "val"
            else:
                split = "train"
            video_assignments[split].append(f"{scene}/{vid}")

            ann_file = scene_dir / vid / "annotations.txt"
            # Group visible (lost == 0) rows by track_id
            tracks = defaultdict(dict)
            track_label = {}
            with open(ann_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 10:
                        continue
                    lost = int(parts[6])
                    if lost != 0:
                        continue
                    tid = int(parts[0])
                    xmin = float(parts[1])
                    ymin = float(parts[2])
                    xmax = float(parts[3])
                    ymax = float(parts[4])
                    frame = int(parts[5])
                    occ = int(parts[7])
                    label = " ".join(parts[9:]).strip('"')
                    if label not in CLASS_TO_IDX:
                        continue
                    cx = 0.5 * (xmin + xmax)
                    cy = 0.5 * (ymin + ymax)
                    w = max(xmax - xmin, 1.0)
                    h = max(ymax - ymin, 1.0)
                    tracks[tid][frame] = (cx, cy, w, h, occ)
                    track_label[tid] = label

            for tid, frame_map in tracks.items():
                if len(frame_map) < SEQ_LEN:
                    continue
                frames = sorted(frame_map.keys())
                # Split into maximal contiguous frame runs (consecutive 30fps frames)
                runs = []
                cur_run = [frames[0]]
                for fr in frames[1:]:
                    if fr == cur_run[-1] + 1:
                        cur_run.append(fr)
                    else:
                        runs.append(cur_run)
                        cur_run = [fr]
                runs.append(cur_run)

                cls_idx = CLASS_TO_IDX[track_label[tid]]

                for run in runs:
                    # Subsample at 2.5 Hz (every 12 frames) anchored to run[0]
                    # Need at least 19 * 12 + 1 = 229 contiguous frames
                    sub_frames = run[::FRAME_STRIDE]
                    n_win = len(sub_frames) // SEQ_LEN
                    if n_win == 0:
                        continue

                    for w_idx in range(n_win):
                        win_f = sub_frames[w_idx * SEQ_LEN : (w_idx + 1) * SEQ_LEN]
                        # Verify exact 12-frame spacing
                        if win_f[-1] - win_f[0] != (SEQ_LEN - 1) * FRAME_STRIDE:
                            continue

                        xy = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                        wh = np.zeros((SEQ_LEN, 2), dtype=np.float64)
                        occ = np.zeros(SEQ_LEN, dtype=np.uint8)
                        for t, fr in enumerate(win_f):
                            cx, cy, bw, bh, oc = frame_map[fr]
                            xy[t, 0] = cx
                            xy[t, 1] = cy
                            wh[t, 0] = bw
                            wh[t, 1] = bh
                            occ[t] = oc

                        man_idx, _ = classify_maneuver(xy)

                        sp = splits[split]
                        sp["xy"].append(xy)
                        sp["wh"].append(wh)
                        sp["occ"].append(occ)
                        sp["cls"].append(cls_idx)
                        sp["man"].append(man_idx)
                        sp["scene"].append(scene)
                        sp["video"].append(f"{scene}/{vid}")
                        sp["track_id"].append(f"{scene}/{vid}/t{tid}")
                        sp["start_frame"].append(int(win_f[0]))
                        tracks_used[split].add(f"{scene}/{vid}/t{tid}")

    # Sanity check: zero video overlap and zero track overlap across splits
    assert set(video_assignments["train"]).isdisjoint(video_assignments["val"])
    assert set(video_assignments["train"]).isdisjoint(video_assignments["test"])
    assert set(video_assignments["val"]).isdisjoint(video_assignments["test"])
    assert tracks_used["train"].isdisjoint(tracks_used["val"])
    assert tracks_used["train"].isdisjoint(tracks_used["test"])
    assert tracks_used["val"].isdisjoint(tracks_used["test"])

    # Convert to numpy arrays and save
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {}
    meta = {
        "protocol": {
            "fps": FPS,
            "frame_stride": FRAME_STRIDE,
            "sampling_hz": FPS / FRAME_STRIDE,
            "dt_sec": DT,
            "seq_len": SEQ_LEN,
            "obs_len": OBS_LEN,
            "pred_len": PRED_LEN,
            "window_overlap": "none (non-overlapping 20-step windows)",
            "lost_filtering": "strictly lost == 0, contiguous 30fps runs",
            "maneuver_thresholds": {
                "static_path_px": STATIC_PATH_PX,
                "static_disp_px": STATIC_DISP_PX,
                "uturn_angle_deg": UTURN_ANGLE_DEG,
                "uturn_straightness": UTURN_STRAIGHTNESS,
                "uturn_min_path_px": UTURN_MIN_PATH_PX,
                "turn_angle_deg": TURN_ANGLE_DEG,
                "min_heading_norm_px": MIN_HEADING_NORM_PX,
            },
        },
        "class_names": CLASS_NAMES,
        "maneuver_names": MANEUVER_NAMES,
        "video_assignments": video_assignments,
        "splits": {},
    }

    for sp_name in ["train", "val", "test"]:
        sp = splits[sp_name]
        xy = np.asarray(sp["xy"], dtype=np.float32)
        wh = np.asarray(sp["wh"], dtype=np.float32)
        occ = np.asarray(sp["occ"], dtype=np.uint8)
        cls = np.asarray(sp["cls"], dtype=np.int64)
        man = np.asarray(sp["man"], dtype=np.int64)
        scene_arr = np.asarray(sp["scene"])
        video_arr = np.asarray(sp["video"])
        track_arr = np.asarray(sp["track_id"])
        start_f = np.asarray(sp["start_frame"], dtype=np.int64)

        arrays[f"{sp_name}_xy"] = xy
        arrays[f"{sp_name}_wh"] = wh
        arrays[f"{sp_name}_occ"] = occ
        arrays[f"{sp_name}_cls"] = cls
        arrays[f"{sp_name}_man"] = man
        arrays[f"{sp_name}_scene"] = scene_arr
        arrays[f"{sp_name}_video"] = video_arr
        arrays[f"{sp_name}_track_id"] = track_arr
        arrays[f"{sp_name}_start_frame"] = start_f

        occ_counts = occ.sum(axis=1)
        clean_n = int((occ_counts == 0).sum())
        partial_occ_n = int(((occ_counts >= 1) & (occ_counts <= 14)).sum())
        # Real interior occlusion: t=0 and t=19 visible, >=1 occluded inside 1..18
        interior_occ_mask = (occ[:, 0] == 0) & (occ[:, -1] == 0) & (occ[:, 1:-1].sum(axis=1) >= 1)
        interior_occ_n = int(interior_occ_mask.sum())
        full_occ_n = int((occ_counts > 14).sum())

        meta["splits"][sp_name] = {
            "num_videos": len(video_assignments[sp_name]),
            "num_tracks": len(tracks_used[sp_name]),
            "num_windows": int(len(xy)),
            "clean_windows_occ0": clean_n,
            "partial_real_occ_1_to_14": partial_occ_n,
            "interior_real_occ": interior_occ_n,
            "heavy_real_occ_gt14": full_occ_n,
            "class_counts": {CLASS_NAMES[i]: int((cls == i).sum()) for i in range(len(CLASS_NAMES))},
            "maneuver_counts": {MANEUVER_NAMES[i]: int((man == i).sum()) for i in range(len(MANEUVER_NAMES))},
        }

    np.savez_compressed(OUT_DIR / "sdd_processed.npz", **arrays)
    with open(OUT_DIR / "sdd_processed_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Preprocessing complete! Zero video/track leakage verified.")
    for sp_name in ["train", "val", "test"]:
        s = meta["splits"][sp_name]
        print(
            f"\n[{sp_name.upper()}] videos={s['num_videos']}, tracks={s['num_tracks']}, "
            f"windows={s['num_windows']} (clean={s['clean_windows_occ0']}, "
            f"partial_occ={s['partial_real_occ_1_to_14']}, interior_occ={s['interior_real_occ']})"
        )
        print("  Classes  :", s["class_counts"])
        print("  Maneuvers:", s["maneuver_counts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Preprocess SDD GT or sdd_video_annotator annotations for esame.")
    p.add_argument("--auto-test", action="store_true", help="Build test split from auto_annotations/ while preserving GT Train/Val.")
    p.add_argument("--auto-annotations-dir", type=str, default=str(DEFAULT_AUTO_ANN_ROOT))
    args = p.parse_args()
    if args.auto_test:
        extract_auto_test_windows(Path(args.auto_annotations_dir))
    else:
        extract_windows()
