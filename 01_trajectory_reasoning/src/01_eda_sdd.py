"""Exploratory Data Analysis of Stanford Drone Dataset (SDD).
Inspects all 60 annotations.txt files across the 8 campus scenes and saves
structured statistics to Progetti/esame/results/sdd_eda.json.
"""
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

SDD_ROOT = Path(
    os.environ.get(
        "SDD_ROOT",
        str(Path(__file__).resolve().parents[3] / "SDD"),
    )
)
OUT_PATH = Path(__file__).resolve().parent.parent / "results" / "sdd_eda.json"


def inspect_sdd():
    ann_root = SDD_ROOT / "annotations"
    if not ann_root.exists():
        raise FileNotFoundError(f"SDD annotations not found at {ann_root}")

    scenes = sorted([p.name for p in ann_root.iterdir() if p.is_dir()])
    total_rows = 0
    total_tracks = 0
    class_rows = Counter()
    class_tracks = Counter()
    flag_counts = Counter()  # lost, occluded, generated, both_lost_occ
    class_occ_rows = Counter()
    class_lost_rows = Counter()
    class_visible_rows = Counter()
    scene_stats = {}
    track_durations_all = []
    track_durations_visible = []
    track_has_occ = 0
    track_has_occ_visible = 0
    occ_run_lengths_frames = []
    resolutions = {}

    for scene in scenes:
        scene_dir = ann_root / scene
        videos = sorted(
            [p.name for p in scene_dir.iterdir() if p.is_dir()],
            key=lambda s: int(s.replace("video", "")),
        )
        s_rows = 0
        s_tracks = 0
        s_class_tracks = Counter()
        s_occ_rows = 0
        s_lost_rows = 0
        s_res = {}

        for vid in videos:
            vid_dir = scene_dir / vid
            ann_file = vid_dir / "annotations.txt"
            ref_img = vid_dir / "reference.jpg"
            if ref_img.exists():
                with Image.open(ref_img) as im:
                    w, h = im.size
                s_res[vid] = [w, h]
                resolutions[f"{scene}_{vid}"] = [w, h]

            # Parse annotations.txt:
            # track_id xmin ymin xmax ymax frame lost occluded generated "label"
            tracks = defaultdict(list)
            with open(ann_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 10:
                        continue
                    tid = int(parts[0])
                    frame = int(parts[5])
                    lost = int(parts[6])
                    occ = int(parts[7])
                    gen = int(parts[8])
                    label = " ".join(parts[9:]).strip('"')
                    tracks[tid].append((frame, lost, occ, gen, label))

                    total_rows += 1
                    s_rows += 1
                    class_rows[label] += 1
                    if lost:
                        flag_counts["lost"] += 1
                        s_lost_rows += 1
                        class_lost_rows[label] += 1
                    else:
                        class_visible_rows[label] += 1
                    if occ:
                        flag_counts["occluded"] += 1
                        s_occ_rows += 1
                        class_occ_rows[label] += 1
                    if gen:
                        flag_counts["generated"] += 1
                    if lost and occ:
                        flag_counts["lost_and_occluded"] += 1
                    if (not lost) and occ:
                        flag_counts["visible_and_occluded"] += 1

            for tid, recs in tracks.items():
                recs.sort(key=lambda r: r[0])
                label = recs[0][4]
                total_tracks += 1
                s_tracks += 1
                class_tracks[label] += 1
                s_class_tracks[label] += 1
                track_durations_all.append(len(recs))
                vis_recs = [r for r in recs if r[1] == 0]
                track_durations_visible.append(len(vis_recs))

                if any(r[2] == 1 for r in recs):
                    track_has_occ += 1
                if any(r[2] == 1 for r in vis_recs):
                    track_has_occ_visible += 1
                    # Measure contiguous occluded runs among non-lost frames
                    run = 0
                    prev_f = None
                    for r in vis_recs:
                        f_id, _, occ, _, _ = r
                        if occ == 1:
                            if prev_f is not None and f_id == prev_f + 1:
                                run += 1
                            else:
                                if run > 0:
                                    occ_run_lengths_frames.append(run)
                                run = 1
                        else:
                            if run > 0:
                                occ_run_lengths_frames.append(run)
                                run = 0
                        prev_f = f_id
                    if run > 0:
                        occ_run_lengths_frames.append(run)

        scene_stats[scene] = {
            "num_videos": len(videos),
            "videos": videos,
            "num_rows": s_rows,
            "num_tracks": s_tracks,
            "lost_rows": s_lost_rows,
            "occluded_rows": s_occ_rows,
            "lost_pct": round(100.0 * s_lost_rows / max(s_rows, 1), 2),
            "occluded_pct": round(100.0 * s_occ_rows / max(s_rows, 1), 2),
            "class_tracks": dict(s_class_tracks),
            "resolutions_sample": next(iter(s_res.values())) if s_res else None,
        }

    dur_all = np.array(track_durations_all)
    dur_vis = np.array(track_durations_visible)
    occ_runs = np.array(occ_run_lengths_frames) if occ_run_lengths_frames else np.array([0])

    summary = {
        "sdd_root": str(SDD_ROOT),
        "num_scenes": len(scenes),
        "scenes": scenes,
        "total_videos": sum(v["num_videos"] for v in scene_stats.values()),
        "total_rows": total_rows,
        "total_tracks": total_tracks,
        "class_tracks": dict(class_tracks),
        "class_rows": dict(class_rows),
        "class_visible_rows": dict(class_visible_rows),
        "class_occ_rows": dict(class_occ_rows),
        "class_lost_rows": dict(class_lost_rows),
        "flags": {
            k: {
                "count": int(v),
                "pct_of_rows": round(100.0 * v / total_rows, 3),
            }
            for k, v in flag_counts.items()
        },
        "tracks_with_any_occluded": {
            "count": track_has_occ,
            "pct": round(100.0 * track_has_occ / total_tracks, 2),
        },
        "tracks_with_visible_occluded": {
            "count": track_has_occ_visible,
            "pct": round(100.0 * track_has_occ_visible / total_tracks, 2),
        },
        "track_duration_frames_all": {
            "mean": round(float(dur_all.mean()), 2),
            "std": round(float(dur_all.std()), 2),
            "min": int(dur_all.min()),
            "p25": float(np.percentile(dur_all, 25)),
            "median": float(np.median(dur_all)),
            "p75": float(np.percentile(dur_all, 75)),
            "p95": float(np.percentile(dur_all, 95)),
            "max": int(dur_all.max()),
        },
        "track_duration_frames_visible": {
            "mean": round(float(dur_vis.mean()), 2),
            "std": round(float(dur_vis.std()), 2),
            "min": int(dur_vis.min()),
            "p25": float(np.percentile(dur_vis, 25)),
            "median": float(np.median(dur_vis)),
            "p75": float(np.percentile(dur_vis, 75)),
            "p95": float(np.percentile(dur_vis, 95)),
            "max": int(dur_vis.max()),
            "ge_240_frames_8s": int((dur_vis >= 240).sum()),
        },
        "visible_occluded_run_frames": {
            "num_runs": int(len(occ_run_lengths_frames)),
            "mean": round(float(occ_runs.mean()), 2),
            "median": float(np.median(occ_runs)),
            "p75": float(np.percentile(occ_runs, 75)),
            "p95": float(np.percentile(occ_runs, 95)),
            "max": int(occ_runs.max()),
        },
        "scene_stats": scene_stats,
        "video_resolutions": resolutions,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"SDD root: {SDD_ROOT}")
    print(f"Scenes: {len(scenes)}, Videos: {summary['total_videos']}, Tracks: {total_tracks:,}, Rows: {total_rows:,}")
    print("\nTracks per class:")
    for k, v in class_tracks.most_common():
        print(f"  {k:12s}: {v:6d} ({100*v/total_tracks:5.2f}%) | rows={class_rows[k]:9,d} | occ_rows={class_occ_rows[k]:8,d}")
    print("\nFlags (% of all rows):")
    for k, d in summary["flags"].items():
        print(f"  {k:24s}: {d['count']:10,d} ({d['pct_of_rows']:6.2f}%)")
    print("\nVisible track duration (frames @ 30fps):")
    print(" ", summary["track_duration_frames_visible"])
    print("\nTracks with visible occluded=1:", summary["tracks_with_visible_occluded"])
    print("Occluded contiguous runs (frames):", summary["visible_occluded_run_frames"])
    print("\nSaved EDA JSON to:", OUT_PATH)


if __name__ == "__main__":
    inspect_sdd()
