"""Unseen-Color Invariance Experiments for Pure-Syn²Pre Object Recognition.

Systematically tests how image preprocessing eliminates the "unseen colors"
(out-of-distribution RGB/hue/tint/exposure) problem in Syn²Pre:

1. **Experiment A — Controlled Synthetic Unseen-Color & Isoluminant Stress Test**:
   - Educates 6 pure-Syn²Pre models (``raw_rgb``, ``luma_clahe``,
     ``retinex_gray_world``, ``opponent_invariant``, ``canonical_struct``,
     ``lab_chroma_invariant``) strictly on a NARROW palette (dark/blue/gray
     objects on cool-gray pavement).
   - Evaluates on:
     (a) Seen-color test set (same palette)
     (b) Unseen-color test set (bright red/magenta/lime/cyan/yellow objects on
         green grass & warm ochre pavement!)
     (c) Isoluminant unseen-color test set (saturated red/cyan objects with the
         EXACT SAME brightness as the green/magenta background — where pure
         grayscale ``luma_clahe`` goes blind, while ``opponent_invariant`` and
         ``canonical_struct`` preserve sharp contours!)
   - Reports Object-vs-BG F1, 6-Class Accuracy, Syn²Pre OOD Energy Ratio
     ``E_unseen / E_seen``, and Full Chunked-Scan Detection F1!

2. **Experiment B — Real SDD Cross-Scene & Unseen-Color Perturbation Benchmark**:
   - Educates pure-Syn²Pre models on real SDD training videos
     (``bookstore/video0``, ``coupa/video2``, ``deathCircle/video0``) for key
     preprocessors (``raw_rgb``, ``luma_clahe``, ``retinex_gray_world``,
     ``opponent_invariant``, ``canonical_struct``).
   - Tests on unseen real SDD video (default ``little/video0`` & ``quad/video2``)
     under: ``none``, ``hue_shift_120``, ``channel_swap_gbr``, ``cool_tint``,
     and ``gamma_dark`` using BOTH crop-level Syn²Pre object recognition AND
     full parallel chunked video annotation -> ``annotations.txt``!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.chunk_scanner import (  # noqa: E402
    ChunkScanConfig,
    annotate_video_chunked,
    educate_preprocessed_sdd,
)
from src.color_preprocess import (  # noqa: E402
    PREPROCESS_METHODS,
    apply_color_perturbation,
    preprocess_frame,
)
from src.evaluation import evaluate_files  # noqa: E402
from src.sdd_format import (  # noqa: E402
    CLASS_NAMES,
    CLASS_TO_IDX,
    DETECTOR_CLASS_TO_IDX,
    AnnotationRow,
    bbox_iou,
    discover_sdd_videos,
    group_by_frame,
    read_annotations,
)
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402
from src.video_io import VideoReader  # noqa: E402
from src.visual_features import extract_crop_and_surround  # noqa: E402


# ---------------------------------------------------------------------------
# Experiment A: Controlled Synthetic Unseen-Color & Isoluminant Benchmark
# ---------------------------------------------------------------------------

def _draw_synthetic_object(
    img: np.ndarray,
    label: str,
    cx: int,
    cy: int,
    color: tuple[int, int, int],
    accent: tuple[int, int, int],
    *,
    angle_horiz: bool = True,
) -> tuple[int, int, int, int]:
    """Draw a distinct aerial SDD-like shape (Pedestrian/Biker/Cart/Car) onto ``img``."""
    H, W = img.shape[:2]
    col = np.array(color, dtype=np.uint8)
    acc = np.array(accent, dtype=np.uint8)

    if label == "Pedestrian":
        rw, rh = 11, 11
    elif label == "Biker":
        rw, rh = (17, 10) if angle_horiz else (10, 17)
    elif label == "Cart":
        rw, rh = (24, 15) if angle_horiz else (15, 24)
    else:  # Car
        rw, rh = (36, 20) if angle_horiz else (20, 36)

    x1, y1 = max(2, cx - rw), max(2, cy - rh)
    x2, y2 = min(W - 2, cx + rw), min(H - 2, cy + rh)
    yy, xx = np.ogrid[y1:y2, x1:x2]
    rx = max(1.0, 0.5 * (x2 - x1))
    ry = max(1.0, 0.5 * (y2 - y1))
    nx = (xx - 0.5 * (x1 + x2)) / rx
    ny = (yy - 0.5 * (y1 + y2)) / ry

    if label == "Pedestrian":
        body = (nx * nx + ny * ny) <= 0.85
        head = (nx * nx + ny * ny) <= 0.28
        patch = img[y1:y2, x1:x2]
        patch[body] = col
        patch[head] = acc
    elif label == "Biker":
        body = (np.abs(nx) <= 0.88) & (np.abs(ny) <= 0.72)
        rider = (nx * nx + ny * ny) <= 0.36
        patch = img[y1:y2, x1:x2]
        patch[body] = acc
        patch[rider] = col
    elif label == "Cart":
        body = (np.abs(nx) <= 0.90) & (np.abs(ny) <= 0.85)
        roof = (np.abs(nx) <= 0.58) & (np.abs(ny) <= 0.62)
        patch = img[y1:y2, x1:x2]
        patch[body] = col
        patch[roof] = acc
    else:  # Car with windshield band
        body = (np.abs(nx) <= 0.94) & (np.abs(ny) <= 0.88)
        glass = (np.abs(nx) <= 0.55) & (np.abs(ny) <= 0.68)
        if angle_horiz:
            wind = (np.abs(nx - 0.25) <= 0.20) & (np.abs(ny) <= 0.65)
        else:
            wind = (np.abs(ny - 0.25) <= 0.20) & (np.abs(nx) <= 0.65)
        patch = img[y1:y2, x1:x2]
        patch[body] = col
        patch[glass] = acc
        patch[wind] = np.clip(col.astype(np.int32) * 0.55, 0, 255).astype(np.uint8)
    return (x1, y1, x2, y2)


def _generate_palette_dataset(
    *,
    n_frames: int,
    palette_regime: str,
    seed: int,
    H: int = 384,
    W: int = 512,
) -> list[tuple[np.ndarray, list[tuple[tuple[int, int, int, int], str]]]]:
    """Generate synthetic aerial scenes with strictly controlled color palettes.

    ``palette_regime``:
      - ``seen_train``: muted dark-blue / slate / charcoal objects on neutral gray road
      - ``unseen_vivid``: vivid red / magenta / lime / cyan / gold objects on green grass & ochre
      - ``unseen_isoluminant``: saturated objects with IDENTICAL mean intensity as the background!
    """
    rng = np.random.default_rng(seed)
    classes = ("Pedestrian", "Biker", "Cart", "Car")
    frames_out = []

    for fi in range(n_frames):
        if palette_regime == "seen_train":
            bg_base = np.array([132, 134, 138], dtype=np.float32) + rng.uniform(-6, 6, size=3)
            obj_colors = [
                ((42, 54, 78), (85, 96, 118)),
                ((58, 62, 70), (195, 200, 208)),
                ((188, 192, 198), (70, 76, 86)),
                ((70, 82, 102), (145, 152, 165)),
            ]
        elif palette_regime == "unseen_vivid":
            bg_choices = [
                np.array([76, 142, 68], dtype=np.float32),   # lush green grass
                np.array([186, 154, 98], dtype=np.float32),  # warm sunlit ochre
                np.array([92, 112, 164], dtype=np.float32),  # cool blue-shaded plaza
            ]
            bg_base = bg_choices[fi % len(bg_choices)] + rng.uniform(-6, 6, size=3)
            obj_colors = [
                ((228, 38, 44), (250, 190, 50)),   # bright crimson + gold
                ((218, 42, 196), (52, 230, 224)),  # neon magenta + cyan
                ((38, 210, 84), (240, 232, 42)),   # vivid lime + yellow
                ((244, 128, 22), (48, 212, 240)),  # bright orange + turquoise
            ]
        else:  # unseen_isoluminant: exact same (R+G+B)/3 = 128 as background!
            bg_base = np.array([86, 170, 128], dtype=np.float32)  # mean = 128.0 (green-teal)
            obj_colors = [
                ((210, 84, 90), (176, 104, 104)),   # red, mean = 128.0!
                ((196, 68, 120), (156, 110, 118)),  # magenta, mean = 128.0!
                ((180, 150, 54), (148, 138, 98)),   # gold/olive, mean = 128.0!
                ((120, 74, 190), (126, 98, 160)),   # violet, mean = 128.0!
            ]

        noise = rng.normal(0.0, 4.5, size=(H, W, 3)).astype(np.float32)
        img = np.clip(bg_base[None, None, :] + noise, 0.0, 255.0).astype(np.uint8)

        # Place 6 non-overlapping objects
        placed: list[tuple[tuple[int, int, int, int], str]] = []
        for _ in range(6):
            lbl = classes[int(rng.integers(0, len(classes)))]
            col, acc = obj_colors[int(rng.integers(0, len(obj_colors)))]
            horiz = bool(rng.integers(0, 2))
            for _att in range(25):
                cx = int(rng.integers(56, W - 56))
                cy = int(rng.integers(56, H - 56))
                cand = (cx - 42, cy - 42, cx + 42, cy + 42)
                if all(bbox_iou(cand, b) == 0.0 for b, _ in placed):
                    box = _draw_synthetic_object(img, lbl, cx, cy, col, acc, angle_horiz=horiz)
                    placed.append((box, lbl))
                    break
        frames_out.append((img, placed))
    return frames_out


def run_synthetic_unseen_color_benchmark(methods: Sequence[str], *, seed: int = 42) -> dict:
    """Train on narrow muted colors -> test on seen, vivid unseen, and isoluminant unseen colors."""
    train_data = _generate_palette_dataset(n_frames=14, palette_regime="seen_train", seed=seed)
    test_seen = _generate_palette_dataset(n_frames=8, palette_regime="seen_train", seed=seed + 101)
    test_vivid = _generate_palette_dataset(n_frames=8, palette_regime="unseen_vivid", seed=seed + 202)
    test_iso = _generate_palette_dataset(n_frames=8, palette_regime="unseen_isoluminant", seed=seed + 303)

    rng = np.random.default_rng(seed)
    results: dict[str, dict] = {}

    for method in methods:
        t0 = time.perf_counter()
        model = Syn2PreSDDModel(kernel_mode="compat", input_domain="rgb", visual_t0=1.2, enable_box_refinement=False)
        model.metadata["preprocess_method"] = method
        model.ref_diag = float(np.hypot(512, 384))

        # Educate visual bank + detector strictly on seen_train preprocessed frames
        bank_crops = []
        proc_train = []
        for img, objs in train_data:
            pimg = preprocess_frame(img, method=method)
            proc_train.append((pimg, objs))
            for box, _ in objs:
                c01, _, _ = extract_crop_and_surround(pimg, box, crop_size=8)
                bank_crops.append(c01)
        model.visual_bank.educate_patch_bank(bank_crops, seed=seed)

        X_tr, y_tr = [], []
        for pimg, objs in proc_train:
            H, W = pimg.shape[:2]
            gt_b = [b for b, _ in objs]
            for box, lbl in objs:
                fv = model.visual_bank.encode_crop(pimg, box, motion_features=None, frame_ref_diag=model.ref_diag)
                X_tr.append(fv)
                y_tr.append(DETECTOR_CLASS_TO_IDX[lbl])
            # Random background crops
            for _ in range(10):
                bw = int(rng.integers(20, 74))
                bh = int(rng.integers(20, 64))
                x1 = int(rng.integers(0, W - bw))
                y1 = int(rng.integers(0, H - bh))
                rb = (x1, y1, x1 + bw, y1 + bh)
                if any(bbox_iou(rb, b) > 0.05 for b in gt_b):
                    continue
                fv = model.visual_bank.encode_crop(pimg, rb, motion_features=None, frame_ref_diag=model.ref_diag)
                X_tr.append(fv)
                y_tr.append(0)

        model.educate_visual(
            np.asarray(X_tr, dtype=np.float64),
            np.asarray(y_tr, dtype=int),
            np.zeros((len(X_tr), 4), dtype=np.float64),
            max_witnesses=450,
            seed=seed,
        )

        def _eval_split(dataset: list, eval_seed: int) -> dict:
            erng = np.random.default_rng(eval_seed)
            tp = fp = fn = tn = cls_ok = cls_tot = 0
            pos_energies: list[float] = []
            for img, objs in dataset:
                pimg = preprocess_frame(img, method=method)
                H, W = pimg.shape[:2]
                gt_b = [b for b, _ in objs]
                for box, lbl in objs:
                    pred = model.score_box(pimg, box, motion_features=None, refine_box=False)
                    pos_energies.append(pred.energy)
                    if pred.p_object >= 0.50:
                        tp += 1
                    else:
                        fn += 1
                    cls_tot += 1
                    if pred.label == lbl:
                        cls_ok += 1
                # Negative background boxes
                n_bg = 0
                for _ in range(40):
                    if n_bg >= 8:
                        break
                    bw = int(erng.integers(20, 74))
                    bh = int(erng.integers(20, 64))
                    x1 = int(erng.integers(0, W - bw))
                    y1 = int(erng.integers(0, H - bh))
                    rb = (x1, y1, x1 + bw, y1 + bh)
                    if any(bbox_iou(rb, b) > 0.05 for b in gt_b):
                        continue
                    pred = model.score_box(pimg, rb, motion_features=None, refine_box=False)
                    if pred.p_object >= 0.50:
                        fp += 1
                    else:
                        tn += 1
                    n_bg += 1
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
            return {
                "obj_f1": round(f1, 4),
                "obj_prec": round(prec, 4),
                "obj_rec": round(rec, 4),
                "cls_acc": round(cls_ok / max(cls_tot, 1), 4),
                "mean_pos_energy": round(float(np.mean(pos_energies)) if pos_energies else 0.0, 3),
            }

        s_seen = _eval_split(test_seen, seed + 11)
        s_vivid = _eval_split(test_vivid, seed + 22)
        s_iso = _eval_split(test_iso, seed + 33)
        e_base = max(s_seen["mean_pos_energy"], 1e-4)
        results[method] = {
            "seen": s_seen,
            "unseen_vivid": s_vivid,
            "unseen_isoluminant": s_iso,
            "ood_energy_ratio_vivid": round(s_vivid["mean_pos_energy"] / e_base, 3),
            "ood_energy_ratio_iso": round(s_iso["mean_pos_energy"] / e_base, 3),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        print(
            f"[Synth Color] {method:22s} | Seen F1={s_seen['obj_f1']*100:5.1f}% Cls={s_seen['cls_acc']*100:5.1f}% | "
            f"UnseenVivid F1={s_vivid['obj_f1']*100:5.1f}% Cls={s_vivid['cls_acc']*100:5.1f}% (E_rat={results[method]['ood_energy_ratio_vivid']:.2f}x) | "
            f"Isolum F1={s_iso['obj_f1']*100:5.1f}% Cls={s_iso['cls_acc']*100:5.1f}%"
        )
    return results


# ---------------------------------------------------------------------------
# Experiment B: Real SDD Unseen-Color Perturbation + Chunked Scan Benchmark
# ---------------------------------------------------------------------------

def run_real_sdd_color_benchmark(
    sdd_root: Path,
    out_root: Path,
    *,
    train_keys: Sequence[str],
    test_video_key: str,
    methods: Sequence[str],
    perturbations: Sequence[str],
    chunk_size: int = 64,
    workers: int = 8,
    max_frames: int = 25,
    frame_stride: int = 5,
    seed: int = 42,
) -> dict:
    """Educate preprocessed Syn²Pre models on real SDD -> test on unseen & color-shifted SDD."""
    entries = {e.key: e for e in discover_sdd_videos(sdd_root)}
    train_entries = [entries[k] for k in train_keys if k in entries]
    test_entry = entries[test_video_key]
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Pre-sample 12 test frames for fast, exact crop-level unseen-color evaluation (identical boxes across all methods!)
    gt_rows = read_annotations(test_entry.annotations_path, keep_lost=False)
    by_f = group_by_frame(gt_rows, include_lost=False)
    sample_eval_frames: list[tuple[int, np.ndarray, list[AnnotationRow], list[tuple[float, float, float, float]]]] = []
    rng = np.random.default_rng(seed + 777)
    with VideoReader(test_entry.video_path) as reader:
        avail = sorted(f for f in by_f if 0 <= f < reader.meta.frame_count)
        pick_idx = np.linspace(0, max(0, len(avail) - 1), min(12, len(avail)), dtype=int)
        for fi in sorted(set(avail[i] for i in pick_idx)):
            fr = reader.read_frame(fi)
            if fr is None:
                continue
            H, W = fr.shape[:2]
            gts = [r for r in by_f[fi] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
            gt_b = [r.box for r in gts]
            negs = []
            for _ in range(60):
                if len(negs) >= 12:
                    break
                bw = int(rng.integers(24, 96))
                bh = int(rng.integers(24, 96))
                x1 = float(rng.integers(0, max(1, W - bw)))
                y1 = float(rng.integers(0, max(1, H - bh)))
                rb = (x1, y1, x1 + bw, y1 + bh)
                if all(bbox_iou(rb, b) <= 0.05 for b in gt_b):
                    negs.append(rb)
            sample_eval_frames.append((fi, fr, gts, negs))

    real_results: dict[str, dict] = {}
    for method in methods:
        ckpt_path = ckpt_dir / f"sdd_prep_{method}.json"
        if ckpt_path.exists():
            print(f"[Real SDD Color] Loading existing checkpoint {ckpt_path.name}...")
            model = Syn2PreSDDModel.load(ckpt_path)
            edu_summary = {"loaded_from_cache": True}
        else:
            print(f"[Real SDD Color] Educating pure-Syn²Pre model with preprocess={method}...")
            model, edu_summary = educate_preprocessed_sdd(
                train_entries,
                preprocess_method=method,
                frames_per_video=12,
                max_visual_witnesses=900,
                max_kinematic_witnesses=600,
                seed=seed,
            )
            model.save(ckpt_path)

        # 1) Crop-level Object Recognition across all unseen-color perturbations
        crop_eval: dict[str, dict] = {}
        base_energy = None
        for pert in perturbations:
            tp = fp = fn = tn = cls_ok = cls_tot = 0
            energies: list[float] = []
            for _, fr, gts, negs in sample_eval_frames:
                fr_p = apply_color_perturbation(fr, pert) if pert != "none" else fr
                proc = preprocess_frame(fr_p, method=method)
                for r in gts:
                    pred = model.score_box(proc, r.box, motion_features=None, refine_box=False)
                    energies.append(pred.energy)
                    if pred.p_object >= 0.45:
                        tp += 1
                    else:
                        fn += 1
                    cls_tot += 1
                    if pred.label == r.label:
                        cls_ok += 1
                for nb in negs:
                    pred = model.score_box(proc, nb, motion_features=None, refine_box=False)
                    if pred.p_object >= 0.45:
                        fp += 1
                    else:
                        tn += 1
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
            mean_e = float(np.mean(energies)) if energies else 0.0
            if pert == "none":
                base_energy = max(mean_e, 1e-4)
            crop_eval[pert] = {
                "obj_f1": round(f1, 4),
                "obj_prec": round(prec, 4),
                "obj_rec": round(rec, 4),
                "cls_acc": round(cls_ok / max(cls_tot, 1), 4),
                "mean_pos_energy": round(mean_e, 3),
                "ood_energy_ratio": round(mean_e / max(base_energy or mean_e, 1e-4), 3),
            }
            print(
                f"  [{method:20s} | {pert:16s}] Crop Obj-F1={f1*100:5.1f}% (P={prec*100:4.1f}% R={rec*100:4.1f}%) "
                f"Cls={cls_ok/max(cls_tot,1)*100:5.1f}% E={mean_e:5.2f} ({crop_eval[pert]['ood_energy_ratio']:.2f}x)"
            )

        # 2) Full End-to-End Parallel Chunked Video Annotation -> annotations.txt (normal vs hue_shift_120 vs cool_tint)
        chunk_video_eval: dict[str, dict] = {}
        for pert in ("none", "hue_shift_120", "cool_tint"):
            if pert not in perturbations:
                continue
            cfg = ChunkScanConfig(
                chunk_sizes=(chunk_size,),
                overlap_frac=0.25,
                scan_mode="chunk_sharp",
                preprocess_method=method,
                test_color_perturbation=pert,
                n_workers=workers,
                parallel_backend="process",
                frame_stride=frame_stride,
                start_frame=0,
                max_frames=max_frames,
                min_sharp_thresh=14.0,
                obj_thresh=0.45,
                stitched_obj_thresh=0.42,
                min_hits=2,
                max_occlusion_steps=3,
                abruptness_alpha=0.20,
                render_video=False,
            )
            run_info = annotate_video_chunked(
                model,
                test_entry.video_path,
                out_root / f"chunk_video_{method}_{pert}",
                config=cfg,
                gt_annotations_path=test_entry.annotations_path,
            )
            fr = tuple(run_info["frame_range"]) if run_info["frame_range"] else None
            ev = evaluate_files(test_entry.annotations_path, run_info["annotations_path"], iou_thresh=0.30, frame_range=fr)
            chunk_video_eval[pert] = {"run": run_info, "evaluation": ev}
            ov = ev["overall"]
            print(
                f"  [{method:20s} | {pert:16s}] FULL CHUNK VIDEO -> F1={ov['f1']*100:5.1f}% "
                f"Prec={ov['precision']*100:5.1f}% Rec={ov['recall']*100:5.1f}% Cls={ov['class_accuracy_on_matched']*100:5.1f}%"
            )

        real_results[method] = {
            "checkpoint": str(ckpt_path),
            "education": edu_summary,
            "crop_eval": crop_eval,
            "chunk_video_eval": chunk_video_eval,
        }
    return real_results


def _generate_comparison_figure(
    synth_res: dict,
    real_res: dict,
    out_png: Path,
) -> None:
    """Create a publication-quality summary chart of unseen-color invariance."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)

    # Panel 1: Synthetic Seen vs Unseen Vivid vs Isoluminant Object F1
    methods_s = list(synth_res.keys())
    x = np.arange(len(methods_s))
    w = 0.26
    seen_f1 = [synth_res[m]["seen"]["obj_f1"] * 100 for m in methods_s]
    vivid_f1 = [synth_res[m]["unseen_vivid"]["obj_f1"] * 100 for m in methods_s]
    iso_f1 = [synth_res[m]["unseen_isoluminant"]["obj_f1"] * 100 for m in methods_s]

    ax = axes[0]
    ax.bar(x - w, seen_f1, w, label="Seen Colors", color="#3498db")
    ax.bar(x, vivid_f1, w, label="Unseen Vivid Colors", color="#e74c3c")
    ax.bar(x + w, iso_f1, w, label="Unseen Isoluminant", color="#2ecc71")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in methods_s], fontsize=8)
    ax.set_ylabel("Object Recognition F1 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("A. Synthetic Unseen-Color & Isoluminant Test")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Real SDD Crop-Level Obj-F1 across Color Perturbations
    ax2 = axes[1]
    if real_res:
        methods_r = list(real_res.keys())
        perts = list(real_res[methods_r[0]]["crop_eval"].keys())
        xr = np.arange(len(perts))
        palette = ["#e74c3c", "#95a5a6", "#f39c12", "#2ecc71", "#2980b9", "#9b59b6"]
        for i, m in enumerate(methods_r):
            vals = [real_res[m]["crop_eval"][pt]["obj_f1"] * 100 for pt in perts]
            ax2.plot(xr, vals, marker="o", linewidth=2.2, label=m, color=palette[i % len(palette)])
        ax2.set_xticks(xr)
        ax2.set_xticklabels([pt.replace("_", "\n") for pt in perts], fontsize=8)
        ax2.set_ylabel("Real SDD Crop Obj-F1 (%)")
        ax2.set_ylim(0, 105)
        ax2.set_title("B. Real SDD Recognition Under Unseen Colors")
        ax2.legend(fontsize=7.5)
        ax2.grid(alpha=0.3)

    # Panel 3: Real SDD OOD Syn2Pre Energy Ratio (E_perturbed / E_original) — ideal = 1.0!
    ax3 = axes[2]
    if real_res:
        methods_r = list(real_res.keys())
        perts_ood = [pt for pt in real_res[methods_r[0]]["crop_eval"].keys() if pt != "none"]
        xo = np.arange(len(methods_r))
        w3 = 0.8 / max(1, len(perts_ood))
        pcols = ["#e67e22", "#8e44ad", "#2980b9", "#34495e"]
        for j, pt in enumerate(perts_ood):
            rats = [real_res[m]["crop_eval"][pt]["ood_energy_ratio"] for m in methods_r]
            ax3.bar(xo + (j - 0.5 * (len(perts_ood) - 1)) * w3, rats, w3, label=pt, color=pcols[j % len(pcols)])
        ax3.axhline(1.0, color="#27ae60", linestyle="--", linewidth=1.5, label="Ideal Invariance (1.0x)")
        ax3.set_xticks(xo)
        ax3.set_xticklabels([m.replace("_", "\n") for m in methods_r], fontsize=8)
        ax3.set_ylabel("Syn²Pre Energy Ratio (E_pert / E_orig)")
        ax3.set_title("C. Syn²Pre OOD Energy Drift (1.0x = Zero Drift)")
        ax3.legend(fontsize=7.5)
        ax3.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Unseen-Color Invariance Experiments for Pure-Syn²Pre.")
    p.add_argument("--sdd-root", type=str, default=str(PROJ_DIR.parents[1] / "SDD"))
    p.add_argument("--test-video", type=str, default="little/video0")
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-frames", type=int, default=25)
    p.add_argument("--frame-stride", type=int, default=5)
    p.add_argument("--output-dir", type=str, default=str(PROJ_DIR / "results" / "color_invariance_benchmark"))
    p.add_argument("--synthetic-only", action="store_true")
    args = p.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print("=== EXPERIMENT A: Controlled Synthetic Unseen-Color & Isoluminant Stress Test ===")
    synth_res = run_synthetic_unseen_color_benchmark(PREPROCESS_METHODS)

    real_res: dict = {}
    if not args.synthetic_only and Path(args.sdd_root).exists():
        print(f"\n=== EXPERIMENT B: Real SDD Unseen-Color Perturbation + Chunked Scan ({args.test_video}) ===")
        real_methods = ("raw_rgb", "luma_clahe", "retinex_gray_world", "opponent_invariant", "canonical_struct")
        real_perts = ("none", "hue_shift_120", "channel_swap_gbr", "cool_tint", "gamma_dark")
        real_res = run_real_sdd_color_benchmark(
            Path(args.sdd_root),
            out_root,
            train_keys=("bookstore/video0", "coupa/video2", "deathCircle/video0"),
            test_video_key=args.test_video,
            methods=real_methods,
            perturbations=real_perts,
            chunk_size=args.chunk_size,
            workers=args.workers,
            max_frames=args.max_frames,
            frame_stride=args.frame_stride,
        )

    fig_path = out_root / "color_invariance_comparison.png"
    _generate_comparison_figure(synth_res, real_res, fig_path)

    # Markdown report
    lines = [
        "# Pure-Syn²Pre Color-Invariant Preprocessing Benchmark\n",
        "## A. Controlled Synthetic Unseen-Color & Isoluminant Stress Test\n",
        "| Preprocessor | Seen Obj-F1 | Seen Cls | Unseen Vivid F1 | Unseen Vivid Cls | OOD E Ratio | Isoluminant F1 | Isoluminant Cls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, d in synth_res.items():
        lines.append(
            f"| `{m}` | {d['seen']['obj_f1']*100:.1f}% | {d['seen']['cls_acc']*100:.1f}% | "
            f"**{d['unseen_vivid']['obj_f1']*100:.1f}%** | {d['unseen_vivid']['cls_acc']*100:.1f}% | "
            f"{d['ood_energy_ratio_vivid']:.2f}x | **{d['unseen_isoluminant']['obj_f1']*100:.1f}%** | "
            f"{d['unseen_isoluminant']['cls_acc']*100:.1f}% |"
        )

    if real_res:
        lines.extend(
            [
                f"\n## B. Real SDD Crop-Level Recognition Under Unseen Colors (`{args.test_video}`)\n",
                "| Preprocessor | Orig F1 | Hue+120° F1 (E_rat) | Swap GBR F1 (E_rat) | Cool Tint F1 (E_rat) | Gamma Dark F1 (E_rat) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m, d in real_res.items():
            ce = d["crop_eval"]
            lines.append(
                f"| `{m}` | {ce['none']['obj_f1']*100:.1f}% | "
                f"**{ce['hue_shift_120']['obj_f1']*100:.1f}%** ({ce['hue_shift_120']['ood_energy_ratio']:.2f}x) | "
                f"**{ce['channel_swap_gbr']['obj_f1']*100:.1f}%** ({ce['channel_swap_gbr']['ood_energy_ratio']:.2f}x) | "
                f"**{ce['cool_tint']['obj_f1']*100:.1f}%** ({ce['cool_tint']['ood_energy_ratio']:.2f}x) | "
                f"**{ce['gamma_dark']['obj_f1']*100:.1f}%** ({ce['gamma_dark']['ood_energy_ratio']:.2f}x) |"
            )

        lines.extend(
            [
                f"\n## C. Real SDD Full Parallel Chunked Video Annotation (`{args.chunk_size}x{args.chunk_size}` chunks -> `annotations.txt`)\n",
                "| Preprocessor | Perturbation | Precision | Recall | CtrHit | F1 | IoU | Cls Acc | Tracks | ms/frame |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m, d in real_res.items():
            for pt, bundle in d["chunk_video_eval"].items():
                r = bundle["run"]
                ov = bundle["evaluation"]["overall"]
                lines.append(
                    f"| `{m}` | `{pt}` | {ov['precision']*100:.1f}% | {ov['recall']*100:.1f}% | "
                    f"{ov.get('center_hit_recall', 0.0)*100:.1f}% | **{ov['f1']*100:.1f}%** | {ov['mean_iou']:.3f} | "
                    f"{ov['class_accuracy_on_matched']*100:.1f}% | {r['tracks_total']} | {r['ms_per_processed_frame']:.1f} |"
                )

    payload = {
        "synthetic_benchmark": synth_res,
        "real_sdd_benchmark": real_res,
        "figure_path": str(fig_path),
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }
    (out_root / "experiment_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_p = out_root / "experiment_summary.md"
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"[Color Bench] Saved -> {md_p} & {fig_path}")
    assert verify_no_neural_libraries() == []


if __name__ == "__main__":
    main()
