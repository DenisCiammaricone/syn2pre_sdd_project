"""Data-Scaling Hypothesis Test: Does Syn²Pre Improve Significantly With 75% SDD @ 1 FPS?

Systematically tests the hypothesis *"Syn²Pre funziona notevolmente meglio con tanti dati"*
by:
1. Extracting live Syn²Pre features in **parallel** (10 CPU workers, zero-seek 1-FPS
   ``grab/retrieve``) across **exact 75% of SDD (45 training videos)** while keeping
   15 TrajNet test videos (including ``little/video0``, ``nexus/video5``, ``quad/video2``)
   strictly unseen.
2. Educating a controlled scaling ladder on the exact same 1-FPS feature pool:
   - ``M0_baseline_5vid_24fr`` : existing small baseline (5 videos × 24 fr ≈ 4.4k samples, W=806)
   - ``M1_1fps_5vid_W800``     : same 5 videos @ 1 FPS (W=800) — more frames/video
   - ``M2_1fps_20vid_W800``    : 20 videos @ 1 FPS (W=800) — intermediate scale
   - ``M3_1fps_45vid_W800``    : 45 videos (75% SDD) @ 1 FPS (W=800) — max data, fixed capacity
   - ``M4_1fps_45vid_W2000``   : 45 videos (75% SDD) @ 1 FPS (W=2000, gate=1200)
   - ``M5_1fps_45vid_W3600``   : 45 videos (75% SDD) @ 1 FPS (W=3600, gate=1600)
3. Evaluating EVERY model on 3 unseen SDD test videos (``little/video0``, ``nexus/video5``,
   ``quad/video2``) at BOTH:
   - **Crop-level (tracker-free)** education quality: Object-vs-BG F1, 6-Class Acc, Macro-F1,
     Box-Refinement IoU gain, and OOD Energy AUROC.
   - **End-to-end video annotation** (`strict_preset` + parallel `chunk_128_stitched`).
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

from src.chunk_scanner import ChunkScanConfig, annotate_video_chunked  # noqa: E402
from src.evaluation import evaluate_files  # noqa: E402
from src.parallel_educate import (  # noqa: E402
    ParallelEducateConfig,
    educate_model_from_extracted,
    extract_features_parallel_1fps,
    load_extracted_1fps_cache,
)
from src.pipeline import AnnotationConfig, annotate_video  # noqa: E402
from src.sdd_format import (  # noqa: E402
    CLASS_NAMES,
    CLASS_TO_IDX,
    TRAJNET_TEST_KEYS,
    bbox_iou,
    discover_sdd_videos,
    group_by_frame,
    read_annotations,
)
from src.sharp_change import SharpChangeProposalEngine, compute_box_physical_cues, default_sharp_lag, scale_box_to_work  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402
from src.video_io import VideoReader  # noqa: E402


# Exact 15 held-out TrajNet test videos -> remaining 45 videos = exact 75.0% of 60-video SDD!
HELD_OUT_TEST_15: frozenset[str] = frozenset(
    {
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

BASELINE_5_KEYS: tuple[str, ...] = (
    "bookstore/video0",
    "coupa/video2",
    "deathCircle/video0",
    "gates/video8",
    "hyang/video10",
)


def _auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pure-NumPy exact AUROC (higher score = positive class)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    sum_pos = float(ranks[y == 1].sum())
    n_p, n_n = float(len(pos)), float(len(neg))
    return float((sum_pos - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


def _build_unseen_crop_eval_set(
    entries_map: dict,
    test_keys: tuple[str, ...],
    *,
    frames_per_video: int = 16,
    seed: int = 123,
) -> list[dict]:
    """Pre-extract identical unseen test blobs + GT boxes once so all 6 models are compared apples-to-apples."""
    samples: list[dict] = []
    rng = np.random.default_rng(seed)

    for vkey in test_keys:
        entry = entries_map[vkey]
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        by_f = group_by_frame(rows, include_lost=False)
        with VideoReader(entry.video_path) as reader:
            W, H = reader.meta.width, reader.meta.height
            fps = float(reader.meta.fps or 30.0)
            total_v = int(reader.meta.frame_count)
            lag = default_sharp_lag(fps)
            avail = sorted(f for f in by_f if 0 <= f < total_v)
            pick_idx = np.linspace(0, max(0, len(avail) - 1), min(frames_per_video, len(avail)), dtype=int)
            picked = [avail[i] for i in sorted(set(pick_idx.tolist()))]
            sharp_eng = SharpChangeProposalEngine(work_max_dim=720, max_proposals=45, suppress_shadows=True, compute_flow=True)

            for fidx in picked:
                fp_i = max(0, fidx - lag) if fidx >= lag else min(total_v - 1, fidx + lag)
                fn_i = min(total_v - 1, fidx + lag) if fidx + lag < total_v else max(0, fidx - 2 * lag)
                fm, fc, fp = reader.read_frame(fp_i), reader.read_frame(fidx), reader.read_frame(fn_i)
                if fm is None or fc is None or fp is None:
                    continue
                props, sres = sharp_eng.propose(fm, fc, fp)
                gts = [r for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
                gt_b = [r.box for r in gts]

                # Match real sharp proposals to GT -> positive test samples + hard negative proposals
                for mp in props:
                    best_gi, best_sc = -1, 0.0
                    mcx, mcy = 0.5 * (mp.box[0] + mp.box[2]), 0.5 * (mp.box[1] + mp.box[3])
                    for gi, r in enumerate(gts):
                        ov = bbox_iou(mp.box, r.box)
                        cin = (r.xmin <= mcx <= r.xmax) and (r.ymin <= mcy <= r.ymax)
                        sc = ov + (0.15 if cin else 0.0)
                        if (ov >= 0.22 or cin) and sc > best_sc:
                            best_sc, best_gi = sc, gi
                    wb = scale_box_to_work(mp.box, sres.scale, sres.tensor_u8.shape[:2])
                    cues = compute_box_physical_cues(sres, wb)
                    if best_gi >= 0:
                        r = gts[best_gi]
                        samples.append(
                            {
                                "video": vkey,
                                "is_pos": 1,
                                "label": r.label,
                                "box": mp.box,
                                "gt_box": r.box,
                                "wb": wb,
                                "tensor_u8": sres.tensor_u8,
                                "mfeat": mp.motion_features,
                                "cues": cues,
                                "orig_hw": (H, W),
                            }
                        )
                    elif all(bbox_iou(mp.box, gb) <= 0.10 for gb in gt_b):
                        samples.append(
                            {
                                "video": vkey,
                                "is_pos": 0,
                                "label": "Background",
                                "box": mp.box,
                                "gt_box": None,
                                "wb": wb,
                                "tensor_u8": sres.tensor_u8,
                                "mfeat": mp.motion_features,
                                "cues": cues,
                                "orig_hw": (H, W),
                            }
                        )
                # Also add exact moving GT crops that may have been missed by proposals
                for r in gts:
                    wb = scale_box_to_work(r.box, sres.scale, sres.tensor_u8.shape[:2])
                    patch_s = sres.sharp_map[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])]
                    if patch_s.size == 0 or float(patch_s.max()) < max(12.0, sres.threshold * 0.85):
                        continue
                    me = float(sres.fg_norm[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])].mean())
                    ff = float((sres.fg_norm[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])] >= 0.25).mean())
                    samples.append(
                        {
                            "video": vkey,
                            "is_pos": 1,
                            "label": r.label,
                            "box": r.box,
                            "gt_box": r.box,
                            "wb": wb,
                            "tensor_u8": sres.tensor_u8,
                            "mfeat": (me, ff, me * 0.5),
                            "cues": compute_box_physical_cues(sres, wb),
                            "orig_hw": (H, W),
                        }
                    )
    # Shuffle deterministically and keep bounded size (~1200 unseen test crops across all 3 videos)
    if len(samples) > 1400:
        idx = rng.choice(len(samples), size=1400, replace=False)
        samples = [samples[i] for i in sorted(idx.tolist())]
    return samples


def _eval_model_crop_level(model: Syn2PreSDDModel, test_samples: list[dict]) -> dict:
    """Evaluate pure education quality (tracker-free) on unseen test crops."""
    y_bin, p_objs, p_gates, neg_energies = [], [], [], []
    cls_true, cls_pred = [], []
    iou_before, iou_after = [], []
    t0 = time.perf_counter()

    for s in test_samples:
        pred, raw_feat = model.score_box(
            s["tensor_u8"],
            s["box"],
            motion_features=s["mfeat"],
            refine_box=True,
            crop_source_rgb=s["tensor_u8"],
            crop_box_override=s["wb"],
            orig_hw=s["orig_hw"],
            return_raw_feat=True,
        )
        y_bin.append(s["is_pos"])
        p_objs.append(pred.p_object)
        if model.has_objectness_gate():
            pg, pen, _ = model.score_objectness_gate(raw_feat, s["cues"])
            p_gates.append(pg)
            neg_energies.append(-pen)
        else:
            p_gates.append(pred.p_object)
            neg_energies.append(-pred.energy)

        if s["is_pos"] == 1:
            cls_true.append(CLASS_TO_IDX[s["label"]])
            cls_pred.append(CLASS_TO_IDX[pred.label])
            if s["gt_box"] is not None and s["box"] != s["gt_box"]:
                iou_before.append(bbox_iou(s["box"], s["gt_box"]))
                iou_after.append(bbox_iou(pred.refined_box, s["gt_box"]))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(test_samples), 1)
    yb = np.asarray(y_bin, dtype=int)
    po = np.asarray(p_objs, dtype=np.float64)
    pg = np.asarray(p_gates, dtype=np.float64)
    ne = np.asarray(neg_energies, dtype=np.float64)

    # Object-vs-BG F1 at 0.50 (visual_detector) & 0.45 (binary gate)
    def _f1_at(scores: np.ndarray, thr: float) -> tuple[float, float, float]:
        pr = (scores >= thr).astype(int)
        tp = int(np.sum((pr == 1) & (yb == 1)))
        fp = int(np.sum((pr == 1) & (yb == 0)))
        fn = int(np.sum((pr == 0) & (yb == 1)))
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        return (2 * p * r / max(p + r, 1e-12), p, r)

    vis_f1, vis_p, vis_r = _f1_at(po, 0.50)
    gate_f1, gate_p, gate_r = _f1_at(pg, 0.45)

    # 6-Class Accuracy + Macro-F1 across present classes
    ct = np.asarray(cls_true, dtype=int)
    cp = np.asarray(cls_pred, dtype=int)
    cls_acc = float(np.mean(ct == cp)) if len(ct) else 0.0
    per_c_f1 = []
    for c in sorted(set(ct.tolist())):
        tp = int(np.sum((cp == c) & (ct == c)))
        fp = int(np.sum((cp == c) & (ct != c)))
        fn = int(np.sum((cp != c) & (ct == c)))
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        per_c_f1.append(2 * p * r / max(p + r, 1e-12))
    macro_f1 = float(np.mean(per_c_f1)) if per_c_f1 else 0.0

    return {
        "n_samples": len(test_samples),
        "n_pos": int(yb.sum()),
        "n_neg": int(len(yb) - yb.sum()),
        "vis_auroc": round(_auroc_binary(yb, po), 4),
        "gate_auroc": round(_auroc_binary(yb, pg), 4),
        "ood_energy_auroc": round(_auroc_binary(yb, ne), 4),
        "vis_f1": round(vis_f1, 4),
        "vis_prec": round(vis_p, 4),
        "vis_rec": round(vis_r, 4),
        "gate_f1": round(gate_f1, 4),
        "gate_prec": round(gate_p, 4),
        "gate_rec": round(gate_r, 4),
        "cls_acc": round(cls_acc, 4),
        "cls_macro_f1": round(macro_f1, 4),
        "iou_before_refine": round(float(np.mean(iou_before)) if iou_before else 0.0, 4),
        "iou_after_refine": round(float(np.mean(iou_after)) if iou_after else 0.0, 4),
        "ms_per_crop": round(elapsed_ms, 2),
    }


def _plot_scaling_results(model_order: list[str], results: dict, out_png: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    labels = [
        m.replace("M0_baseline_", "Base\n").replace("M1_1fps_", "1fps\n")
        .replace("M2_1fps_", "1fps\n").replace("M3_1fps_", "1fps\n")
        .replace("M4_1fps_", "1fps\n").replace("M5_1fps_", "1fps\n")
        .replace("_", "\n")
        for m in model_order
    ]
    x = np.arange(len(model_order))
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), dpi=150)

    # Panel A: Crop-Level Education Quality (Tracker-Free)
    ax = axes[0]
    ax.plot(x, [results[m]["crop_eval"]["vis_auroc"] * 100 for m in model_order], "o-", lw=2.2, label="Visual AUROC (%)", color="#2980b9")
    ax.plot(x, [results[m]["crop_eval"]["gate_auroc"] * 100 for m in model_order], "s-", lw=2.2, label="Gate AUROC (%)", color="#27ae60")
    ax.plot(x, [results[m]["crop_eval"]["cls_acc"] * 100 for m in model_order], "^-", lw=2.2, label="6-Class Acc (%)", color="#e67e22")
    ax.plot(x, [results[m]["crop_eval"]["cls_macro_f1"] * 100 for m in model_order], "d--", lw=2.0, label="6-Class Macro-F1 (%)", color="#8e44ad")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Score (%)"); ax.set_ylim(0, 102)
    ax.set_title("A. Education Quality on Unseen Crops (Tracker-Free)")
    ax.legend(fontsize=7.5, loc="lower right"); ax.grid(alpha=0.3)

    # Panel B: Full End-to-End Video F1 across 3 Unseen Test Videos
    ax2 = axes[1]
    w = 0.25
    v_little = [results[m]["video_eval"]["little/video0"]["evaluation"]["overall"]["f1"] * 100 for m in model_order]
    v_nexus = [results[m]["video_eval"]["nexus/video5"]["evaluation"]["overall"]["f1"] * 100 for m in model_order]
    v_quad = [results[m]["video_eval"]["quad/video2_chunk128"]["evaluation"]["overall"]["f1"] * 100 for m in model_order]
    ax2.bar(x - w, v_little, w, label="little/video0 (strict)", color="#3498db")
    ax2.bar(x, v_nexus, w, label="nexus/video5 (strict)", color="#2ecc71")
    ax2.bar(x + w, v_quad, w, label="quad/video2 (chunk 128)", color="#e74c3c")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylabel("End-to-End Video F1 (%)")
    ax2.set_title("B. Full Video Annotation F1 on 3 Unseen SDD Scenes")
    ax2.legend(fontsize=7.5); ax2.grid(axis="y", alpha=0.3)

    # Panel C: Latency vs Witness Count Trade-off
    ax3 = axes[2]
    wit = [results[m]["visual_witnesses"] for m in model_order]
    ms_c = [results[m]["crop_eval"]["ms_per_crop"] for m in model_order]
    mean_f1 = [(v_little[i] + v_nexus[i] + v_quad[i]) / 3.0 for i in range(len(model_order))]
    ax3_r = ax3.twinx()
    b1 = ax3.bar(x - 0.18, mean_f1, 0.36, color="#16a085", label="Mean Video F1 (%)")
    l1 = ax3_r.plot(x + 0.18, ms_c, "o-", color="#c0392b", lw=2.2, label="ms / crop (inferenza)")
    ax3.set_xticks(x); ax3.set_xticklabels(labels, fontsize=7.5)
    ax3.set_ylabel("Mean 3-Video F1 (%)", color="#16a085")
    ax3_r.set_ylabel("Inference Cost (ms/crop)", color="#c0392b")
    ax3.set_title("C. Mean Video F1 vs Inference Cost Scaling")
    ax3.grid(axis="y", alpha=0.3)
    h1, lb1 = ax3.get_legend_handles_labels()
    h2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, lb1 + lb2, fontsize=7.5, loc="upper left")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Parallel 1-FPS 75% SDD Education & Data-Scaling Experiment.")
    p.add_argument("--sdd-root", type=str, default=str(PROJ_DIR.parents[1] / "SDD"))
    p.add_argument("--baseline-model", type=str, default=str(PROJ_DIR / "checkpoints" / "sdd_real_sharp_strict.json"))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--sample-fps", type=float, default=1.0)
    p.add_argument("--eval-max-frames", type=int, default=35)
    p.add_argument("--eval-stride", type=int, default=5)
    p.add_argument("--output-dir", type=str, default=str(PROJ_DIR / "results" / "data_scaling_1fps"))
    p.add_argument("--reuse-cache", action="store_true", help="Reuse cached 1-FPS NPZ features if present.")
    args = p.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = out_root / "extracted_1fps_75pct.npz"

    all_entries = discover_sdd_videos(args.sdd_root)
    entries_map = {e.key: e for e in all_entries}

    # Exact 75% split: 45 training videos (holding out 15 unseen TrajNet test videos!)
    train_entries = [e for e in all_entries if e.key not in HELD_OUT_TEST_15]
    # Put the 5 baseline videos first so subset [:5] matches M0's exact 5 videos!
    base_first = [e for e in train_entries if e.key in BASELINE_5_KEYS]
    rest = [e for e in train_entries if e.key not in BASELINE_5_KEYS]
    train_entries = base_first + rest
    print(
        f"[Scaling 1FPS] Total SDD={len(all_entries)} | Train 75%={len(train_entries)} videos | "
        f"Held-out Test={len(all_entries) - len(train_entries)} videos",
        flush=True,
    )

    # Step 1: Parallel 1-FPS feature extraction across all 45 training videos
    if args.reuse_cache and cache_npz.is_file() and cache_npz.with_suffix(".meta.json").is_file():
        print(f"[Scaling 1FPS] Loading cached 1-FPS features from {cache_npz}...", flush=True)
        bundle = load_extracted_1fps_cache(cache_npz)
    else:
        cfg = ParallelEducateConfig(
            input_domain="sharp_diff",
            sample_fps=args.sample_fps,
            work_max_dim=720,
            jitter_per_positive=0,
            negatives_per_frame=6,
            max_positives_per_frame=24,
            n_workers=args.workers,
            seed=42,
        )
        print(f"[Scaling 1FPS] Extracting 1-FPS live Syn²Pre features across {len(train_entries)} videos ({args.workers} workers)...", flush=True)
        bundle = extract_features_parallel_1fps(train_entries, cfg=cfg, cache_npz_path=cache_npz)

    print(
        f"[Scaling 1FPS] Extracted {len(bundle['y_cls']):,} samples from {bundle['total_frames_sampled']:,} 1-FPS frames "
        f"in {bundle['total_extract_sec']:.1f}s ({bundle['extraction_ticks']:,} live Syn²Pre ticks)!",
        flush=True,
    )

    # Step 2: Educate scaling ladder on the exact 1-FPS feature pool
    models: dict[str, tuple[Syn2PreSDDModel, dict]] = {}
    base_m = Syn2PreSDDModel.load(args.baseline_model)
    models["M0_baseline_5vid_24fr"] = (
        base_m,
        {
            "n_videos": 5,
            "raw_samples_pool": 4417,
            "visual_witnesses": int(len(base_m.os.instructions["visual_detector"].symbols)),
            "gate_witnesses": int(len(base_m.os.instructions["objectness_gate"].symbols)) if base_m.has_objectness_gate() else 0,
            "consolidate_elapsed_sec": 0.0,
        },
    )

    # Diverse 20-video subset across all scenes (includes the 5 baseline videos + 15 evenly spaced others)
    n_tr = len(bundle["video_keys"])
    idx_5 = list(range(min(5, n_tr)))
    extra_15 = np.linspace(5, max(5, n_tr - 1), min(15, max(0, n_tr - 5)), dtype=int).tolist()
    idx_20 = sorted(set(idx_5 + extra_15))
    idx_45 = list(range(n_tr))

    ladder_specs = [
        ("M1_1fps_5vid_W800", idx_5, 800, 700, 12000),
        ("M2_1fps_20vid_W800", idx_20, 800, 700, 14000),
        ("M3_1fps_45vid_W800", idx_45, 800, 700, 16000),
        ("M4_1fps_45vid_W2000", idx_45, 2000, 1200, 18000),
        ("M5_1fps_45vid_W3600", idx_45, 3600, 1600, 20000),
    ]

    for mname, vidxs, w_vis, w_gate, max_cons in ladder_specs:
        ckpt_p = ckpt_dir / f"{mname}.json"
        print(f"[Scaling 1FPS] Educating {mname} ({len(vidxs)} vids, W_vis={w_vis}, W_gate={w_gate})...", flush=True)
        mdl, summ = educate_model_from_extracted(
            bundle,
            video_indices=vidxs,
            max_visual_witnesses=w_vis,
            max_gate_witnesses=w_gate,
            max_kinematic_witnesses=1200,
            max_consolidate_per_class=max_cons,
            seed=42,
        )
        mdl.save(ckpt_p)
        summ["checkpoint"] = str(ckpt_p)
        summ["visual_witnesses"] = int(summ["visual_instruction"]["witnesses"])
        summ["gate_witnesses"] = int(summ["objectness_gate"].get("pos_witnesses", 0) + summ["objectness_gate"].get("neg_witnesses", 0))
        models[mname] = (mdl, summ)
        print(
            f"  -> Done in {summ['consolidate_elapsed_sec']:.1f}s | pool={summ['raw_samples_pool']:,} "
            f"| W_vis={summ['visual_witnesses']} | W_gate={summ['gate_witnesses']}",
            flush=True,
        )

    # Step 3: Build apples-to-apples unseen test crop set across 3 unseen TrajNet videos
    test_videos = ("little/video0", "nexus/video5", "quad/video2")
    print(f"[Scaling 1FPS] Building unseen crop evaluation set on {test_videos}...", flush=True)
    test_crops = _build_unseen_crop_eval_set(entries_map, test_videos, frames_per_video=16)
    print(f"[Scaling 1FPS] Unseen crop eval set ready: {len(test_crops)} crops", flush=True)

    # Step 4: Evaluate ALL 6 models (crop-level + end-to-end video on 3 unseen scenes!)
    all_results: dict[str, dict] = {}
    model_order = list(models.keys())

    for mname in model_order:
        mdl, summ = models[mname]
        print(f"\n[Scaling 1FPS] === Evaluating {mname} ===", flush=True)
        crop_ev = _eval_model_crop_level(mdl, test_crops)
        print(
            f"  [Crop Unseen] Vis-AUROC={crop_ev['vis_auroc']*100:.1f}% Gate-AUROC={crop_ev['gate_auroc']*100:.1f}% "
            f"OOD-AUROC={crop_ev['ood_energy_auroc']*100:.1f}% | ClsAcc={crop_ev['cls_acc']*100:.1f}% "
            f"MacroF1={crop_ev['cls_macro_f1']*100:.1f}% | Refine IoU: {crop_ev['iou_before_refine']:.3f}->{crop_ev['iou_after_refine']:.3f} "
            f"({crop_ev['ms_per_crop']:.2f} ms/crop)",
            flush=True,
        )

        video_ev: dict[str, dict] = {}
        # 1) little/video0 (strict_preset)
        for vkey, sf in (("little/video0", 0), ("nexus/video5", 500)):
            ve = entries_map[vkey]
            vcfg = AnnotationConfig.strict_preset(
                start_frame=sf,
                frame_stride=args.eval_stride,
                max_frames=args.eval_max_frames,
                render_video=False,
            )
            rdir = out_root / f"eval_{mname}_{vkey.replace('/', '_')}"
            rinfo = annotate_video(mdl, ve.video_path, rdir, config=vcfg, gt_annotations_path=ve.annotations_path)
            fr = tuple(rinfo["frame_range"]) if rinfo["frame_range"] else None
            ev = evaluate_files(ve.annotations_path, rinfo["annotations_path"], iou_thresh=0.30, frame_range=fr)
            video_ev[vkey] = {"run": rinfo, "evaluation": ev}
            ov = ev["overall"]
            print(
                f"  [Video {vkey:14s}] F1={ov['f1']*100:5.1f}% Prec={ov['precision']*100:5.1f}% "
                f"Rec={ov['recall']*100:5.1f}% IoU={ov['mean_iou']:.3f} Cls={ov['class_accuracy_on_matched']*100:5.1f}% "
                f"MOTA={ov['mota']*100:+6.1f}% ({rinfo['ms_per_processed_frame']:.0f} ms/fr)",
                flush=True,
            )

        # 2) quad/video2 using parallel chunk_128_stitched (tiny 30x27 objects!)
        ve_q = entries_map["quad/video2"]
        qcfg = ChunkScanConfig(
            chunk_sizes=(128,),
            overlap_frac=0.25,
            scan_mode="chunk_sharp",
            n_workers=min(8, args.workers),
            parallel_backend="process",
            frame_stride=args.eval_stride,
            start_frame=0,
            max_frames=min(25, args.eval_max_frames),
            min_sharp_thresh=15.0,
            obj_thresh=0.46,
            stitched_obj_thresh=0.42,
            min_hits=3,
            max_occlusion_steps=3,
            abruptness_alpha=0.20,
            render_video=False,
        )
        rinfo_q = annotate_video_chunked(
            mdl, ve_q.video_path, out_root / f"eval_{mname}_quad_chunk128",
            config=qcfg, gt_annotations_path=ve_q.annotations_path,
        )
        fr_q = tuple(rinfo_q["frame_range"]) if rinfo_q["frame_range"] else None
        ev_q = evaluate_files(ve_q.annotations_path, rinfo_q["annotations_path"], iou_thresh=0.30, frame_range=fr_q)
        video_ev["quad/video2_chunk128"] = {"run": rinfo_q, "evaluation": ev_q}
        ovq = ev_q["overall"]
        print(
            f"  [Video quad/chunk128 ] F1={ovq['f1']*100:5.1f}% Prec={ovq['precision']*100:5.1f}% "
            f"Rec={ovq['recall']*100:5.1f}% IoU={ovq['mean_iou']:.3f} Cls={ovq['class_accuracy_on_matched']*100:5.1f}% "
            f"MOTA={ovq['mota']*100:+6.1f}% ({rinfo_q['ms_per_processed_frame']:.0f} ms/fr)",
            flush=True,
        )

        all_results[mname] = {
            "n_videos": summ["n_videos"],
            "raw_samples_pool": summ["raw_samples_pool"],
            "visual_witnesses": summ["visual_witnesses"],
            "gate_witnesses": summ["gate_witnesses"],
            "consolidate_elapsed_sec": summ["consolidate_elapsed_sec"],
            "crop_eval": crop_ev,
            "video_eval": video_ev,
        }

    # Generate comparison chart + Markdown summary
    fig_p = out_root / "data_scaling_1fps_comparison.png"
    _plot_scaling_results(model_order, all_results, fig_p)

    lines = [
        "# Syn²Pre Data-Scaling Experiment (75% SDD = 45 Videos @ 1 FPS, Parallel Extraction)\n",
        f"- **Parallel 1-FPS Extraction:** `{len(train_entries)}` videos, `{bundle['total_frames_sampled']:,}` frames, "
        f"`{len(bundle['y_cls']):,}` live Syn²Pre samples in **`{bundle['total_extract_sec']:.1f}s`** (`{bundle['n_workers']}` workers, "
        f"`{bundle['extraction_ticks']:,}` Syn²Pre Core ticks).",
        f"- **Held-out Test Videos (100% Unseen):** `little/video0`, `nexus/video5`, `quad/video2`.\n",
        "## 1. Direct Education Quality on Unseen Test Crops (Tracker-Free)\n",
        "| Model | Train Vids | Raw Samples | W_vis | W_gate | Vis AUROC | Gate AUROC | OOD AUROC | Vis F1 | Gate F1 | 6-Cls Acc | Macro-F1 | Refine IoU | ms/crop |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in model_order:
        d = all_results[m]
        c = d["crop_eval"]
        lines.append(
            f"| `{m}` | {d['n_videos']} | {d['raw_samples_pool']:,} | {d['visual_witnesses']} | {d['gate_witnesses']} | "
            f"**{c['vis_auroc']*100:.1f}%** | **{c['gate_auroc']*100:.1f}%** | {c['ood_energy_auroc']*100:.1f}% | "
            f"{c['vis_f1']*100:.1f}% | {c['gate_f1']*100:.1f}% | **{c['cls_acc']*100:.1f}%** | **{c['cls_macro_f1']*100:.1f}%** | "
            f"{c['iou_before_refine']:.3f}→{c['iou_after_refine']:.3f} | {c['ms_per_crop']:.2f} |"
        )

    lines.extend(
        [
            "\n## 2. Full End-to-End Video Annotation Quality on 3 Unseen Test Scenes\n",
            "| Model | `little/video0` F1 (P/R/Cls) | `nexus/video5` F1 (P/R/Cls) | `quad/video2` Chunk-128 F1 (P/R/Cls) | Mean 3-Video F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for m in model_order:
        ve = all_results[m]["video_eval"]
        l_ov = ve["little/video0"]["evaluation"]["overall"]
        n_ov = ve["nexus/video5"]["evaluation"]["overall"]
        q_ov = ve["quad/video2_chunk128"]["evaluation"]["overall"]
        mf1 = (l_ov["f1"] + n_ov["f1"] + q_ov["f1"]) / 3.0
        lines.append(
            f"| `{m}` | **{l_ov['f1']*100:.1f}%** ({l_ov['precision']*100:.0f}/{l_ov['recall']*100:.0f}/{l_ov['class_accuracy_on_matched']*100:.0f}) | "
            f"**{n_ov['f1']*100:.1f}%** ({n_ov['precision']*100:.0f}/{n_ov['recall']*100:.0f}/{n_ov['class_accuracy_on_matched']*100:.0f}) | "
            f"**{q_ov['f1']*100:.1f}%** ({q_ov['precision']*100:.0f}/{q_ov['recall']*100:.0f}/{q_ov['class_accuracy_on_matched']*100:.0f}) | "
            f"**{mf1*100:.1f}%** |"
        )

    payload = {
        "extraction_stats": {
            k: bundle[k]
            for k in ("video_keys", "total_frames_sampled", "extraction_ticks", "n_workers", "pass1_sec", "pass2_sec", "total_extract_sec")
        },
        "n_raw_samples_75pct": int(len(bundle["y_cls"])),
        "models": all_results,
        "figure_path": str(fig_p),
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }
    (out_root / "experiment_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_p = out_root / "experiment_summary.md"
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"[Scaling 1FPS] Saved -> {md_p} & {fig_p}", flush=True)
    assert verify_no_neural_libraries() == []


if __name__ == "__main__":
    main()
