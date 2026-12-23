"""End-to-End Pure-Syn²Pre Education and Video-to-Annotated-Video Pipeline.

Provides:
1. ``educate_from_sdd(...)``:
   Educates a unified pure-Syn²Pre model (Visual Filter Bank + Visual Detector/Refiner +
   Kinematic Tracker) from one or more SDD videos with ground-truth ``annotations.txt``.
   Automatically includes BOTH moving AND stationary objects + hard-negative background crops.
2. ``annotate_video(...)``:
   Runs the full Video -> ``annotations.txt`` -> Annotated Video pipeline in any of the
   three experimental modes: ``motion``, ``single_frame``, or ``hybrid``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .abruptness import compute_abruptness_scores, filter_annotations_by_alpha
from .conv_bbox_refiner import ConvBBoxRefiner
from .proposals import (
    HybridProposalEngine,
    MotionProposalEngine,
    SingleFrameProposalEngine,
    extract_motion_features_from_map,
)
from .sdd_format import (
    ALL_DETECTOR_CLASSES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DETECTOR_CLASS_TO_IDX,
    AnnotationRow,
    SDDVideoEntry,
    bbox_iou,
    build_track_motion_map,
    group_by_frame,
    read_annotations,
    write_annotations,
)
from .sharp_change import (
    SharpChangeProposalEngine,
    SharpChangeResult,
    compute_box_physical_cues,
    default_sharp_lag,
    scale_box_to_work,
)
from .syn2pre_bridge import audit_snapshot, verify_no_neural_libraries
from .syn2pre_models import Syn2PreSDDModel, compute_box_regression_target
from .tracker import Detection, Syn2PreTracker
from .video_io import VideoReader, VideoWriter, render_annotated_frame
from .visual_features import extract_crop_and_surround


@dataclass
class AnnotationConfig:
    """Configuration for Video -> annotations.txt -> Annotated Video inference."""

    mode: str = "hybrid"                      # "motion" | "single_frame" | "hybrid" | "sharp_diff"
    frame_stride: int = 1                     # process every k-th frame (intermediate interpolated)
    start_frame: int = 0
    max_frames: int | None = None             # limit processed frames (None = full video)
    bg_sample_frames: int = 25                # frames sampled for median background
    motion_diff_threshold: float = 18.0
    motion_work_max_dim: int = 800
    sharp_lag: int | None = None              # None -> auto (~0.40s: 12f @ 30fps, 6f @ 15fps)
    sharp_min_threshold: float = 13.0
    sharp_p99_mult: float = 1.65
    sharp_max_proposals: int = 35
    sharp_suppress_shadows: bool = True
    trim_shadow_tails: bool = False           # directional cast-shadow tail peeling along local/solar shadow vector
    use_flicker_mask: bool = False            # auto scene flicker mask (silences swaying palm trees/roofs)
    min_flow_coherence: float = 0.0           # reject incoherent foliage/noise blobs via optical flow
    min_chroma_contrast: float = 0.0          # reject low-chroma cast shadows
    max_flicker_duty: float = 1.0             # reject blobs inside persistent flicker zones
    use_binary_gate: bool = False             # run dedicated binary Syn²Pre objectness_gate + OOD energy
    gate_thresh: float = 0.55
    ood_energy_mult: float = 1.45
    conv_bbox_refiner_path: str | Path | None = None
    conv_refine_mode: str = "shadow_gated_consensus"
    static_work_max_dim: int = 440
    static_max_proposals: int = 100
    static_min_saliency: float = 0.25
    static_scan_interval: int = 8
    static_dense_grid: bool = False
    stabilize_camera: bool = True
    motion_obj_thresh: float = 0.50
    static_obj_thresh: float = 0.64
    static_keep_thresh: float = 0.48
    nms_iou: float = 0.40
    max_occlusion_steps: int = 12
    min_hits: int = 2
    match_max_dist_px: float = 65.0
    strict_confirm: bool = False
    max_occ_frac: float = 1.0
    dedup_shadow_clones: bool = False
    filter_motion_flicker: bool = True
    abruptness_alpha: float = 0.0             # optional post-filter removing tracks with B > 1 - alpha
    interpolate_skipped: bool = True
    render_video: bool = True
    draw_gt_overlay: bool = False

    @classmethod
    def strict_preset(cls, **overrides) -> "AnnotationConfig":
        """High-precision anti-FP preset (winning P1_gate_nophy_045 + directional shadow-tail trimming).

        Leaves chroma/flow decisions jointly to Syn²Pre's native binary ``objectness_gate``
        and OOD ``res["energy"]`` manifold (preserving low-chroma gray/shaded pedestrians
        while achieving up to 100% precision) and geometrically trims attached sunlit shadow tails.
        """
        base = dict(
            mode="sharp_diff",
            sharp_suppress_shadows=False,
            trim_shadow_tails=True,
            use_flicker_mask=True,
            min_flow_coherence=0.0,
            min_chroma_contrast=0.0,
            max_flicker_duty=0.45,
            use_binary_gate=True,
            gate_thresh=0.45,
            ood_energy_mult=1.80,
            max_occlusion_steps=2,
            min_hits=4,
            match_max_dist_px=48.0,
            strict_confirm=True,
            max_occ_frac=0.25,
            dedup_shadow_clones=True,
            filter_motion_flicker=True,
            abruptness_alpha=0.25,
        )
        base.update(overrides)
        return cls(**base)


def _jitter_box(
    box: Sequence[float],
    img_w: int,
    img_h: int,
    rng: np.random.Generator,
    *,
    shift_frac: float = 0.14,
    scale_frac: float = 0.14,
) -> tuple[float, float, float, float]:
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    w = max(4.0, float(box[2] - box[0]))
    h = max(4.0, float(box[3] - box[1]))
    ncx = cx + float(rng.uniform(-shift_frac, shift_frac)) * w
    ncy = cy + float(rng.uniform(-shift_frac, shift_frac)) * h
    nw = max(4.0, w * float(np.exp(rng.uniform(-scale_frac, scale_frac))))
    nh = max(4.0, h * float(np.exp(rng.uniform(-scale_frac, scale_frac))))
    x1 = float(np.clip(ncx - 0.5 * nw, 0.0, max(0.0, img_w - 2.0)))
    y1 = float(np.clip(ncy - 0.5 * nh, 0.0, max(0.0, img_h - 2.0)))
    x2 = float(np.clip(ncx + 0.5 * nw, x1 + 2.0, float(img_w)))
    y2 = float(np.clip(ncy + 0.5 * nh, y1 + 2.0, float(img_h)))
    return (x1, y1, x2, y2)


def _sample_video_frames_for_bg(
    reader: VideoReader,
    *,
    n_samples: int = 25,
    start_frame: int = 0,
    max_span: int | None = None,
) -> list[np.ndarray]:
    total = reader.meta.frame_count
    if total > 0:
        end = total if max_span is None else min(total, start_frame + max_span)
        n = min(max(1, n_samples), max(1, end - start_frame))
        indices = np.linspace(start_frame, max(start_frame, end - 1), n, dtype=int)
        frames = []
        for idx in sorted(set(indices.tolist())):
            fr = reader.read_frame(idx)
            if fr is not None:
                frames.append(fr)
        if frames:
            return frames
    # Fallback sequential sampling if frame_count unavailable
    frames = []
    for _, fr in reader.iter_frames(start_frame=start_frame, max_frames=n_samples, step=max(1, (max_span or 300) // max(n_samples, 1))):
        frames.append(fr)
    return frames


def _neighbor_indices(fidx: int, lag: int, total_frames: int) -> tuple[int, int]:
    """Return boundary-safe ``(f_prev, f_next)`` distinct from ``fidx`` for 3-frame sharp change."""
    last = max(0, total_frames - 1) if total_frames > 0 else fidx + 2 * lag
    if fidx >= lag and fidx + lag <= last:
        return fidx - lag, fidx + lag
    if fidx < lag:
        return min(last, fidx + lag), min(last, fidx + 2 * lag)
    return max(0, fidx - 2 * lag), max(0, fidx - lag)


def educate_from_sdd(
    entries: Sequence[SDDVideoEntry],
    *,
    kernel_mode: str = "compat",
    input_domain: str = "rgb",
    visual_t0: float = 1.2,
    kinematic_t0: float = 1.0,
    n_learned_filters: int = 8,
    max_visual_witnesses: int = 1200,
    max_kinematic_witnesses: int = 1200,
    frames_per_video: int = 24,
    jitter_per_positive: int = 1,
    negatives_per_frame: int = 20,
    hard_negative_frac: float = 0.70,
    enable_box_refinement: bool = True,
    seed: int = 42,
) -> tuple[Syn2PreSDDModel, dict]:
    """Educate a pure-Syn²Pre SDD visual + kinematic model from labeled SDD videos.

    Supports two visual input domains:
    - ``input_domain='rgb'``: encodes crops from raw RGB frames (supports static + moving).
    - ``input_domain='sharp_diff'``: encodes crops directly from the 3-channel subpixel-aligned
      Sharp Inter-Frame Change Tensor ``[S_rgb, S_edge, S_coh]`` (scene-invariant silhouettes!).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    model = Syn2PreSDDModel(
        kernel_mode=kernel_mode,
        input_domain=input_domain,
        visual_t0=visual_t0,
        kinematic_t0=kinematic_t0,
        n_learned_filters=n_learned_filters,
        enable_box_refinement=enable_box_refinement,
    )

    valid_entries = [e for e in entries if e.annotations_path is not None and e.annotations_path.exists()]
    if not valid_entries:
        raise ValueError("No SDD video entries with valid annotations.txt provided for education")

    # Pass 1: collect sample crops for educating the unsupervised Syn²Pre learned patch bank
    bank_crops: list[np.ndarray] = []
    all_gt_rows: list[AnnotationRow] = []
    cached_video_samples: list[tuple[SDDVideoEntry, list]] = []

    ref_diags: list[float] = []
    fps_list: list[float] = []

    for entry in valid_entries:
        assert entry.annotations_path is not None
        rows = read_annotations(entry.annotations_path, keep_lost=False)
        all_gt_rows.extend(rows)
        by_frame = group_by_frame(rows, include_lost=False)
        if not by_frame:
            continue

        with VideoReader(entry.video_path) as reader:
            W, H = reader.meta.width, reader.meta.height
            ref_diags.append(float(np.hypot(W, H)))
            fps_list.append(reader.meta.fps)
            lag = default_sharp_lag(reader.meta.fps)

            mot_engine = None
            sharp_engine = None
            if input_domain == "sharp_diff":
                sharp_engine = SharpChangeProposalEngine(
                    work_max_dim=800,
                    max_proposals=50,
                    suppress_shadows=True,
                    trim_shadow_tails=True,
                    compute_flow=True,
                )
            else:
                bg_samples = _sample_video_frames_for_bg(reader, n_samples=20)
                mot_engine = MotionProposalEngine(work_max_dim=800, stabilize=False, max_proposals=60)
                mot_engine.fit_background(bg_samples)

            avail_frames = sorted(by_frame.keys())
            if reader.meta.frame_count > 0:
                avail_frames = [f for f in avail_frames if 0 <= f < reader.meta.frame_count]
            if not avail_frames:
                continue
            pick_n = min(len(avail_frames), frames_per_video)
            pick_idx = np.linspace(0, len(avail_frames) - 1, pick_n, dtype=int)
            picked_frames = [avail_frames[i] for i in sorted(set(pick_idx.tolist()))]

            # Build per-video persistent flicker mask on sampled triplets when educating sharp_diff
            if input_domain == "sharp_diff" and sharp_engine is not None and len(picked_frames) >= 4:
                triplets = []
                for fidx in picked_frames:
                    fr = reader.read_frame(fidx)
                    fp_idx, fn_idx = _neighbor_indices(fidx, lag, reader.meta.frame_count)
                    fm = reader.read_frame(fp_idx)
                    fp = reader.read_frame(fn_idx)
                    if fr is not None and fm is not None and fp is not None:
                        triplets.append((fm, fr, fp))
                if len(triplets) >= 4:
                    sharp_engine.fit_flicker_mask(triplets)

            vid_bundle = []
            for fidx in picked_frames:
                fr = reader.read_frame(fidx)
                if fr is None:
                    continue
                gt_list = [r for r in by_frame[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]

                if input_domain == "sharp_diff":
                    assert sharp_engine is not None
                    fp_idx, fn_idx = _neighbor_indices(fidx, lag, reader.meta.frame_count)
                    fm = reader.read_frame(fp_idx)
                    fp = reader.read_frame(fn_idx)
                    if fm is None or fp is None:
                        continue
                    sharp_props, sharp_res = sharp_engine.propose(fm, fr, fp)
                    vid_bundle.append((fidx, fr, gt_list, sharp_res.fg_norm, sharp_res.scale, sharp_props, sharp_res))
                    # Collect sharp-change silhouette crops for patch bank (only moving GT with real sharp signal)
                    added_c = 0
                    for r in gt_list:
                        if added_c >= 6:
                            break
                        wb = scale_box_to_work(r.box, sharp_res.scale, sharp_res.tensor_u8.shape[:2])
                        patch_s = sharp_res.sharp_map[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])]
                        if patch_s.size > 0 and float(patch_s.max()) >= max(10.0, sharp_res.threshold * 0.65):
                            crop01, _, _ = extract_crop_and_surround(sharp_res.tensor_u8, wb, crop_size=8)
                            bank_crops.append(crop01)
                            added_c += 1
                else:
                    assert mot_engine is not None
                    mot_props_f, fg_norm = mot_engine.propose(fr)
                    fg_scale = mot_engine.scale
                    vid_bundle.append((fidx, fr, gt_list, fg_norm, fg_scale, mot_props_f, None))
                    for r in gt_list[:6]:
                        crop01, _, _ = extract_crop_and_surround(fr, r.box, crop_size=8)
                        bank_crops.append(crop01)
            cached_video_samples.append((entry, vid_bundle))

    if not cached_video_samples:
        raise RuntimeError("Failed to read any annotated frames from the provided SDD videos")

    model.ref_diag = float(np.median(ref_diags))
    model.visual_bank.educate_patch_bank(bank_crops, seed=seed)

    # Pass 2: encode positive (exact + jittered) and hard/random background witnesses through live Syn²Pre
    static_proposer = SingleFrameProposalEngine(work_max_dim=400, max_proposals=60, min_saliency=0.06)
    feats_list: list[np.ndarray] = []
    phy_list: list[tuple[float, float, float, float]] = []
    cls_list: list[int] = []
    reg_list: list[np.ndarray] = []
    n_pos_exact = 0
    n_pos_jitter = 0
    n_neg_motion_hard = 0
    n_neg_static_hard = 0
    n_neg_rand = 0

    def _encode_sample_and_cues(
        fr_orig: np.ndarray,
        box_orig: Sequence[float],
        mfeat,
        sharp_res: SharpChangeResult | None,
    ) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        if input_domain == "sharp_diff" and sharp_res is not None:
            wb = scale_box_to_work(box_orig, sharp_res.scale, sharp_res.tensor_u8.shape[:2])
            wh_orig = (max(1.0, float(box_orig[2] - box_orig[0])), max(1.0, float(box_orig[3] - box_orig[1])))
            f_vec = model.visual_bank.encode_crop(
                sharp_res.tensor_u8,
                wb,
                motion_features=mfeat,
                frame_ref_diag=model.ref_diag,
                box_wh_override=wh_orig,
            )
            cues = compute_box_physical_cues(sharp_res, wb)
            return f_vec, cues
        f_vec = model.visual_bank.encode_crop(
            fr_orig,
            box_orig,
            motion_features=mfeat,
            frame_ref_diag=model.ref_diag,
        )
        return f_vec, (0.65, 0.5, 0.5, 1.0)

    for entry, vid_bundle in cached_video_samples:
        for fidx, fr, gt_list, fg_norm, fg_scale, mot_props_f, sharp_res in vid_bundle:
            H, W = fr.shape[:2]
            gt_boxes = [r.box for r in gt_list]

            # Positives:
            # In sharp_diff domain, match actual SharpChangeProposalEngine blobs to GT boxes so
            # positive & negative witnesses share the EXACT same tight-blob feature distribution
            # AND the Syn²Pre box refiner learns to expand tight sharp blobs to full SDD GT boxes!
            matched_gt_indices: set[int] = set()
            if input_domain == "sharp_diff" and sharp_res is not None:
                for mp in mot_props_f:
                    if not gt_list:
                        break
                    best_gi = -1
                    best_iou = 0.0
                    mcx = 0.5 * (mp.box[0] + mp.box[2])
                    mcy = 0.5 * (mp.box[1] + mp.box[3])
                    for gi, r in enumerate(gt_list):
                        ov = bbox_iou(mp.box, r.box)
                        ctr_in = (r.xmin <= mcx <= r.xmax) and (r.ymin <= mcy <= r.ymax)
                        score_m = ov + (0.15 if ctr_in else 0.0)
                        if (ov >= 0.22 or ctr_in) and score_m > best_iou:
                            best_iou = score_m
                            best_gi = gi
                    if best_gi >= 0:
                        r = gt_list[best_gi]
                        matched_gt_indices.add(best_gi)
                        cidx = DETECTOR_CLASS_TO_IDX[r.label]
                        fv, pc = _encode_sample_and_cues(fr, mp.box, mp.motion_features, sharp_res)
                        feats_list.append(fv)
                        phy_list.append(pc)
                        cls_list.append(cidx)
                        reg_list.append(compute_box_regression_target(mp.box, r.box))
                        n_pos_exact += 1

            # Also include exact GT boxes (+ jittered perturbations)
            for gi, r in enumerate(gt_list):
                if input_domain == "sharp_diff" and sharp_res is not None:
                    wb = scale_box_to_work(r.box, sharp_res.scale, sharp_res.tensor_u8.shape[:2])
                    patch_s = sharp_res.sharp_map[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])]
                    if patch_s.size == 0 or float(patch_s.max()) < max(12.0, sharp_res.threshold * 0.85):
                        continue

                cidx = DETECTOR_CLASS_TO_IDX[r.label]
                mfeat = None
                if fg_norm is not None:
                    bw = (r.xmin * fg_scale, r.ymin * fg_scale, r.xmax * fg_scale, r.ymax * fg_scale)
                    mfeat = extract_motion_features_from_map(fg_norm, bw)

                fv, pc = _encode_sample_and_cues(fr, r.box, mfeat, sharp_res)
                feats_list.append(fv)
                phy_list.append(pc)
                cls_list.append(cidx)
                reg_list.append(np.zeros(4, dtype=np.float64))
                n_pos_exact += 1

                for _ in range(jitter_per_positive):
                    jbox = _jitter_box(r.box, W, H, rng)
                    if bbox_iou(jbox, r.box) < 0.45:
                        continue
                    jmfeat = None
                    if fg_norm is not None:
                        jbw = (jbox[0] * fg_scale, jbox[1] * fg_scale, jbox[2] * fg_scale, jbox[3] * fg_scale)
                        jmfeat = extract_motion_features_from_map(fg_norm, jbw)
                    fv_j, pc_j = _encode_sample_and_cues(fr, jbox, jmfeat, sharp_res)
                    feats_list.append(fv_j)
                    phy_list.append(pc_j)
                    cls_list.append(cidx)
                    reg_list.append(compute_box_regression_target(jbox, r.box))
                    n_pos_jitter += 1

            # 1) Motion / Sharp-Change Hard Negatives: swaying tree leaves, shadows, roof edges!
            mot_ratio = 0.75 if input_domain == "sharp_diff" else 0.40
            n_mot_hard_target = int(round(negatives_per_frame * mot_ratio))
            mot_added = 0
            for mp in mot_props_f:
                if mot_added >= n_mot_hard_target:
                    break
                if any(bbox_iou(mp.box, gb) > 0.12 for gb in gt_boxes):
                    continue
                fv_n, pc_n = _encode_sample_and_cues(fr, mp.box, mp.motion_features, sharp_res)
                feats_list.append(fv_n)
                phy_list.append(pc_n)
                cls_list.append(0)
                reg_list.append(np.zeros(4, dtype=np.float64))
                mot_added += 1
                n_neg_motion_hard += 1

            # 2) Static Hard Negatives (for RGB domain; skipped in pure sharp_diff)
            hard_added = 0
            if input_domain == "rgb":
                n_hard_target = max(4, int(round(negatives_per_frame * hard_negative_frac)) - mot_added)
                n_rand_target = max(2, negatives_per_frame - mot_added - n_hard_target)
                static_props = static_proposer.propose(fr)
                for sp in static_props:
                    if hard_added >= n_hard_target:
                        break
                    if any(bbox_iou(sp.box, gb) > 0.12 for gb in gt_boxes):
                        continue
                    nmfeat = None
                    if fg_norm is not None:
                        nbw = (sp.box[0] * fg_scale, sp.box[1] * fg_scale, sp.box[2] * fg_scale, sp.box[3] * fg_scale)
                        nmfeat = extract_motion_features_from_map(fg_norm, nbw)
                    fv_s, pc_s = _encode_sample_and_cues(fr, sp.box, nmfeat, sharp_res)
                    feats_list.append(fv_s)
                    phy_list.append(pc_s)
                    cls_list.append(0)
                    reg_list.append(np.zeros(4, dtype=np.float64))
                    hard_added += 1
                    n_neg_static_hard += 1
            else:
                n_rand_target = max(4, negatives_per_frame - mot_added)

            # 3) Random background negatives across representative SDD scales
            rand_added = 0
            attempts = 0
            scale_pool = [(18, 18), (26, 26), (40, 30), (75, 45), (120, 58)]
            ref_scale = float(np.hypot(W, H)) / 1000.0
            while rand_added < n_rand_target and attempts < n_rand_target * 6:
                attempts += 1
                bw0, bh0 = scale_pool[int(rng.integers(0, len(scale_pool)))]
                bw = max(10, int(round(bw0 * ref_scale)))
                bh = max(10, int(round(bh0 * ref_scale)))
                if bw >= W - 2 or bh >= H - 2:
                    continue
                x1 = float(rng.integers(0, W - bw))
                y1 = float(rng.integers(0, H - bh))
                rbox = (x1, y1, x1 + bw, y1 + bh)
                if any(bbox_iou(rbox, gb) > 0.10 for gb in gt_boxes):
                    continue
                nmfeat = None
                if fg_norm is not None:
                    nbw = (rbox[0] * fg_scale, rbox[1] * fg_scale, rbox[2] * fg_scale, rbox[3] * fg_scale)
                    nmfeat = extract_motion_features_from_map(fg_norm, nbw)
                fv_r, pc_r = _encode_sample_and_cues(fr, rbox, nmfeat, sharp_res)
                feats_list.append(fv_r)
                phy_list.append(pc_r)
                cls_list.append(0)
                reg_list.append(np.zeros(4, dtype=np.float64))
                rand_added += 1
                n_neg_rand += 1

    X_feats_arr = np.asarray(feats_list, dtype=np.float64)
    cls_arr = np.asarray(cls_list, dtype=int)
    reg_arr = np.asarray(reg_list, dtype=np.float64)

    vis_info = model.educate_visual(
        X_feats_arr,
        cls_arr,
        reg_arr,
        max_witnesses=max_visual_witnesses,
        seed=seed,
    )

    # Educate dedicated binary Syn²Pre objectness_gate + OOD positive energy manifold!
    gate_info = model.educate_objectness_gate(
        X_feats_arr,
        np.asarray(phy_list, dtype=np.float64),
        (cls_arr > 0).astype(int),
        max_witnesses=min(700, max_visual_witnesses),
        seed=seed,
    )

    kin_info = model.educate_kinematic(
        all_gt_rows,
        fps=float(np.median(fps_list)) if fps_list else 30.0,
        max_witnesses=max_kinematic_witnesses,
        seed=seed,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "videos_used": [e.key for e in valid_entries],
        "input_domain": input_domain,
        "samples_collected": {
            "pos_exact": n_pos_exact,
            "pos_jitter": n_pos_jitter,
            "neg_motion_hard": n_neg_motion_hard,
            "neg_static_hard": n_neg_static_hard,
            "neg_random": n_neg_rand,
            "total": len(feats_list),
        },
        "visual_instruction": vis_info,
        "objectness_gate": gate_info,
        "kinematic_instruction": kin_info,
        "elapsed_sec": round(elapsed, 3),
        "syn2pre_audit": audit_snapshot(model.os),
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }
    return model, summary


def detect_single_frame(
    model: Syn2PreSDDModel,
    frame_rgb: np.ndarray,
    proposals: Sequence,
    *,
    motion_obj_thresh: float = 0.50,
    static_obj_thresh: float = 0.64,
    static_keep_thresh: float = 0.48,
    nms_iou: float = 0.40,
    sharp_res: SharpChangeResult | None = None,
    use_binary_gate: bool = False,
    gate_thresh: float = 0.55,
    ood_energy_mult: float = 1.45,
    conv_refiner: ConvBBoxRefiner | None = None,
    conv_refine_mode: str = "shadow_gated_consensus",
) -> list[Detection]:
    """Run pure-Syn²Pre verification, optional binary OOD gate, classification, refinement, and NMS."""
    raw_dets: list[Detection] = []
    use_sharp_crop = (model.input_domain == "sharp_diff") and (sharp_res is not None)
    H_orig, W_orig = frame_rgb.shape[:2]

    for prop in proposals:
        is_existing_static = prop.source == "static_track"
        wb = None
        if use_sharp_crop and sharp_res is not None:
            wb = scale_box_to_work(prop.box, sharp_res.scale, sharp_res.tensor_u8.shape[:2])
            pred, raw_feat = model.score_box(
                frame_rgb,
                prop.box,
                motion_features=prop.motion_features,
                refine_box=False if is_existing_static else None,
                crop_source_rgb=sharp_res.tensor_u8,
                crop_box_override=wb,
                orig_hw=(H_orig, W_orig),
                return_raw_feat=True,
            )
            cues = compute_box_physical_cues(sharp_res, wb)
        else:
            pred, raw_feat = model.score_box(
                frame_rgb,
                prop.box,
                motion_features=prop.motion_features,
                refine_box=False if is_existing_static else None,
                return_raw_feat=True,
            )
            cues = (0.65, 0.5, 0.5, 1.0)

        # Optional strict binary Syn²Pre objectness gate + native OOD residual energy check!
        eff_p_obj = pred.p_object
        if use_binary_gate and model.has_objectness_gate():
            p_gate, _, e_ratio = model.score_objectness_gate(raw_feat, cues)
            if p_gate < gate_thresh or e_ratio > ood_energy_mult:
                continue
            eff_p_obj = min(pred.p_object, p_gate)

        if prop.source == "sharp_diff":
            thresh = min(motion_obj_thresh, 0.42)
        elif prop.source == "motion":
            thresh = motion_obj_thresh
        elif is_existing_static:
            thresh = static_keep_thresh
        else:
            thresh = static_obj_thresh

        if pred.p_object >= thresh:
            box_out = pred.refined_box
            if conv_refiner is not None and not is_existing_static:
                box_out = conv_refiner.refine_box(frame_rgb, box_out, mode=conv_refine_mode)
            raw_dets.append(
                Detection(
                    box=box_out,
                    p_object=eff_p_obj,
                    class_probs=pred.class_probs,
                    label=pred.label,
                    source="single_frame" if is_existing_static else prop.source,
                    chroma_contrast=float(cues[2]),
                    flow_coherence=float(cues[0]),
                )
            )
    if not raw_dets:
        return []
    keep_idx = model.nms_syn2pre(
        [d.box for d in raw_dets],
        [d.p_object for d in raw_dets],
        iou_threshold=nms_iou,
    )
    return [raw_dets[i] for i in keep_idx]


def annotate_video(
    model: Syn2PreSDDModel,
    video_source: str | Path,
    output_dir: str | Path,
    *,
    config: AnnotationConfig | None = None,
    gt_annotations_path: str | Path | None = None,
    video_output_name: str = "annotated_video.mp4",
    conv_refiner: ConvBBoxRefiner | None = None,
) -> dict:
    """Run full pure-Syn²Pre pipeline: Raw Video -> ``annotations.txt`` -> Annotated Video."""
    cfg = config or AnnotationConfig()
    if cfg.mode not in ("motion", "single_frame", "hybrid", "sharp_diff"):
        raise ValueError(f"Unsupported mode {cfg.mode!r}; choose 'motion', 'single_frame', 'hybrid', or 'sharp_diff'")

    active_conv_refiner = conv_refiner
    if active_conv_refiner is None and cfg.conv_bbox_refiner_path is not None:
        active_conv_refiner = ConvBBoxRefiner.load(cfg.conv_bbox_refiner_path)
    conv_ticks_before = int(active_conv_refiner.os.core.ticks) if active_conv_refiner is not None else 0

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_out_path = out_dir / "annotations.txt"
    ticks_before = int(model.os.core.ticks)
    t_start = time.perf_counter()

    gt_by_frame: dict[int, list[AnnotationRow]] = {}
    if gt_annotations_path is not None and Path(gt_annotations_path).is_file():
        gt_by_frame = group_by_frame(read_annotations(gt_annotations_path, keep_lost=False))

    with VideoReader(video_source) as reader:
        W, H, fps = reader.meta.width, reader.meta.height, reader.meta.fps
        span = None if cfg.max_frames is None else cfg.max_frames * cfg.frame_stride

        # Setup sensory proposal engine(s)
        mot_engine = None
        if cfg.mode in ("motion", "hybrid"):
            bg_samples = _sample_video_frames_for_bg(
                reader,
                n_samples=cfg.bg_sample_frames,
                start_frame=cfg.start_frame,
                max_span=span,
            )
            mot_engine = MotionProposalEngine(
                work_max_dim=cfg.motion_work_max_dim,
                diff_threshold=cfg.motion_diff_threshold,
                stabilize=cfg.stabilize_camera,
            )
            mot_engine.fit_background(bg_samples)

        sharp_engine = None
        if cfg.mode == "sharp_diff":
            sharp_engine = SharpChangeProposalEngine(
                work_max_dim=cfg.motion_work_max_dim,
                align=cfg.stabilize_camera,
                min_threshold=cfg.sharp_min_threshold,
                p99_mult=cfg.sharp_p99_mult,
                suppress_shadows=cfg.sharp_suppress_shadows,
                trim_shadow_tails=cfg.trim_shadow_tails,
                compute_flow=(cfg.min_flow_coherence > 0.0 or cfg.use_binary_gate),
                min_flow_coherence=cfg.min_flow_coherence,
                min_chroma_contrast=cfg.min_chroma_contrast,
                max_flicker_duty=cfg.max_flicker_duty,
                max_proposals=cfg.sharp_max_proposals,
            )

        static_engine = None
        if cfg.mode in ("single_frame", "hybrid"):
            static_engine = SingleFrameProposalEngine(
                work_max_dim=cfg.static_work_max_dim,
                max_proposals=cfg.static_max_proposals,
                min_saliency=cfg.static_min_saliency,
                dense_grid=cfg.static_dense_grid,
            )

        hybrid_engine = (
            HybridProposalEngine(
                mot_engine,
                static_engine,
                static_scan_interval=cfg.static_scan_interval,
            )
            if cfg.mode == "hybrid" and mot_engine is not None and static_engine is not None
            else None
        )

        tracker = Syn2PreTracker(
            model,
            img_w=W,
            img_h=H,
            fps=fps,
            frame_stride=cfg.frame_stride,
            max_occlusion_steps=cfg.max_occlusion_steps,
            min_hits=cfg.min_hits,
            match_max_dist_px=cfg.match_max_dist_px,
        )

        processed_frames: list[int] = []
        total_proposals = 0
        total_detections = 0

        if cfg.mode == "sharp_diff":
            assert sharp_engine is not None
            lag = cfg.sharp_lag if cfg.sharp_lag is not None else default_sharp_lag(fps)
            total_v = reader.meta.frame_count
            if cfg.max_frames is not None:
                target_frames = [
                    cfg.start_frame + k * cfg.frame_stride
                    for k in range(cfg.max_frames)
                    if total_v <= 0 or (cfg.start_frame + k * cfg.frame_stride) < total_v
                ]
            else:
                end_f = max(cfg.start_frame, total_v - 1) if total_v > 0 else cfg.start_frame + 300
                target_frames = list(range(cfg.start_frame, end_f + 1, cfg.frame_stride))

            if target_frames:
                # Optional automatic persistent flicker mask sampled across clip triplets
                if cfg.use_flicker_mask and len(target_frames) >= 6:
                    n_fl = min(16, len(target_frames))
                    fl_idx = [target_frames[i] for i in np.linspace(0, len(target_frames) - 1, n_fl, dtype=int)]
                    triplets = []
                    for ff in fl_idx:
                        fp_i, fn_i = _neighbor_indices(ff, lag, total_v)
                        fm = reader.read_frame(fp_i)
                        fc = reader.read_frame(ff)
                        fp = reader.read_frame(fn_i)
                        if fm is not None and fc is not None and fp is not None:
                            triplets.append((fm, fc, fp))
                    if len(triplets) >= 4:
                        sharp_engine.fit_flicker_mask(triplets)

                # Zero-seek sequential ring buffer covering [min_needed .. max_needed]
                needed_pairs = {f: _neighbor_indices(f, lag, total_v) for f in target_frames}
                min_read = min(min(f, p[0], p[1]) for f, p in needed_pairs.items())
                max_read = max(max(f, p[0], p[1]) for f, p in needed_pairs.items())
                needed_set: set[int] = set()
                for f, (fp, fn) in needed_pairs.items():
                    needed_set.add(f)
                    needed_set.add(fp)
                    needed_set.add(fn)

                # Track the last target frame that needs each buffered frame so RAM stays tiny
                last_use: dict[int, int] = {}
                for f, (fp, fn) in needed_pairs.items():
                    for req in (f, fp, fn):
                        if req not in last_use or f > last_use[req]:
                            last_use[req] = f

                buf: dict[int, np.ndarray] = {}
                next_t_ptr = 0

                for f_cur, fr in reader.iter_frames(
                    start_frame=min_read,
                    max_frames=(max_read - min_read + 1),
                    step=1,
                ):
                    if f_cur in needed_set:
                        buf[f_cur] = fr
                    while next_t_ptr < len(target_frames):
                        tf = target_frames[next_t_ptr]
                        fp_idx, fn_idx = needed_pairs[tf]
                        if tf in buf and fp_idx in buf and fn_idx in buf:
                            props, sharp_res = sharp_engine.propose(buf[fp_idx], buf[tf], buf[fn_idx])
                            dets = detect_single_frame(
                                model,
                                buf[tf],
                                props,
                                motion_obj_thresh=cfg.motion_obj_thresh,
                                static_obj_thresh=cfg.static_obj_thresh,
                                static_keep_thresh=cfg.static_keep_thresh,
                                nms_iou=cfg.nms_iou,
                                sharp_res=sharp_res,
                                use_binary_gate=cfg.use_binary_gate,
                                gate_thresh=cfg.gate_thresh,
                                ood_energy_mult=cfg.ood_energy_mult,
                                conv_refiner=active_conv_refiner,
                                conv_refine_mode=cfg.conv_refine_mode,
                            )
                            # In sharp_diff domain, skip static re-verify on raw RGB frame
                            tracker.update(
                                tf,
                                dets,
                                frame_rgb=None if model.input_domain == "sharp_diff" else buf[tf],
                            )
                            processed_frames.append(tf)
                            total_proposals += len(props)
                            total_detections += len(dets)
                            # Evict frames no longer needed
                            for old_k in [k for k in list(buf.keys()) if last_use.get(k, -1) <= tf]:
                                buf.pop(old_k, None)
                            next_t_ptr += 1
                        else:
                            break
        else:
            for step_idx, (fidx, frame_rgb) in enumerate(
                reader.iter_frames(
                    start_frame=cfg.start_frame,
                    max_frames=cfg.max_frames,
                    step=cfg.frame_stride,
                )
            ):
                if cfg.mode == "motion":
                    assert mot_engine is not None
                    props, _ = mot_engine.propose(frame_rgb)
                elif cfg.mode == "single_frame":
                    assert static_engine is not None
                    props = static_engine.propose(frame_rgb)
                else:
                    assert hybrid_engine is not None
                    props, _ = hybrid_engine.propose(
                        frame_rgb,
                        step_index=step_idx,
                        existing_static_boxes=tracker.get_active_static_boxes(),
                        active_moving_boxes=tracker.get_active_moving_boxes(),
                    )

                dets = detect_single_frame(
                    model,
                    frame_rgb,
                    props,
                    motion_obj_thresh=cfg.motion_obj_thresh,
                    static_obj_thresh=cfg.static_obj_thresh,
                    static_keep_thresh=cfg.static_keep_thresh,
                    nms_iou=cfg.nms_iou,
                    conv_refiner=active_conv_refiner,
                    conv_refine_mode=cfg.conv_refine_mode,
                )
                tracker.update(fidx, dets, frame_rgb=frame_rgb)
                processed_frames.append(fidx)
                total_proposals += len(props)
                total_detections += len(dets)

        pred_rows = tracker.finalize(
            interpolate_skipped_frames=cfg.interpolate_skipped,
            drop_motion_only_flicker=(cfg.filter_motion_flicker and cfg.mode in ("motion", "hybrid", "sharp_diff")),
            strict_confirm=cfg.strict_confirm,
            max_occ_frac=cfg.max_occ_frac,
            dedup_shadow_clones=cfg.dedup_shadow_clones,
        )
        if cfg.abruptness_alpha > 0.0 and pred_rows:
            ab_stats = compute_abruptness_scores(pred_rows)
            pred_rows, _ = filter_annotations_by_alpha(pred_rows, ab_stats, cfg.abruptness_alpha, mode="track")
        write_annotations(ann_out_path, pred_rows)
        inference_elapsed = time.perf_counter() - t_start

        # Pass 2 (optional): render annotated video from generated annotations.txt
        video_out_actual: Path | None = None
        writer_backend = None
        if cfg.render_video and processed_frames:
            pred_by_frame = group_by_frame(pred_rows, include_lost=False)
            pred_motion_map = build_track_motion_map(pred_rows)
            trails: dict[int, list[tuple[float, float]]] = {}
            render_start = processed_frames[0]
            render_end = processed_frames[-1]
            render_count = render_end - render_start + 1

            with VideoWriter(out_dir / video_output_name, W, H, fps=fps) as writer:
                writer_backend = writer.backend
                for fidx, frame_rgb in reader.iter_frames(
                    start_frame=render_start,
                    max_frames=render_count,
                    step=1,
                ):
                    f_rows = pred_by_frame.get(fidx, [])
                    for r in f_rows:
                        if r.lost == 0:
                            trails.setdefault(r.track_id, []).append((r.cx, r.cy))
                    hud = [
                        f"Syn2Pre SDD Annotator | mode={cfg.mode} | kernel={model.kernel_mode}",
                        f"Frame {fidx} | Active: {len(f_rows)} | Core ticks: {model.os.core.ticks - ticks_before:,}",
                    ]
                    rendered = render_annotated_frame(
                        frame_rgb,
                        f_rows,
                        frame_idx=fidx,
                        trails=trails,
                        track_motion=pred_motion_map,
                        gt_rows=gt_by_frame.get(fidx) if cfg.draw_gt_overlay else None,
                        hud_lines=hud,
                    )
                    writer.write(rendered)
                video_out_actual = writer.close()

    elapsed = time.perf_counter() - t_start
    n_proc = max(1, len(processed_frames))
    ticks_delta = int(model.os.core.ticks) - ticks_before
    conv_ticks_delta = (
        int(active_conv_refiner.os.core.ticks) - conv_ticks_before
        if active_conv_refiner is not None
        else 0
    )
    pred_motion = build_track_motion_map(pred_rows)
    n_tracks = len(pred_motion)
    n_moving_tracks = sum(1 for v in pred_motion.values() if v == "moving")
    n_static_tracks = sum(1 for v in pred_motion.values() if v == "stationary")

    return {
        "video_source": str(video_source),
        "mode": cfg.mode,
        "input_domain": model.input_domain,
        "kernel_mode": model.kernel_mode,
        "abruptness_alpha": float(cfg.abruptness_alpha),
        "annotations_path": str(ann_out_path),
        "annotated_video_path": None if video_out_actual is None else str(video_out_actual),
        "video_writer_backend": writer_backend,
        "frames_processed": len(processed_frames),
        "frame_range": [processed_frames[0], processed_frames[-1]] if processed_frames else [],
        "total_proposals": total_proposals,
        "avg_proposals_per_frame": round(total_proposals / n_proc, 2),
        "total_detections": total_detections,
        "annotation_rows": len(pred_rows),
        "tracks_total": n_tracks,
        "tracks_moving": n_moving_tracks,
        "tracks_stationary": n_static_tracks,
        "elapsed_sec": round(elapsed, 3),
        "inference_elapsed_sec": round(inference_elapsed, 3),
        "ms_per_processed_frame": round(1000.0 * inference_elapsed / n_proc, 2),
        "syn2pre_ticks_run": ticks_delta,
        "conv_bbox_refiner_mode": cfg.conv_refine_mode if active_conv_refiner is not None else None,
        "conv_bbox_refiner_ticks": conv_ticks_delta,
        "syn2pre_audit": audit_snapshot(model.os),
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }
