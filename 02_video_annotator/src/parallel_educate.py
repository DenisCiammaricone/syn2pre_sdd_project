"""Parallel 1-FPS Pure-Syn²Pre Education Engine for Full-Scale SDD Training (Zero Neural Networks).

Accelerates education across large SDD splits (e.g., 45 videos = 75% of SDD at 1 FPS)
using two key non-neural engineering optimizations:
1. **Zero-Seek Sequential Video Sampling (`grab`/`retrieve`)**:
   Skips non-target frames via fast ``cv2.VideoCapture.grab()`` without YUV->RGB
   decoding, only materializing the 3-frame triplets ``(f - lag, f, f + lag)``
   needed at 1 FPS (``step = round(fps)``).
2. **Multi-Process Video-Level Parallelism (`ProcessPoolExecutor`)**:
   - Pass 1 (parallel): collects representative silhouette/RGB crops from all videos
     to educate one shared ``Syn2PreVisualBank`` (`vb.patch_bank`).
   - Pass 2 (parallel): dispatches videos across ``N`` CPU worker processes, each
     running live ``Syn2PreVisualBank.encode_crop()`` (native ``BipolarOS``) and
     ``encode_kinematic_window()``, returning exact feature tensors plus exact
     worker ``Core.ticks`` & ``Core.audit`` deltas.
   - Pass 3 (coordinator): consolidates prototypes via native ``synpre.primitives.adapt``
     into ``visual_detector``, ``objectness_gate``, ``objectness_pos_manifold``, and
     ``kinematic_tracker`` at any desired witness budget (e.g. 800, 2000, 4000).
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .color_preprocess import preprocess_frame
from .sdd_format import (
    ALL_DETECTOR_CLASSES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DETECTOR_CLASS_TO_IDX,
    AnnotationRow,
    SDDVideoEntry,
    bbox_iou,
    classify_track_motion,
    group_by_frame,
    group_by_track,
    read_annotations,
)
from .sharp_change import (
    SharpChangeProposalEngine,
    compute_box_physical_cues,
    default_sharp_lag,
    scale_box_to_work,
)
from .syn2pre_bridge import Instruction, audit_snapshot, verify_no_neural_libraries
from .syn2pre_models import (
    KIN_DT,
    KIN_SEQ_LEN,
    Syn2PreSDDModel,
    compute_box_regression_target,
    encode_kinematic_window,
)
from .video_io import VideoReader
from .visual_features import extract_crop_and_surround

try:
    import cv2 as _cv2
except Exception:
    _cv2 = None


@dataclass
class ParallelEducateConfig:
    """Configuration for parallel 1-FPS SDD feature extraction and education."""

    input_domain: str = "sharp_diff"        # "sharp_diff" | "rgb"
    preprocess_method: str = "raw_rgb"      # used when input_domain == "rgb"
    sample_fps: float = 1.0                 # 1.0 -> ~1 frame/sec (step = round(video_fps / sample_fps))
    max_frames_per_video: int | None = None # None -> full video at sample_fps
    work_max_dim: int = 720                 # working resolution for sharp_diff engine
    jitter_per_positive: int = 0            # 0 at 1 FPS (huge natural variety already!) or 1
    negatives_per_frame: int = 6            # hard motion negatives + random bg negatives per sampled frame
    max_positives_per_frame: int = 24       # cap crowded frames so all 45 videos contribute evenly
    n_workers: int = 10
    kernel_mode: str = "compat"
    visual_t0: float = 1.2
    kinematic_t0: float = 1.0
    n_learned_filters: int = 8
    max_visual_witnesses: int = 2000
    max_gate_witnesses: int = 1200
    max_kinematic_witnesses: int = 1200
    seed: int = 42


def _neighbor_indices(fidx: int, lag: int, total_frames: int) -> tuple[int, int]:
    last = max(0, total_frames - 1) if total_frames > 0 else fidx + 2 * lag
    if fidx >= lag and fidx + lag <= last:
        return fidx - lag, fidx + lag
    if fidx < lag:
        return min(last, fidx + lag), min(last, fidx + 2 * lag)
    return max(0, fidx - 2 * lag), max(0, fidx - lag)


def _iter_needed_frames_fast(video_path: Path, needed_frames: set[int]):
    """Yield ``(frame_idx, rgb_uint8)`` in one zero-seek sequential pass using ``grab/retrieve``."""
    if not needed_frames:
        return
    max_f = max(needed_frames)

    if _cv2 is not None and video_path.is_file() and video_path.suffix.lower() not in (".gif", ".npz"):
        cap = _cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            try:
                fidx = 0
                while fidx <= max_f:
                    ok = cap.grab()
                    if not ok:
                        break
                    if fidx in needed_frames:
                        ok_r, bgr = cap.retrieve()
                        if ok_r and bgr is not None:
                            yield fidx, _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)
                    fidx += 1
                return
            finally:
                cap.release()

    # Fallback for GIF/NPZ/directory sources
    with VideoReader(video_path) as reader:
        for fidx in sorted(needed_frames):
            fr = reader.read_frame(fidx)
            if fr is not None:
                yield fidx, fr


def _select_1fps_frames(
    avail_frames: list[int],
    fps: float,
    sample_fps: float,
    max_frames: int | None,
) -> list[int]:
    """Select annotated frames spaced by ``round(fps / sample_fps)`` (exact 1 FPS when sample_fps=1.0)."""
    if not avail_frames:
        return []
    step = max(1, int(round(max(fps, 1.0) / max(sample_fps, 0.05))))
    picked: list[int] = []
    last_f = -step * 2
    for f in avail_frames:
        if f - last_f >= step:
            picked.append(f)
            last_f = f
    if max_frames is not None and len(picked) > max_frames:
        idx = np.linspace(0, len(picked) - 1, max_frames, dtype=int)
        picked = [picked[i] for i in sorted(set(idx.tolist()))]
    return picked


# ---------------------------------------------------------------------------
# Pass 1 Worker: Collect Sample Crops for Shared Syn²Pre Learned Patch Bank
# ---------------------------------------------------------------------------

def _pass1_collect_crops_worker(task: dict) -> dict:
    """Top-level picklable worker collecting up to ~20 patch-bank crops from one video."""
    vpath = Path(task["video_path"])
    apath = Path(task["annotations_path"])
    input_domain = task["input_domain"]
    prep = task["preprocess_method"]
    work_max_dim = int(task["work_max_dim"])

    rows = read_annotations(apath, keep_lost=False)
    by_frame = group_by_frame(rows, include_lost=False)
    if not by_frame:
        return {"crops": [], "diag": 0.0, "fps": 30.0}

    with VideoReader(vpath) as reader:
        W, H = reader.meta.width, reader.meta.height
        fps = float(reader.meta.fps or 30.0)
        total_v = int(reader.meta.frame_count)
    diag = float(np.hypot(W, H))
    lag = default_sharp_lag(fps)

    avail = sorted(f for f in by_frame if total_v <= 0 or 0 <= f < total_v)
    if not avail:
        return {"crops": [], "diag": diag, "fps": fps}

    pick_n = min(len(avail), 6)
    pick_idx = np.linspace(0, len(avail) - 1, pick_n, dtype=int)
    picked = [avail[i] for i in sorted(set(pick_idx.tolist()))]

    needed: set[int] = set(picked)
    pairs = {}
    if input_domain == "sharp_diff":
        for f in picked:
            fp_i, fn_i = _neighbor_indices(f, lag, total_v)
            pairs[f] = (fp_i, fn_i)
            needed.add(fp_i)
            needed.add(fn_i)

    buf: dict[int, np.ndarray] = {}
    with VideoReader(vpath) as reader:
        for fidx in sorted(needed):
            fr = reader.read_frame(fidx)
            if fr is not None:
                buf[fidx] = fr

    crops: list[np.ndarray] = []
    sharp_eng = (
        SharpChangeProposalEngine(work_max_dim=work_max_dim, max_proposals=40, suppress_shadows=True, compute_flow=False)
        if input_domain == "sharp_diff"
        else None
    )

    for f in picked:
        fr = buf.get(f)
        if fr is None:
            continue
        gts = [r for r in by_frame[f] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
        if input_domain == "sharp_diff" and sharp_eng is not None:
            fp_i, fn_i = pairs[f]
            fm, fp = buf.get(fp_i), buf.get(fn_i)
            if fm is None or fp is None:
                continue
            _, sres = sharp_eng.propose(fm, fr, fp)
            added = 0
            for r in gts:
                if added >= 4:
                    break
                wb = scale_box_to_work(r.box, sres.scale, sres.tensor_u8.shape[:2])
                patch_s = sres.sharp_map[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])]
                if patch_s.size > 0 and float(patch_s.max()) >= max(10.0, sres.threshold * 0.65):
                    c01, _, _ = extract_crop_and_surround(sres.tensor_u8, wb, crop_size=8)
                    crops.append(c01.astype(np.float32))
                    added += 1
        else:
            proc = preprocess_frame(fr, method=prep)
            for r in gts[:4]:
                c01, _, _ = extract_crop_and_surround(proc, r.box, crop_size=8)
                crops.append(c01.astype(np.float32))

    return {"crops": crops, "diag": diag, "fps": fps}


# ---------------------------------------------------------------------------
# Pass 2 Worker: Full 1-FPS Live Syn²Pre Feature Extraction per Video
# ---------------------------------------------------------------------------

def _extract_kinematic_windows_for_rows(
    rows: Sequence[AnnotationRow],
    fps: float,
    max_per_video: int = 400,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract rotation-aligned kinematic windows from one video's GT tracks."""
    tracks = group_by_track(rows, include_lost=False)
    frame_step = max(1, int(round(fps * KIN_DT)))
    dt = frame_step / max(fps, 1.0)
    feats, plus_rows, cls_ids = [], [], []
    window_span = frame_step * (KIN_SEQ_LEN - 1)

    for _, trows in tracks.items():
        if len(trows) < window_span + 1:
            continue
        label = trows[0].label
        if label not in CLASS_TO_IDX:
            continue
        cidx = CLASS_TO_IDX[label]
        is_moving = 0.0 if classify_track_motion(trows) == "stationary" else 1.0
        fmap = {r.frame: r for r in trows}
        f_start, f_end = trows[0].frame, trows[-1].frame
        cur = f_start
        while cur + window_span <= f_end:
            wfs = [cur + k * frame_step for k in range(KIN_SEQ_LEN)]
            if all(wf in fmap for wf in wfs):
                xy = np.array([[fmap[wf].cx, fmap[wf].cy] for wf in wfs], dtype=np.float64)
                w_m = float(np.mean([fmap[wf].width for wf in wfs]))
                h_m = float(np.mean([fmap[wf].height for wf in wfs]))
                fvec, _, _ = encode_kinematic_window(xy, (w_m, h_m), np.ones(KIN_SEQ_LEN, dtype=bool), dt=dt)
                if np.isfinite(fvec).all():
                    pvec = np.zeros(len(CLASS_NAMES) + 1, dtype=np.float64)
                    pvec[cidx] = 1.0
                    pvec[-1] = is_moving
                    feats.append(fvec)
                    plus_rows.append(pvec)
                    cls_ids.append(cidx)
                cur += window_span + frame_step
            else:
                cur += frame_step

    if not feats:
        return (
            np.zeros((0, 38), dtype=np.float32),
            np.zeros((0, len(CLASS_NAMES) + 1), dtype=np.float32),
            np.zeros((0,), dtype=np.int16),
        )
    X = np.asarray(feats, dtype=np.float32)
    Y = np.asarray(plus_rows, dtype=np.float32)
    C = np.asarray(cls_ids, dtype=np.int16)
    if len(X) > max_per_video:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(X), size=max_per_video, replace=False)
        X, Y, C = X[sel], Y[sel], C[sel]
    return X, Y, C


def _pass2_extract_video_worker(task: dict) -> dict:
    """Top-level picklable worker encoding one full video at 1 FPS via live Syn²Pre."""
    t0 = time.perf_counter()
    vkey = task["video_key"]
    vpath = Path(task["video_path"])
    apath = Path(task["annotations_path"])
    vid_idx = int(task["video_idx"])
    input_domain = task["input_domain"]
    prep = task["preprocess_method"]
    sample_fps = float(task["sample_fps"])
    max_frames = task["max_frames_per_video"]
    work_max_dim = int(task["work_max_dim"])
    jitter_per_pos = int(task["jitter_per_positive"])
    neg_per_frame = int(task["negatives_per_frame"])
    max_pos_per_frame = int(task["max_positives_per_frame"])
    ref_diag = float(task["ref_diag"])
    seed = int(task["seed"]) + vid_idx * 97
    rng = np.random.default_rng(seed)

    # Reconstruct worker-local Syn2PreVisualBank with shared patch_bank
    model = Syn2PreSDDModel(
        kernel_mode="compat",
        input_domain=input_domain,
        n_learned_filters=int(task["n_learned_filters"]),
    )
    model.ref_diag = ref_diag
    model.os.install(Instruction.load(task["patch_bank_dump"]))
    ticks_before = int(model.os.core.ticks)
    audit_before = dict(model.os.core.audit)

    rows = read_annotations(apath, keep_lost=False)
    by_frame = group_by_frame(rows, include_lost=False)
    with VideoReader(vpath) as reader:
        W, H = reader.meta.width, reader.meta.height
        fps = float(reader.meta.fps or 30.0)
        total_v = int(reader.meta.frame_count)

    kin_X, kin_Y, kin_C = _extract_kinematic_windows_for_rows(rows, fps, max_per_video=350, seed=seed)

    avail = sorted(f for f in by_frame if total_v <= 0 or 0 <= f < total_v)
    target_frames = _select_1fps_frames(avail, fps, sample_fps, max_frames)
    if not target_frames:
        return {
            "video_key": vkey,
            "video_idx": vid_idx,
            "frames_sampled": 0,
            "X_feats": np.zeros((0, model.visual_bank.feature_dim), dtype=np.float32),
            "X_phy": np.zeros((0, 4), dtype=np.float32),
            "y_cls": np.zeros((0,), dtype=np.int16),
            "y_reg": np.zeros((0, 4), dtype=np.float32),
            "kin_X": kin_X,
            "kin_Y": kin_Y,
            "kin_C": kin_C,
            "ticks_delta": 0,
            "audit_delta": {},
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    lag = default_sharp_lag(fps)
    needed_pairs = {f: _neighbor_indices(f, lag, total_v) for f in target_frames}
    needed_set: set[int] = set()
    last_use: dict[int, int] = {}
    for f, (fp_i, fn_i) in needed_pairs.items():
        reqs = (f, fp_i, fn_i) if input_domain == "sharp_diff" else (f,)
        for req in reqs:
            needed_set.add(req)
            if req not in last_use or f > last_use[req]:
                last_use[req] = f

    sharp_eng = (
        SharpChangeProposalEngine(
            work_max_dim=work_max_dim,
            max_proposals=45,
            suppress_shadows=True,
            trim_shadow_tails=True,
            compute_flow=True,
        )
        if input_domain == "sharp_diff"
        else None
    )

    # Fit per-video flicker mask on 12 evenly spaced triplets if sharp_diff
    if input_domain == "sharp_diff" and sharp_eng is not None and len(target_frames) >= 6:
        fl_idx = np.linspace(0, len(target_frames) - 1, min(12, len(target_frames)), dtype=int)
        fl_targets = [target_frames[i] for i in sorted(set(fl_idx.tolist()))]
        fl_needed: set[int] = set()
        for ff in fl_targets:
            fp_i, fn_i = needed_pairs[ff]
            fl_needed.update((ff, fp_i, fn_i))
        fl_buf: dict[int, np.ndarray] = {}
        with VideoReader(vpath) as fl_reader:
            for f_c in sorted(fl_needed):
                fr_c = fl_reader.read_frame(f_c)
                if fr_c is not None:
                    fl_buf[f_c] = fr_c
        triplets = []
        for ff in fl_targets:
            fp_i, fn_i = needed_pairs[ff]
            if ff in fl_buf and fp_i in fl_buf and fn_i in fl_buf:
                triplets.append((fl_buf[fp_i], fl_buf[ff], fl_buf[fn_i]))
        if len(triplets) >= 4:
            sharp_eng.fit_flicker_mask(triplets)
        fl_buf.clear()

    feats_list: list[np.ndarray] = []
    phy_list: list[tuple[float, float, float, float]] = []
    cls_list: list[int] = []
    reg_list: list[np.ndarray] = []

    buf: dict[int, np.ndarray] = {}
    next_ptr = 0
    scale_pool = [(20, 20), (28, 28), (42, 32), (76, 46), (120, 58)]
    ref_scale = float(np.hypot(W, H)) / 1000.0
    n_pos = 0
    n_neg_hard = 0
    n_neg_rand = 0

    for f_cur, fr in _iter_needed_frames_fast(vpath, needed_set):
        buf[f_cur] = fr
        while next_ptr < len(target_frames):
            tf = target_frames[next_ptr]
            if input_domain == "sharp_diff":
                fp_i, fn_i = needed_pairs[tf]
                if tf not in buf or fp_i not in buf or fn_i not in buf:
                    break
                fm, fc, fp = buf[fp_i], buf[tf], buf[fn_i]
            else:
                if tf not in buf:
                    break
                fc = buf[tf]
                fm = fp = None

            gt_list = [r for r in by_frame[tf] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
            if len(gt_list) > max_pos_per_frame:
                sel_g = rng.choice(len(gt_list), size=max_pos_per_frame, replace=False)
                gt_list = [gt_list[i] for i in sel_g]
            gt_boxes = [r.box for r in gt_list]

            if input_domain == "sharp_diff":
                assert sharp_eng is not None and fm is not None and fp is not None
                props, sres = sharp_eng.propose(fm, fc, fp)
                matched_gt: set[int] = set()

                # Positives from matched sharp blobs (teaches box refinement & tight-blob distribution!)
                for mp in props:
                    if not gt_list:
                        break
                    best_gi = -1
                    best_sc = 0.0
                    mcx = 0.5 * (mp.box[0] + mp.box[2])
                    mcy = 0.5 * (mp.box[1] + mp.box[3])
                    for gi, r in enumerate(gt_list):
                        ov = bbox_iou(mp.box, r.box)
                        ctr_in = (r.xmin <= mcx <= r.xmax) and (r.ymin <= mcy <= r.ymax)
                        sc = ov + (0.15 if ctr_in else 0.0)
                        if (ov >= 0.22 or ctr_in) and sc > best_sc:
                            best_sc = sc
                            best_gi = gi
                    if best_gi >= 0:
                        r = gt_list[best_gi]
                        matched_gt.add(best_gi)
                        wb = scale_box_to_work(mp.box, sres.scale, sres.tensor_u8.shape[:2])
                        wh_o = (max(1.0, mp.box[2] - mp.box[0]), max(1.0, mp.box[3] - mp.box[1]))
                        fv = model.visual_bank.encode_crop(
                            sres.tensor_u8, wb, motion_features=mp.motion_features,
                            frame_ref_diag=ref_diag, box_wh_override=wh_o,
                        )
                        feats_list.append(fv)
                        phy_list.append(compute_box_physical_cues(sres, wb))
                        cls_list.append(DETECTOR_CLASS_TO_IDX[r.label])
                        reg_list.append(compute_box_regression_target(mp.box, r.box))
                        n_pos += 1

                # Exact moving GT boxes (also gives rare classes full representation)
                for gi, r in enumerate(gt_list):
                    wb = scale_box_to_work(r.box, sres.scale, sres.tensor_u8.shape[:2])
                    patch_s = sres.sharp_map[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])]
                    if patch_s.size == 0 or float(patch_s.max()) < max(12.0, sres.threshold * 0.85):
                        continue
                    me = float(sres.fg_norm[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])].mean())
                    ff = float((sres.fg_norm[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])] >= 0.25).mean())
                    wh_o = (float(r.width), float(r.height))
                    fv = model.visual_bank.encode_crop(
                        sres.tensor_u8, wb, motion_features=(me, ff, me * 0.5),
                        frame_ref_diag=ref_diag, box_wh_override=wh_o,
                    )
                    feats_list.append(fv)
                    phy_list.append(compute_box_physical_cues(sres, wb))
                    cls_list.append(DETECTOR_CLASS_TO_IDX[r.label])
                    reg_list.append(np.zeros(4, dtype=np.float64))
                    n_pos += 1

                    for _ in range(jitter_per_pos):
                        cx, cy = r.cx, r.cy
                        nw = max(6.0, r.width * float(np.exp(rng.uniform(-0.14, 0.14))))
                        nh = max(6.0, r.height * float(np.exp(rng.uniform(-0.14, 0.14))))
                        ncx = cx + float(rng.uniform(-0.14, 0.14)) * r.width
                        ncy = cy + float(rng.uniform(-0.14, 0.14)) * r.height
                        jbox = (
                            float(np.clip(ncx - 0.5 * nw, 0.0, W - 2.0)),
                            float(np.clip(ncy - 0.5 * nh, 0.0, H - 2.0)),
                            float(np.clip(ncx + 0.5 * nw, 2.0, W)),
                            float(np.clip(ncy + 0.5 * nh, 2.0, H)),
                        )
                        if jbox[2] <= jbox[0] + 2 or jbox[3] <= jbox[1] + 2 or bbox_iou(jbox, r.box) < 0.45:
                            continue
                        jwb = scale_box_to_work(jbox, sres.scale, sres.tensor_u8.shape[:2])
                        jfv = model.visual_bank.encode_crop(
                            sres.tensor_u8, jwb, motion_features=(me, ff, me * 0.5),
                            frame_ref_diag=ref_diag, box_wh_override=(jbox[2] - jbox[0], jbox[3] - jbox[1]),
                        )
                        feats_list.append(jfv)
                        phy_list.append(compute_box_physical_cues(sres, jwb))
                        cls_list.append(DETECTOR_CLASS_TO_IDX[r.label])
                        reg_list.append(compute_box_regression_target(jbox, r.box))
                        n_pos += 1

                # Hard motion negatives (swaying leaves, shadows, parallax clutter)
                n_hard_t = max(2, int(round(neg_per_frame * 0.65)))
                hard_added = 0
                for mp in props:
                    if hard_added >= n_hard_t:
                        break
                    if any(bbox_iou(mp.box, gb) > 0.12 for gb in gt_boxes):
                        continue
                    wb = scale_box_to_work(mp.box, sres.scale, sres.tensor_u8.shape[:2])
                    wh_o = (max(1.0, mp.box[2] - mp.box[0]), max(1.0, mp.box[3] - mp.box[1]))
                    fv = model.visual_bank.encode_crop(
                        sres.tensor_u8, wb, motion_features=mp.motion_features,
                        frame_ref_diag=ref_diag, box_wh_override=wh_o,
                    )
                    feats_list.append(fv)
                    phy_list.append(compute_box_physical_cues(sres, wb))
                    cls_list.append(0)
                    reg_list.append(np.zeros(4, dtype=np.float64))
                    hard_added += 1
                    n_neg_hard += 1

                # Random background negatives
                n_rand_t = max(1, neg_per_frame - hard_added)
                rand_added = 0
                attempts = 0
                while rand_added < n_rand_t and attempts < n_rand_t * 6:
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
                    wb = scale_box_to_work(rbox, sres.scale, sres.tensor_u8.shape[:2])
                    patch_fg = sres.fg_norm[int(wb[1]) : int(wb[3]), int(wb[0]) : int(wb[2])]
                    me = float(patch_fg.mean()) if patch_fg.size else 0.0
                    ff = float((patch_fg >= 0.25).mean()) if patch_fg.size else 0.0
                    fv = model.visual_bank.encode_crop(
                        sres.tensor_u8, wb, motion_features=(me, ff, 0.0),
                        frame_ref_diag=ref_diag, box_wh_override=(float(bw), float(bh)),
                    )
                    feats_list.append(fv)
                    phy_list.append(compute_box_physical_cues(sres, wb))
                    cls_list.append(0)
                    reg_list.append(np.zeros(4, dtype=np.float64))
                    rand_added += 1
                    n_neg_rand += 1
            else:
                # RGB / color-invariant preprocessed appearance domain
                proc = preprocess_frame(fc, method=prep)
                for r in gt_list:
                    fv = model.visual_bank.encode_crop(proc, r.box, motion_features=None, frame_ref_diag=ref_diag)
                    feats_list.append(fv)
                    phy_list.append((0.65, 0.5, 0.5, 1.0))
                    cls_list.append(DETECTOR_CLASS_TO_IDX[r.label])
                    reg_list.append(np.zeros(4, dtype=np.float64))
                    n_pos += 1
                rand_added = 0
                attempts = 0
                while rand_added < neg_per_frame and attempts < neg_per_frame * 6:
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
                    fv = model.visual_bank.encode_crop(proc, rbox, motion_features=None, frame_ref_diag=ref_diag)
                    feats_list.append(fv)
                    phy_list.append((0.65, 0.5, 0.5, 1.0))
                    cls_list.append(0)
                    reg_list.append(np.zeros(4, dtype=np.float64))
                    rand_added += 1
                    n_neg_rand += 1

            # Evict buffered frames no longer needed
            for old_k in [k for k in list(buf.keys()) if last_use.get(k, -1) <= tf]:
                buf.pop(old_k, None)
            next_ptr += 1

    ticks_delta = int(model.os.core.ticks) - ticks_before
    audit_delta = {
        k: int(v) - int(audit_before.get(k, 0))
        for k, v in model.os.core.audit.items()
        if int(v) - int(audit_before.get(k, 0)) > 0
    }
    return {
        "video_key": vkey,
        "video_idx": vid_idx,
        "frames_sampled": len(target_frames),
        "n_pos": n_pos,
        "n_neg_hard": n_neg_hard,
        "n_neg_rand": n_neg_rand,
        "X_feats": np.asarray(feats_list, dtype=np.float32) if feats_list else np.zeros((0, model.visual_bank.feature_dim), dtype=np.float32),
        "X_phy": np.asarray(phy_list, dtype=np.float32) if phy_list else np.zeros((0, 4), dtype=np.float32),
        "y_cls": np.asarray(cls_list, dtype=np.int16) if cls_list else np.zeros((0,), dtype=np.int16),
        "y_reg": np.asarray(reg_list, dtype=np.float32) if reg_list else np.zeros((0, 4), dtype=np.float32),
        "kin_X": kin_X,
        "kin_Y": kin_Y,
        "kin_C": kin_C,
        "ticks_delta": ticks_delta,
        "audit_delta": audit_delta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Public Parallel Feature Extraction & Scalable Model Education API
# ---------------------------------------------------------------------------

def extract_features_parallel_1fps(
    entries: Sequence[SDDVideoEntry],
    *,
    cfg: ParallelEducateConfig | None = None,
    cache_npz_path: str | Path | None = None,
) -> dict:
    """Extract live Syn²Pre features at 1 FPS across all ``entries`` in parallel.

    Returns a dictionary containing stacked arrays + ``video_ids`` (so subsets
    of 5 / 20 / 45 videos can be educated instantaneously without re-decoding!)
    plus the educated ``patch_bank_dump``, ``ref_diag``, and exact ``syn2pre_ticks``.
    """
    c = cfg or ParallelEducateConfig()
    valid = [e for e in entries if e.annotations_path is not None and e.annotations_path.exists()]
    if not valid:
        raise ValueError("No valid SDD entries provided")

    t0 = time.perf_counter()
    nw = max(1, min(int(c.n_workers), os.cpu_count() or 1, len(valid)))

    # Pass 1: Parallel crop sampling for shared Syn²Pre patch bank
    p1_tasks = [
        {
            "video_path": str(e.video_path),
            "annotations_path": str(e.annotations_path),
            "input_domain": c.input_domain,
            "preprocess_method": c.preprocess_method,
            "work_max_dim": c.work_max_dim,
        }
        for e in valid
    ]
    if nw > 1:
        with ProcessPoolExecutor(max_workers=nw) as pool:
            p1_res = list(pool.map(_pass1_collect_crops_worker, p1_tasks))
    else:
        p1_res = [_pass1_collect_crops_worker(t) for t in p1_tasks]

    bank_crops: list[np.ndarray] = []
    diags: list[float] = []
    fps_list: list[float] = []
    for r in p1_res:
        bank_crops.extend([cr.astype(np.float64) for cr in r["crops"]])
        if r["diag"] > 0:
            diags.append(float(r["diag"]))
        fps_list.append(float(r["fps"]))

    ref_diag = float(np.median(diags)) if diags else 2360.0
    med_fps = float(np.median(fps_list)) if fps_list else 30.0

    # Educate shared Syn²Pre visual patch bank on coordinator
    coord_model = Syn2PreSDDModel(
        kernel_mode=c.kernel_mode,
        input_domain=c.input_domain,
        n_learned_filters=c.n_learned_filters,
    )
    coord_model.visual_bank.educate_patch_bank(bank_crops, seed=c.seed)
    pb_dump = coord_model.os.instructions[coord_model.visual_bank.patch_bank_name].dump()
    p1_ticks = int(coord_model.os.core.ticks)
    p1_elapsed = time.perf_counter() - t0
    print(
        f"[Parallel 1FPS] Pass 1 done in {p1_elapsed:.1f}s: {len(valid)} videos, "
        f"{len(bank_crops)} bank crops, ref_diag={ref_diag:.1f} (workers={nw})",
        flush=True,
    )

    # Pass 2: Parallel full 1-FPS feature extraction across all videos
    t2 = time.perf_counter()
    p2_tasks = [
        {
            "video_key": e.key,
            "video_idx": i,
            "video_path": str(e.video_path),
            "annotations_path": str(e.annotations_path),
            "input_domain": c.input_domain,
            "preprocess_method": c.preprocess_method,
            "sample_fps": c.sample_fps,
            "max_frames_per_video": c.max_frames_per_video,
            "work_max_dim": c.work_max_dim,
            "jitter_per_positive": c.jitter_per_positive,
            "negatives_per_frame": c.negatives_per_frame,
            "max_positives_per_frame": c.max_positives_per_frame,
            "ref_diag": ref_diag,
            "n_learned_filters": c.n_learned_filters,
            "patch_bank_dump": pb_dump,
            "seed": c.seed,
        }
        for i, e in enumerate(valid)
    ]

    p2_res: list[dict] = []
    if nw > 1:
        with ProcessPoolExecutor(max_workers=nw) as pool:
            for done_i, res in enumerate(pool.map(_pass2_extract_video_worker, p2_tasks), start=1):
                p2_res.append(res)
                if done_i % 5 == 0 or done_i == len(valid):
                    print(
                        f"  [Parallel 1FPS] {done_i}/{len(valid)} videos done "
                        f"(last: {res['video_key']}, {res['frames_sampled']} fr, "
                        f"{len(res['y_cls']):,} samples in {res['elapsed_sec']:.1f}s)",
                        flush=True,
                    )
    else:
        for done_i, t in enumerate(p2_tasks, start=1):
            res = _pass2_extract_video_worker(t)
            p2_res.append(res)

    X_list, P_list, C_list, R_list, V_list = [], [], [], [], []
    KX_list, KY_list, KC_list, KV_list = [], [], [], []
    total_frames_sampled = 0
    total_ticks = p1_ticks
    audit_tot: dict[str, int] = {k: int(v) for k, v in coord_model.os.core.audit.items()}
    video_keys = [e.key for e in valid]

    for r in p2_res:
        total_frames_sampled += int(r["frames_sampled"])
        total_ticks += int(r["ticks_delta"])
        for k, v in r["audit_delta"].items():
            audit_tot[k] = audit_tot.get(k, 0) + int(v)
        n_s = len(r["y_cls"])
        if n_s > 0:
            X_list.append(r["X_feats"])
            P_list.append(r["X_phy"])
            C_list.append(r["y_cls"])
            R_list.append(r["y_reg"])
            V_list.append(np.full(n_s, int(r["video_idx"]), dtype=np.int16))
        n_k = len(r["kin_C"])
        if n_k > 0:
            KX_list.append(r["kin_X"])
            KY_list.append(r["kin_Y"])
            KC_list.append(r["kin_C"])
            KV_list.append(np.full(n_k, int(r["video_idx"]), dtype=np.int16))

    bundle = {
        "video_keys": video_keys,
        "input_domain": c.input_domain,
        "preprocess_method": c.preprocess_method,
        "sample_fps": c.sample_fps,
        "ref_diag": ref_diag,
        "fps": med_fps,
        "n_learned_filters": c.n_learned_filters,
        "patch_bank_dump": pb_dump,
        "X_feats": np.vstack(X_list) if X_list else np.zeros((0, coord_model.visual_bank.feature_dim), dtype=np.float32),
        "X_phy": np.vstack(P_list) if P_list else np.zeros((0, 4), dtype=np.float32),
        "y_cls": np.concatenate(C_list) if C_list else np.zeros((0,), dtype=np.int16),
        "y_reg": np.vstack(R_list) if R_list else np.zeros((0, 4), dtype=np.float32),
        "video_ids": np.concatenate(V_list) if V_list else np.zeros((0,), dtype=np.int16),
        "kin_X": np.vstack(KX_list) if KX_list else np.zeros((0, 38), dtype=np.float32),
        "kin_Y": np.vstack(KY_list) if KY_list else np.zeros((0, len(CLASS_NAMES) + 1), dtype=np.float32),
        "kin_C": np.concatenate(KC_list) if KC_list else np.zeros((0,), dtype=np.int16),
        "kin_video_ids": np.concatenate(KV_list) if KV_list else np.zeros((0,), dtype=np.int16),
        "total_frames_sampled": total_frames_sampled,
        "extraction_ticks": total_ticks,
        "extraction_audit": audit_tot,
        "n_workers": nw,
        "pass1_sec": round(p1_elapsed, 2),
        "pass2_sec": round(time.perf_counter() - t2, 2),
        "total_extract_sec": round(time.perf_counter() - t0, 2),
    }

    if cache_npz_path is not None:
        cp = Path(cache_npz_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        import json

        meta = {
            k: bundle[k]
            for k in (
                "video_keys", "input_domain", "preprocess_method", "sample_fps",
                "ref_diag", "fps", "n_learned_filters", "patch_bank_dump",
                "total_frames_sampled", "extraction_ticks", "extraction_audit",
                "n_workers", "pass1_sec", "pass2_sec", "total_extract_sec",
            )
        }
        np.savez_compressed(
            cp,
            X_feats=bundle["X_feats"],
            X_phy=bundle["X_phy"],
            y_cls=bundle["y_cls"],
            y_reg=bundle["y_reg"],
            video_ids=bundle["video_ids"],
            kin_X=bundle["kin_X"],
            kin_Y=bundle["kin_Y"],
            kin_C=bundle["kin_C"],
            kin_video_ids=bundle["kin_video_ids"],
        )
        cp.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return bundle


def load_extracted_1fps_cache(cache_npz_path: str | Path) -> dict:
    """Reload a cached parallel 1-FPS extraction bundle from disk."""
    import json

    cp = Path(cache_npz_path)
    meta = json.loads(cp.with_suffix(".meta.json").read_text(encoding="utf-8"))
    npz = np.load(cp)
    for k in npz.files:
        meta[k] = npz[k]
    return meta


def educate_model_from_extracted(
    bundle: dict,
    *,
    video_indices: Sequence[int] | None = None,
    max_visual_witnesses: int = 2000,
    max_gate_witnesses: int = 1200,
    max_kinematic_witnesses: int = 1200,
    max_consolidate_per_class: int = 16000,
    kernel_mode: str = "compat",
    visual_t0: float = 1.2,
    kinematic_t0: float = 1.0,
    seed: int = 42,
) -> tuple[Syn2PreSDDModel, dict]:
    """Educate a ``Syn2PreSDDModel`` from a pre-extracted 1-FPS feature bundle (or video subset)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    X_f = bundle["X_feats"]
    X_p = bundle["X_phy"]
    y_c = bundle["y_cls"]
    y_r = bundle["y_reg"]
    v_ids = bundle["video_ids"]

    kX = bundle["kin_X"]
    kY = bundle["kin_Y"]
    kC = bundle["kin_C"]
    kV = bundle["kin_video_ids"]

    if video_indices is not None:
        vset = set(int(i) for i in video_indices)
        mask = np.isin(v_ids, list(vset))
        X_f, X_p, y_c, y_r = X_f[mask], X_p[mask], y_c[mask], y_r[mask]
        kmask = np.isin(kV, list(vset))
        kX, kY, kC = kX[kmask], kY[kmask], kC[kmask]
        used_keys = [bundle["video_keys"][i] for i in sorted(vset) if 0 <= i < len(bundle["video_keys"])]
    else:
        used_keys = list(bundle["video_keys"])

    # Stratified cap strictly for prototype-consolidation runtime (preserves all rare classes 100%!)
    keep_idx_parts = []
    for c in sorted(set(y_c.tolist())):
        ci = np.flatnonzero(y_c == c)
        if len(ci) > max_consolidate_per_class:
            keep_idx_parts.append(rng.choice(ci, size=max_consolidate_per_class, replace=False))
        else:
            keep_idx_parts.append(ci)
    sel = np.sort(np.concatenate(keep_idx_parts))
    X_use = X_f[sel].astype(np.float64)
    P_use = X_p[sel].astype(np.float64)
    C_use = y_c[sel].astype(int)
    R_use = y_r[sel].astype(np.float64)

    model = Syn2PreSDDModel(
        kernel_mode=kernel_mode,
        input_domain=bundle["input_domain"],
        visual_t0=visual_t0,
        kinematic_t0=kinematic_t0,
        n_learned_filters=int(bundle["n_learned_filters"]),
        enable_box_refinement=True,
    )
    model.ref_diag = float(bundle["ref_diag"])
    model.metadata["preprocess_method"] = bundle["preprocess_method"]
    model.metadata["sample_fps"] = float(bundle["sample_fps"])
    model.metadata["n_train_videos"] = len(used_keys)
    model.metadata["n_raw_samples_pool"] = int(len(y_c))
    model.os.install(Instruction.load(bundle["patch_bank_dump"]))

    vis_info = model.educate_visual(
        X_use,
        C_use,
        R_use,
        max_witnesses=max_visual_witnesses,
        seed=seed,
    )
    gate_info = model.educate_objectness_gate(
        X_use,
        P_use,
        (C_use > 0).astype(int),
        max_witnesses=max_gate_witnesses,
        seed=seed,
    )

    # Educate kinematic instruction directly from pre-extracted kinematic windows
    from .syn2pre_models import FeatureStandardizer

    if len(kX) > 0:
        kX64 = kX.astype(np.float64)
        kY64 = kY.astype(np.float64)
        k_weights = np.ones(kX64.shape[1], dtype=np.float64)
        k_weights[-2:] = 0.75
        model.kinematic_scaler = FeatureStandardizer.fit(kX64, weights=k_weights)
        n_rel = KIN_SEQ_LEN - 1
        for pair_i in range(2 * n_rel):
            c0 = 2 * pair_i
            iso_s = float(np.hypot(model.kinematic_scaler.std[c0], model.kinematic_scaler.std[c0 + 1]) / np.sqrt(2.0))
            model.kinematic_scaler.std[c0] = max(iso_s, 1e-3)
            model.kinematic_scaler.std[c0 + 1] = max(iso_s, 1e-3)
        kX_std = model.kinematic_scaler.transform(kX64)
        if len(kX_std) > max_kinematic_witnesses:
            chosen = []
            present = sorted(set(kC.tolist()))
            per_c = max(10, max_kinematic_witnesses // len(present))
            for c_id in present:
                ci = np.flatnonzero(kC == c_id)
                chosen.append(rng.choice(ci, size=per_c, replace=False) if len(ci) > per_c else ci)
            ksel = np.concatenate(chosen)
            kX_std, kY64 = kX_std[ksel], kY64[ksel]
        kin_instr = Instruction(
            name=model.KINEMATIC_INSTR_NAME,
            minus=kX_std,
            plus=kY64,
            symbols=[f"kin_{i}" for i in range(len(kX_std))],
            provenance={"role": "sdd_kinematic_tracker_1fps", "dt": KIN_DT, "seq_len": KIN_SEQ_LEN},
        )
        model.os.install(kin_instr)
        model.metadata["kinematic_witnesses"] = int(len(kX_std))
        model.metadata["kinematic_dt"] = float(KIN_DT)
        kin_info = {"witnesses": int(len(kX_std)), "dt": float(KIN_DT)}
    else:
        kin_info = model._install_default_kinematic_priors()

    elapsed = time.perf_counter() - t0
    raw_class_dist = {ALL_DETECTOR_CLASSES[c]: int(np.sum(y_c == c)) for c in sorted(set(y_c.tolist()))}
    summary = {
        "n_videos": len(used_keys),
        "videos_used": used_keys,
        "input_domain": bundle["input_domain"],
        "preprocess_method": bundle["preprocess_method"],
        "sample_fps": float(bundle["sample_fps"]),
        "raw_samples_pool": int(len(y_c)),
        "raw_class_distribution": raw_class_dist,
        "samples_consolidated": int(len(C_use)),
        "visual_instruction": vis_info,
        "objectness_gate": gate_info,
        "kinematic_instruction": kin_info,
        "consolidate_elapsed_sec": round(elapsed, 2),
        "syn2pre_audit": audit_snapshot(model.os),
        "forbidden_neural_modules": verify_no_neural_libraries(),
    }
    return model, summary


__all__ = [
    "ParallelEducateConfig",
    "extract_features_parallel_1fps",
    "load_extracted_1fps_cache",
    "educate_model_from_extracted",
]
