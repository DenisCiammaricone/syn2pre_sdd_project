"""Educazione parallela (12 core) di ConvBBoxRefiner su 24 video TRAIN (zero data leakage).

Tutti i 24 video provengono strettamente da `01_trajectory_reasoning/results/sdd_processed_meta.json`
-> `video_assignments.train` (6/6 scene di train, ZERO video di `val`, `test`, `little`, `quad`).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

PROJ_DIR = Path(__file__).resolve().parent
SDD_ROOT = PROJ_DIR.parents[1] / "SDD"
WORKSPACE_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "synpre" / "core.py").is_file()), PROJ_DIR.parents[2])
for _p in (WORKSPACE_ROOT, PROJ_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from synpre.core import Instruction  # noqa: E402
from synpre.os import BipolarOS  # noqa: E402
from src.conv_bbox_refiner import (  # noqa: E402
    ConvBBoxRefiner,
    _build_conv_bank,
    _extract_canonical_4side_strips,
    _extract_conv_heatmap,
    _extract_conv_sep,
    _extract_grid_descriptors,
    _l2_normalize_rows,
    _side_targets,
    _standardize_fit,
    compute_border_shadow_cues,
    compute_box_target,
)
from src.sdd_format import CLASS_TO_IDX, discover_sdd_videos, group_by_frame, read_annotations  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.video_io import VideoReader  # noqa: E402


TRAIN_24: tuple[str, ...] = (
    # bookstore (4)
    "bookstore/video0", "bookstore/video1", "bookstore/video4", "bookstore/video5",
    # coupa (1 - only coupa video in train!)
    "coupa/video3",
    # deathCircle (4)
    "deathCircle/video0", "deathCircle/video1", "deathCircle/video2", "deathCircle/video4",
    # gates (5)
    "gates/video0", "gates/video3", "gates/video5", "gates/video6", "gates/video8",
    # hyang (6)
    "hyang/video2", "hyang/video4", "hyang/video7", "hyang/video10", "hyang/video11", "hyang/video14",
    # nexus (4)
    "nexus/video0", "nexus/video1", "nexus/video4", "nexus/video8",
)


def _worker_extract_conv(args: tuple) -> dict:
    """Worker: collects perturbed real proposals and computes live BipolarOS conv features."""
    vi, vkey, video_path, ann_path, frames_per_video, max_per_frame, seed = args
    rng = np.random.default_rng(seed + vi * 97)
    shadow_ang = np.deg2rad(35.0 + 18.0 * (vi % 3))
    sdx_u, sdy_u = float(np.cos(shadow_ang)), float(np.sin(shadow_ang))

    os_w = BipolarOS()
    _build_conv_bank(os_w)

    rows = read_annotations(Path(ann_path), keep_lost=False)
    by_f = group_by_frame(rows, include_lost=False)

    cues_l, sep_l, sides_l, descs_l = [], [], [], []
    cell_labels_l = []  # (49,) int: 0=bg, 1=shadow, 2=obj
    y_box_l, y_side_l, is_sh_l, scene_l = [], [], [], []
    scene = vkey.split("/")[0]
    grid_n = 7
    cs_hm = 1.65

    with VideoReader(video_path) as vr:
        W, H = vr.meta.width, vr.meta.height
        total_v = int(vr.meta.frame_count)
        avail = sorted(f for f in by_f if 0 <= f < total_v) if total_v > 0 else sorted(by_f.keys())
        if avail:
            pick_idx = np.linspace(0, len(avail) - 1, min(frames_per_video, len(avail)), dtype=int)
            for fidx in [avail[i] for i in sorted(set(pick_idx.tolist()))]:
                fr = vr.read_frame(fidx)
                if fr is None:
                    continue
                gts = [r for r in by_f[fidx] if r.lost == 0 and r.occluded == 0 and r.label in CLASS_TO_IDX]
                if not gts:
                    continue
                if len(gts) > max_per_frame:
                    sel = rng.choice(len(gts), size=max_per_frame, replace=False)
                    gts = [gts[i] for i in sel]
                for r in gts:
                    gb = tuple(float(v) for v in r.box)
                    gw, gh = max(6.0, gb[2] - gb[0]), max(6.0, gb[3] - gb[1])
                    gcx, gcy = 0.5 * (gb[0] + gb[2]), 0.5 * (gb[1] + gb[3])
                    is_sh = bool(rng.random() < 0.50)
                    if is_sh:
                        ext = float(rng.uniform(0.28, 0.65))
                        x1 = gb[0] + float(rng.uniform(-0.12, 0.08)) * gw
                        y1 = gb[1] + float(rng.uniform(-0.12, 0.08)) * gh
                        x2 = gb[2] + ext * sdx_u * gw + float(rng.uniform(-0.08, 0.12)) * gw
                        y2 = gb[3] + ext * sdy_u * gh + float(rng.uniform(-0.08, 0.12)) * gh
                    else:
                        sx = float(rng.uniform(0.76, 1.36))
                        sy = float(rng.uniform(0.76, 1.36))
                        dx = float(rng.uniform(-0.26, 0.26)) * gw
                        dy = float(rng.uniform(-0.26, 0.26)) * gh
                        x1, y1 = gcx + dx - 0.5 * gw * sx, gcy + dy - 0.5 * gh * sy
                        x2, y2 = gcx + dx + 0.5 * gw * sx, gcy + dy + 0.5 * gh * sy
                    px1 = float(np.clip(x1, 0.0, max(0.0, W - 4.0)))
                    py1 = float(np.clip(y1, 0.0, max(0.0, H - 4.0)))
                    px2 = float(np.clip(x2, px1 + 4.0, float(W)))
                    py2 = float(np.clip(y2, py1 + 4.0, float(H)))
                    pb = (px1, py1, px2, py2)

                    cues_l.append(compute_border_shadow_cues(fr, pb))
                    sep_l.append(_extract_conv_sep(os_w, fr, pb))
                    sides_l.append(_extract_canonical_4side_strips(os_w, fr, pb))
                    desc, _ = _extract_grid_descriptors(fr, pb, context_scale=cs_hm, grid_n=grid_n)
                    descs_l.append(desc)

                    pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                    ew = max(4.0, pb[2] - pb[0]) * cs_hm
                    eh = max(4.0, pb[3] - pb[1]) * cs_hm
                    x0, y0 = pcx - 0.5 * ew, pcy - 0.5 * eh
                    clbl = np.zeros((grid_n, grid_n), dtype=np.int8)
                    for rr in range(grid_n):
                        for cc in range(grid_n):
                            wx = x0 + (cc + 0.5) / grid_n * ew
                            wy = y0 + (rr + 0.5) / grid_n * eh
                            if (gb[0] <= wx <= gb[2]) and (gb[1] <= wy <= gb[3]):
                                clbl[rr, cc] = 2
                            elif (pb[0] <= wx <= pb[2]) and (pb[1] <= wy <= pb[3]):
                                clbl[rr, cc] = 1
                    cell_labels_l.append(clbl)
                    y_box_l.append(compute_box_target(pb, gb))
                    y_side_l.append(_side_targets(pb, gb))
                    is_sh_l.append(1 if is_sh else 0)
                    scene_l.append(scene)

    return {
        "vkey": vkey,
        "n": len(cues_l),
        "cues": np.asarray(cues_l, dtype=np.float64),
        "sep": np.asarray(sep_l, dtype=np.float64),
        "sides": np.asarray(sides_l, dtype=np.float64),
        "descs": np.asarray(descs_l, dtype=np.float64),
        "cell_labels": np.asarray(cell_labels_l, dtype=np.int8),
        "y_box": np.asarray(y_box_l, dtype=np.float64),
        "y_side": np.asarray(y_side_l, dtype=np.float64),
        "is_sh": np.asarray(is_sh_l, dtype=np.int8),
        "scenes": scene_l,
        "ticks": int(os_w.core.ticks),
    }


def _stratified_pick(scenes: list[str], is_sh: np.ndarray, budget: int, rng: np.random.Generator) -> np.ndarray:
    n = len(scenes)
    if n <= budget:
        return np.arange(n)
    groups: dict[tuple[str, int], list[int]] = {}
    for i, (sc, sh) in enumerate(zip(scenes, is_sh.tolist())):
        groups.setdefault((sc, int(sh)), []).append(i)
    per_g = max(1, budget // len(groups))
    sel = []
    leftovers = []
    for k in sorted(groups.keys()):
        idxs = np.asarray(groups[k], dtype=int)
        rng.shuffle(idxs)
        sel.extend(idxs[:per_g].tolist())
        leftovers.extend(idxs[per_g:].tolist())
    if len(sel) < budget and leftovers:
        need = min(budget - len(sel), len(leftovers))
        rng.shuffle(leftovers)
        sel.extend(leftovers[:need])
    return np.asarray(sorted(sel[:budget]), dtype=int)


def main() -> None:
    t0 = time.perf_counter()
    # Sanity: assert ZERO overlap with 01_trajectory_reasoning val/test!
    meta = json.loads((PROJ_DIR.parent / "01_trajectory_reasoning" / "results" / "sdd_processed_meta.json").read_text())
    forbidden_vids = set(meta["video_assignments"]["val"]) | set(meta["video_assignments"]["test"])
    overlap = set(TRAIN_24) & forbidden_vids
    assert not overlap, f"DATA LEAKAGE detected: {overlap}"

    entries_map = {e.key: e for e in discover_sdd_videos(SDD_ROOT)}
    tasks = []
    for vi, vk in enumerate(TRAIN_24):
        e = entries_map[vk]
        tasks.append((vi, vk, str(e.video_path), str(e.annotations_path), 8, 10, 42))

    print(f"[ConvRefiner-24] Extracting from {len(tasks)} TRAIN videos on 12 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        parts = list(ex.map(_worker_extract_conv, tasks))

    worker_ticks = sum(p["ticks"] for p in parts)
    parts = [p for p in parts if p["n"] > 0]
    cues = np.vstack([p["cues"] for p in parts])
    sep = np.vstack([p["sep"] for p in parts])
    sides = np.vstack([p["sides"] for p in parts])
    descs = np.vstack([p["descs"] for p in parts])          # (N, 7, 7, 12)
    cell_labels = np.vstack([p["cell_labels"] for p in parts])
    y_box = np.vstack([p["y_box"] for p in parts])
    y_side = np.vstack([p["y_side"] for p in parts])
    is_sh = np.concatenate([p["is_sh"] for p in parts])
    scenes = [s for p in parts for s in p["scenes"]]
    print(f"[ConvRefiner-24] Extracted {len(cues)} proposals ({worker_ticks:,} worker ticks) in {time.perf_counter()-t0:.1f}s", flush=True)

    rng = np.random.default_rng(42)
    ref = ConvBBoxRefiner()
    ref.os = BipolarOS()
    _build_conv_bank(ref.os)

    # 1. Fit shared 7x7 conv_obj_shadow instruction (150 witnesses per class -> 450 total)
    flat_d = descs.reshape(-1, 12)
    flat_y = cell_labels.reshape(-1)
    _, hm_mu, hm_sd = _standardize_fit(flat_d)

    def _pick_cls(c_id: int, k: int = 150) -> np.ndarray:
        arr = flat_d[flat_y == c_id]
        if len(arr) > k:
            arr = arr[rng.choice(len(arr), size=k, replace=False)]
        return _l2_normalize_rows((arr - hm_mu) / hm_sd)

    S_bg, S_sh, S_obj = _pick_cls(0), _pick_cls(1), _pick_cls(2)
    M_hm = np.vstack([S_bg, S_sh, S_obj])
    y_hm = np.concatenate([np.zeros(len(S_bg), int), np.ones(len(S_sh), int), np.full(len(S_obj), 2, int)])
    P_hm = np.zeros((len(M_hm), 3), dtype=np.float64)
    P_hm[np.arange(len(M_hm)), y_hm] = 1.0
    mass_hm = np.concatenate([
        np.full(len(S_bg), 1.0 / max(len(S_bg), 1)),
        np.full(len(S_sh), 1.0 / max(len(S_sh), 1)),
        np.full(len(S_obj), 1.0 / max(len(S_obj), 1)),
    ])
    ref.os.install(Instruction("conv_obj_shadow", M_hm, P_hm, [f"p_{i}" for i in range(len(M_hm))], mass=mass_hm))

    # 2. Compute heatmap summary features from pre-extracted cell descriptors through live BipolarOS!
    grid_n, cs_hm = 7, 1.65
    lin = np.linspace(-0.5 * cs_hm + 0.5 * cs_hm / grid_n, 0.5 * cs_hm - 0.5 * cs_hm / grid_n, grid_n)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    coords = np.stack([xx, yy], axis=-1)

    hm_feats = np.empty((len(descs), 43), dtype=np.float64)
    for idx in range(len(descs)):
        fz = _l2_normalize_rows((descs[idx].reshape(-1, 12) - hm_mu) / hm_sd)
        probs = np.empty((49, 3), dtype=np.float64)
        for ci in range(49):
            r = ref.os.execute("conv_obj_shadow", minus=fz[ci].tolist(), temperature=0.08, mode="exact")
            p = np.clip(np.asarray(r["plus"], dtype=np.float64), 0.0, 1.0)
            s = float(p.sum())
            probs[ci] = p / s if s > 1e-12 else np.array([1 / 3, 1 / 3, 1 / 3])
        h_bg, h_sh, h_obj = probs[:, 0].reshape(7, 7), probs[:, 1].reshape(7, 7), probs[:, 2].reshape(7, 7)
        sc = np.clip(h_obj - 0.55 * h_sh, 0.0, 1.0)
        w = sc ** 2 + 1e-6
        cx_e = float((coords[..., 0] * w).sum() / w.sum())
        cy_e = float((coords[..., 1] * w).sum() / w.sum())
        sx_e = float(np.sqrt((((coords[..., 0] - cx_e) ** 2) * w).sum() / w.sum()))
        sy_e = float(np.sqrt((((coords[..., 1] - cy_e) ** 2) * w).sum() / w.sum()))
        dd = np.asarray([np.clip(cx_e, -0.5, 0.5), np.clip(cy_e, -0.5, 0.5),
                         np.log(float(np.clip(sx_e / 0.289, 0.55, 1.65))),
                         np.log(float(np.clip(sy_e / 0.289, 0.55, 1.65)))])
        ws = h_sh ** 2 + 1e-6
        sh_cx = float((coords[..., 0] * ws).sum() / ws.sum())
        sh_cy = float((coords[..., 1] * ws).sum() / ws.sum())
        hm_feats[idx] = np.concatenate([
            dd,
            np.array([
                float(h_obj.mean()), float(h_sh.mean()), float(h_bg.mean()),
                sh_cx, sh_cy, sh_cx - cx_e, sh_cy - cy_e,
                float(h_obj[:, :3].mean() - h_obj[:, 4:].mean()),
                float(h_obj[:3, :].mean() - h_obj[4:, :].mean()),
                float(h_sh[:, :3].mean() - h_sh[:, 4:].mean()),
                float(h_sh[:3, :].mean() - h_sh[4:, :].mean()),
            ]),
            h_obj.mean(axis=0), h_obj.mean(axis=1),
            h_sh.mean(axis=0), h_sh.mean(axis=1),
        ])

    # 3. Standardize on ALL 24-video samples, then stratified-cap witnesses for fast inference!
    Z_cue, mu_cue, sd_cue = _standardize_fit(cues)
    Z_sep, mu_sep, sd_sep = _standardize_fit(sep)
    Z_hm, mu_hm, sd_hm = _standardize_fit(hm_feats)
    D_side = sides.shape[2]
    Z_sf, mu_side, sd_side = _standardize_fit(sides.reshape(-1, D_side))
    y_sf_all = y_side.reshape(-1, 1)

    sel_box = _stratified_pick(scenes, is_sh, budget=900, rng=rng)
    scenes_side = [s for s in scenes for _ in range(4)]
    is_sh_side = np.repeat(is_sh, 4)
    sel_side = _stratified_pick(scenes_side, is_sh_side, budget=2000, rng=rng)

    Str_cue = _l2_normalize_rows(Z_cue[sel_box])
    Str_sep = _l2_normalize_rows(Z_sep[sel_box])
    Str_hm = _l2_normalize_rows(Z_hm[sel_box])
    w3 = 1.0 / np.sqrt(3.0)
    M_3s = np.hstack([w3 * Str_cue, w3 * Str_sep, w3 * Str_hm])
    Y_sel = y_box[sel_box]
    y_sh_sel = is_sh[sel_box].astype(np.float64).reshape(-1, 1)

    Str_sf = _l2_normalize_rows(Z_sf[sel_side])
    Y_sf = y_sf_all[sel_side]

    ref.os.install(Instruction("reg_cue", Str_cue, Y_sel, [f"b_{i}" for i in range(len(sel_box))]))
    ref.os.install(Instruction("reg_3s", M_3s, Y_sel, [f"b_{i}" for i in range(len(sel_box))]))
    ref.os.install(Instruction("reg_conv_side", Str_sf, Y_sf, [f"s_{i}" for i in range(len(sel_side))]))
    ref.os.install(Instruction("clf_shadow_gate", M_3s, y_sh_sel, [f"b_{i}" for i in range(len(sel_box))]))

    ref.stats = {
        "hm_mu": hm_mu, "hm_sd": hm_sd,
        "mu_cue": mu_cue, "sd_cue": sd_cue,
        "mu_sep": mu_sep, "sd_sep": sd_sep,
        "mu_hm": mu_hm, "sd_hm": sd_hm,
        "mu_side": mu_side, "sd_side": sd_side,
    }
    ref.is_fitted = True

    out_p = PROJ_DIR / "checkpoints" / "conv_bbox_refiner_sdd_24vid.json"
    ref.save(out_p)
    forbidden = verify_no_neural_libraries()
    assert forbidden == [], f"Forbidden neural libs detected: {forbidden}"

    print(
        f"[OK] Saved {out_p} ({out_p.stat().st_size / 1024:.1f} KB) | "
        f"extracted={len(cues)} boxes, W_box={len(sel_box)}, W_side={len(sel_side)} | "
        f"elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
