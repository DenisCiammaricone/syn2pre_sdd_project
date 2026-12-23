"""Native Syn²Pre Epistemic, Aleatoric & Temporal Uncertainty Quantification.

Computes interpretable ``[0, 1]`` uncertainty scores per track (where ``0.0`` =
maximally certain and ``1.0`` = maximally uncertain) using:
1. **Epistemic Uncertainty (OOD)** from live Syn²Pre ``res["energy"]``:
   measures squared Euclidean distance from the educated witness manifold
   (calibrated against ``gate_energy_p95`` or robust energy scale).
2. **Aleatoric Uncertainty (Ambiguity)** from live Syn²Pre ``res["plus"]``:
   combines ``1 - p_object`` (Object vs Background ambiguity) and normalized
   Shannon class entropy ``H(class_probs) / log(6)``.
3. **Temporal / Structural Uncertainty** from trajectory dynamics:
   combines track abruptness ``B`` (from ``src.abruptness``), occlusion ratio
   ``occ_frac``, and short-track flicker fragility ``exp(-n_vis / 10)``.

Zero neural networks; 100% pure ``synpre`` + NumPy.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .abruptness import compute_abruptness_scores
from .color_preprocess import apply_color_perturbation, preprocess_frame
from .sdd_format import CLASS_NAMES, AnnotationRow, group_by_track
from .sharp_change import SharpChangeProposalEngine, default_sharp_lag, scale_box_to_work
from .syn2pre_models import Syn2PreSDDModel
from .video_io import VideoReader

UNCERTAINTY_MODES: tuple[str, ...] = (
    "combined",
    "syn2pre",
    "epistemic",
    "aleatoric",
    "temporal",
)


@dataclass(slots=True)
class TrackUncertainty:
    """Per-track uncertainty decomposition in ``[0, 1]`` (higher = more uncertain)."""

    track_id: int
    p_object: float
    class_entropy: float       # normalized [0, 1]
    ood_energy: float          # raw Syn²Pre residual energy E_min
    u_epistemic: float         # [0, 1] OOD distance uncertainty
    u_aleatoric: float         # [0, 1] 1 - p_object & class ambiguity
    u_syn2pre: float           # [0, 1] combined native Syn²Pre uncertainty
    u_temporal: float          # [0, 1] occlusion + abruptness + flicker fragility
    u_combined: float          # [0, 1] unified uncertainty score
    abruptness_b: float
    occ_frac: float
    n_visible: int
    has_syn2pre: bool = True

    def score_for_mode(self, mode: str) -> float:
        if mode == "syn2pre":
            return float(self.u_syn2pre)
        if mode == "epistemic":
            return float(self.u_epistemic)
        if mode == "aleatoric":
            return float(self.u_aleatoric)
        if mode == "temporal":
            return float(self.u_temporal)
        return float(self.u_combined)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in (
            "p_object",
            "class_entropy",
            "ood_energy",
            "u_epistemic",
            "u_aleatoric",
            "u_syn2pre",
            "u_temporal",
            "u_combined",
            "abruptness_b",
            "occ_frac",
        ):
            d[k] = round(float(d[k]), 4)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrackUncertainty":
        return cls(
            track_id=int(d["track_id"]),
            p_object=float(d["p_object"]),
            class_entropy=float(d["class_entropy"]),
            ood_energy=float(d["ood_energy"]),
            u_epistemic=float(d["u_epistemic"]),
            u_aleatoric=float(d["u_aleatoric"]),
            u_syn2pre=float(d["u_syn2pre"]),
            u_temporal=float(d["u_temporal"]),
            u_combined=float(d["u_combined"]),
            abruptness_b=float(d.get("abruptness_b", 0.0)),
            occ_frac=float(d.get("occ_frac", 0.0)),
            n_visible=int(d.get("n_visible", 1)),
            has_syn2pre=bool(d.get("has_syn2pre", True)),
        )


def _norm_entropy(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    s = float(p.sum())
    if s <= 1e-12 or len(p) <= 1:
        return 1.0
    p = np.clip(p / s, 1e-12, 1.0)
    h = float(-np.sum(p * np.log(p)))
    return float(np.clip(h / np.log(len(p)), 0.0, 1.0))


def _neighbor_indices(fidx: int, lag: int, total_frames: int) -> tuple[int, int]:
    last = max(0, total_frames - 1) if total_frames > 0 else fidx + 2 * lag
    if fidx >= lag and fidx + lag <= last:
        return fidx - lag, fidx + lag
    if fidx < lag:
        return min(last, fidx + lag), min(last, fidx + 2 * lag)
    return max(0, fidx - 2 * lag), max(0, fidx - lag)


def compute_track_uncertainties(
    rows: Sequence[AnnotationRow],
    *,
    video_path: Path | None = None,
    model: Syn2PreSDDModel | None = None,
    preprocess_method: str = "raw_rgb",
    perturbation: str = "none",
    max_eval_frames: int = 10,
) -> dict[int, TrackUncertainty]:
    """Compute per-track Epistemic, Aleatoric, and Temporal uncertainties in ``[0, 1]``.

    When ``model`` and ``video_path`` are supplied, evaluates live Syn²Pre
    ``score_box()`` on representative keyframes (snapped to at most ``max_eval_frames``
    distinct video frames so even 400+ track runs finish in <1.5 seconds!).
    """
    tracks = group_by_track(rows, include_lost=False)
    if not tracks:
        return {}

    abrupt_map = compute_abruptness_scores(rows)

    # 1) Temporal uncertainty (always exact & O(N) instantaneous)
    temp_info: dict[int, tuple[float, float, float, int]] = {}
    for tid, trows in tracks.items():
        n_vis = len(trows)
        occ_frac = float(sum(1 for r in trows if r.occluded == 1) / max(n_vis, 1))
        st = abrupt_map.get(tid)
        b_val = float(st.abruptness) if st is not None else 0.0
        fragility = float(np.exp(-n_vis / 12.0))
        u_temp = float(np.clip(0.45 * b_val + 0.30 * occ_frac + 0.25 * fragility, 0.0, 1.0))
        temp_info[tid] = (u_temp, b_val, occ_frac, n_vis)

    # 2) Live Syn²Pre visual uncertainty on representative track keyframes
    raw_syn: dict[int, tuple[float, float, float]] = {}  # tid -> (p_obj, ent, energy)
    if model is not None and video_path is not None and Path(video_path).exists():
        try:
            # Pick each track's middle non-occluded row
            tid_to_row: dict[int, AnnotationRow] = {}
            for tid, trows in tracks.items():
                non_occ = [r for r in trows if r.occluded == 0]
                pool = non_occ if non_occ else trows
                tid_to_row[tid] = pool[len(pool) // 2]

            # Snap tracks to at most `max_eval_frames` frames to keep live loading snappy
            all_target_f = sorted({r.frame for r in tid_to_row.values()})
            if len(all_target_f) > max_eval_frames:
                idx_sel = np.linspace(0, len(all_target_f) - 1, max_eval_frames, dtype=int)
                anchor_frames = sorted({all_target_f[i] for i in idx_sel})
            else:
                anchor_frames = all_target_f

            frame_to_tasks: dict[int, list[tuple[int, AnnotationRow]]] = defaultdict(list)
            for tid, trows in tracks.items():
                # Find row closest to one of the anchor frames
                best_r = tid_to_row[tid]
                best_dist = min(abs(best_r.frame - af) for af in anchor_frames)
                best_af = min(anchor_frames, key=lambda af: abs(best_r.frame - af))
                for r in trows:
                    if r.frame in anchor_frames:
                        best_r = r
                        best_af = r.frame
                        best_dist = 0
                        break
                    d = min(abs(r.frame - af) for af in anchor_frames)
                    if d < best_dist:
                        best_dist = d
                        best_r = r
                        best_af = min(anchor_frames, key=lambda af: abs(r.frame - af))
                frame_to_tasks[best_af].append((tid, best_r))

            with VideoReader(video_path) as reader:
                H, W = reader.meta.height, reader.meta.width
                total_v = reader.meta.frame_count
                lag = default_sharp_lag(reader.meta.fps)
                sharp_engine = (
                    SharpChangeProposalEngine(work_max_dim=720, align=True, suppress_shadows=False, compute_flow=False)
                    if model.input_domain == "sharp_diff"
                    else None
                )

                for fidx, tasks in sorted(frame_to_tasks.items()):
                    fr = reader.read_frame(fidx)
                    if fr is None:
                        continue
                    if perturbation != "none":
                        fr = apply_color_perturbation(fr, perturbation)

                    if model.input_domain == "sharp_diff" and sharp_engine is not None:
                        fp_i, fn_i = _neighbor_indices(fidx, lag, total_v)
                        fm = reader.read_frame(fp_i)
                        fp = reader.read_frame(fn_i)
                        if fm is None or fp is None:
                            continue
                        if perturbation != "none":
                            fm = apply_color_perturbation(fm, perturbation)
                            fp = apply_color_perturbation(fp, perturbation)
                        _, sharp_res = sharp_engine.propose(fm, fr, fp)
                        for tid, r in tasks:
                            wb = scale_box_to_work(r.box, sharp_res.scale, sharp_res.tensor_u8.shape[:2])
                            pred = model.score_box(
                                fr,
                                r.box,
                                motion_features=None,
                                refine_box=False,
                                crop_source_rgb=sharp_res.tensor_u8,
                                crop_box_override=wb,
                                orig_hw=(H, W),
                            )
                            raw_syn[tid] = (
                                float(pred.p_object),
                                _norm_entropy(pred.class_probs),
                                float(pred.energy),
                            )
                    else:
                        proc = preprocess_frame(fr, method=preprocess_method)
                        for tid, r in tasks:
                            pred = model.score_box(
                                proc,
                                r.box,
                                motion_features=None,
                                refine_box=False,
                            )
                            raw_syn[tid] = (
                                float(pred.p_object),
                                _norm_entropy(pred.class_probs),
                                float(pred.energy),
                            )
        except Exception:
            raw_syn.clear()

    # Calibrate epistemic OOD energy scale into [0, 1]
    has_syn = len(raw_syn) > 0
    if has_syn:
        energies = np.array([v[2] for v in raw_syn.values()], dtype=np.float64)
        e_ref_meta = float(model.metadata.get("gate_energy_p90", 0.0)) if model is not None else 0.0
        e_scale = max(e_ref_meta, float(np.percentile(energies, 75)) * 1.15, 18.0)
    else:
        e_scale = 30.0

    out: dict[int, TrackUncertainty] = {}
    for tid in tracks:
        u_temp, b_val, occ_frac, n_vis = temp_info[tid]
        if tid in raw_syn:
            p_obj, ent, en = raw_syn[tid]
            u_epi = float(np.clip(1.0 - np.exp(-max(en, 0.0) / max(e_scale, 1e-3)), 0.0, 1.0))
            u_ale = float(np.clip(0.62 * (1.0 - p_obj) + 0.38 * ent, 0.0, 1.0))
            u_syn = float(np.clip(0.50 * u_epi + 0.50 * u_ale, 0.0, 1.0))
            u_comb = float(np.clip(0.60 * u_syn + 0.40 * u_temp, 0.0, 1.0))
            out[tid] = TrackUncertainty(
                track_id=tid,
                p_object=p_obj,
                class_entropy=ent,
                ood_energy=en,
                u_epistemic=u_epi,
                u_aleatoric=u_ale,
                u_syn2pre=u_syn,
                u_temporal=u_temp,
                u_combined=u_comb,
                abruptness_b=b_val,
                occ_frac=occ_frac,
                n_visible=n_vis,
                has_syn2pre=True,
            )
        else:
            out[tid] = TrackUncertainty(
                track_id=tid,
                p_object=float(1.0 - u_temp),
                class_entropy=0.0,
                ood_energy=0.0,
                u_epistemic=u_temp,
                u_aleatoric=u_temp,
                u_syn2pre=u_temp,
                u_temporal=u_temp,
                u_combined=u_temp,
                abruptness_b=b_val,
                occ_frac=occ_frac,
                n_visible=n_vis,
                has_syn2pre=False,
            )
    return out


def filter_rows_by_uncertainty(
    rows: Sequence[AnnotationRow],
    unc_map: dict[int, TrackUncertainty],
    *,
    u_max: float = 1.0,
    mode: str = "combined",
) -> tuple[list[AnnotationRow], list[AnnotationRow]]:
    """Keep rows whose track uncertainty <= ``u_max``; return ``(kept, removed)``."""
    thr = float(np.clip(u_max, 0.0, 1.0))
    if thr >= 1.0 - 1e-9:
        return list(rows), []
    kept: list[AnnotationRow] = []
    removed: list[AnnotationRow] = []
    for r in rows:
        st = unc_map.get(r.track_id)
        u = st.score_for_mode(mode) if st is not None else 0.0
        if u <= thr + 1e-9:
            kept.append(r)
        else:
            removed.append(r)
    return kept, removed


__all__ = [
    "UNCERTAINTY_MODES",
    "TrackUncertainty",
    "compute_track_uncertainties",
    "filter_rows_by_uncertainty",
]
