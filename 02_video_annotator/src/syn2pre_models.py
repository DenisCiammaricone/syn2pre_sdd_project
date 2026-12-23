"""Unified Pure-Syn²Pre Models for SDD Video Annotation (Zero Neural Networks).

All learned models reside inside ONE native ``BipolarOS`` instance:
1. ``Syn2PreVisualBank`` (``vb.sobel_x``, ``vb.sobel_y``, ``vb.laplacian``, ``vb.patch_bank``):
   exact bipolar Conv2D + learned local patch bank.
2. ``visual_detector`` Instruction:
   - Left boundary R^-: standardized pure-Syn²Pre visual + geometry + optional motion vector.
   - Right boundary R^+: ``[one-hot(Background + 6 SDD classes) || (dx, dy, dlogw, dlogh)]`` (11 dims).
   - Simultaneously performs Object-vs-Background filtering, 6-class classification,
     and conditional bounding-box offset refinement in a SINGLE ``BipolarOS.execute`` call!
   - Supports BOTH ``compat`` (CoreISA exact Boltzmann with adaptive T) AND ``lf3``
     (Core 3 LF3 residual-gated plasticity via ``Core.acquire_observation``).
3. ``kinematic_tracker`` Instruction:
   - Left boundary R^-: rotation-aligned short trajectory (displacements + velocities + box size).
   - Right boundary R^+: ``[one-hot(6 SDD classes) || is_moving]`` (7 dims).
   - Simultaneously performs multi-step trajectory forecasting / occlusion completion
     (passing future steps as ``None``) AND kinematic class recognition!
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .sdd_format import (
    ALL_DETECTOR_CLASSES,
    BACKGROUND_CLASS,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DETECTOR_CLASS_TO_IDX,
    AnnotationRow,
    bbox_iou,
    classify_track_motion,
    group_by_track,
)
from .syn2pre_bridge import (
    BipolarOS,
    Instruction,
    adaptive_temperature,
    audit_snapshot,
    core_adapt,
    to_boundary,
)
from .visual_features import (
    N_MOTION_FEATURES,
    FeatureStandardizer,
    Syn2PreVisualBank,
    default_visual_feature_weights,
)

# Short online kinematic window parameters (at kinematic_dt ≈ 0.2 s, e.g. 5 Hz)
KIN_SEQ_LEN = 10   # 6 observed past steps + 4 future predicted steps
KIN_OBS_LEN = 6
KIN_PRED_LEN = 4
KIN_DT = 0.2       # seconds per kinematic step


@dataclass(slots=True)
class VisualPrediction:
    """Output of a single Syn²Pre visual_detector execution."""

    p_object: float
    p_background: float
    class_probs: np.ndarray          # (6,) probabilities over CLASS_NAMES (normalized)
    label: str
    class_confidence: float
    refined_box: tuple[float, float, float, float]
    energy: float
    witness_index: int


def _rotate_2d(pts: np.ndarray, angle_rad: float) -> np.ndarray:
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    out = np.empty_like(pts, dtype=np.float64)
    out[..., 0] = c * pts[..., 0] - s * pts[..., 1]
    out[..., 1] = s * pts[..., 0] + c * pts[..., 1]
    return out


def _estimate_heading(xy: np.ndarray, obs_mask: np.ndarray, min_norm: float = 2.0) -> float:
    """Zero-leakage heading angle estimated strictly from observed positions."""
    idx = np.flatnonzero(obs_mask)
    if len(idx) < 2:
        return 0.0
    # Prefer recent displacement over earliest observed span
    d = xy[idx[-1]] - xy[idx[0]]
    if float(np.hypot(d[0], d[1])) >= min_norm:
        return float(np.arctan2(d[1], d[0]))
    return 0.0


def encode_kinematic_window(
    xy: np.ndarray,
    wh_mean: tuple[float, float],
    obs_mask: np.ndarray,
    *,
    dt: float = KIN_DT,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Encode a length-``KIN_SEQ_LEN`` trajectory into rotation-aligned features.

    Feature layout (D = 38):
      - Relative positions ``Delta p_t`` for ``t=1..9`` (18 dims, anchored at ``p_0``)
      - Velocities ``v_t`` for ``t=1..9`` (18 dims)
      - Mean box dimensions ``(log1p(min(w,h)), log1p(max(w,h)))`` (2 dims)
    """
    xy = np.asarray(xy, dtype=np.float64)
    obs_mask = np.asarray(obs_mask, dtype=bool)
    theta0 = _estimate_heading(xy, obs_mask)
    has_p0 = bool(obs_mask[0])
    p0 = xy[0].copy() if has_p0 else np.zeros(2, dtype=np.float64)

    dpos = np.full((KIN_SEQ_LEN - 1, 2), np.nan, dtype=np.float64)
    if has_p0:
        rel = _rotate_2d(xy[1:] - p0[None, :], -theta0)
        for i in range(KIN_SEQ_LEN - 1):
            if obs_mask[i + 1]:
                dpos[i] = rel[i]

    vel = np.full((KIN_SEQ_LEN - 1, 2), np.nan, dtype=np.float64)
    raw_v = _rotate_2d((xy[1:] - xy[:-1]) / max(dt, 1e-3), -theta0)
    for i in range(KIN_SEQ_LEN - 1):
        if obs_mask[i] and obs_mask[i + 1]:
            vel[i] = raw_v[i]

    w, h = max(float(wh_mean[0]), 1.0), max(float(wh_mean[1]), 1.0)
    box_feat = np.array([np.log1p(min(w, h)), np.log1p(max(w, h))], dtype=np.float64)

    feat = np.concatenate([dpos.ravel(), vel.ravel(), box_feat])
    fmask = np.isfinite(feat)
    info = {"p0": p0, "theta0": theta0, "has_p0": has_p0}
    return feat, fmask, info


def decode_kinematic_positions(
    raw_feat: np.ndarray,
    info: dict,
    *,
    anchor_idx: int | None = None,
    anchor_xy: np.ndarray | None = None,
) -> np.ndarray:
    """Invert rotation-aligned kinematic feature back to native pixel positions ``(KIN_SEQ_LEN, 2)``."""
    n_rel = KIN_SEQ_LEN - 1
    dpos_rot = np.asarray(raw_feat[: 2 * n_rel], dtype=np.float64).reshape(n_rel, 2)
    dpos_img = _rotate_2d(dpos_rot, float(info["theta0"]))
    xy = np.zeros((KIN_SEQ_LEN, 2), dtype=np.float64)
    xy[0] = info["p0"]
    xy[1:] = info["p0"][None, :] + dpos_img

    # C0 continuity anchoring at the last observed position
    if anchor_idx is not None and anchor_xy is not None:
        shift = np.asarray(anchor_xy, dtype=np.float64) - xy[int(anchor_idx)]
        xy[int(anchor_idx) :] += shift[None, :]
    return xy


def compute_box_regression_target(
    cand_box: Sequence[float], gt_box: Sequence[float]
) -> np.ndarray:
    """Compute normalized ``(dx, dy, dlogw, dlogh)`` target from candidate to GT box."""
    cx = 0.5 * (cand_box[0] + cand_box[2])
    cy = 0.5 * (cand_box[1] + cand_box[3])
    cw = max(float(cand_box[2] - cand_box[0]), 2.0)
    ch = max(float(cand_box[3] - cand_box[1]), 2.0)

    gx = 0.5 * (gt_box[0] + gt_box[2])
    gy = 0.5 * (gt_box[1] + gt_box[3])
    gw = max(float(gt_box[2] - gt_box[0]), 2.0)
    gh = max(float(gt_box[3] - gt_box[1]), 2.0)

    dx = np.clip((gx - cx) / cw, -0.5, 0.5)
    dy = np.clip((gy - cy) / ch, -0.5, 0.5)
    dlw = np.clip(np.log(gw / cw), -0.5, 0.5)
    dlh = np.clip(np.log(gh / ch), -0.5, 0.5)
    return np.array([dx, dy, dlw, dlh], dtype=np.float64)


def apply_box_refinement(
    box: Sequence[float],
    delta: Sequence[float],
    *,
    img_w: int,
    img_h: int,
    strength: float = 0.85,
) -> tuple[float, float, float, float]:
    """Apply predicted ``(dx, dy, dlogw, dlogh)`` refinement to a candidate box."""
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    cw = max(float(box[2] - box[0]), 2.0)
    ch = max(float(box[3] - box[1]), 2.0)

    dx = float(np.clip(delta[0], -0.45, 0.45)) * strength
    dy = float(np.clip(delta[1], -0.45, 0.45)) * strength
    dlw = float(np.clip(delta[2], -0.40, 0.40)) * strength
    dlh = float(np.clip(delta[3], -0.40, 0.40)) * strength

    ncx = cx + dx * cw
    ncy = cy + dy * ch
    nw = max(4.0, cw * float(np.exp(dlw)))
    nh = max(4.0, ch * float(np.exp(dlh)))

    x1 = float(np.clip(ncx - 0.5 * nw, 0.0, max(0.0, img_w - 2.0)))
    y1 = float(np.clip(ncy - 0.5 * nh, 0.0, max(0.0, img_h - 2.0)))
    x2 = float(np.clip(ncx + 0.5 * nw, x1 + 2.0, float(img_w)))
    y2 = float(np.clip(ncy + 0.5 * nh, y1 + 2.0, float(img_h)))
    return (x1, y1, x2, y2)


def _consolidate_prototypes_syn2pre(
    os_inst: BipolarOS,
    X: np.ndarray,
    Y: np.ndarray,
    k_target: int,
    *,
    temperature: float = 1.0,
    eta: float = 0.12,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compress a class witness set to ``k_target`` prototypes using pure Syn²Pre novelty + adapt."""
    n = len(X)
    if n <= k_target:
        return X.copy(), Y.copy(), np.ones(n, dtype=np.float64)
    rng = np.random.default_rng(seed)
    # Seed prototypes via stratified random init + novelty replacement
    init_idx = rng.choice(n, size=k_target, replace=False)
    P_x = X[init_idx].copy()
    P_y = Y[init_idx].copy()
    counts = np.ones(k_target, dtype=np.float64)

    instr = Instruction(
        name="@proto_consolidate",
        minus=P_x,
        plus=P_y,
        symbols=[f"c{i}" for i in range(k_target)],
    )
    order = rng.permutation(n)
    for idx in order:
        x_row = X[idx]
        obs = to_boundary(x_row)
        res = os_inst.core.execute(instr, minus=obs, temperature=temperature, mode="exact")
        win = int(res["index"])
        # Update only observed coordinates using native synpre.primitives.adapt
        valid = np.isfinite(x_row)
        if valid.any():
            resid = np.zeros_like(P_x[win])
            resid[valid] = x_row[valid] - P_x[win][valid]
            core_adapt(P_x[win], resid, eta=eta)
            instr.minus[win] = P_x[win]
        core_adapt(P_y[win], Y[idx] - P_y[win], eta=eta)
        instr.plus[win] = P_y[win]
        counts[win] += 1.0

    # Replace any remaining NaNs in prototypes with 0.0 (standardized mean)
    P_x = np.where(np.isfinite(P_x), P_x, 0.0)
    return P_x, P_y, counts


class Syn2PreSDDModel:
    """Complete pure-Syn²Pre perception + kinematic model inside a single ``BipolarOS``."""

    VISUAL_INSTR_NAME = "visual_detector"
    KINEMATIC_INSTR_NAME = "kinematic_tracker"
    GATE_INSTR_NAME = "objectness_gate"
    GATE_POS_INSTR_NAME = "objectness_pos_manifold"

    def __init__(
        self,
        *,
        kernel_mode: str = "compat",
        input_domain: str = "rgb",
        visual_t0: float = 1.2,
        kinematic_t0: float = 1.0,
        gate_t0: float = 1.1,
        n_learned_filters: int = 8,
        enable_box_refinement: bool = True,
    ) -> None:
        if kernel_mode not in ("compat", "lf3"):
            raise ValueError(f"Unsupported kernel_mode: {kernel_mode!r}")
        if input_domain not in ("rgb", "sharp_diff"):
            raise ValueError(f"Unsupported input_domain: {input_domain!r}")
        self.kernel_mode = kernel_mode
        self.input_domain = input_domain
        self.visual_t0 = float(visual_t0)
        self.kinematic_t0 = float(kinematic_t0)
        self.gate_t0 = float(gate_t0)
        self.enable_box_refinement = bool(enable_box_refinement)

        self.os = BipolarOS()
        self.visual_bank = Syn2PreVisualBank(
            self.os,
            name="vb",
            n_learned_filters=n_learned_filters,
        )
        self.visual_scaler: FeatureStandardizer | None = None
        self.kinematic_scaler: FeatureStandardizer | None = None
        self.gate_scaler: FeatureStandardizer | None = None
        self.ref_diag: float | None = None
        self.metadata: dict = {
            "kernel_mode": self.kernel_mode,
            "input_domain": self.input_domain,
            "visual_t0": self.visual_t0,
            "kinematic_t0": self.kinematic_t0,
            "gate_t0": self.gate_t0,
            "n_learned_filters": n_learned_filters,
            "enable_box_refinement": self.enable_box_refinement,
        }

    # ------------------------------------------------------------------
    # Education (100% Syn²Pre — zero neural backpropagation!)
    # ------------------------------------------------------------------

    def educate_visual(
        self,
        raw_features: np.ndarray,
        class_indices: np.ndarray,
        box_targets: np.ndarray,
        *,
        crops01_for_bank: Sequence[np.ndarray] | None = None,
        max_witnesses: int = 1200,
        balance_classes: bool = True,
        seed: int = 42,
    ) -> dict:
        """Educate the visual_detector Instruction (and optionally the learned patch bank)."""
        if crops01_for_bank is not None and not self.visual_bank.has_patch_bank():
            self.visual_bank.educate_patch_bank(crops01_for_bank, seed=seed)

        X_raw = np.asarray(raw_features, dtype=np.float64)
        cls_idx = np.asarray(class_indices, dtype=int)
        reg_t = np.asarray(box_targets, dtype=np.float64)
        if len(X_raw) == 0:
            raise ValueError("Cannot educate visual_detector on empty sample set")

        weights = default_visual_feature_weights(X_raw.shape[1])
        self.visual_scaler = FeatureStandardizer.fit(X_raw, weights=weights)
        X_std = self.visual_scaler.transform(X_raw)
        # Replace any NaN in training witness rows (e.g. if educated purely from static frames) with 0.0
        X_std = np.where(np.isfinite(X_std), X_std, 0.0)

        # Build right boundary Y_plus: [7-dim class one-hot || 4-dim box refinement target]
        n_det = len(ALL_DETECTOR_CLASSES)
        Y_plus = np.zeros((len(X_std), n_det + 4), dtype=np.float64)
        Y_plus[np.arange(len(X_std)), cls_idx] = 1.0
        Y_plus[:, n_det : n_det + 4] = reg_t

        # Stratified witness budgeting + optional prototype consolidation
        rng = np.random.default_rng(seed)
        present_classes = sorted(set(cls_idx.tolist()))
        if self.kernel_mode == "lf3":
            # Keep LF3 witness table compact for fast per-coordinate plasticity acquisition
            max_witnesses = min(max_witnesses, 240)

        n_obj_classes = max(1, sum(1 for c in present_classes if c != 0))
        # Balanced witness budget: give Background enough capacity to cover diverse clutter
        bg_budget = max(24, int(max_witnesses * 0.42))
        obj_budget_each = max(12, int((max_witnesses - bg_budget) // n_obj_classes))
        kept_X: list[np.ndarray] = []
        kept_Y: list[np.ndarray] = []
        kept_mass: list[np.ndarray] = []
        kept_sym: list[str] = []
        class_counts: dict[str, int] = {}

        for c in present_classes:
            idxs = np.flatnonzero(cls_idx == c)
            cname = ALL_DETECTOR_CLASSES[c]
            budget_c = bg_budget if c == 0 else obj_budget_each
            if len(idxs) > budget_c:
                # Consolidate into prototypes via native Syn²Pre adapt when heavily oversampled
                if len(idxs) > budget_c * 2:
                    px, py, pm = _consolidate_prototypes_syn2pre(
                        self.os,
                        X_std[idxs],
                        Y_plus[idxs],
                        budget_c,
                        temperature=self.visual_t0,
                        seed=seed + c,
                    )
                else:
                    sub = rng.choice(idxs, size=budget_c, replace=False)
                    px, py = X_std[sub], Y_plus[sub]
                    pm = np.ones(len(sub), dtype=np.float64)
            else:
                px, py = X_std[idxs], Y_plus[idxs]
                pm = np.ones(len(idxs), dtype=np.float64)

            if balance_classes:
                # Calibrate prior mass so Background competes fairly against ALL object classes combined
                # (1.25 * n_obj_classes gives ~55.6% prior Background vs ~44.4% combined Object).
                target_mass = (1.25 * n_obj_classes) if c == 0 else 1.0
                pm = (pm / max(pm.sum(), 1e-9)) * target_mass

            kept_X.append(px)
            kept_Y.append(py)
            kept_mass.append(pm)
            kept_sym.extend([f"{cname}_{i}" for i in range(len(px))])
            class_counts[cname] = int(len(px))

        M_minus = np.vstack(kept_X)
        M_plus = np.vstack(kept_Y)
        M_mass = np.concatenate(kept_mass)

        instr = Instruction(
            name=self.VISUAL_INSTR_NAME,
            minus=M_minus,
            plus=M_plus,
            symbols=kept_sym,
            mass=M_mass,
            provenance={
                "role": "sdd_visual_detector_refiner",
                "classes": list(ALL_DETECTOR_CLASSES),
                "kernel_mode": self.kernel_mode,
                "class_witness_counts": class_counts,
            },
        )

        if self.kernel_mode == "lf3":
            # Educate LF3 residual-gated contrast plasticity across every witness
            order = rng.permutation(len(M_minus))
            for idx in order:
                encoded = np.concatenate([M_minus[idx], M_plus[idx]])
                self.os.core.acquire_observation(instr, None if instr.dyad_state is None else instr, encoded)

        self.os.install(instr)
        self.metadata["visual_witnesses"] = int(len(M_minus))
        self.metadata["visual_class_counts"] = class_counts
        return {
            "witnesses": int(len(M_minus)),
            "feature_dim": int(M_minus.shape[1]),
            "class_counts": class_counts,
            "kernel_mode": self.kernel_mode,
        }

    def educate_objectness_gate(
        self,
        raw_visual_features: np.ndarray,
        physical_cues: np.ndarray,
        is_object_labels: np.ndarray,
        *,
        max_witnesses: int = 700,
        nothing_prior_weight: float = 1.85,
        seed: int = 42,
    ) -> dict:
        """Educate a strict binary Syn²Pre gate (``RealObject`` vs ``Nothing``) + OOD energy threshold.

        Fuses the visual descriptor with 4 physical anti-FP cues
        ``[flow_coherence, log_flow_speed, chroma_contrast, flicker_quietness]``
        and calibrates the 90th/95th-percentile nearest-positive witness residual
        energy for native Out-of-Distribution (OOD) rejection of "nothing".
        """
        X_vis = np.asarray(raw_visual_features, dtype=np.float64)
        X_phy = np.asarray(physical_cues, dtype=np.float64)
        y_bin = np.asarray(is_object_labels, dtype=int)
        if len(X_vis) == 0 or not np.any(y_bin == 1) or not np.any(y_bin == 0):
            return {"enabled": False}

        X_full = np.hstack([X_vis, X_phy])
        w_vis = default_visual_feature_weights(X_vis.shape[1])
        # Give high discriminative weight to flow coherence, chroma contrast, and flicker quietness!
        w_phy = np.array([1.75, 1.15, 1.65, 1.55], dtype=np.float64)
        if X_phy.shape[1] != 4:
            w_phy = np.full(X_phy.shape[1], 1.5, dtype=np.float64)
        self.gate_scaler = FeatureStandardizer.fit(X_full, weights=np.concatenate([w_vis, w_phy]))
        X_std = self.gate_scaler.transform(X_full)
        X_std = np.where(np.isfinite(X_std), X_std, 0.0)

        rng = np.random.default_rng(seed + 99)
        pos_idx = np.flatnonzero(y_bin == 1)
        neg_idx = np.flatnonzero(y_bin == 0)

        neg_budget = max(32, int(max_witnesses * 0.58))
        pos_budget = max(32, max_witnesses - neg_budget)

        if len(pos_idx) > pos_budget:
            sel_pos = rng.choice(pos_idx, size=pos_budget, replace=False)
        else:
            sel_pos = pos_idx
        if len(neg_idx) > neg_budget:
            sel_neg = rng.choice(neg_idx, size=neg_budget, replace=False)
        else:
            sel_neg = neg_idx

        X_pos = X_std[sel_pos]
        X_neg = X_std[sel_neg]

        # Binary one-hot: [Nothing, RealObject]
        Y_pos = np.tile(np.array([0.0, 1.0], dtype=np.float64), (len(X_pos), 1))
        Y_neg = np.tile(np.array([1.0, 0.0], dtype=np.float64), (len(X_neg), 1))

        # Strong prior mass on Nothing (nothing_prior_weight : 1.0) to minimize false positives!
        m_pos = np.full(len(X_pos), 1.0 / max(len(X_pos), 1), dtype=np.float64)
        m_neg = np.full(len(X_neg), float(nothing_prior_weight) / max(len(X_neg), 1), dtype=np.float64)

        gate_instr = Instruction(
            name=self.GATE_INSTR_NAME,
            minus=np.vstack([X_neg, X_pos]),
            plus=np.vstack([Y_neg, Y_pos]),
            symbols=[f"nothing_{i}" for i in range(len(X_neg))] + [f"obj_{i}" for i in range(len(X_pos))],
            mass=np.concatenate([m_neg, m_pos]),
            provenance={"role": "sdd_binary_objectness_gate", "nothing_prior_weight": float(nothing_prior_weight)},
        )
        self.os.install(gate_instr)

        # Positive-only witness manifold for native OOD residual energy measurement (res["energy"])
        pos_instr = Instruction(
            name=self.GATE_POS_INSTR_NAME,
            minus=X_pos,
            plus=np.ones((len(X_pos), 1), dtype=np.float64),
            symbols=[f"pos_{i}" for i in range(len(X_pos))],
            provenance={"role": "sdd_positive_energy_manifold"},
        )
        self.os.install(pos_instr)

        # Calibrate leave-one-out positive residual energy percentiles (p85, p90, p95)
        eval_sub = X_pos if len(X_pos) <= 160 else X_pos[rng.choice(len(X_pos), size=160, replace=False)]
        # Compute squared Euclidean distance to nearest OTHER positive witness
        d2 = np.sum((eval_sub[:, None, :] - X_pos[None, :, :]) ** 2, axis=2)
        d2_masked = np.where(d2 > 1e-10, d2, np.inf)
        nn_e = np.min(d2_masked, axis=1)
        finite_e = nn_e[np.isfinite(nn_e)]
        e_p85 = float(np.percentile(finite_e, 85)) if len(finite_e) else 50.0
        e_p90 = float(np.percentile(finite_e, 90)) if len(finite_e) else 60.0
        e_p95 = float(np.percentile(finite_e, 95)) if len(finite_e) else 75.0

        self.metadata["gate_witnesses_pos"] = int(len(X_pos))
        self.metadata["gate_witnesses_neg"] = int(len(X_neg))
        self.metadata["gate_energy_p85"] = round(e_p85, 4)
        self.metadata["gate_energy_p90"] = round(e_p90, 4)
        self.metadata["gate_energy_p95"] = round(e_p95, 4)
        return {
            "enabled": True,
            "pos_witnesses": int(len(X_pos)),
            "neg_witnesses": int(len(X_neg)),
            "energy_p85": round(e_p85, 3),
            "energy_p90": round(e_p90, 3),
            "energy_p95": round(e_p95, 3),
        }

    def has_objectness_gate(self) -> bool:
        return (
            self.gate_scaler is not None
            and self.GATE_INSTR_NAME in self.os.instructions
            and self.GATE_POS_INSTR_NAME in self.os.instructions
        )

    def score_objectness_gate(
        self,
        raw_visual_feat: np.ndarray,
        physical_cues: Sequence[float | None],
    ) -> tuple[float, float, float]:
        """Run strict binary Syn²Pre gate + OOD positive-manifold energy check.

        Returns ``(p_real_object, pos_energy, energy_ratio_to_p95)``.
        """
        if not self.has_objectness_gate():
            return 1.0, 0.0, 0.0
        assert self.gate_scaler is not None
        phy = np.array([np.nan if v is None else float(v) for v in physical_cues], dtype=np.float64)
        full = np.concatenate([np.asarray(raw_visual_feat, dtype=np.float64), phy])
        obs = self.gate_scaler.to_boundary(full)
        t_eff = adaptive_temperature(self.gate_t0, obs)
        res_gate = self.os.execute(self.GATE_INSTR_NAME, minus=obs, temperature=t_eff, mode="exact")
        plus_g = np.asarray(res_gate["plus"], dtype=np.float64)
        s = float(plus_g.sum())
        p_real = float(np.clip(plus_g[1] / max(s, 1e-12), 0.0, 1.0))

        res_pos = self.os.execute(self.GATE_POS_INSTR_NAME, minus=obs, temperature=t_eff, mode="exact")
        pos_en = float(res_pos["energy"])
        ref_p95 = max(float(self.metadata.get("gate_energy_p95", 50.0)), 1e-3)
        return p_real, pos_en, pos_en / ref_p95

    def educate_kinematic(
        self,
        annotation_rows: Sequence[AnnotationRow],
        *,
        fps: float = 30.0,
        max_witnesses: int = 1200,
        seed: int = 42,
    ) -> dict:
        """Educate the kinematic_tracker Instruction from SDD ground-truth tracks."""
        tracks = group_by_track(annotation_rows, include_lost=False)
        frame_step = max(1, int(round(fps * KIN_DT)))
        dt = frame_step / max(fps, 1.0)

        feats: list[np.ndarray] = []
        plus_rows: list[np.ndarray] = []
        cls_ids: list[int] = []

        for tid, trows in tracks.items():
            if len(trows) < frame_step * (KIN_SEQ_LEN - 1) + 1:
                continue
            label = trows[0].label
            if label not in CLASS_TO_IDX:
                continue
            cidx = CLASS_TO_IDX[label]
            is_moving = 0.0 if classify_track_motion(trows) == "stationary" else 1.0

            # Build frame lookup
            fmap = {r.frame: r for r in trows}
            frames_sorted = [r.frame for r in trows]
            f_start = frames_sorted[0]
            f_end = frames_sorted[-1]

            # Extract non-overlapping length-KIN_SEQ_LEN windows at step=frame_step
            window_span = frame_step * (KIN_SEQ_LEN - 1)
            cur = f_start
            while cur + window_span <= f_end:
                window_frames = [cur + k * frame_step for k in range(KIN_SEQ_LEN)]
                if all(wf in fmap for wf in window_frames):
                    xy = np.array([[fmap[wf].cx, fmap[wf].cy] for wf in window_frames], dtype=np.float64)
                    w_mean = float(np.mean([fmap[wf].width for wf in window_frames]))
                    h_mean = float(np.mean([fmap[wf].height for wf in window_frames]))
                    obs_all = np.ones(KIN_SEQ_LEN, dtype=bool)
                    fvec, _, _ = encode_kinematic_window(xy, (w_mean, h_mean), obs_all, dt=dt)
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
            # Synthesize canonical physical kinematic priors if no long tracks available
            return self._install_default_kinematic_priors()

        X_raw = np.asarray(feats, dtype=np.float64)
        Y_plus = np.asarray(plus_rows, dtype=np.float64)
        cls_arr = np.asarray(cls_ids, dtype=int)

        # Isotropic scaling on (dx, dy) and (vx, vy) pairs, moderate weight on box size
        k_weights = np.ones(X_raw.shape[1], dtype=np.float64)
        k_weights[-2:] = 0.75
        self.kinematic_scaler = FeatureStandardizer.fit(X_raw, weights=k_weights)
        # Enforce isotropic std for 2D position & velocity pairs
        n_rel = KIN_SEQ_LEN - 1
        for pair_i in range(2 * n_rel):
            c0 = 2 * pair_i
            iso_s = float(np.hypot(self.kinematic_scaler.std[c0], self.kinematic_scaler.std[c0 + 1]) / np.sqrt(2.0))
            self.kinematic_scaler.std[c0] = max(iso_s, 1e-3)
            self.kinematic_scaler.std[c0 + 1] = max(iso_s, 1e-3)

        X_std = self.kinematic_scaler.transform(X_raw)
        rng = np.random.default_rng(seed)
        if len(X_std) > max_witnesses:
            # Stratified subsampling by class
            chosen = []
            present = sorted(set(cls_arr.tolist()))
            per_c = max(10, max_witnesses // len(present))
            for c in present:
                ci = np.flatnonzero(cls_arr == c)
                if len(ci) > per_c:
                    chosen.append(rng.choice(ci, size=per_c, replace=False))
                else:
                    chosen.append(ci)
            sel = np.concatenate(chosen)
            X_std = X_std[sel]
            Y_plus = Y_plus[sel]

        instr = Instruction(
            name=self.KINEMATIC_INSTR_NAME,
            minus=X_std,
            plus=Y_plus,
            symbols=[f"kin_{i}" for i in range(len(X_std))],
            provenance={"role": "sdd_kinematic_tracker", "dt": dt, "seq_len": KIN_SEQ_LEN},
        )
        self.os.install(instr)
        self.metadata["kinematic_witnesses"] = int(len(X_std))
        self.metadata["kinematic_dt"] = float(dt)
        return {"witnesses": int(len(X_std)), "dt": float(dt)}

    def _install_default_kinematic_priors(self) -> dict:
        """Install compact physics-consistent witness priors for all 6 SDD classes (moving + static)."""
        # Canonical speeds (px/s) and box sizes (w, h)
        priors = [
            ("Pedestrian", 0.0, (20.0, 20.0), 0.0),
            ("Pedestrian", 20.0, (20.0, 20.0), 1.0),
            ("Biker", 0.0, (26.0, 26.0), 0.0),
            ("Biker", 65.0, (28.0, 24.0), 1.0),
            ("Skater", 50.0, (24.0, 22.0), 1.0),
            ("Cart", 0.0, (44.0, 32.0), 0.0),
            ("Cart", 35.0, (46.0, 32.0), 1.0),
            ("Car", 0.0, (84.0, 48.0), 0.0),
            ("Car", 85.0, (86.0, 48.0), 1.0),
            ("Bus", 0.0, (140.0, 64.0), 0.0),
            ("Bus", 45.0, (145.0, 64.0), 1.0),
        ]
        feats = []
        plus_rows = []
        for cname, speed, wh, moving in priors:
            for turn_rate in (0.0, 0.08, -0.08):
                if moving == 0.0 and turn_rate != 0.0:
                    continue
                xy = np.zeros((KIN_SEQ_LEN, 2), dtype=np.float64)
                ang = 0.0
                for t in range(1, KIN_SEQ_LEN):
                    xy[t, 0] = xy[t - 1, 0] + speed * KIN_DT * np.cos(ang)
                    xy[t, 1] = xy[t - 1, 1] + speed * KIN_DT * np.sin(ang)
                    ang += turn_rate
                fvec, _, _ = encode_kinematic_window(xy, wh, np.ones(KIN_SEQ_LEN, dtype=bool), dt=KIN_DT)
                pvec = np.zeros(len(CLASS_NAMES) + 1, dtype=np.float64)
                pvec[CLASS_TO_IDX[cname]] = 1.0
                pvec[-1] = moving
                feats.append(fvec)
                plus_rows.append(pvec)
        X_raw = np.asarray(feats, dtype=np.float64)
        Y_plus = np.asarray(plus_rows, dtype=np.float64)
        self.kinematic_scaler = FeatureStandardizer.fit(X_raw)
        instr = Instruction(
            name=self.KINEMATIC_INSTR_NAME,
            minus=self.kinematic_scaler.transform(X_raw),
            plus=Y_plus,
            symbols=[f"prior_{i}" for i in range(len(X_raw))],
            provenance={"role": "sdd_kinematic_priors", "dt": KIN_DT, "seq_len": KIN_SEQ_LEN},
        )
        self.os.install(instr)
        self.metadata["kinematic_witnesses"] = int(len(X_raw))
        self.metadata["kinematic_dt"] = float(KIN_DT)
        return {"witnesses": int(len(X_raw)), "dt": float(KIN_DT), "priors": True}

    # ------------------------------------------------------------------
    # Live Inference via BipolarOS.execute
    # ------------------------------------------------------------------

    def score_box(
        self,
        frame_rgb: np.ndarray,
        box: Sequence[float],
        *,
        motion_features: Sequence[float | None] | None = None,
        refine_box: bool | None = None,
        crop_source_rgb: np.ndarray | None = None,
        crop_box_override: Sequence[float] | None = None,
        orig_hw: tuple[int, int] | None = None,
        return_raw_feat: bool = False,
    ) -> VisualPrediction | tuple[VisualPrediction, np.ndarray]:
        """Classify, verify (Object vs Background), and refine a candidate box via Syn²Pre.

        When ``crop_source_rgb`` and ``crop_box_override`` are supplied (e.g. for the
        ``sharp_diff`` 3-channel inter-frame change tensor), Syn²Pre encodes visual
        features directly from the sharp-change tensor while keeping geometry and
        bounding-box refinement in native original pixel coordinates.
        """
        if self.visual_scaler is None or self.VISUAL_INSTR_NAME not in self.os.instructions:
            raise RuntimeError("visual_detector has not been educated or loaded")

        H, W = orig_hw if orig_hw is not None else frame_rgb.shape[:2]
        src_img = crop_source_rgb if crop_source_rgb is not None else frame_rgb
        src_box = crop_box_override if crop_box_override is not None else box
        wh_orig = (max(1.0, float(box[2] - box[0])), max(1.0, float(box[3] - box[1])))

        raw_feat = self.visual_bank.encode_crop(
            src_img,
            src_box,
            motion_features=motion_features,
            frame_ref_diag=self.ref_diag,
            box_wh_override=wh_orig if crop_box_override is not None else None,
        )
        obs = self.visual_scaler.to_boundary(raw_feat)
        t_eff = adaptive_temperature(self.visual_t0, obs)
        res = self.os.execute(
            self.VISUAL_INSTR_NAME,
            minus=obs,
            temperature=t_eff,
            mode="exact",
        )
        plus = np.asarray(res["plus"], dtype=np.float64)
        n_det = len(ALL_DETECTOR_CLASSES)
        probs_all = np.clip(plus[:n_det], 0.0, 1.0)
        s_all = float(probs_all.sum())
        if s_all > 1e-12:
            probs_all /= s_all

        p_bg = float(probs_all[0])
        p_obj = float(max(0.0, 1.0 - p_bg))
        cls_raw = probs_all[1:n_det]
        cls_sum = float(cls_raw.sum())
        cls_probs = cls_raw / cls_sum if cls_sum > 1e-12 else np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))
        best_c = int(np.argmax(cls_probs))
        label = CLASS_NAMES[best_c]
        conf = float(cls_probs[best_c])

        do_refine = self.enable_box_refinement if refine_box is None else refine_box
        if do_refine and p_obj >= 0.25:
            # Conditional expectation E[delta | object] = plus[n_det:] / p_obj (since bg delta = 0)
            delta_cond = plus[n_det : n_det + 4] / max(p_obj, 0.25)
            refined = apply_box_refinement(box, delta_cond, img_w=W, img_h=H)
        else:
            refined = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))

        pred = VisualPrediction(
            p_object=p_obj,
            p_background=p_bg,
            class_probs=cls_probs,
            label=label,
            class_confidence=conf,
            refined_box=refined,
            energy=float(res["energy"]),
            witness_index=int(res["index"]),
        )
        if return_raw_feat:
            return pred, raw_feat
        return pred

    def predict_kinematics(
        self,
        history_xy: Sequence[Sequence[float]],
        wh_mean: tuple[float, float],
        *,
        dt: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Forecast next ``KIN_PRED_LEN`` positions and infer kinematic class posterior via Syn²Pre.

        Returns:
          future_xy: ``(KIN_PRED_LEN, 2)`` predicted pixel positions
          class_probs: ``(6,)`` probability distribution over ``CLASS_NAMES``
          p_moving: probability in ``[0, 1]`` that the object is moving
        """
        if self.kinematic_scaler is None or self.KINEMATIC_INSTR_NAME not in self.os.instructions:
            # Graceful fallback if kinematic instruction not present
            pts = np.asarray(history_xy, dtype=np.float64)
            v = (pts[-1] - pts[-2]) if len(pts) >= 2 else np.zeros(2)
            fut = np.array([pts[-1] + (k + 1) * v for k in range(KIN_PRED_LEN)], dtype=np.float64)
            return fut, np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES)), float(np.linalg.norm(v) > 1.5)

        pts = np.asarray(history_xy, dtype=np.float64)
        k_obs = min(len(pts), KIN_OBS_LEN)
        recent = pts[-k_obs:]
        xy_full = np.zeros((KIN_SEQ_LEN, 2), dtype=np.float64)
        xy_full[:k_obs] = recent
        obs_mask = np.zeros(KIN_SEQ_LEN, dtype=bool)
        obs_mask[:k_obs] = True

        use_dt = float(self.metadata.get("kinematic_dt", KIN_DT)) if dt is None else float(dt)
        feat_raw, _, info = encode_kinematic_window(xy_full, wh_mean, obs_mask, dt=use_dt)
        obs_boundary = self.kinematic_scaler.to_boundary(feat_raw)
        t_eff = adaptive_temperature(self.kinematic_t0, obs_boundary)

        res = self.os.execute(
            self.KINEMATIC_INSTR_NAME,
            minus=obs_boundary,
            temperature=t_eff,
            mode="exact",
        )
        completed_std = np.asarray(res["minus"], dtype=np.float64)
        completed_raw = (
            completed_std / np.maximum(self.kinematic_scaler.weights, 1e-9)
        ) * self.kinematic_scaler.std + self.kinematic_scaler.mean

        decoded_xy = decode_kinematic_positions(
            completed_raw,
            info,
            anchor_idx=k_obs - 1,
            anchor_xy=recent[-1],
        )
        future_xy = decoded_xy[k_obs : k_obs + KIN_PRED_LEN]
        if len(future_xy) < KIN_PRED_LEN:
            pad_n = KIN_PRED_LEN - len(future_xy)
            last = future_xy[-1] if len(future_xy) else recent[-1]
            future_xy = np.vstack([future_xy, np.tile(last, (pad_n, 1))])

        plus = np.asarray(res["plus"], dtype=np.float64)
        cls_p = np.clip(plus[: len(CLASS_NAMES)], 0.0, 1.0)
        s = float(cls_p.sum())
        cls_p = cls_p / s if s > 1e-12 else np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))
        p_mov = float(np.clip(plus[len(CLASS_NAMES)], 0.0, 1.0))
        return future_xy, cls_p, p_mov

    def nms_syn2pre(
        self,
        boxes: Sequence[tuple[float, float, float, float]],
        scores: Sequence[float],
        *,
        iou_threshold: float = 0.40,
    ) -> list[int]:
        """Non-Maximum Suppression selecting each winning box via native ``Core.choose``."""
        if not boxes:
            return []
        remaining = list(range(len(boxes)))
        kept: list[int] = []
        while remaining:
            # Core.choose minimizes loss -> pass -scores to pick max confidence box
            losses = [-float(scores[i]) for i in remaining]
            best_idx = int(self.os.core.choose(remaining, losses))
            kept.append(best_idx)
            best_box = boxes[best_idx]
            remaining = [
                i for i in remaining
                if i != best_idx and bbox_iou(best_box, boxes[i]) < iou_threshold
            ]
        return kept

    # ------------------------------------------------------------------
    # Persistence (Single Unified JSON Checkpoint)
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "syn2pre_sdd_video_annotator_v1",
            "metadata": self.metadata,
            "ref_diag": self.ref_diag,
            "visual_scaler": None if self.visual_scaler is None else self.visual_scaler.dump(),
            "kinematic_scaler": None if self.kinematic_scaler is None else self.kinematic_scaler.dump(),
            "gate_scaler": None if self.gate_scaler is None else self.gate_scaler.dump(),
            "instructions": {
                name: instr.dump() for name, instr in self.os.instructions.items()
            },
            "audit": audit_snapshot(self.os),
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "Syn2PreSDDModel":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        meta = payload.get("metadata", {})
        model = cls(
            kernel_mode=meta.get("kernel_mode", "compat"),
            input_domain=meta.get("input_domain", "rgb"),
            visual_t0=meta.get("visual_t0", 1.2),
            kinematic_t0=meta.get("kinematic_t0", 1.0),
            gate_t0=meta.get("gate_t0", 1.1),
            n_learned_filters=meta.get("n_learned_filters", 8),
            enable_box_refinement=meta.get("enable_box_refinement", True),
        )
        model.metadata = dict(meta)
        model.ref_diag = payload.get("ref_diag")
        if payload.get("visual_scaler") is not None:
            model.visual_scaler = FeatureStandardizer.load(payload["visual_scaler"])
        if payload.get("kinematic_scaler") is not None:
            model.kinematic_scaler = FeatureStandardizer.load(payload["kinematic_scaler"])
        if payload.get("gate_scaler") is not None:
            model.gate_scaler = FeatureStandardizer.load(payload["gate_scaler"])
        # Restore all native Syn²Pre instructions into BipolarOS
        model.os.instructions.clear()
        for name, idict in payload.get("instructions", {}).items():
            model.os.install(Instruction.load(idict))
        return model
