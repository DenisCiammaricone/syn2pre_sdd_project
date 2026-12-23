"""Trajectory feature representation, occlusion masks, inverse pixel transforms,
and Syn2Pre Instruction builder for Stanford Drone Dataset (SDD).

Zero-leakage guarantees:
1. All standardization statistics (mean, isotropic std) are fitted EXCLUSIVELY on train.
2. Initial heading angle theta_0 for rotation alignment is estimated STRICTLY from
   observed timesteps at inference time (never from occluded/future timesteps).
3. When t=0 is occluded, all anchor-relative positions Delta_p_t are masked as None/False
   so anchor p_0 is never leaked; only observed velocities and bbox dimensions enter inference.
4. Exact inverse transform reconstructs native image pixel coordinates (x_t, y_t).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np

# Import workspace Syn2Pre kernel (supports both Core 3 LF3 workspace root & Syn2Pre_School_04)
_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[4] if len(_HERE.parents) > 4 else _HERE.parents[-1]
for _anc in _HERE.parents:
    for _cand in (_anc, _anc / "Syn2Pre_School_04"):
        if (_cand / "synpre" / "core.py").is_file():
            REPO_ROOT = _anc
            if str(_cand) not in sys.path:
                sys.path.insert(0, str(_cand))
            break
    else:
        continue
    break

from synpre.core import Core, Instruction  # noqa: E402

SEQ_LEN = 20
OBS_LEN = 8
PRED_LEN = 12
DT = 0.4  # 2.5 Hz

N_CLASSES = 6
N_MANEUVERS = 5
CLASS_NAMES = ["Pedestrian", "Biker", "Skater", "Cart", "Car", "Bus"]
MANEUVER_NAMES = ["static", "straight", "turn_left", "turn_right", "u_turn"]

# Feature slices
POS_DIM = (SEQ_LEN - 1) * 2  # 38 (t=1..19)
VEL_DIM = (SEQ_LEN - 1) * 2  # 38 (t=1..19)
BBOX_DIM = SEQ_LEN * 2       # 40 (t=0..19)

# Standard synthetic temporal observation masks (True = observed, False = occluded/NaN)
def make_time_masks() -> dict[str, np.ndarray]:
    m = {}
    # Complete
    m["complete"] = np.ones(SEQ_LEN, dtype=bool)
    # Early recognition (first 20%, 40%, 60%)
    for pct, k in [(20, 4), (40, 8), (60, 12)]:
        arr = np.zeros(SEQ_LEN, dtype=bool)
        arr[:k] = True
        m[f"early_{pct}"] = arr
    # Standard SDD forecasting (8 obs -> 12 future) — identical to early_40
    arr = np.zeros(SEQ_LEN, dtype=bool)
    arr[:OBS_LEN] = True
    m["forecast_8_12"] = arr
    # Temporal block occlusions (25% = 5 steps, 50% = 10 steps)
    # Start block
    arr = np.ones(SEQ_LEN, dtype=bool); arr[:5] = False; m["start_25"] = arr
    arr = np.ones(SEQ_LEN, dtype=bool); arr[:10] = False; m["start_50"] = arr
    # Center block (centered inside 0..19)
    arr = np.ones(SEQ_LEN, dtype=bool); arr[7:12] = False; m["center_25"] = arr
    arr = np.ones(SEQ_LEN, dtype=bool); arr[5:15] = False; m["center_50"] = arr
    # End block
    arr = np.ones(SEQ_LEN, dtype=bool); arr[15:] = False; m["end_25"] = arr
    arr = np.ones(SEQ_LEN, dtype=bool); arr[10:] = False; m["end_50"] = arr
    return m


TIME_MASKS = make_time_masks()


def estimate_heading_from_obs(xy: np.ndarray, obs_t: np.ndarray, min_norm: float = 3.0) -> float:
    """Estimate heading angle strictly from observed timesteps (zero leakage).

    Priority:
    1. If t=0 and t=3 observed and ||p_3 - p_0|| >= min_norm -> angle(p_3 - p_0)
    2. Else if t=0 and t=7 observed and ||p_7 - p_0|| >= min_norm -> angle(p_7 - p_0)
    3. Else search earliest observed pair (t_a, t_b) with t_b - t_a >= 3 (or >= 1) and norm >= min_norm
    4. Else 0.0 (static trajectory)
    """
    if obs_t[0] and obs_t[3]:
        d = xy[3] - xy[0]
        if float(np.hypot(d[0], d[1])) >= min_norm:
            return float(np.arctan2(d[1], d[0]))
    if obs_t[0] and obs_t[7]:
        d = xy[7] - xy[0]
        if float(np.hypot(d[0], d[1])) >= min_norm:
            return float(np.arctan2(d[1], d[0]))
    obs_idx = np.flatnonzero(obs_t)
    if len(obs_idx) >= 2:
        # Try span of ~3 steps from first observed frame
        t0 = obs_idx[0]
        for t1 in obs_idx[1:]:
            if t1 - t0 >= 3:
                d = xy[t1] - xy[t0]
                if float(np.hypot(d[0], d[1])) >= min_norm:
                    return float(np.arctan2(d[1], d[0]))
        # Fallback: full observed span
        d = xy[obs_idx[-1]] - xy[obs_idx[0]]
        if float(np.hypot(d[0], d[1])) >= min_norm:
            return float(np.arctan2(d[1], d[0]))
    return 0.0


def rotate_2d(pts: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate (..., 2) array by angle_rad (radians)."""
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    x = pts[..., 0]
    y = pts[..., 1]
    out = np.empty_like(pts, dtype=np.float64)
    out[..., 0] = c * x - s * y
    out[..., 1] = s * x + c * y
    return out


def raw_features_single(
    xy: np.ndarray,
    wh: np.ndarray,
    obs_t: np.ndarray,
    align_rot: bool = True,
    use_bbox: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute raw (unstandardized) feature vector and feature-level observation mask
    for a single trajectory, strictly respecting obs_t (zero leakage).

    Returns:
      feat: (D,) float64 (unobserved coordinates set to 0.0, never used when mask=False)
      fmask: (D,) bool (True = coordinate observed)
      transform_info: dict with origin p0 and heading theta0 for exact inverse pixel transform
    """
    xy = np.asarray(xy, dtype=np.float64)
    wh = np.asarray(wh, dtype=np.float64)
    obs_t = np.asarray(obs_t, dtype=bool)

    theta0 = estimate_heading_from_obs(xy, obs_t) if align_rot else 0.0
    has_origin = bool(obs_t[0])
    p0 = xy[0].copy() if has_origin else np.zeros(2, dtype=np.float64)

    # Relative positions (t=1..19): only observed if BOTH t=0 AND t are observed
    dpos = np.zeros((SEQ_LEN - 1, 2), dtype=np.float64)
    pos_mask = np.zeros((SEQ_LEN - 1, 2), dtype=bool)
    if has_origin:
        raw_dpos = xy[1:] - p0[None, :]
        rot_dpos = rotate_2d(raw_dpos, -theta0) if align_rot else raw_dpos
        for idx in range(SEQ_LEN - 1):
            t = idx + 1
            if obs_t[t]:
                dpos[idx] = rot_dpos[idx]
                pos_mask[idx] = True

    # Velocities (t=1..19): observed if BOTH t-1 AND t are observed (translation-invariant!)
    vel = np.zeros((SEQ_LEN - 1, 2), dtype=np.float64)
    vel_mask = np.zeros((SEQ_LEN - 1, 2), dtype=bool)
    raw_vel = (xy[1:] - xy[:-1]) / DT
    rot_vel = rotate_2d(raw_vel, -theta0) if align_rot else raw_vel
    for idx in range(SEQ_LEN - 1):
        t = idx + 1
        if obs_t[t - 1] and obs_t[t]:
            vel[idx] = rot_vel[idx]
            vel_mask[idx] = True

    parts = [dpos.ravel(), vel.ravel()]
    mparts = [pos_mask.ravel(), vel_mask.ravel()]

    if use_bbox:
        bb = np.zeros((SEQ_LEN, 2), dtype=np.float64)
        bb_mask = np.zeros((SEQ_LEN, 2), dtype=bool)
        for t in range(SEQ_LEN):
            if obs_t[t]:
                bb[t] = wh[t]
                bb_mask[t] = True
        parts.append(bb.ravel())
        mparts.append(bb_mask.ravel())

    feat = np.concatenate(parts)
    fmask = np.concatenate(mparts)
    info = {
        "p0": p0,
        "has_origin": has_origin,
        "theta0": theta0,
        "align_rot": align_rot,
    }
    return feat, fmask, info


@dataclass
class FeatureScaler:
    """Train-only isotropic-per-timestep feature scaler with exact inverse transform."""
    align_rot: bool
    use_bbox: bool
    bbox_weight: float
    mean: np.ndarray
    scale: np.ndarray  # divide by scale, then multiply by weight_vec
    weight_vec: np.ndarray

    @classmethod
    def fit(
        cls,
        train_xy: np.ndarray,
        train_wh: np.ndarray,
        align_rot: bool = True,
        use_bbox: bool = True,
        bbox_weight: float = 0.35,
    ) -> "FeatureScaler":
        n = len(train_xy)
        full_obs = np.ones(SEQ_LEN, dtype=bool)
        feats = np.empty(
            (n, POS_DIM + VEL_DIM + (BBOX_DIM if use_bbox else 0)), dtype=np.float64
        )
        for i in range(n):
            f, _, _ = raw_features_single(
                train_xy[i], train_wh[i], full_obs, align_rot=align_rot, use_bbox=use_bbox
            )
            feats[i] = f

        mean = feats.mean(axis=0)
        var = feats.var(axis=0)
        scale = np.ones_like(mean)

        # Isotropic per-timestep scale for 2D position pairs (dx_t, dy_t)
        for t_idx in range(SEQ_LEN - 1):
            c0 = 2 * t_idx
            s = float(np.sqrt(0.5 * (var[c0] + var[c0 + 1])))
            scale[c0] = max(s, 1e-3)
            scale[c0 + 1] = max(s, 1e-3)

        # Isotropic per-timestep scale for 2D velocity pairs (vx_t, vy_t)
        for t_idx in range(SEQ_LEN - 1):
            c0 = POS_DIM + 2 * t_idx
            s = float(np.sqrt(0.5 * (var[c0] + var[c0 + 1])))
            scale[c0] = max(s, 1e-3)
            scale[c0 + 1] = max(s, 1e-3)

        weight_vec = np.ones_like(mean)
        if use_bbox:
            for t in range(SEQ_LEN):
                c0 = POS_DIM + VEL_DIM + 2 * t
                scale[c0] = max(float(np.sqrt(var[c0])), 1e-3)
                scale[c0 + 1] = max(float(np.sqrt(var[c0 + 1])), 1e-3)
                weight_vec[c0] = bbox_weight
                weight_vec[c0 + 1] = bbox_weight

        return cls(
            align_rot=align_rot,
            use_bbox=use_bbox,
            bbox_weight=bbox_weight,
            mean=mean,
            scale=scale,
            weight_vec=weight_vec,
        )

    @property
    def dim(self) -> int:
        return len(self.mean)

    def transform_raw(self, raw_feat: np.ndarray) -> np.ndarray:
        return ((raw_feat - self.mean) / self.scale) * self.weight_vec

    def inverse_transform_raw(self, z_feat: np.ndarray) -> np.ndarray:
        return (z_feat / self.weight_vec) * self.scale + self.mean

    def transform_dataset_complete(self, xy: np.ndarray, wh: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        n = len(xy)
        full_obs = np.ones(SEQ_LEN, dtype=bool)
        Z = np.empty((n, self.dim), dtype=np.float64)
        infos = []
        for i in range(n):
            f, _, info = raw_features_single(
                xy[i], wh[i], full_obs, align_rot=self.align_rot, use_bbox=self.use_bbox
            )
            Z[i] = self.transform_raw(f)
            infos.append(info)
        return Z, infos

    def encode_query(
        self, xy: np.ndarray, wh: np.ndarray, obs_t: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        f, fmask, info = raw_features_single(
            xy, wh, obs_t, align_rot=self.align_rot, use_bbox=self.use_bbox
        )
        z = self.transform_raw(f)
        z = np.where(fmask, z, 0.0)
        return z, fmask, info

    def decode_positions_to_pixels(
        self, z_feat: np.ndarray, info: dict, anchor_shift_t: int | None = None, true_xy_anchor: np.ndarray | None = None
    ) -> np.ndarray:
        """Inverse transform standardized feature vector back to (20, 2) native image pixels.

        Standard case (has_origin=True):
          Reconstructs p_0 = info['p0'], p_{1..19} = p_0 + R(+theta0) * dpos_{1..19}.
        Optional continuity anchor (anchor_shift_t, e.g., t=7 for forecasting):
          Not used by default so exact inverse transform is preserved; if requested,
          shifts predicted future to connect cleanly at anchor_shift_t.
        """
        raw = self.inverse_transform_raw(np.asarray(z_feat, dtype=np.float64))
        dpos = raw[:POS_DIM].reshape(SEQ_LEN - 1, 2)
        if info["align_rot"]:
            dpos = rotate_2d(dpos, info["theta0"])
        xy_rec = np.zeros((SEQ_LEN, 2), dtype=np.float64)
        xy_rec[0] = info["p0"]
        xy_rec[1:] = info["p0"][None, :] + dpos
        if anchor_shift_t is not None and true_xy_anchor is not None:
            delta = true_xy_anchor - xy_rec[anchor_shift_t]
            xy_rec[anchor_shift_t + 1 :] += delta[None, :]
            xy_rec[anchor_shift_t] = true_xy_anchor
        return xy_rec

    def decode_canonical_pixels(self, z_feat: np.ndarray) -> np.ndarray:
        """Decode standardized feature vector to canonical origin-centered (20, 2) trajectory
        (used for Task C inverse queries: hard=True on class/maneuver -> canonical trajectory)."""
        raw = self.inverse_transform_raw(np.asarray(z_feat, dtype=np.float64))
        dpos = raw[:POS_DIM].reshape(SEQ_LEN - 1, 2)
        xy_rec = np.zeros((SEQ_LEN, 2), dtype=np.float64)
        xy_rec[1:] = dpos
        return xy_rec


def build_plus_matrix(cls_ids: np.ndarray, man_ids: np.ndarray) -> np.ndarray:
    """Build (N, 11) one-hot R+ matrix: [6 object classes | 5 kinematic maneuvers]."""
    n = len(cls_ids)
    plus = np.zeros((n, N_CLASSES + N_MANEUVERS), dtype=np.float64)
    plus[np.arange(n), cls_ids] = 1.0
    plus[np.arange(n), N_CLASSES + man_ids] = 1.0
    return plus


def build_synpre_instruction(
    Z_minus: np.ndarray,
    cls_ids: np.ndarray,
    man_ids: np.ndarray,
    symbols: list[str] | None = None,
    name: str = "sdd_unified",
    mass: np.ndarray | None = None,
) -> Instruction:
    """Build the unified Syn2Pre Instruction (CoreISA 0.1) storing complete trajectories
    on R- and [class_onehot, maneuver_onehot] on R+."""
    plus = build_plus_matrix(cls_ids, man_ids)
    if symbols is None:
        symbols = [f"w{i}" for i in range(len(Z_minus))]
    return Instruction(name=name, minus=Z_minus, plus=plus, symbols=symbols, mass=mass)


def query_to_boundary(z: np.ndarray, fmask: np.ndarray) -> list[float | None]:
    """Convert standardized query vector + boolean mask to Syn2Pre boundary list (None = unobserved)."""
    return [float(z[i]) if fmask[i] else None for i in range(len(z))]


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        if tp + fp + fn == 0:
            continue
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        f1s.append(f1)
    return float(np.mean(f1s)) if f1s else 0.0


def compute_ade_fde(pred_xy: np.ndarray, true_xy: np.ndarray, eval_mask: np.ndarray) -> tuple[float, float, float]:
    """Compute ADE, FDE, and RMSE in native pixels over timesteps where eval_mask is True."""
    diff = pred_xy[eval_mask] - true_xy[eval_mask]  # (K, 2)
    dists = np.linalg.norm(diff, axis=1)
    ade = float(dists.mean())
    fde = float(dists[-1])
    rmse = float(np.sqrt(np.mean(dists ** 2)))
    return ade, fde, rmse


def verify_roundtrip_and_speed():
    import time
    data_path = Path(__file__).resolve().parent.parent / "results" / "sdd_processed.npz"
    d = np.load(data_path, allow_pickle=True)
    tr_xy, tr_wh = d["train_xy"], d["train_wh"]
    te_xy, te_wh = d["test_xy"], d["test_wh"]

    for align_rot in [False, True]:
        scaler = FeatureScaler.fit(tr_xy, tr_wh, align_rot=align_rot, use_bbox=True, bbox_weight=0.35)
        Z_te, infos = scaler.transform_dataset_complete(te_xy[:200], te_wh[:200])
        max_err = 0.0
        for i in range(200):
            rec = scaler.decode_positions_to_pixels(Z_te[i], infos[i])
            err = float(np.max(np.abs(rec - te_xy[i])))
            max_err = max(max_err, err)
        print(f"Roundtrip max pixel error (align_rot={align_rot}): {max_err:.3e} px")
        assert max_err < 1e-4

    # Benchmark actual Core.execute() speed with full N=16019 memory
    scaler = FeatureScaler.fit(tr_xy, tr_wh, align_rot=True, use_bbox=True, bbox_weight=0.35)
    Z_tr, _ = scaler.transform_dataset_complete(tr_xy, tr_wh)
    I = build_synpre_instruction(Z_tr, d["train_cls"], d["train_man"])
    core = Core()
    obs_m = TIME_MASKS["forecast_8_12"]
    t0 = time.perf_counter()
    for i in range(50):
        z, fm, _ = scaler.encode_query(te_xy[i], te_wh[i], obs_m)
        q = query_to_boundary(z, fm)
        _ = core.execute(I, minus=q, plus=None, temperature=1.0, mode="exact", hard=False)
    dt = time.perf_counter() - t0
    print(f"Core.execute() (N={len(Z_tr)}, d={Z_tr.shape[1]}): {1000*dt/50:.2f} ms/query (ticks={core.ticks})")


if __name__ == "__main__":
    verify_roundtrip_and_speed()
