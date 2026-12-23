"""100% Pure-Syn²Pre Visual Feature Encoder (Zero Neural Networks).

All convolutional filter responses (Sobel-X, Sobel-Y, Center-Surround Laplacian,
and learned 4x4x3 local patch prototypes) execute LIVE through ``BipolarOS.execute``
and ``synpre.primitives.adapt`` inside the native Syn²Pre kernel.

Design goals for Stanford Drone Dataset (aerial bird's-eye view):
- Rotation invariance (360-degree top-down objects): gradient magnitudes, radial
  center-vs-ring Laplacian energy, and center-vs-outer-quadrant learned patch
  responses are invariant to object orientation.
- Works for BOTH moving AND stationary objects: strong center-vs-surround color
  and contrast cues separate stationary parked cars / standing pedestrians from
  campus background even with zero motion signal.
- Native Syn²Pre missing-coordinate marginalization: the trailing 3 motion
  coordinates ``[motion_energy, fg_fill_ratio, motion_contrast]`` are populated
  when a foreground map is available and set to ``NaN`` (``None`` on boundary)
  during pure single-frame / static queries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image

from .syn2pre_bridge import BipolarOS, Instruction, core_adapt, to_boundary

# Exact 3x3 analytical kernels installed via the Syn²Pre bipolar theorem
_BIPOLAR_KERNELS: dict[str, np.ndarray] = {
    "sobel_x": np.array(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float64
    ) / 4.0,
    "sobel_y": np.array(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=np.float64
    ) / 4.0,
    "laplacian": np.array(
        [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], dtype=np.float64
    ) / 4.0,
}

# Number of trailing motion/foreground coordinates (masked as None in single-frame mode)
N_MOTION_FEATURES = 3


def _resize_rgb(crop: np.ndarray, size: int) -> np.ndarray:
    """Resize RGB uint8/float crop to ``(size, size, 3)`` float64 in ``[0, 1]``."""
    arr = np.asarray(crop)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr).resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64) / 255.0


def _rgb_to_luma(rgb01: np.ndarray) -> np.ndarray:
    return 0.299 * rgb01[..., 0] + 0.587 * rgb01[..., 1] + 0.114 * rgb01[..., 2]


def _rgb_to_saturation(rgb01: np.ndarray) -> np.ndarray:
    cmax = rgb01.max(axis=-1)
    cmin = rgb01.min(axis=-1)
    return np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)


def extract_crop_and_surround(
    frame_rgb: np.ndarray,
    box: Sequence[float],
    *,
    crop_size: int = 8,
    context_scale: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Extract normalized ``(crop_size, crop_size, 3)`` crop and surround ring pixels.

    Returns:
      crop01: ``(crop_size, crop_size, 3)`` float64 in ``[0, 1]``
      ring_rgb01: ``(M, 3)`` float64 in ``[0, 1]`` sampled from the outer context ring
      wh: ``(width_px, height_px)`` of the clamped box
    """
    H, W = frame_rgb.shape[:2]
    x1 = int(np.clip(np.floor(box[0]), 0, W - 1))
    y1 = int(np.clip(np.floor(box[1]), 0, H - 1))
    x2 = int(np.clip(np.ceil(box[2]), x1 + 1, W))
    y2 = int(np.clip(np.ceil(box[3]), y1 + 1, H))

    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    crop_raw = frame_rgb[y1:y2, x1:x2]
    crop01 = _resize_rgb(crop_raw, crop_size)

    # Context ring: expand box by context_scale and keep pixels outside inner box
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    rw = max(w * context_scale, w + 8.0)
    rh = max(h * context_scale, h + 8.0)
    rx1 = int(np.clip(np.floor(cx - 0.5 * rw), 0, W - 1))
    ry1 = int(np.clip(np.floor(cy - 0.5 * rh), 0, H - 1))
    rx2 = int(np.clip(np.ceil(cx + 0.5 * rw), rx1 + 1, W))
    ry2 = int(np.clip(np.ceil(cy + 0.5 * rh), ry1 + 1, H))

    outer = frame_rgb[ry1:ry2, rx1:rx2]
    oh, ow = outer.shape[:2]
    # Subsample outer patch if very large for speed
    step_y = max(1, oh // 24)
    step_x = max(1, ow // 24)
    ys = np.arange(ry1, ry2, step_y)
    xs = np.arange(rx1, rx2, step_x)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    in_inner = (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)
    outer_sub = frame_rgb[yy, xx]
    ring_pixels = outer_sub[~in_inner]
    if len(ring_pixels) == 0:
        ring_pixels = outer_sub.reshape(-1, 3)
    ring_rgb01 = ring_pixels.astype(np.float64) / 255.0
    return crop01, ring_rgb01, (float(w), float(h))


def _sample_4x4_patches(crop01: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Extract center 4x4x3 patch and 4 quadrant 4x4x3 patches from an 8x8x3 crop."""
    # crop01 has shape (8, 8, 3)
    center = crop01[2:6, 2:6, :].ravel()
    quads = [
        crop01[0:4, 0:4, :].ravel(),
        crop01[0:4, 4:8, :].ravel(),
        crop01[4:8, 0:4, :].ravel(),
        crop01[4:8, 4:8, :].ravel(),
    ]
    return center, quads


class Syn2PreVisualBank:
    """Pure-Syn²Pre 2D Filter Bank living inside a ``BipolarOS``.

    Installs:
    1. Exact bipolar analytical Conv2D instructions (``vb.sobel_x``, ``vb.sobel_y``,
       ``vb.laplacian``) via the bipolar theorem (``+alpha*K``, ``-alpha*K``).
    2. An unsupervised learned local ``4x4x3`` patch prototype instruction
       (``vb.patch_bank``) acquired via ``novelty_adapt`` (``Core.execute``,
       ``Core.choose``, and ``synpre.primitives.adapt``).
    """

    def __init__(
        self,
        os_inst: BipolarOS,
        *,
        name: str = "vb",
        n_learned_filters: int = 8,
        alpha: float = 1e-3,
        patch_temperature: float = 0.35,
    ) -> None:
        self.os = os_inst
        self.name = name
        self.n_learned_filters = int(n_learned_filters)
        self.alpha = float(alpha)
        self.patch_temperature = float(patch_temperature)
        self.bipolar_names: dict[str, str] = {}
        self.patch_bank_name = f"{name}.patch_bank"
        self._install_bipolar_filters()

    def _install_bipolar_filters(self) -> None:
        """Install Sobel-X, Sobel-Y, and Laplacian as native 2-witness instructions."""
        T = 1.0
        plus_endpoints = np.array([[T / self.alpha], [-T / self.alpha]], dtype=np.float64)
        for kname, kernel in _BIPOLAR_KERNELS.items():
            iname = f"{self.name}.{kname}"
            kvec = kernel.ravel()
            if iname not in self.os.instructions:
                instr = Instruction(
                    name=iname,
                    minus=np.vstack([self.alpha * kvec, -self.alpha * kvec]),
                    plus=plus_endpoints.copy(),
                    symbols=["+filter", "-filter"],
                    mass=np.array([1.0, 1.0], dtype=np.float64),
                    cost=np.array([0.0, 0.0], dtype=np.float64),
                    provenance={
                        "layer": "Syn2PreBipolarConv2D",
                        "kernel": kname,
                        "alpha": self.alpha,
                        "temperature": T,
                    },
                )
                self.os.install(instr)
            self.bipolar_names[kname] = iname

    def educate_patch_bank(
        self,
        crops01: Sequence[np.ndarray],
        *,
        eta: float = 0.15,
        epochs: int = 2,
        max_patches: int = 400,
        seed: int = 42,
    ) -> Instruction:
        """Educate K local 4x4x3 prototypes natively using Core.execute + Core.choose + adapt."""
        patches: list[np.ndarray] = []
        for crop in crops01:
            if crop.shape != (8, 8, 3):
                crop = _resize_rgb(crop, 8)
            center, quads = _sample_4x4_patches(crop)
            patches.append(center)
            patches.extend(quads)

        if not patches:
            # Fallback deterministic basis patches if no crops provided
            rng = np.random.default_rng(seed)
            prototypes = rng.uniform(0.1, 0.9, size=(self.n_learned_filters, 48))
        else:
            rng = np.random.default_rng(seed)
            arr = np.asarray(patches, dtype=np.float64)
            if len(arr) > max_patches:
                idx = rng.choice(len(arr), size=max_patches, replace=False)
                arr = arr[idx]

            # Subtract per-patch mean luminance slightly? Keep raw RGB01 centered by 0.5
            arr_c = arr - 0.5
            k_target = min(self.n_learned_filters, len(arr_c))

            # Step 1: Novelty-driven acquisition using Core.execute + Core.choose
            selected = [arr_c[0].copy()]
            for _ in range(1, k_target):
                tmp_instr = Instruction(
                    name="@pb_acq",
                    minus=np.asarray(selected, dtype=np.float64),
                    plus=np.eye(len(selected), dtype=np.float64),
                    symbols=[f"f{i}" for i in range(len(selected))],
                )
                # Evaluate residual energy on a subsample for speed
                cand_idx = rng.choice(len(arr_c), size=min(len(arr_c), 80), replace=False)
                energies = []
                for ci in cand_idx:
                    res = self.os.core.execute(
                        tmp_instr, minus=arr_c[ci].tolist(), temperature=self.patch_temperature, mode="exact"
                    )
                    energies.append(float(res["energy"]))
                # Core.choose minimizes loss -> pass -energies to pick highest novelty!
                win_pos = self.os.core.choose(list(range(len(cand_idx))), [-e for e in energies])
                selected.append(arr_c[cand_idx[win_pos]].copy())

            # Pad if fewer unique patches than n_learned_filters
            while len(selected) < self.n_learned_filters:
                selected.append(selected[-1].copy() + rng.normal(0.0, 0.05, size=48))

            prototypes = np.asarray(selected, dtype=np.float64)

            # Step 2: Local residual refinement via native synpre.primitives.adapt
            for _ in range(epochs):
                order = rng.permutation(len(arr_c))
                instr_iter = Instruction(
                    name="@pb_refine",
                    minus=prototypes,
                    plus=np.eye(self.n_learned_filters, dtype=np.float64),
                    symbols=[f"f{i}" for i in range(self.n_learned_filters)],
                )
                for idx in order:
                    p = arr_c[idx]
                    res = self.os.core.execute(
                        instr_iter, minus=p.tolist(), temperature=self.patch_temperature, mode="exact"
                    )
                    w_idx = int(res["index"])
                    core_adapt(prototypes[w_idx], p - prototypes[w_idx], eta=eta)
                    instr_iter.minus[w_idx] = prototypes[w_idx]

        instr = Instruction(
            name=self.patch_bank_name,
            minus=prototypes,
            plus=np.eye(self.n_learned_filters, dtype=np.float64),
            symbols=[f"p{i}" for i in range(self.n_learned_filters)],
            provenance={
                "layer": "Syn2PreLearnedPatchBank",
                "patch_shape": [4, 4, 3],
                "temperature": self.patch_temperature,
            },
        )
        self.os.install(instr)
        return instr

    def has_patch_bank(self) -> bool:
        return self.patch_bank_name in self.os.instructions

    def _run_bipolar_grid(self, luma8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run exact bipolar Sobel-X, Sobel-Y, and Laplacian on 8x8 luma with stride 2 (3x3 grid)."""
        # 3x3 patches at offsets (0, 2, 4) -> 3x3 = 9 spatial positions
        gx = np.empty((3, 3), dtype=np.float64)
        gy = np.empty((3, 3), dtype=np.float64)
        lap = np.empty((3, 3), dtype=np.float64)
        sx_name = self.bipolar_names["sobel_x"]
        sy_name = self.bipolar_names["sobel_y"]
        lp_name = self.bipolar_names["laplacian"]

        for r_i, r0 in enumerate((0, 2, 4)):
            for c_i, c0 in enumerate((0, 2, 4)):
                patch_list = luma8[r0 : r0 + 3, c0 : c0 + 3].ravel().tolist()
                gx[r_i, c_i] = self.os.execute(sx_name, minus=patch_list, temperature=1.0, mode="exact")["plus"][0]
                gy[r_i, c_i] = self.os.execute(sy_name, minus=patch_list, temperature=1.0, mode="exact")["plus"][0]
                lap[r_i, c_i] = self.os.execute(lp_name, minus=patch_list, temperature=1.0, mode="exact")["plus"][0]
        return gx, gy, lap

    def encode_crop(
        self,
        frame_rgb: np.ndarray,
        box: Sequence[float],
        *,
        motion_features: Sequence[float | None] | None = None,
        frame_ref_diag: float | None = None,
        box_wh_override: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Encode one candidate bounding box into a rotation-invariant pure-Syn²Pre feature vector.

        Feature layout (total D = 40 when ``n_learned_filters=8``):
          [0..3]   Geometry (scale & rotation-invariant aspect ratio):
                   log(min_dim), log(max_dim), log(area), aspect_ratio (max/min)
          [4..9]   Inner crop RGB mean (3) & RGB std (3)
          [10..12] Center-vs-Surround RGB signed contrast (crop_mean - ring_mean)
          [13..17] Luminance & Saturation contrast:
                   luma_mean, luma_std, abs_luma_contrast, sat_mean, sat_contrast
          [18..23] Bipolar Syn²Pre Conv2D (Sobel + Laplacian, 3x3 spatial grid):
                   grad_mag_mean, grad_mag_max, grad_center_vs_border,
                   lap_center, lap_abs_mean, lap_border_mean
          [24..31] Learned Syn²Pre 4x4x3 Patch Bank (center 4x4 response, K=8)
          [32..36] Learned Patch Bank spatial summary (5):
                   quad_mean_max, quad_mean_entropy, center_vs_quad_l1,
                   center_energy, quad_energy_mean
          [37..39] Optional motion/foreground features (NaN -> None in single-frame mode!):
                   motion_energy, fg_fill_ratio, motion_vs_surround
        """
        crop01, ring_rgb01, (w, h) = extract_crop_and_surround(frame_rgb, box, crop_size=8)
        if box_wh_override is not None:
            w, h = float(box_wh_override[0]), float(box_wh_override[1])

        # Normalize box scale optionally against reference resolution (~1400x1900 diag ≈ 2360)
        scale_norm = 1.0 if frame_ref_diag is None else (2360.0 / max(frame_ref_diag, 1.0))
        w_n = max(w * scale_norm, 1.0)
        h_n = max(h * scale_norm, 1.0)
        min_d = min(w_n, h_n)
        max_d = max(w_n, h_n)
        geom = np.array(
            [
                np.log1p(min_d),
                np.log1p(max_d),
                np.log1p(w_n * h_n),
                min(max_d / max(min_d, 1.0), 6.0),
            ],
            dtype=np.float64,
        )

        # Inner color & center-vs-surround contrast
        crop_flat = crop01.reshape(-1, 3)
        rgb_mean = crop_flat.mean(axis=0)
        rgb_std = crop_flat.std(axis=0)
        ring_mean = ring_rgb01.mean(axis=0)
        rgb_contrast = rgb_mean - ring_mean

        luma_crop = _rgb_to_luma(crop01)
        luma_ring = _rgb_to_luma(ring_rgb01)
        sat_crop = _rgb_to_saturation(crop01)
        sat_ring = _rgb_to_saturation(ring_rgb01)
        luma_sat = np.array(
            [
                float(luma_crop.mean()),
                float(luma_crop.std()),
                float(abs(luma_crop.mean() - luma_ring.mean())),
                float(sat_crop.mean()),
                float(sat_crop.mean() - sat_ring.mean()),
            ],
            dtype=np.float64,
        )

        # Bipolar Syn²Pre Conv2D responses (LIVE via BipolarOS.execute!)
        gx, gy, lap = self._run_bipolar_grid(luma_crop)
        gmag = np.hypot(gx, gy)
        border_mask = np.ones((3, 3), dtype=bool)
        border_mask[1, 1] = False
        conv_feats = np.array(
            [
                float(gmag.mean()),
                float(gmag.max()),
                float(gmag[1, 1] - gmag[border_mask].mean()),
                float(lap[1, 1]),
                float(np.abs(lap).mean()),
                float(lap[border_mask].mean()),
            ],
            dtype=np.float64,
        )

        # Learned Syn²Pre Patch Bank responses (LIVE via BipolarOS.execute!)
        if self.has_patch_bank():
            center_p, quad_ps = _sample_4x4_patches(crop01)
            c_res = self.os.execute(
                self.patch_bank_name,
                minus=(center_p - 0.5).tolist(),
                temperature=self.patch_temperature,
                mode="exact",
            )
            c_resp = np.asarray(c_res["plus"], dtype=np.float64)
            c_en = float(c_res["energy"])

            q_resps = []
            q_ens = []
            for qp in quad_ps:
                qr = self.os.execute(
                    self.patch_bank_name,
                    minus=(qp - 0.5).tolist(),
                    temperature=self.patch_temperature,
                    mode="exact",
                )
                q_resps.append(np.asarray(qr["plus"], dtype=np.float64))
                q_ens.append(float(qr["energy"]))
            q_mean = np.mean(q_resps, axis=0)
            q_entropy = float(-np.sum(q_mean * np.log(np.clip(q_mean, 1e-12, 1.0))))
            pb_summary = np.array(
                [
                    float(q_mean.max()),
                    q_entropy,
                    float(np.abs(c_resp - q_mean).sum()),
                    float(np.log1p(c_en)),
                    float(np.log1p(np.mean(q_ens))),
                ],
                dtype=np.float64,
            )
        else:
            c_resp = np.zeros(self.n_learned_filters, dtype=np.float64)
            pb_summary = np.zeros(5, dtype=np.float64)

        # Optional motion features (NaN -> None on Syn²Pre boundary in single-frame mode)
        if motion_features is None:
            mot = np.full(N_MOTION_FEATURES, np.nan, dtype=np.float64)
        else:
            mot = np.array(
                [np.nan if v is None else float(v) for v in motion_features],
                dtype=np.float64,
            )
            if mot.shape != (N_MOTION_FEATURES,):
                raise ValueError(f"Expected {N_MOTION_FEATURES} motion features, got {mot.shape}")

        return np.concatenate([geom, rgb_mean, rgb_std, rgb_contrast, luma_sat, conv_feats, c_resp, pb_summary, mot])

    @property
    def feature_dim(self) -> int:
        return 4 + 3 + 3 + 3 + 5 + 6 + self.n_learned_filters + 5 + N_MOTION_FEATURES


@dataclass
class FeatureStandardizer:
    """Train-only feature standardizer with optional group weights and NaN preservation."""

    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        min_std: float = 1e-4,
    ) -> "FeatureStandardizer":
        arr = np.asarray(X, dtype=np.float64)
        mean = np.nanmean(arr, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.nanstd(arr, axis=0)
        std = np.where(np.isfinite(std) & (std > min_std), std, 1.0)
        w = np.ones(arr.shape[1], dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        return cls(mean=mean, std=std, weights=w)

    def transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return ((arr - self.mean) / self.std) * self.weights

    def to_boundary(self, x: np.ndarray) -> list[float | None]:
        return to_boundary(self.transform(x))

    def dump(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "weights": self.weights.tolist(),
        }

    @classmethod
    def load(cls, d: dict) -> "FeatureStandardizer":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float64),
            std=np.asarray(d["std"], dtype=np.float64),
            weights=np.asarray(d["weights"], dtype=np.float64),
        )


def default_visual_feature_weights(feature_dim: int) -> np.ndarray:
    """Balanced coordinate weights emphasizing scale, contrast, and Syn²Pre filters."""
    w = np.ones(feature_dim, dtype=np.float64)
    # Geometry (scale + aspect ratio): strong discriminator across SDD classes
    w[0:4] = 1.35
    # Center-vs-surround RGB + luma/sat contrast: key for stationary object detection!
    w[10:18] = 1.25
    # Bipolar Syn²Pre Conv2D (Sobel + Laplacian): edge & blob structure
    w[18:24] = 1.15
    # Learned Syn²Pre patch bank: slightly tempered so 13 dims don't drown geometry
    w[24 : feature_dim - N_MOTION_FEATURES] = 0.75
    # Optional trailing motion features: helpful when present, never dominating appearance
    w[feature_dim - N_MOTION_FEATURES :] = 0.70
    return w
