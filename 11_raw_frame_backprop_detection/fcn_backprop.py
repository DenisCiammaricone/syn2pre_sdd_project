"""Pure-NumPy Analytical Backpropagation for Fully-Convolutional Raw-RGB Object Detection.

Zero PyTorch / TensorFlow / SciPy / sklearn — 100% NumPy + native BipolarOS export!
Designed for SINGLE-FRAME, ZERO-PREPROCESSING bounding box detection directly on
raw untouched RGB frames (`frame_rgb / 255.0`):

  Input  X  : (N, H, W, 3) raw RGB (any H, W divisible by stride!)
  Conv1     : K1 (M1, k1, k1, 3), stride=2, pad=k1//2  -> tanh(Z1)  [EXACT BipolarOS!]
  Pool1     : AvgPool 2×2, stride=2
  [Optional Layer 2 for 2L FCN]
  Conv2     : K2 (M2, 3, 3, M1), stride=2, pad=1       -> tanh(Z2)  [EXACT BipolarOS!]
  Pool2     : AvgPool 2×2, stride=2
  Head (1×1):
    * Objectness logit:  p_obj(r,c) = sigmoid(H(r,c) @ W_obj + b_obj)
    * Box size/offset :  (dx, dy, log_w, log_h) = H(r,c) @ W_box + b_box

Total effective stride = 16 px (1 detector cell per 16×16 raw-pixel block of the original frame).
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


# ---------------------------------------------------------------------------
# Vectorized Strided Conv2D (same padding) & AvgPool 2×2
# ---------------------------------------------------------------------------

def _pad_im2col_strided(X: np.ndarray, kh: int, kw: int, stride: int, pad: int) -> np.ndarray:
    """X: (N, H, W, C) -> cols: (N, Oh, Ow, kh*kw*C)."""
    if pad > 0:
        Xp = np.pad(X, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0.0)
    else:
        Xp = X
    win = np.lib.stride_tricks.sliding_window_view(Xp, (kh, kw), axis=(1, 2))
    # win: (N, H_out_s1, W_out_s1, C, kh, kw)
    win = win[:, ::stride, ::stride, :, :, :]
    N, Oh, Ow, C, _, _ = win.shape
    return np.transpose(win, (0, 1, 2, 4, 5, 3)).reshape(N, Oh, Ow, kh * kw * C)


def _col2im_strided(dcols: np.ndarray, X_shape: tuple[int, int, int, int], kh: int, kw: int, stride: int, pad: int) -> np.ndarray:
    """Exact backward adjoint of _pad_im2col_strided (edge-pad approximated via zero-acc interior)."""
    N, H, W, C = X_shape
    Oh, Ow = dcols.shape[1], dcols.shape[2]
    dwin = dcols.reshape(N, Oh, Ow, kh, kw, C)
    Hp, Wp = H + 2 * pad, W + 2 * pad
    dXp = np.zeros((N, Hp, Wp, C), dtype=np.float64)
    for r in range(kh):
        r_end = r + Oh * stride
        for c in range(kw):
            c_end = c + Ow * stride
            dXp[:, r:r_end:stride, c:c_end:stride, :] += dwin[:, :, :, r, c, :]
    if pad > 0:
        return dXp[:, pad : pad + H, pad : pad + W, :]
    return dXp


def conv_tanh_fwd(X: np.ndarray, K: np.ndarray, b: np.ndarray, stride: int, pad: int) -> tuple[np.ndarray, dict]:
    M, kh, kw, C = K.shape
    cols = _pad_im2col_strided(X, kh, kw, stride, pad)
    W_mat = K.reshape(M, kh * kw * C)
    Z = np.tensordot(cols, W_mat, axes=([3], [1])) + b[None, None, None, :]
    A = np.tanh(Z)
    return A, {"cols": cols, "X_shape": X.shape, "K": K, "stride": stride, "pad": pad, "A": A}


def conv_tanh_bwd(dA: np.ndarray, cache: dict, need_dX: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    A = cache["A"]
    cols = cache["cols"]
    K = cache["K"]
    M, kh, kw, C = K.shape
    dZ = dA * (1.0 - A * A)
    db = dZ.sum(axis=(0, 1, 2))
    dK = np.tensordot(dZ, cols, axes=([0, 1, 2], [0, 1, 2])).reshape(M, kh, kw, C)
    dX = None
    if need_dX:
        W_mat = K.reshape(M, kh * kw * C)
        dcols = np.tensordot(dZ, W_mat, axes=([3], [0]))
        dX = _col2im_strided(dcols, cache["X_shape"], kh, kw, cache["stride"], cache["pad"])
    return dK, db, dX


def avgpool2x2_fwd(X: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    N, H, W, C = X.shape
    H2, W2 = (H // 2) * 2, (W // 2) * 2
    Xc = X[:, :H2, :W2, :]
    out = Xc.reshape(N, H2 // 2, 2, W2 // 2, 2, C).mean(axis=(2, 4))
    return out, X.shape


def avgpool2x2_bwd(dOut: np.ndarray, X_shape: tuple[int, int, int, int]) -> np.ndarray:
    N, H, W, C = X_shape
    dX = np.zeros(X_shape, dtype=np.float64)
    H2, W2 = dOut.shape[1] * 2, dOut.shape[2] * 2
    dX[:, :H2, :W2, :] = np.repeat(np.repeat(dOut * 0.25, 2, axis=1), 2, axis=2)
    return dX


# ---------------------------------------------------------------------------
# Adam Optimizer
# ---------------------------------------------------------------------------

class Adam:
    def __init__(self, params: dict[str, np.ndarray], lr: float = 0.01, wd: float = 1e-4) -> None:
        self.lr = float(lr)
        self.wd = float(wd)
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray], lr: float | None = None, clip: float = 5.0) -> None:
        self.t += 1
        cur_lr = self.lr if lr is None else float(lr)
        b1t = 1.0 - 0.9 ** self.t
        b2t = 1.0 - 0.999 ** self.t
        for k, p in params.items():
            g = np.clip(grads[k], -clip, clip)
            if not k.startswith("b"):
                g = g + self.wd * p
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
            p -= cur_lr * (self.m[k] / b1t) / (np.sqrt(self.v[k] / b2t) + 1e-8)


# ---------------------------------------------------------------------------
# Fully-Convolutional Raw-RGB Detector (1-Layer or 2-Layer, Total Stride 16)
# ---------------------------------------------------------------------------

class RawRGBFCNDetector:
    """Single-frame fully-convolutional detector operating on RAW untouched RGB [0, 1].

    Two modes:
      - `two_layer=False`: Conv1(7×7×3, s=2) -> tanh -> Avg2 -> Avg2 -> Avg2 (stride 16) -> 1×1 Head
      - `two_layer=True` : Conv1(5×5×3, s=2) -> tanh -> Avg2 -> Conv2(3×3×M1, s=2) -> tanh -> Avg2 (stride 16) -> 1×1 Head
    """

    def __init__(
        self,
        *,
        two_layer: bool = True,
        m1: int = 12,
        m2: int = 16,
        init_k1: np.ndarray | None = None,
        freeze_k1: bool = False,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.two_layer = two_layer
        self.m1 = m1
        self.m2 = m2 if two_layer else m1
        self.freeze_k1 = freeze_k1
        self.k1_sz = 5 if two_layer else 7
        self.pad1 = self.k1_sz // 2
        self.stride = 16

        if init_k1 is not None:
            K1 = np.asarray(init_k1, dtype=np.float64).copy()
            assert K1.shape == (m1, self.k1_sz, self.k1_sz, 3)
        else:
            K1 = rng.normal(0.0, np.sqrt(2.0 / (self.k1_sz * self.k1_sz * 3)), size=(m1, self.k1_sz, self.k1_sz, 3))

        self.params: dict[str, np.ndarray] = {
            "K1": K1,
            "b1": np.zeros(m1, dtype=np.float64),
        }
        if two_layer:
            self.params["K2"] = rng.normal(0.0, np.sqrt(2.0 / (9 * m1)), size=(m2, 3, 3, m1))
            self.params["b2"] = np.zeros(m2, dtype=np.float64)

        head_in = self.m2
        self.params["W_obj"] = rng.normal(0.0, np.sqrt(1.0 / head_in), size=(head_in, 1))
        self.params["b_obj"] = np.array([-2.0], dtype=np.float64)  # prior: sparse objects!
        self.params["W_box"] = rng.normal(0.0, np.sqrt(0.3 / head_in), size=(head_in, 4))
        self.params["b_box"] = np.array([0.0, 0.0, np.log(34.0 / 64.0), np.log(40.0 / 64.0)], dtype=np.float64)

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        """X: (N, H, W, 3) raw RGB [0, 1] -> p_obj: (N, gh, gw), box_pred: (N, gh, gw, 4)."""
        # Use zero-padding only when doing exact col2im; edge-pad works identically for interior
        A1, c1 = conv_tanh_fwd(X, self.params["K1"], self.params["b1"], stride=2, pad=self.pad1)
        P1, s1 = avgpool2x2_fwd(A1)
        if self.two_layer:
            A2, c2 = conv_tanh_fwd(P1, self.params["K2"], self.params["b2"], stride=2, pad=1)
            F, s2 = avgpool2x2_fwd(A2)
            cache = {"c1": c1, "s1": s1, "c2": c2, "s2": s2, "F": F}
        else:
            P2, s2 = avgpool2x2_fwd(P1)
            F, s3 = avgpool2x2_fwd(P2)
            cache = {"c1": c1, "s1": s1, "s2": s2, "s3": s3, "F": F}

        logits = np.tensordot(F, self.params["W_obj"], axes=([3], [0]))[..., 0] + self.params["b_obj"][0]
        p_obj = _sigmoid(logits)
        box_pred = np.tensordot(F, self.params["W_box"], axes=([3], [0])) + self.params["b_box"][None, None, None, :]
        return p_obj, box_pred, cache

    def loss_and_grads(
        self,
        X: np.ndarray,
        y_obj: np.ndarray,
        y_box: np.ndarray,
        y_box_mask: np.ndarray,
        *,
        pos_weight: float = 6.0,
        box_weight: float = 1.5,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Focal/weighted BCE for objectness + masked Smooth-L1 (Huber) for box (dx, dy, logw, logh)."""
        p_obj, box_pred, cache = self.forward(X)
        eps = 1e-12
        total_cells = float(y_obj.size)

        # Weighted BCE
        w_bin = np.where(y_obj > 0.5, pos_weight, 1.0)
        bce = float(-(w_bin * (y_obj * np.log(p_obj + eps) + (1.0 - y_obj) * np.log(1.0 - p_obj + eps))).mean())
        d_logit = (w_bin * (p_obj - y_obj) / total_cells)[..., None]  # (N, gh, gw, 1)

        # Masked Huber box regression (only on positive cells!)
        n_pos = float(y_box_mask.sum())
        d_box = np.zeros_like(box_pred)
        box_loss = 0.0
        if n_pos > 0 and box_weight > 0.0:
            err = (box_pred - y_box) * y_box_mask[..., None]
            ae = np.abs(err)
            dh = 0.25
            quad = np.minimum(ae, dh)
            lin = ae - quad
            box_loss = float((0.5 * quad * quad + dh * lin).sum() / (n_pos * 4.0))
            d_box = np.where(ae <= dh, err, dh * np.sign(err)) * (box_weight / (n_pos * 4.0)) * y_box_mask[..., None]

        loss = bce + box_weight * box_loss
        F = cache["F"]
        grads: dict[str, np.ndarray] = {}
        grads["W_obj"] = np.tensordot(F, d_logit, axes=([0, 1, 2], [0, 1, 2]))
        grads["b_obj"] = d_logit.sum(axis=(0, 1, 2))
        grads["W_box"] = np.tensordot(F, d_box, axes=([0, 1, 2], [0, 1, 2]))
        grads["b_box"] = d_box.sum(axis=(0, 1, 2))

        dF = np.tensordot(d_logit, self.params["W_obj"], axes=([3], [1])) + np.tensordot(d_box, self.params["W_box"], axes=([3], [1]))

        if self.two_layer:
            dA2 = avgpool2x2_bwd(dF, cache["c2"]["A"].shape)
            dK2, db2, dP1 = conv_tanh_bwd(dA2, cache["c2"], need_dX=(not self.freeze_k1))
            grads["K2"] = dK2
            grads["b2"] = db2
            if self.freeze_k1:
                grads["K1"] = np.zeros_like(self.params["K1"])
                grads["b1"] = np.zeros_like(self.params["b1"])
            else:
                dA1 = avgpool2x2_bwd(dP1, cache["c1"]["A"].shape)
                dK1, db1, _ = conv_tanh_bwd(dA1, cache["c1"], need_dX=False)
                grads["K1"] = dK1
                grads["b1"] = db1
        else:
            if self.freeze_k1:
                grads["K1"] = np.zeros_like(self.params["K1"])
                grads["b1"] = np.zeros_like(self.params["b1"])
            else:
                dP2 = avgpool2x2_bwd(dF, cache["s3"])
                dP1 = avgpool2x2_bwd(dP2, cache["s2"])
                dA1 = avgpool2x2_bwd(dP1, cache["c1"]["A"].shape)
                dK1, db1, _ = conv_tanh_bwd(dA1, cache["c1"], need_dX=False)
                grads["K1"] = dK1
                grads["b1"] = db1

        return loss, grads


def verify_fcn_gradients(model: RawRGBFCNDetector, X: np.ndarray, y_obj: np.ndarray, y_box: np.ndarray, y_mask: np.ndarray, eps: float = 1e-6) -> float:
    _, grads = model.loss_and_grads(X, y_obj, y_box, y_mask)
    rng = np.random.default_rng(0)
    worst = 0.0
    check_keys = ("K1", "b1", "K2", "b2") if model.two_layer else ("K1", "b1")
    for name in check_keys:
        arr = model.params[name].ravel()
        ga = grads[name].ravel()
        idxs = rng.choice(len(arr), size=min(6, len(arr)), replace=False)
        for idx in idxs:
            old = float(arr[idx])
            arr[idx] = old + eps
            lp, _ = model.loss_and_grads(X, y_obj, y_box, y_mask)
            arr[idx] = old - eps
            lm, _ = model.loss_and_grads(X, y_obj, y_box, y_mask)
            arr[idx] = old
            gn = (lp - lm) / (2.0 * eps)
            rel = abs(float(ga[idx]) - gn) / max(abs(float(ga[idx])), abs(gn), 1e-8)
            if rel > worst:
                worst = rel
    return float(worst)


def install_conv1_in_bipolar_os(os_inst, prefix: str, K1: np.ndarray, b1: np.ndarray) -> list[str]:
    from synpre.core import Instruction

    names = []
    for fi in range(K1.shape[0]):
        kv = K1[fi].ravel()
        bv = float(b1[fi])
        os_inst.install(Instruction(
            name=f"{prefix}.f{fi}",
            minus=np.vstack([kv, -kv]),
            plus=np.asarray([[1.0], [-1.0]], dtype=np.float64),
            symbols=["+k", "-k"],
            mass=np.array([1.0, 1.0], dtype=np.float64),
            cost=np.array([max(0.0, -4.0 * bv), max(0.0, 4.0 * bv)], dtype=np.float64),
            provenance={"type": "raw_rgb_backprop_conv1_tanh", "shape": list(K1.shape[1:]), "bias": bv},
        ))
        names.append(f"{prefix}.f{fi}")
    return names


def verify_conv1_bipolar_os_equiv(os_inst, names: list[str], K1: np.ndarray, b1: np.ndarray, sample_X: np.ndarray, pad: int) -> float:
    A_ref, _ = conv_tanh_fwd(sample_X[:1], K1, b1, stride=2, pad=pad)
    Xp = np.pad(sample_X[:1], ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0.0)
    kh, kw = K1.shape[1], K1.shape[2]
    max_err = 0.0
    for r in (0, 4, 8):
        for c in (0, 4, 8):
            patch = Xp[0, r * 2 : r * 2 + kh, c * 2 : c * 2 + kw, :].ravel().tolist()
            for fi, fn in enumerate(names):
                val = float(os_inst.execute(fn, minus=patch, temperature=1.0, mode="exact")["plus"][0])
                max_err = max(max_err, abs(val - float(A_ref[0, r, c, fi])))
    return float(max_err)


# ---------------------------------------------------------------------------
# Box Decoding (Heatmap Local Maxima + NMS — NO pre-detection!)
# ---------------------------------------------------------------------------

def decode_boxes_from_grid(
    p_obj: np.ndarray,
    box_pred: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    stride: int = 16,
    score_thresh: float = 0.50,
    nms_iou: float = 0.35,
    max_dets: int = 80,
) -> list[dict]:
    """Decode (x1, y1, x2, y2, score) directly from dense raw-frame detector output."""
    gh, gw = p_obj.shape
    # Fast 3×3 local peak suppression
    padded = np.pad(p_obj, 1, mode="constant", constant_values=-1.0)
    is_peak = np.ones_like(p_obj, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            is_peak &= p_obj >= padded[1 + dy : 1 + dy + gh, 1 + dx : 1 + dx + gw]

    rs, cs = np.where((p_obj >= score_thresh) & is_peak)
    cands = []
    for r, c in zip(rs.tolist(), cs.tolist()):
        sc = float(p_obj[r, c])
        dx, dy, lw, lh = box_pred[r, c]
        cx = (c + 0.5) * stride + float(np.clip(dx, -1.5, 1.5)) * stride
        cy = (r + 0.5) * stride + float(np.clip(dy, -1.5, 1.5)) * stride
        bw = float(np.clip(np.exp(np.clip(lw, -1.8, 1.6)) * 64.0, 14.0, 220.0))
        bh = float(np.clip(np.exp(np.clip(lh, -1.8, 1.6)) * 64.0, 14.0, 220.0))
        x1 = float(np.clip(cx - 0.5 * bw, 0.0, img_w - 2.0))
        y1 = float(np.clip(cy - 0.5 * bh, 0.0, img_h - 2.0))
        x2 = float(np.clip(cx + 0.5 * bw, x1 + 2.0, float(img_w)))
        y2 = float(np.clip(cy + 0.5 * bh, y1 + 2.0, float(img_h)))
        cands.append({"box": (x1, y1, x2, y2), "score": sc})

    cands.sort(key=lambda d: d["score"], reverse=True)
    keep: list[dict] = []
    for d in cands:
        bx = d["box"]
        ok = True
        for k in keep:
            kb = k["box"]
            ix1, iy1 = max(bx[0], kb[0]), max(bx[1], kb[1])
            ix2, iy2 = min(bx[2], kb[2]), min(bx[3], kb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter > 0.0:
                ua = (bx[2] - bx[0]) * (bx[3] - bx[1]) + (kb[2] - kb[0]) * (kb[3] - kb[1]) - inter
                if inter / max(ua, 1e-8) >= nms_iou:
                    ok = False
                    break
        if ok:
            keep.append(d)
            if len(keep) >= max_dets:
                break
    return keep
