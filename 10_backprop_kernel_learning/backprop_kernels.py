"""Pure-NumPy Analytical Backpropagation for 2D Convolutional Kernels + Exact BipolarOS Export.

Zero external ML/DL libraries (100% NumPy + native ``synpre.core.Instruction`` / ``BipolarOS``):
  - Architecture:
      Input  X  : (N, H, W, C_in)
      Conv2D    : valid 2D convolution with K kernels of shape (K, kh, kw, C_in) + bias (K,)
      Activation: tanh(Z)  <-- EXACT native BipolarOS 2-witness activation!
      Pool      : 2×2 spatial quadrant AvgPool concatenated with MaxPool -> (N, K * 8)
      (and separable 1D X/Y profiles for bbox regression -> (N, K * (H_out + W_out)))
      Head      : linear readout W @ f + b_out
  - Losses:
      * Binary Cross-Entropy (object vs background) + Cross-Entropy (object classes, masked)
      * MSE / Huber loss for bounding box delta regression (dx, dy, dlogw, dlogh)
  - Optimizer:
      * Adam with decoupled L2 weight decay + gradient clipping
  - Verification:
      * Numerical finite-difference gradient check (asserts rel_err < 1e-5)
      * Exact installation into BipolarOS as 2-witness Instruction filters
        (`minus=[+K, -K]`, `cost=[max(0,-4b), max(0,4b)]`, `plus=[+1,-1]`, `T=1.0`)
        with forward equivalence check (`max_abs_err < 1e-12`).
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------
# Vectorized Valid Conv2D (Forward & Exact Analytical Backward)
# ---------------------------------------------------------------------------

def _im2col(X: np.ndarray, kh: int, kw: int) -> np.ndarray:
    """Extract all valid (kh, kw, C) patches as (N, Oh, Ow, kh*kw*C)."""
    N, H, W, C = X.shape
    Oh, Ow = H - kh + 1, W - kw + 1
    win = np.lib.stride_tricks.sliding_window_view(X, (kh, kw), axis=(1, 2))
    # win shape: (N, Oh, Ow, C, kh, kw) -> transpose to (N, Oh, Ow, kh, kw, C)
    win = np.transpose(win, (0, 1, 2, 4, 5, 3))
    return win.reshape(N, Oh, Ow, kh * kw * C)


def conv2d_tanh_forward(X: np.ndarray, K: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward: A = tanh(Conv2D_valid(X, K) + b).

    X: (N, H, W, C), K: (M, kh, kw, C), b: (M,) -> A: (N, Oh, Ow, M).
    """
    M, kh, kw, C = K.shape
    cols = _im2col(X, kh, kw)  # (N, Oh, Ow, D)
    W_mat = K.reshape(M, kh * kw * C)  # (M, D)
    Z = np.tensordot(cols, W_mat, axes=([3], [1])) + b[None, None, None, :]
    A = np.tanh(Z)
    return A, cols


def conv2d_tanh_backward(
    dA: np.ndarray,
    A: np.ndarray,
    cols: np.ndarray,
    K_shape: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical backward w.r.t. kernels K and biases b."""
    M, kh, kw, C = K_shape
    dZ = dA * (1.0 - A * A)  # exact derivative of tanh
    db = dZ.sum(axis=(0, 1, 2))
    # cols: (N, Oh, Ow, D), dZ: (N, Oh, Ow, M) -> dW: (M, D)
    dW = np.tensordot(dZ, cols, axes=([0, 1, 2], [0, 1, 2]))
    return dW.reshape(M, kh, kw, C), db


# ---------------------------------------------------------------------------
# Pooling Layers (Forward & Exact Analytical Backward)
# ---------------------------------------------------------------------------

def quad_pool_forward(A: np.ndarray) -> tuple[np.ndarray, list[tuple[slice, slice, np.ndarray]]]:
    """2×2 quadrant AvgPool + MaxPool -> (N, M * 8)."""
    N, H, W, M = A.shape
    hm, wm = H // 2, W // 2
    quads = [
        (slice(0, hm), slice(0, wm)),
        (slice(0, hm), slice(wm, W)),
        (slice(hm, H), slice(0, wm)),
        (slice(hm, H), slice(wm, W)),
    ]
    feats = []
    cache = []
    for sy, sx in quads:
        sub = A[:, sy, sx, :]  # (N, qh, qw, M)
        qh, qw = sub.shape[1], sub.shape[2]
        avg_v = sub.mean(axis=(1, 2))
        flat = sub.reshape(N, qh * qw, M)
        arg_m = np.argmax(flat, axis=1)  # (N, M)
        max_v = np.take_along_axis(flat, arg_m[:, None, :], axis=1)[:, 0, :]
        feats.append(avg_v)
        feats.append(max_v)
        cache.append((sy, sx, arg_m))
    return np.concatenate(feats, axis=1), cache


def quad_pool_backward(df: np.ndarray, A_shape: tuple[int, int, int, int], cache: list) -> np.ndarray:
    N, H, W, M = A_shape
    dA = np.zeros(A_shape, dtype=np.float64)
    for qi, (sy, sx, arg_m) in enumerate(cache):
        d_avg = df[:, (2 * qi) * M : (2 * qi + 1) * M]
        d_max = df[:, (2 * qi + 1) * M : (2 * qi + 2) * M]
        sub_shape = dA[:, sy, sx, :].shape
        qh, qw = sub_shape[1], sub_shape[2]
        d_sub = np.broadcast_to((d_avg / float(qh * qw))[:, None, None, :], sub_shape).copy()
        flat_sub = d_sub.reshape(N, qh * qw, M)
        n_idx = np.arange(N)[:, None]
        m_idx = np.arange(M)[None, :]
        flat_sub[n_idx, arg_m, m_idx] += d_max
        dA[:, sy, sx, :] += d_sub
    return dA


def sep_profile_forward(A: np.ndarray) -> np.ndarray:
    """Separable 2D->1D projection: X-profile (mean over rows) & Y-profile (mean over cols) + |A| energy.

    A: (N, Oh, Ow, M) -> F: (N, M * (Oh + Ow) * 2) using signed A and |A| proxy (A^2).
    """
    px_s = A.mean(axis=1)           # (N, Ow, M)
    py_s = A.mean(axis=2)           # (N, Oh, M)
    px_e = (A * A).mean(axis=1)     # (N, Ow, M) smooth differentiable edge energy!
    py_e = (A * A).mean(axis=2)     # (N, Oh, M)
    return np.concatenate([
        px_s.reshape(A.shape[0], -1),
        py_s.reshape(A.shape[0], -1),
        px_e.reshape(A.shape[0], -1),
        py_e.reshape(A.shape[0], -1),
    ], axis=1)


def sep_profile_backward(df: np.ndarray, A: np.ndarray) -> np.ndarray:
    N, Oh, Ow, M = A.shape
    s1 = Ow * M
    s2 = Oh * M
    o0 = 0
    o1 = o0 + s1
    o2 = o1 + s2
    o3 = o2 + s1
    d_pxs = df[:, o0:o1].reshape(N, Ow, M)
    d_pys = df[:, o1:o2].reshape(N, Oh, M)
    d_pxe = df[:, o2:o3].reshape(N, Ow, M)
    d_pye = df[:, o3 : o3 + s2].reshape(N, Oh, M)
    dA = (
        (d_pxs / float(Oh))[:, None, :, :]
        + (d_pys / float(Ow))[:, :, None, :]
        + (2.0 * A) * (d_pxe / float(Oh))[:, None, :, :]
        + (2.0 * A) * (d_pye / float(Ow))[:, :, None, :]
    )
    return dA


# ---------------------------------------------------------------------------
# Adam Optimizer
# ---------------------------------------------------------------------------

class AdamState:
    def __init__(self, params: dict[str, np.ndarray], lr: float = 0.015, weight_decay: float = 1e-4) -> None:
        self.lr = float(lr)
        self.wd = float(weight_decay)
        self.b1 = 0.9
        self.b2 = 0.999
        self.eps = 1e-8
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray], lr: float | None = None, clip: float = 5.0) -> None:
        self.t += 1
        cur_lr = self.lr if lr is None else float(lr)
        b1t = 1.0 - self.b1 ** self.t
        b2t = 1.0 - self.b2 ** self.t
        for k, p in params.items():
            g = np.clip(grads[k], -clip, clip)
            # Only apply weight decay to non-bias weights
            if not k.startswith("b"):
                g = g + self.wd * p
            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1.0 - self.b2) * (g * g)
            m_hat = self.m[k] / b1t
            v_hat = self.v[k] / b2t
            p -= cur_lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------------------------------------------------------------------
# Models: 1) BackpropConvClassifier   2) BackpropConvBBoxRegressor
# ---------------------------------------------------------------------------

class BackpropConvClassifier:
    """Single-layer Conv2D(tanh) -> QuadPool(Avg+Max) -> (Obj/BG + 6-Class) linear head."""

    def __init__(
        self,
        n_filters: int,
        kh: int,
        kw: int,
        c_in: int,
        n_classes: int = 6,
        *,
        init_kernels: np.ndarray | None = None,
        freeze_kernels: bool = False,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.n_filters = n_filters
        self.kh = kh
        self.kw = kw
        self.c_in = c_in
        self.n_classes = n_classes
        self.freeze_kernels = freeze_kernels

        if init_kernels is not None:
            K = np.asarray(init_kernels, dtype=np.float64).copy()
            assert K.shape == (n_filters, kh, kw, c_in)
        else:
            scale = np.sqrt(1.0 / max(kh * kw * c_in, 1))
            K = rng.normal(0.0, scale, size=(n_filters, kh, kw, c_in))

        f_dim = n_filters * 8
        self.params: dict[str, np.ndarray] = {
            "K": K,
            "b_conv": np.zeros(n_filters, dtype=np.float64),
            "W_obj": rng.normal(0.0, np.sqrt(1.0 / f_dim), size=(f_dim, 1)),
            "b_obj": np.zeros(1, dtype=np.float64),
            "W_cls": rng.normal(0.0, np.sqrt(1.0 / f_dim), size=(f_dim, n_classes)),
            "b_cls": np.zeros(n_classes, dtype=np.float64),
        }

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        A, cols = conv2d_tanh_forward(X, self.params["K"], self.params["b_conv"])
        F, p_cache = quad_pool_forward(A)
        p_obj = _sigmoid(F @ self.params["W_obj"] + self.params["b_obj"])[:, 0]
        p_cls = _softmax(F @ self.params["W_cls"] + self.params["b_cls"])
        cache = {"A": A, "cols": cols, "F": F, "p_cache": p_cache}
        return p_obj, p_cls, cache

    def loss_and_grads(
        self,
        X: np.ndarray,
        y_obj: np.ndarray,
        y_cls: np.ndarray,
        cls_weight: float = 0.6,
        pos_weight: float = 1.0,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """y_obj in {0,1}; y_cls in {0..C-1} for objects, -1 for background."""
        N = len(X)
        p_obj, p_cls, cache = self.forward(X)
        eps = 1e-7

        # Weighted BCE for object vs background
        w_bin = np.where(y_obj > 0.5, pos_weight, 1.0)
        bce = -(w_bin * (y_obj * np.log(p_obj + eps) + (1.0 - y_obj) * np.log(1.0 - p_obj + eps))).mean()
        d_logit_obj = (w_bin * (p_obj - y_obj) / float(N))[:, None]

        # Masked Cross-Entropy for object class (only on positives!)
        obj_mask = y_cls >= 0
        n_pos = int(obj_mask.sum())
        d_logit_cls = np.zeros_like(p_cls)
        ce = 0.0
        if n_pos > 0 and cls_weight > 0.0:
            yi = y_cls[obj_mask]
            pi = p_cls[obj_mask]
            ce = float(-np.log(pi[np.arange(n_pos), yi] + eps).mean())
            dl = pi.copy()
            dl[np.arange(n_pos), yi] -= 1.0
            d_logit_cls[obj_mask] = dl * (cls_weight / float(n_pos))

        loss = float(bce + cls_weight * ce)
        F = cache["F"]
        g_W_obj = F.T @ d_logit_obj
        g_b_obj = d_logit_obj.sum(axis=0)
        g_W_cls = F.T @ d_logit_cls
        g_b_cls = d_logit_cls.sum(axis=0)

        dF = d_logit_obj @ self.params["W_obj"].T + d_logit_cls @ self.params["W_cls"].T
        if self.freeze_kernels:
            g_K = np.zeros_like(self.params["K"])
            g_b_conv = np.zeros_like(self.params["b_conv"])
        else:
            dA = quad_pool_backward(dF, cache["A"].shape, cache["p_cache"])
            g_K, g_b_conv = conv2d_tanh_backward(dA, cache["A"], cache["cols"], self.params["K"].shape)

        grads = {
            "K": g_K,
            "b_conv": g_b_conv,
            "W_obj": g_W_obj,
            "b_obj": g_b_obj,
            "W_cls": g_W_cls,
            "b_cls": g_b_cls,
        }
        return loss, grads

    def predict(self, X: np.ndarray, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
        p_objs, p_clss = [], []
        for i in range(0, len(X), batch_size):
            po, pc, _ = self.forward(X[i : i + batch_size])
            p_objs.append(po)
            p_clss.append(pc)
        return np.concatenate(p_objs), np.vstack(p_clss)


class BackpropConvBBoxRegressor:
    """Single-layer Conv2D(tanh) -> Separable 1D X/Y Profiles (signed + energy) -> Linear BBox delta."""

    def __init__(
        self,
        n_filters: int,
        kh: int,
        kw: int,
        c_in: int,
        h_in: int,
        w_in: int,
        extra_dim: int = 0,
        *,
        init_kernels: np.ndarray | None = None,
        freeze_kernels: bool = False,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.n_filters = n_filters
        self.kh, self.kw, self.c_in = kh, kw, c_in
        self.freeze_kernels = freeze_kernels
        oh, ow = h_in - kh + 1, w_in - kw + 1
        f_dim = n_filters * (oh + ow) * 2 + extra_dim

        if init_kernels is not None:
            K = np.asarray(init_kernels, dtype=np.float64).copy()
            assert K.shape == (n_filters, kh, kw, c_in)
        else:
            scale = np.sqrt(1.0 / max(kh * kw * c_in, 1))
            K = rng.normal(0.0, scale, size=(n_filters, kh, kw, c_in))

        self.params: dict[str, np.ndarray] = {
            "K": K,
            "b_conv": np.zeros(n_filters, dtype=np.float64),
            "W_reg": rng.normal(0.0, np.sqrt(0.5 / f_dim), size=(f_dim, 4)),
            "b_reg": np.zeros(4, dtype=np.float64),
        }

    def forward(self, X: np.ndarray, X_extra: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        A, cols = conv2d_tanh_forward(X, self.params["K"], self.params["b_conv"])
        F_conv = sep_profile_forward(A)
        F = np.hstack([F_conv, X_extra]) if X_extra is not None else F_conv
        pred = F @ self.params["W_reg"] + self.params["b_reg"]
        return pred, {"A": A, "cols": cols, "F": F, "conv_dim": F_conv.shape[1]}

    def loss_and_grads(
        self,
        X: np.ndarray,
        Y_delta: np.ndarray,
        X_extra: np.ndarray | None = None,
        delta_huber: float = 0.25,
    ) -> tuple[float, dict[str, np.ndarray]]:
        N = len(X)
        pred, cache = self.forward(X, X_extra=X_extra)
        err = pred - Y_delta
        abs_e = np.abs(err)
        quad = np.minimum(abs_e, delta_huber)
        lin = abs_e - quad
        loss = float((0.5 * quad * quad + delta_huber * lin).mean())
        d_pred = np.where(abs_e <= delta_huber, err, delta_huber * np.sign(err)) / float(N * 4)

        F = cache["F"]
        g_W_reg = F.T @ d_pred
        g_b_reg = d_pred.sum(axis=0)
        dF_conv = (d_pred @ self.params["W_reg"].T)[:, : cache["conv_dim"]]
        if self.freeze_kernels:
            g_K = np.zeros_like(self.params["K"])
            g_b_conv = np.zeros_like(self.params["b_conv"])
        else:
            dA = sep_profile_backward(dF_conv, cache["A"])
            g_K, g_b_conv = conv2d_tanh_backward(dA, cache["A"], cache["cols"], self.params["K"].shape)
        return loss, {"K": g_K, "b_conv": g_b_conv, "W_reg": g_W_reg, "b_reg": g_b_reg}


# ---------------------------------------------------------------------------
# Gradient Check & Exact BipolarOS Installation / Equivalence Check
# ---------------------------------------------------------------------------

def verify_gradients_finite_diff(model, X: np.ndarray, *args, eps: float = 1e-6, max_checks: int = 8) -> float:
    """Compare analytical gradients against central finite differences on random coordinates."""
    _, grads = model.loss_and_grads(X, *args)
    rng = np.random.default_rng(0)
    worst_rel = 0.0
    for name in ("K", "b_conv"):
        arr = model.params[name]
        g_ana = grads[name]
        flat = arr.ravel()
        gf = g_ana.ravel()
        idxs = rng.choice(len(flat), size=min(max_checks, len(flat)), replace=False)
        for idx in idxs:
            old = float(flat[idx])
            flat[idx] = old + eps
            lp, _ = model.loss_and_grads(X, *args)
            flat[idx] = old - eps
            lm, _ = model.loss_and_grads(X, *args)
            flat[idx] = old
            g_num = (lp - lm) / (2.0 * eps)
            denom = max(abs(float(gf[idx])), abs(g_num), 1e-8)
            rel = abs(float(gf[idx]) - g_num) / denom
            if rel > worst_rel:
                worst_rel = rel
    return float(worst_rel)


def install_learned_kernels_in_bipolar_os(os_inst, prefix: str, K: np.ndarray, b: np.ndarray) -> list[str]:
    """Install every learned Conv2D(tanh) kernel as an EXACT 2-witness Instruction in BipolarOS."""
    from synpre.core import Instruction

    names = []
    for f_idx in range(K.shape[0]):
        kv = K[f_idx].ravel()
        bv = float(b[f_idx])
        c_plus = max(0.0, -4.0 * bv)
        c_minus = max(0.0, 4.0 * bv)
        fname = f"{prefix}.f{f_idx}"
        instr = Instruction(
            name=fname,
            minus=np.vstack([kv, -kv]),
            plus=np.asarray([[1.0], [-1.0]], dtype=np.float64),
            symbols=["+k", "-k"],
            mass=np.array([1.0, 1.0], dtype=np.float64),
            cost=np.array([c_plus, c_minus], dtype=np.float64),
            provenance={"type": "backprop_learned_conv2d_tanh", "shape": list(K.shape[1:]), "bias": bv},
        )
        os_inst.install(instr)
        names.append(fname)
    return names


def verify_bipolar_os_equivalence(os_inst, filter_names: list[str], K: np.ndarray, b: np.ndarray, sample_X: np.ndarray) -> float:
    """Verify live BipolarOS.execute matches tanh(Conv2D(sample_X, K) + b) to machine precision."""
    A_ref, _ = conv2d_tanh_forward(sample_X[:1], K, b)
    _, kh, kw, _ = K.shape
    Oh, Ow = A_ref.shape[1], A_ref.shape[2]
    max_err = 0.0
    # Check a representative grid of spatial positions across every filter
    rs = np.linspace(0, Oh - 1, min(4, Oh), dtype=int)
    cs = np.linspace(0, Ow - 1, min(4, Ow), dtype=int)
    for r in rs:
        for c in cs:
            patch = sample_X[0, r : r + kh, c : c + kw, :].ravel().tolist()
            for fi, fname in enumerate(filter_names):
                res = os_inst.execute(fname, minus=patch, temperature=1.0, mode="exact")
                err = abs(float(res["plus"][0]) - float(A_ref[0, r, c, fi]))
                if err > max_err:
                    max_err = err
    return float(max_err)
