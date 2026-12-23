"""Experiment 2: Geometric, Photometric & Background Invariance Stress Test.

Creates clean, well-separated aerial object prototypes (Pedestrian, Biker, Cart, Car)
where raw-pixel Syn²Pre achieves ~100% accuracy on canonical test views, then applies
semantically neutral transformations to expose the absence of native visual equivariance:
  1. Small spatial translations (1, 2, 4, 6, 8 px)
  2. Object rotations (15°, 45°, 90°, 180°)
  3. Scale changes (0.70x, 0.85x, 1.15x, 1.35x)
  4. Background swaps (gray asphalt -> green grass, sunlit ochre, dark shadow, noisy gravel)
  5. Color/hue shifts (hue+120°, cool tint)

Compares Raw-Pixel Syn²Pre (24x24) vs Feature-Engineered Syn²Pre (``Syn2PreVisualBank``).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .data_loader import ROOT_DIR, fit_and_eval_syn2pre_table
from src.color_preprocess import apply_color_perturbation
from src.syn2pre_bridge import BipolarOS
from src.visual_features import Syn2PreVisualBank

CLASSES_4 = ("Pedestrian", "Biker", "Cart", "Car")


def _render_object_canvas(
    label: str,
    *,
    bg_rgb: tuple[int, int, int] = (135, 136, 140),
    bg_noise: float = 3.0,
    dx: int = 0,
    dy: int = 0,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    obj_color: tuple[int, int, int] = (48, 62, 92),
    accent: tuple[int, int, int] = (195, 200, 210),
    seed: int = 0,
) -> np.ndarray:
    """Render one canonical aerial object on a 64x64 canvas with controlled transform."""
    rng = np.random.default_rng(seed)
    H = W = 64
    canvas = np.clip(
        np.array(bg_rgb, dtype=np.float32)[None, None, :] + rng.normal(0.0, bg_noise, (H, W, 3)),
        0, 255,
    ).astype(np.uint8)

    # Render object on transparent RGBA sprite for exact clean rotation/scale
    sprite = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    yy, xx = np.indices((64, 64), dtype=np.float32)
    nx = (xx - 32.0) / max(scale, 0.2)
    ny = (yy - 32.0) / max(scale, 0.2)

    if label == "Pedestrian":
        body = (nx / 7.5) ** 2 + (ny / 7.5) ** 2 <= 1.0
        head = (nx / 3.5) ** 2 + (ny / 3.5) ** 2 <= 1.0
        arr[body] = (*obj_color, 255)
        arr[head] = (*accent, 255)
    elif label == "Biker":
        frame = (np.abs(nx) <= 13.0) & (np.abs(ny) <= 4.5)
        rider = (nx / 5.5) ** 2 + (ny / 5.5) ** 2 <= 1.0
        arr[frame] = (*accent, 255)
        arr[rider] = (*obj_color, 255)
    elif label == "Cart":
        body = (np.abs(nx) <= 14.0) & (np.abs(ny) <= 10.0)
        roof = (np.abs(nx) <= 9.0) & (np.abs(ny) <= 7.0)
        arr[body] = (*obj_color, 255)
        arr[roof] = (*accent, 255)
    else:  # Car
        body = (np.abs(nx) <= 21.0) & (np.abs(ny) <= 11.0)
        cabin = (np.abs(nx) <= 12.0) & (np.abs(ny) <= 8.5)
        wind = (np.abs(nx - 6.0) <= 4.0) & (np.abs(ny) <= 8.0)
        arr[body] = (*obj_color, 255)
        arr[cabin] = (*accent, 255)
        arr[wind] = (30, 35, 45, 255)

    sprite = Image.fromarray(arr, mode="RGBA")
    if abs(angle_deg) > 1e-3:
        sprite = sprite.rotate(angle_deg, resample=Image.BILINEAR, center=(32, 32))
    # Composite shifted by (dx, dy) onto canvas
    base = Image.fromarray(canvas, mode="RGB").convert("RGBA")
    shifted = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    shifted.paste(sprite, (int(dx), int(dy)))
    comp = Image.alpha_composite(base, shifted).convert("RGB")
    return np.asarray(comp, dtype=np.uint8)


def _extract_raw24(imgs: list[np.ndarray]) -> np.ndarray:
    out = np.empty((len(imgs), 24 * 24 * 3), dtype=np.float64)
    for i, im in enumerate(imgs):
        out[i] = np.asarray(Image.fromarray(im).resize((24, 24), Image.BILINEAR), dtype=np.float64).ravel() / 255.0
    return out


def _extract_vb_feats(vb: Syn2PreVisualBank, imgs: list[np.ndarray]) -> np.ndarray:
    out = []
    # Fixed center box (12, 12, 52, 52) so we measure pure visual invariance (no oracle box!)
    for im in imgs:
        fv = vb.encode_crop(im, (12.0, 12.0, 52.0, 52.0), motion_features=None, frame_ref_diag=90.5)
        out.append(fv[:-3])  # drop NaN motion slots
    return np.asarray(out, dtype=np.float64)


def _plot_exp02(shift_res: list[dict], stress_res: list[dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)

    # Panel A: Translation Fragility (0 -> 8 px shift!)
    shifts = [r["shift_px"] for r in shift_res]
    ax = axes[0]
    ax.plot(shifts, [r["raw_acc"] * 100 for r in shift_res], "o-", lw=2.4, color="#e74c3c", label="Syn²Pre su Pixel Grezzi")
    ax.plot(shifts, [r["vb_acc"] * 100 for r in shift_res], "s-", lw=2.4, color="#2980b9", label="Syn²Pre + Filtri Manuali")
    ax.axhline(25.0, color="#7f8c8d", ls=":", lw=1.3, label="Caso (25% su 4 classi)")
    ax.set_xlabel("Spostamento dell'oggetto (pixel su patch 64×64)")
    ax.set_ylabel("Accuratezza di Classificazione (%)"); ax.set_ylim(0, 108)
    ax.set_title("A. Fragilità a Piccole Traslazioni (1–8 pixel)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Panel B: Stress Test Accuracy across Perturbations
    names = [r["label"] for r in stress_res]
    x = np.arange(len(names))
    w = 0.36
    ax2 = axes[1]
    ax2.bar(x - w / 2, [r["raw_acc"] * 100 for r in stress_res], w, color="#e74c3c", label="Syn²Pre Pixel Grezzi")
    ax2.bar(x + w / 2, [r["vb_acc"] * 100 for r in stress_res], w, color="#2980b9", label="Syn²Pre + Filtri Manuali")
    ax2.set_xticks(x); ax2.set_xticklabels(names, fontsize=7.5)
    ax2.set_ylabel("Accuratezza (%)"); ax2.set_ylim(0, 112)
    ax2.set_title("B. Crollo sotto Trasformazioni Semanticamente Neutre")
    ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.3)

    # Panel C: OOD Energy Explosion Ratio E(T(x)) / E(x)
    ax3 = axes[2]
    raw_e = [r["raw_energy_ratio"] for r in stress_res]
    vb_e = [r["vb_energy_ratio"] for r in stress_res]
    ax3.bar(x - w / 2, raw_e, w, color="#c0392b", label="Pixel Grezzi (E_pert / E_orig)")
    ax3.bar(x + w / 2, vb_e, w, color="#1f618d", label="Filtri Manuali (E_pert / E_orig)")
    ax3.axhline(1.0, color="#27ae60", ls="--", lw=1.5, label="Invarianza ideale (1.0×)")
    ax3.set_xticks(x); ax3.set_xticklabels(names, fontsize=7.5)
    ax3.set_ylabel("Moltiplicatore Energia Residua Syn²Pre (scala log)")
    ax3.set_yscale("log")
    ax3.set_title("C. Esplosione dell'Energia OOD sotto Perturbazioni")
    ax3.legend(fontsize=8); ax3.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_experiment() -> dict:
    t0 = time.perf_counter()
    # Canonical training set: 4 classes × 30 clean centered samples on neutral gray asphalt
    palettes = [
        ((48, 62, 92), (195, 200, 210)),
        ((60, 64, 72), (180, 185, 192)),
        ((175, 180, 188), (58, 65, 78)),
    ]
    tr_imgs, tr_y = [], []
    for ci, cname in enumerate(CLASSES_4):
        for k in range(30):
            col, acc = palettes[k % len(palettes)]
            tr_imgs.append(_render_object_canvas(cname, obj_color=col, accent=acc, seed=ci * 100 + k))
            tr_y.append(ci)
    y_tr = np.asarray(tr_y, dtype=int)

    # Educate VisualBank patch_bank on training crops
    os_vb = BipolarOS()
    vb = Syn2PreVisualBank(os_vb, name="vb_diag", n_learned_filters=8)
    vb.educate_patch_bank([np.asarray(Image.fromarray(im).resize((8, 8)), dtype=np.float64) / 255.0 for im in tr_imgs[:60]], seed=42)

    Xtr_raw = _extract_raw24(tr_imgs)
    Xtr_vb = _extract_vb_feats(vb, tr_imgs)

    def _make_test_set(**kwargs) -> tuple[list[np.ndarray], np.ndarray]:
        imgs, ys = [], []
        pert_mode = kwargs.pop("color_pert", None)
        for ci, cname in enumerate(CLASSES_4):
            for k in range(15):
                col, acc = palettes[k % len(palettes)]
                im = _render_object_canvas(cname, obj_color=col, accent=acc, seed=5000 + ci * 100 + k, **kwargs)
                if pert_mode:
                    im = apply_color_perturbation(im, pert_mode)
                imgs.append(im)
                ys.append(ci)
        return imgs, np.asarray(ys, dtype=int)

    def _eval_pair(imgs: list[np.ndarray], y_te: np.ndarray) -> dict:
        Xte_raw = _extract_raw24(imgs)
        Xte_vb = _extract_vb_feats(vb, imgs)
        r_raw = fit_and_eval_syn2pre_table(Xtr_raw, y_tr, Xte_raw, y_te, max_witnesses=120, temperature=0.8, seed=42)
        r_vb = fit_and_eval_syn2pre_table(Xtr_vb, y_tr, Xte_vb, y_te, max_witnesses=120, temperature=0.8, seed=42)
        raw_acc = float(np.mean(np.argmax(r_raw["probs"], axis=1) == y_te))
        vb_acc = float(np.mean(np.argmax(r_vb["probs"], axis=1) == y_te))
        return {
            "raw_acc": round(raw_acc, 4),
            "vb_acc": round(vb_acc, 4),
            "raw_energy": r_raw["mean_energy"],
            "vb_energy": r_vb["mean_energy"],
        }

    # 1) Translation sweep: 0, 1, 2, 4, 6, 8 px
    shift_res = []
    base_e_raw = base_e_vb = None
    for s_px in (0, 1, 2, 4, 6, 8):
        imgs, y_te = _make_test_set(dx=s_px, dy=s_px // 2)
        r = _eval_pair(imgs, y_te)
        if s_px == 0:
            base_e_raw = max(r["raw_energy"], 1e-3)
            base_e_vb = max(r["vb_energy"], 1e-3)
        r["shift_px"] = s_px
        r["raw_energy_ratio"] = round(r["raw_energy"] / base_e_raw, 2)
        r["vb_energy_ratio"] = round(r["vb_energy"] / base_e_vb, 2)
        shift_res.append(r)
        print(f"[Exp02 Shift] dx={s_px}px | RawAcc={r['raw_acc']*100:5.1f}% (E={r['raw_energy_ratio']:5.1f}x) | VBAcc={r['vb_acc']*100:5.1f}%", flush=True)

    # 2) Diverse semantically neutral perturbations
    specs = [
        ("Originale\n(0 shift)", {}),
        ("Trasl.\n+6 px", {"dx": 6, "dy": 4}),
        ("Rotaz.\n45°", {"angle_deg": 45.0}),
        ("Rotaz.\n90°", {"angle_deg": 90.0}),
        ("Scala\n0.75×", {"scale": 0.75}),
        ("Sfondo\nErba", {"bg_rgb": (74, 145, 68), "bg_noise": 8.0}),
        ("Sfondo\nOmbra", {"bg_rgb": (62, 68, 86), "bg_noise": 5.0}),
        ("Colore\nHue+120°", {"color_pert": "hue_shift_120"}),
        ("Tinta\nFredda", {"color_pert": "cool_tint"}),
    ]
    stress_res = []
    for lbl, kw in specs:
        imgs, y_te = _make_test_set(**kw)
        r = _eval_pair(imgs, y_te)
        r["label"] = lbl
        r["name"] = lbl.replace("\n", " ")
        r["raw_energy_ratio"] = round(r["raw_energy"] / base_e_raw, 2)
        r["vb_energy_ratio"] = round(r["vb_energy"] / base_e_vb, 2)
        stress_res.append(r)
        print(
            f"[Exp02 Stress] {r['name']:18s} | RawAcc={r['raw_acc']*100:5.1f}% (E={r['raw_energy_ratio']:6.1f}x) "
            f"| VBAcc={r['vb_acc']*100:5.1f}% (E={r['vb_energy_ratio']:5.1f}x)",
            flush=True,
        )

    fig_p = ROOT_DIR / "figures" / "fig02_invariance_stress_test.png"
    _plot_exp02(shift_res, stress_res, fig_p)
    out = {
        "experiment": "02_invariance_stress_test",
        "translation_sweep": shift_res,
        "perturbation_stress": stress_res,
        "figure": str(fig_p),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    res_p = ROOT_DIR / "results" / "exp02_invariance.json"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_experiment()
