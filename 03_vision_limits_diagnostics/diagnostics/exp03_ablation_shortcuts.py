"""Experiment 3: Ablation Study (Raw Pixels vs Hand-Crafted Front-End) & Shortcut Learning Test.

The decisive smoking-gun diagnostic on REAL unseen SDD test scenes
(``little/video0``, ``nexus/video5``, ``quad/video2``):
Compares 5 progressively enriched input representations fed into identical native Syn²Pre:
  1. ``raw_pixels_16x16``     : Raw RGB pixels only (D=768) — zero hand-crafted vision
  2. ``appearance_no_geom``   : Hand-crafted color/edge/patch features ONLY, WITHOUT box size!
  3. ``geometry_only_4nums``  : ONLY 4 numbers (width, height, area, aspect ratio) — ZERO PIXELS!
  4. ``visual_plus_geometry`` : Full RGB visual descriptor + box geometry (no motion)
  5. ``canonical_plus_geom``  : Color-invariant canonical_struct visual descriptor + geometry

If ``geometry_only_4nums`` (ZERO PIXELS!) matches or beats pixel/appearance features on
6-class recognition, it proves Syn²Pre relies primarily on bounding-box size shortcuts
rather than genuine visual object recognition!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .data_loader import (
    ROOT_DIR,
    fit_and_eval_syn2pre_table,
    load_or_build_real_sdd_crops,
    resize_rgb_u8,
)
from src.color_preprocess import preprocess_frame
from src.syn2pre_bridge import BipolarOS
from src.visual_features import Syn2PreVisualBank


def _encode_vb_dataset(
    vb: Syn2PreVisualBank,
    crops_64: np.ndarray,
    boxes: np.ndarray,
    orig_hws: np.ndarray,
    *,
    prep_method: str = "raw_rgb",
) -> np.ndarray:
    """Encode real SDD crops with true box geometry & live Syn²Pre visual bank."""
    feats = []
    for c64, box, hw in zip(crops_64, boxes, orig_hws):
        img = preprocess_frame(c64, method=prep_method) if prep_method != "raw_rgb" else c64
        bw = max(1.0, float(box[2] - box[0]))
        bh = max(1.0, float(box[3] - box[1]))
        diag = float(np.hypot(hw[1], hw[0]))
        # Use inner region [8..56] as crop and border [0..8, 56..64] as surround context
        fv = vb.encode_crop(
            img,
            (8.0, 8.0, 56.0, 56.0),
            motion_features=None,
            frame_ref_diag=diag,
            box_wh_override=(bw, bh),
        )
        feats.append(fv[:-3])  # drop NaN motion slots -> 37 dims: [0..3]=geom, [4..36]=visual
    return np.asarray(feats, dtype=np.float64)


def _plot_exp03(rows: list[dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r["short_label"] for r in rows]
    x = np.arange(len(rows))
    w = 0.25

    fig, ax = plt.subplots(figsize=(11.5, 5.0), dpi=150)
    b1 = ax.bar(x - w, [r["obj_auroc"] * 100 for r in rows], w, label="Oggetto vs Sfondo (AUROC %)", color="#2980b9")
    b2 = ax.bar(x, [r["cls_acc"] * 100 for r in rows], w, label="Accuratezza 6 Classi (%)", color="#e67e22")
    b3 = ax.bar(x + w, [r["cls_macro_f1"] * 100 for r in rows], w, label="Macro-F1 6 Classi (%)", color="#8e44ad")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.axhline(50.0, color="#7f8c8d", ls=":", lw=1.2, label="Caso binario (50%)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Prestazione su Scene SDD Mai Viste (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Ablation & Test delle Scorciatoie: Quanto Contano Davvero i Pixel per Syn²Pre?")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_experiment() -> dict:
    t0 = time.perf_counter()
    tr, te = load_or_build_real_sdd_crops()
    y_tr, y_te = tr["labels"], te["labels"]

    # Educate shared live Syn²Pre visual bank on real SDD training crops (raw & canonical)
    os_raw = BipolarOS()
    vb_raw = Syn2PreVisualBank(os_raw, name="vb_raw", n_learned_filters=8)
    vb_raw.educate_patch_bank([resize_rgb_u8(c, 8).astype(np.float64) / 255.0 for c in tr["crops_64"][:250]], seed=42)

    os_can = BipolarOS()
    vb_can = Syn2PreVisualBank(os_can, name="vb_can", n_learned_filters=8)
    vb_can.educate_patch_bank(
        [resize_rgb_u8(preprocess_frame(c, "canonical_struct"), 8).astype(np.float64) / 255.0 for c in tr["crops_64"][:250]],
        seed=42,
    )

    Xtr_raw16 = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in tr["crops_64"]], dtype=np.float64)
    Xte_raw16 = np.asarray([resize_rgb_u8(c, 16).ravel() / 255.0 for c in te["crops_64"]], dtype=np.float64)

    Xtr_vb = _encode_vb_dataset(vb_raw, tr["crops_64"], tr["boxes"], tr["orig_hws"], prep_method="raw_rgb")
    Xte_vb = _encode_vb_dataset(vb_raw, te["crops_64"], te["boxes"], te["orig_hws"], prep_method="raw_rgb")

    Xtr_can = _encode_vb_dataset(vb_can, tr["crops_64"], tr["boxes"], tr["orig_hws"], prep_method="canonical_struct")
    Xte_can = _encode_vb_dataset(vb_can, te["crops_64"], te["boxes"], te["orig_hws"], prep_method="canonical_struct")

    configs = [
        ("raw_pixels_16x16", "1. Solo Pixel Grezzi\n(16×16 RGB, D=768)", Xtr_raw16, Xte_raw16),
        ("appearance_only_no_geom", "2. Solo Aspetto Visivo\n(Filtri, NO taglia box)", Xtr_vb[:, 4:], Xte_vb[:, 4:]),
        ("geometry_only_zero_pixels", "3. SOLO Taglia Box\n(4 numeri, ZERO PIXEL!)", Xtr_vb[:, :4], Xte_vb[:, :4]),
        ("visual_plus_geometry", "4. Aspetto RGB +\nTaglia Box (37 dim)", Xtr_vb, Xte_vb),
        ("canonical_plus_geometry", "5. Canonical Struct +\nTaglia Box (37 dim)", Xtr_can, Xte_can),
    ]

    rows = []
    for name, slbl, Xtr, Xte in configs:
        ev = fit_and_eval_syn2pre_table(Xtr, y_tr, Xte, y_te, max_witnesses=800, temperature=1.1, seed=42)
        ev.pop("probs"); ev.pop("energies")
        row = {"name": name, "short_label": slbl, **ev}
        rows.append(row)
        print(
            f"[Exp03 Abl] {name:26s} (D={ev['feature_dim']:3d}) | Obj-AUROC={ev['obj_auroc']*100:5.1f}% "
            f"| 6-Cls={ev['cls_acc']*100:5.1f}% | MacroF1={ev['cls_macro_f1']*100:5.1f}%",
            flush=True,
        )

    fig_p = ROOT_DIR / "figures" / "fig03_ablation_and_shortcuts.png"
    _plot_exp03(rows, fig_p)
    out = {
        "experiment": "03_ablation_and_shortcuts",
        "train_crops": int(len(y_tr)),
        "test_crops": int(len(y_te)),
        "ablations": rows,
        "figure": str(fig_p),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    res_p = ROOT_DIR / "results" / "exp03_ablation_shortcuts.json"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_experiment()
