"""Generate a publication-grade end-to-end pipeline diagram for Progetti/esame.

Writes:
  - Progetti/esame/figures/fig0_pipeline.png (300 DPI)
  - Progetti/esame/figures/fig0_pipeline.svg (vector)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    badge: str,
    lines: list[str],
    edge_color: str,
    header_color: str,
    bg_color: str = "#ffffff",
    title_size: float = 9.2,
    body_size: float = 7.75,
    footer: str | None = None,
) -> None:
    # Subtle drop shadow
    shadow = FancyBboxPatch(
        (x + 0.05, y - 0.05),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.13",
        facecolor="#0f172a",
        edgecolor="none",
        alpha=0.06,
        zorder=2,
    )
    ax.add_patch(shadow)

    # Card container
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.13",
        facecolor=bg_color,
        edgecolor=edge_color,
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(card)

    # Header bar
    hdr_h = 0.40
    header = FancyBboxPatch(
        (x, y + h - hdr_h),
        w,
        hdr_h,
        boxstyle="round,pad=0.02,rounding_size=0.13",
        facecolor=header_color,
        edgecolor=edge_color,
        linewidth=1.1,
        zorder=4,
    )
    ax.add_patch(header)
    ax.add_patch(
        plt.Rectangle(
            (x - 0.01, y + h - hdr_h - 0.02),
            w + 0.02,
            0.13,
            facecolor=header_color,
            edgecolor="none",
            zorder=4,
        )
    )

    ax.text(
        x + 0.14,
        y + h - hdr_h / 2.0,
        title,
        color="#ffffff",
        fontsize=title_size,
        fontweight="bold",
        va="center",
        ha="left",
        zorder=5,
    )
    if badge:
        ax.text(
            x + w - 0.14,
            y + h - hdr_h / 2.0,
            badge,
            color="#e2e8f0",
            fontsize=7.2,
            fontfamily="monospace",
            va="center",
            ha="right",
            zorder=5,
        )

    # Body bullets
    body_top = y + h - hdr_h - 0.12
    body_bottom = y + (0.34 if footer else 0.10)
    avail = max(body_top - body_bottom, 0.2)
    step = avail / max(len(lines), 1)
    for idx, line in enumerate(lines):
        ly = body_top - idx * step - step * 0.45
        ax.text(
            x + 0.14,
            ly,
            line,
            color="#1e293b",
            fontsize=body_size,
            va="center",
            ha="left",
            zorder=5,
        )

    if footer:
        ax.plot(
            [x + 0.10, x + w - 0.10],
            [y + 0.30, y + 0.30],
            color="#e2e8f0",
            linewidth=0.9,
            zorder=4,
        )
        ax.text(
            x + 0.14,
            y + 0.15,
            footer,
            color="#475569",
            fontsize=7.0,
            fontfamily="monospace",
            va="center",
            ha="left",
            zorder=5,
        )


def draw_arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.8,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=6.2,head_width=3.6",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=6,
    )
    ax.add_patch(arr)


def draw_ortho_arrow(
    ax,
    pts: list[tuple[float, float]],
    color: str = "#334155",
    lw: float = 1.7,
    ls: str = "-",
) -> None:
    """Draw a clean orthogonal polyline ending in an arrowhead (never crosses band titles)."""
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(xs) >= 2:
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_joinstyle="round", zorder=6)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls)


def draw_band(ax, x: float, y: float, w: float, h: float, label: str, fill: str, border: str, txt_color: str) -> None:
    band = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor=fill,
        edgecolor=border,
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(band)
    ax.text(
        x + 0.16,
        y + h - 0.16,
        label,
        color=txt_color,
        fontsize=8.0,
        fontweight="bold",
        va="center",
        ha="left",
        zorder=2,
    )


def build_pipeline_diagram() -> None:
    fig, ax = plt.subplots(figsize=(17.2, 11.8), dpi=300)
    ax.set_xlim(0, 17.2)
    ax.set_ylim(0, 11.8)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    # ── Top Title Banner ───────────────────────────────────────────────────────
    banner = FancyBboxPatch(
        (0.25, 10.82),
        16.70,
        0.78,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor="#0f172a",
        edgecolor="#1e3a8a",
        linewidth=1.5,
        zorder=2,
    )
    ax.add_patch(banner)
    ax.text(
        0.48,
        11.32,
        "Pipeline Sperimentale End-to-End — Riconoscimento e Completamento Traiettorie SDD con Syn²Pre",
        color="#ffffff",
        fontsize=13.4,
        fontweight="bold",
        va="center",
    )
    ax.text(
        0.48,
        11.00,
        "Progetti/esame  ·  Kernel Syn2Pre_School_04 (CoreISA 0.1, 83.825 tick live)  ·  Split TrajNet Zero-Leakage  ·  9 Baseline Locali  ·  Verifica Statistica",
        color="#bfdbfe",
        fontsize=8.6,
        va="center",
    )

    # ── BAND 1: Data Acquisition, EDA & Zero-Leakage Preprocessing ────────────
    draw_band(
        ax, 0.25, 8.28, 16.70, 2.34,
        "FASE 1 · ACQUISIZIONE DATI, EDA E PREPROCESSING ZERO-LEAKAGE",
        fill="#f0f9ff", border="#7dd3fc", txt_color="#0369a1",
    )

    draw_box(
        ax, 0.42, 8.44, 4.10, 1.84,
        "1. Dataset SDD Grezzo", "syn2pre.py",
        [
            "• Stanford Drone Dataset (kagglehub)",
            "• 60 video aerei · 8 scene campus · 30 fps",
            "• 10.616.256 righe · 10.300 tracce (~1400×1900 px)",
            "• 6 classi: Ped, Biker, Car, Skater, Cart, Bus",
        ],
        edge_color="#0284c7", header_color="#0369a1",
        footer="Input: annotations/<scene>/<video>/annotations.txt",
    )
    draw_box(
        ax, 4.94, 8.44, 4.90, 1.84,
        "2. Exploratory Data Analysis", "01_eda_sdd.py",
        [
            "• Audit integrale flag: lost=1 (37.36%), gen=1 (98.39%)",
            "• Occlusioni reali (lost=0 ∧ occ=1): 20.53% delle tracce",
            "• 3.013 blocchi contigui (mediana 70 fr = 2.33 s, μ 3.79 s)",
            "• 7.750 tracce (75.2%) con durata visibile ≥ 8.0 s",
        ],
        edge_color="#0284c7", header_color="#0284c7",
        footer="Out: results/sdd_eda.json  →  fig1_eda_sdd.png",
    )
    draw_box(
        ax, 10.26, 8.44, 6.52, 1.84,
        "3. Preprocessing & Split TrajNet", "02_preprocess_sdd.py",
        [
            "• Filtro stretto lost==0 · 2.5 Hz (stride=12, Δt=0.4 s) · no-overlap",
            "• Finestre 20 step (8.0 s) = 8 osservati (3.2 s) + 12 futuri (4.8 s)",
            "• 5 manovre deterministiche: static, straight, TL, TR, u_turn (Δθ, L, D)",
            "• Split disgiunto: Train 37v (16.019) | Val 6v (3.272) | Test 17v (3.969, 2 scene unseen)",
        ],
        edge_color="#0284c7", header_color="#075985",
        footer="Out: results/sdd_processed.npz + sdd_processed_meta.json",
    )

    draw_arrow(ax, (4.54, 9.36), (4.92, 9.36), color="#0369a1")
    draw_arrow(ax, (9.86, 9.36), (10.24, 9.36), color="#0369a1")

    # ── BAND 2: Invertible Representation & Validation Ablations ──────────────
    draw_band(
        ax, 0.25, 5.56, 16.70, 2.34,
        "FASE 2 · RAPPRESENTAZIONE INVERTIBILE E ABLATION SU VALIDATION",
        fill="#eff6ff", border="#93c5fd", txt_color="#1d4ed8",
    )

    draw_box(
        ax, 0.42, 5.72, 8.05, 1.84,
        "4. Rappresentazione rot_bbox_bal & Anti-Leakage", "sdd_features.py",
        [
            "• Spazio R⁻ (d⁻=116): Δp₁..₁₉ (38) + v₁..₁₉ (38) + w_bb·(w,h)₀..₁₉ (40, w_bb=0.35)",
            "• Spazio R⁺ (d⁺=11): 6 classi one-hot | 5 manovre one-hot  ·  Scaling SOLO su Train",
            "• Rotazione θ₀ stimata solo da frame osservati · Se t=0 occluso ⇒ Δp=None (zero leakage p₀)",
            "• Trasformazione inversa esatta in pixel nativi: errore max round-trip = 2.27×10⁻¹³ px",
        ],
        edge_color="#2563eb", header_color="#1d4ed8",
        footer="Kernel: Syn2Pre_School_04/synpre/core.py (Core, Instruction) · 11 maschere ID/OOD/Reali",
    )
    draw_box(
        ax, 8.95, 5.72, 7.83, 1.84,
        "5. Validation Ablations (N_val = 3.272)", "03_ablations_val.py",
        [
            "• Rappresentazione: allineamento rotazionale −19.7% err. C50; w_bb=0.35 ottimo trade-off",
            "• Temperatura: T₀*=1.0 + scaling adattivo T_eff = T₀·|M|/d (−3.66 px Fore, −2.13 px C50)",
            "• Scalabilità memoria N (500→16.019): O(N·d), latenza live 0.22→4.76 ms/q su CPU (210 q/s)",
            "• Verifica identità numerica valutatore batch vs Core.execute(): max diff < 4.44×10⁻¹⁶",
        ],
        edge_color="#2563eb", header_color="#1e40af",
        footer="Out: results/ablations_val.json  →  fig4_ablations.png",
    )

    # Clean orthogonal routing in the gap (y=8.08) between Band 1 and Band 2
    draw_ortho_arrow(
        ax,
        [(13.52, 8.42), (13.52, 8.08), (7.75, 8.08), (7.75, 7.58)],
        color="#1d4ed8",
    )
    draw_arrow(ax, (8.49, 6.64), (8.93, 6.64), color="#1d4ed8")

    # ── BAND 3: Parallel Test Evaluation (Syn²Pre vs 9 Baselines) ─────────────
    draw_band(
        ax, 0.25, 2.26, 16.70, 2.92,
        "FASE 3 · VALUTAZIONE PARALLELA SU TEST TRAJNET (N=3.969, 11 MASCHERE ID/OOD/REALI)",
        fill="#f8fafc", border="#cbd5e1", txt_color="#334155",
    )

    draw_box(
        ax, 0.42, 2.42, 10.10, 2.40,
        "6A. Syn²Pre Unificato — Valutazione Live CoreISA 0.1", "04_eval_syn2pre_test.py",
        [
            "• Singola Instruction unificata (N=16.019 testimoni completi, ZERO-SHOT su tutte le occlusioni)",
            "• 83.825 esecuzioni live su Core.execute(mode='exact') in parallelo (Adaptive T & Fixed T)",
            "• Task A (Riconoscimento): 6 classi & 5 manovre su Complete, Early, Start/Center/End, Real Occ (N=217)",
            "• Task B (Completamento px): B1 Forecast 8→12 (K=1 + Top-20 da wᵢ: 9.50/15.49 px Ped) · B2 Infill C25/C50 & Real (N=57)",
            "• Task C (Bidirezionale): 1-tick congiunto · Class-Cond Forecast · Query Inverse (hard=True) & contraddizioni",
        ],
        edge_color="#1d4ed8", header_color="#1e3a8a", bg_color="#ffffff",
        footer="Out: results/syn2pre_test_results.json + syn2pre_test_preds.npz",
    )

    draw_box(
        ax, 10.88, 2.42, 5.90, 2.40,
        "6B. 9 Baseline Locali", "05_eval_baselines.py",
        [
            "• Stessi split, feature rot_bbox_bal e 11 maschere",
            "• Fisiche (Forecast): CV last-step & smooth 3-step",
            "• Geometriche (Infill): Linear & Cubic Spline",
            "• Memoria (obs M): 1-NN & 5-NN dist-weighted",
            "• PyTorch: MLP/BiGRU Clean (imp) & End-Mask (ID/OOD)",
        ],
        edge_color="#d97706", header_color="#b45309", bg_color="#fffbeb",
        footer="Out: results/baselines_test_results.json + _preds.npz",
    )

    # Clean orthogonal routing in the gap (y=5.36) between Band 2 and Band 3
    draw_ortho_arrow(
        ax,
        [(12.86, 5.70), (12.86, 5.38), (9.65, 5.38), (9.65, 4.84)],
        color="#1e3a8a",
    )
    draw_ortho_arrow(
        ax,
        [(4.45, 5.70), (4.45, 5.29), (13.83, 5.29), (13.83, 4.84)],
        color="#b45309",
        ls="--",
    )

    # ── BAND 4: Statistical Verification, Plots, Report & Slides ──────────────
    draw_band(
        ax, 0.25, 0.18, 16.70, 1.72,
        "FASE 4 · VERIFICA STATISTICA, FIGURE E DELIVERABLE",
        fill="#ecfdf5", border="#6ee7b7", txt_color="#047857",
    )

    draw_box(
        ax, 0.42, 0.32, 6.50, 1.24,
        "7. Statistica & Figure", "06_stats_and_plots.py",
        [
            "• Test accoppiati (N=3.969): Bootstrap 95% CI (2.000×), McNemar, Wilcoxon",
            "• Esporta 4 tabelle CSV + 6 figure PNG (fig1..fig6) & statistical_tests.json",
        ],
        edge_color="#059669", header_color="#047857",
        footer="Out: statistical_tests.json, table_*.csv, figures/fig1..fig6.png",
    )
    draw_box(
        ax, 7.36, 0.32, 5.28, 1.24,
        "8. Report & Slide Deck", "07_build_slides_html.py",
        [
            "• Report_SDD_Syn2Pre.md (con audit letteratura SDD)",
            "• Slides_SDD_Syn2Pre.md → Slides_SDD_Syn2Pre.html (16:9)",
        ],
        edge_color="#059669", header_color="#059669",
        footer="Out: Report_SDD_Syn2Pre.md, Slides_SDD_Syn2Pre.html",
    )
    draw_box(
        ax, 13.08, 0.32, 3.70, 1.24,
        "Orchestratore CLI", "run_pipeline.py",
        [
            "• Riproduce stadi 00→08 in sequenza",
            "• --list · --verify-only · --dry-run",
        ],
        edge_color="#475569", header_color="#334155", bg_color="#f8fafc",
        footer="Entry point unico: Progetti/esame/",
    )

    # Clean orthogonal routing in the gap (y=2.08) between Band 3 and Band 4
    draw_ortho_arrow(
        ax,
        [(6.05, 2.40), (6.05, 1.58)],
        color="#047857",
    )
    draw_ortho_arrow(
        ax,
        [(13.83, 2.40), (13.83, 2.08), (6.55, 2.08), (6.55, 1.58)],
        color="#047857",
    )
    draw_arrow(ax, (6.94, 0.94), (7.34, 0.94), color="#047857")
    draw_arrow(ax, (13.06, 0.94), (12.66, 0.94), color="#475569", ls=":")

    out_png = FIG_DIR / "fig0_pipeline.png"
    out_svg = FIG_DIR / "fig0_pipeline.svg"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    fig.savefig(out_svg, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved pipeline diagrams:\n  - {out_png}\n  - {out_svg}")


if __name__ == "__main__":
    build_pipeline_diagram()
