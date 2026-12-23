"""Generate a clean, publication-grade diagram of the complete SDD -> Syn2Pre data pipeline
showing every data state, shape, unit, file artifact, and temporal evolution.
Saves to Progetti/esame/figures/fig7_data_pipeline.png.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PATH = Path(__file__).resolve().parent.parent / "figures" / "fig7_data_pipeline.png"


def draw_box(ax, x, y, w, h, title, lines, fc="#ffffff", ec="#2563eb", title_bg="#2563eb", title_fg="#ffffff", lw=1.8):
    # Main rounded card
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(card)
    # Header strip
    hh = 0.044
    hdr = FancyBboxPatch(
        (x, y + h - hh), w, hh,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=title_bg, edgecolor=ec, linewidth=lw * 0.8, zorder=3
    )
    ax.add_patch(hdr)
    ax.text(
        x + w / 2, y + h - hh / 2, title,
        ha="center", va="center", fontsize=9.2, fontweight="bold", color=title_fg, zorder=4
    )
    # Body lines
    body_top = y + h - hh - 0.022
    step = (h - hh - 0.028) / max(len(lines), 1)
    for i, ln in enumerate(lines):
        ax.text(
            x + 0.012, body_top - i * step, ln,
            ha="left", va="top", fontsize=7.8, color="#0f172a", zorder=4,
            family="DejaVu Sans"
        )


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#334155", rad=0.0, lpos=(0, 0)):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=1.8, zorder=5
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (x1 + x2) + lpos[0]
        my = 0.5 * (y1 + y2) + lpos[1]
        ax.text(
            mx, my, label, ha="center", va="center", fontsize=7.4, fontweight="bold",
            color=color, bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec="none", alpha=0.9), zorder=6
        )


def main():
    fig, ax = plt.subplots(figsize=(16, 10), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    # Title banner
    ax.text(
        0.5, 0.972,
        "Data Pipeline End-to-End: Stati dei Dati e Trasformazioni Temporali (SDD → Syn²Pre CoreISA 0.1)",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a"
    )
    ax.text(
        0.5, 0.946,
        "Zero Data Leakage · Fit esclusivamente su Train (37 video) · Test TrajNet (17 video, scene unseen: little, quad) · Round-trip pixel < 2.3×10⁻¹³ px",
        ha="center", va="center", fontsize=9.0, color="#475569"
    )

    # Phase lane backgrounds
    lanes = [
        (0.665, 0.260, "#eff6ff", "#93c5fd", "FASE 1 — OFFLINE PREPROCESSING & SPLIT ZERO-LEAKAGE (01_eda_sdd.py → 02_preprocess_sdd.py)"),
        (0.345, 0.295, "#f0fdf4", "#86efac", "FASE 2 — FEATURE ENGINEERING & EDUCAZIONE MEMORIA SYN²PRE (sdd_features.py, solo Train)"),
        (0.015, 0.305, "#fefce8", "#fde047", "FASE 3 — INFERENZA PARZIALE, CORE.EXECUTE() & DECODIFICA IN PIXEL NATIVI (04_eval / GUI Live)"),
    ]
    for ly, lh, fc, ec, ltxt in lanes:
        bg = FancyBboxPatch((0.015, ly), 0.97, lh, boxstyle="round,pad=0.006,rounding_size=0.014",
                            facecolor=fc, edgecolor=ec, linewidth=1.2, alpha=0.55, zorder=0)
        ax.add_patch(bg)
        ax.text(0.026, ly + lh - 0.010, ltxt, ha="left", va="top", fontsize=8.3, fontweight="bold", color="#1e293b", zorder=1)

    # ---------------- FASE 1 ----------------
    draw_box(
        ax, 0.03, 0.685, 0.21, 0.190,
        "S0 · Dati Grezzi SDD (30 fps)",
        [
            "• 60 video, 8 scene campus",
            "• annotations.txt: 10.616.256 righe",
            "• 10.300 tracce, 6 classi",
            "• Campi: (xmin,ymin,xmax,ymax,",
            "  frame, lost, occluded, label)",
            "• reference.jpg (~1400×1900 px)",
        ],
        ec="#1d4ed8", title_bg="#1d4ed8"
    )
    draw_box(
        ax, 0.285, 0.685, 0.22, 0.190,
        "S1 · Filtraggio & 2.5 Hz",
        [
            "• Scarta lost == 1 (37.36% righe)",
            "• Segmenti contigui a 30 fps",
            "• Centroide (cx,cy) + box (w,h)",
            "• Sottocampionamento: 1 ogni 12 fr",
            "  → 2.5 Hz (Δt = 0.4 s)",
            "• Conserva flag reale occ[t] ∈ {0,1}",
        ],
        ec="#1d4ed8", title_bg="#1d4ed8"
    )
    draw_box(
        ax, 0.55, 0.685, 0.20, 0.190,
        "S2 · Finestre 20-step (8.0 s)",
        [
            "• Finestre NON sovrapposte",
            "• T = 20 step = 8 obs + 12 fut",
            "• Shape: xy(N,20,2), wh(N,20,2),",
            "  occ(N,20)",
            "• Etichetta 1: cls ∈ {0..5}",
            "• Etichetta 2: man ∈ {0..4} (geom.)",
        ],
        ec="#1d4ed8", title_bg="#1d4ed8"
    )
    draw_box(
        ax, 0.79, 0.685, 0.18, 0.190,
        "S3 · Split TrajNet Disgiunto",
        [
            "• File: sdd_processed.npz",
            "• Train: 37 video (16.019 win)",
            "• Val:    6 video ( 3.272 win)",
            "• Test:  17 video ( 3.969 win)",
            "  - 217 occl. reali (1..14 step)",
            "  -  57 occl. reali interne",
        ],
        ec="#0369a1", title_bg="#0369a1"
    )

    draw_arrow(ax, 0.245, 0.78, 0.28, 0.78)
    draw_arrow(ax, 0.51, 0.78, 0.545, 0.78)
    draw_arrow(ax, 0.755, 0.78, 0.785, 0.78)

    # ---------------- FASE 2 ----------------
    draw_box(
        ax, 0.03, 0.365, 0.26, 0.220,
        "S4 · Trasformazione Cinematica",
        [
            "• Ancora origine p₀ = (x₀, y₀)",
            "• Heading iniziale θ₀ = atan2(p₃−p₀)",
            "  (stimato SOLO dai frame osservati!)",
            "• Rotazione R(−θ₀) su Δp₁..₁₉ e v₁..₁₉",
            "• Se t=0 occluso → tutte Δp_t = None",
            "• Vettore grezzo: 38 pos + 38 vel",
            "  + 40 bbox = 116 coordinate",
        ],
        ec="#15803d", title_bg="#15803d"
    )
    draw_box(
        ax, 0.34, 0.365, 0.27, 0.220,
        "S5 · FeatureScaler (Train-Only)",
        [
            "• Fit ESCLUSIVO sui 16.019 Train",
            "• Scala isotropa 2D per coppia (x,y)",
            "  e (vx,vy) → preserva geometria L2",
            "• Peso bilanciato bbox: w_bb = 0.35",
            "• z = ((raw − μ) / σ) · w_vec",
            "• Mantiene (μ, σ, w_vec, p₀, θ₀)",
            "  per inversa esatta in pixel",
        ],
        ec="#15803d", title_bg="#15803d"
    )
    draw_box(
        ax, 0.66, 0.365, 0.31, 0.220,
        "S6 · Memoria Unificata Syn²Pre (Instruction)",
        [
            "• R⁻ (minus): (16.019, 116) float64",
            "  tutte traiettorie complete (zero maschere!)",
            "• R⁺ (plus):  (16.019,  11) float64",
            "  [6 one-hot Classe | 5 one-hot Manovra]",
            "• mass = 1, cost = 0 (tabella esatta)",
            "• Zero epoche di training iterativo (< 1 s)",
            "• RAM tabella completa: ~15.5 MB",
        ],
        ec="#047857", title_bg="#047857"
    )

    draw_arrow(ax, 0.88, 0.678, 0.16, 0.598, label="Train (16.019 complete)", color="#15803d", rad=0.0, lpos=(0.0, 0.012))
    draw_arrow(ax, 0.295, 0.475, 0.335, 0.475)
    draw_arrow(ax, 0.615, 0.475, 0.655, 0.475)

    # ---------------- FASE 3 ----------------
    draw_box(
        ax, 0.03, 0.035, 0.25, 0.230,
        "S7 · Query Parziale / Mascherata",
        [
            "• Test / Video Live (2.5 Hz)",
            "• 11 maschere temporali obs_t[20]:",
            "  Full, Early 20/40/60, Start/Ctr/End",
            "  25/50%, Forecast 8→12, Real occ=1",
            "• Coordinate mancanti → None",
            "• Frazione osservata f_obs = |M|/d",
            "• Temperatura adattiva T_eff = T₀·f_obs",
        ],
        ec="#b45309", title_bg="#b45309"
    )
    draw_box(
        ax, 0.325, 0.035, 0.265, 0.230,
        "S8 · Core.execute() (CoreISA 0.1)",
        [
            "• reflect(): E_i = Σ_{k∈M} (Y_{i,k}−v_k)²",
            "  (coordinate None escluse analiticam.)",
            "• realize(): w_i ∝ exp(−(E_i−E_min)/2T)",
            "• Singola chiamata (4.76 ms/q CPU):",
            "  → minus: ẑ⁻ (media) + map_minus",
            "  → plus:  p̂(cls) [6] + p̂(man) [5]",
            "  → weights: w_i [N] → Top-20 / Div-20",
        ],
        ec="#b91c1c", title_bg="#b91c1c"
    )
    draw_box(
        ax, 0.635, 0.035, 0.335, 0.230,
        "S9 · Decodifica Inversa & Output Finali",
        [
            "• Inverse Transform: raw = (ẑ⁻/w)·σ + μ",
            "• Rotazione R(+θ₀) + traslazione +p₀",
            "  (+ ancoraggio C⁰ su p₇ per forecasting)",
            "• Task A: Classe + Manovra (Acc / F1 / NLL)",
            "• Task B: ADE₁/FDE₁, minADE₂₀, Infill RMSE (px)",
            "• Task C: Query Inverse (hard=True) + Contraddiz.",
            "• GUI Live: Overlay su video.mp4 (scala ref→vid)",
        ],
        ec="#7c3aed", title_bg="#7c3aed"
    )

    draw_arrow(ax, 0.815, 0.358, 0.458, 0.278, label="Instruction (R⁻, R⁺)", color="#047857", lpos=(0.05, 0.012))
    draw_arrow(ax, 0.286, 0.150, 0.319, 0.150, color="#b45309")
    draw_arrow(ax, 0.596, 0.150, 0.629, 0.150, color="#b91c1c")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved pipeline diagram to:", OUT_PATH)


if __name__ == "__main__":
    main()
