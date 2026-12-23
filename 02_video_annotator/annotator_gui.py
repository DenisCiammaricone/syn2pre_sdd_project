"""Web GUI (default) & Optional Desktop Player for SDD Video + Annotations with Interactive Alpha Slider.

Features:
- Opens as a modern **local Web Page** (``http://127.0.0.1:8790/``) in your browser by default
  (pass ``--tk`` to use the legacy Tkinter desktop window instead).
- Plays any raw video (.mov/.mp4/.avi/.gif/.npz/frames dir) with overlaid SDD annotations
  at 60 FPS on an HTML5 Canvas (colored boxes per category, track ID, category name, motion badge,
  trajectories, abruptness B, live B histogram).
- Interactive **Alpha Slider (0.00 -> 1.00)** that smoothly filters out annotated objects with
  excessively abrupt/jerky movements in real time (with toggleable Ghost View of removed boxes!).
- Supports two alpha filtering scopes:
  * ``Intera traccia`` (removes entire erratic tracks with B_track > 1 - alpha)
  * ``Finestra locale`` (removes only locally jerky segments with B_local(t) > 1 - alpha)
- Auto-discovers all results in ``progetti/sdd_video_annotator/results/`` AND allows loading
  any custom video / annotations.txt / GT file directly from the browser UI.
- Live Precision / Recall / F1 / CtrHit / IoU / MOTA readout as you drag the alpha slider.
- One-click browser download of the alpha-filtered ``annotations.txt`` and native-res PNG screenshots.

Usage:
  python progetti/sdd_video_annotator/annotator_gui.py
  python progetti/sdd_video_annotator/annotator_gui.py --result progetti/sdd_video_annotator/results/strict_v2_little_video0 --mode S3_strict_v2_d06 --alpha 0.25
  python progetti/sdd_video_annotator/annotator_gui.py --video path/to/video.mov --annotations path/to/annotations.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except Exception:  # pragma: no cover - optional when running Web GUI headlessly
    tk = None  # type: ignore[assignment]
    filedialog = None  # type: ignore[assignment]
    messagebox = None  # type: ignore[assignment]
    ttk = None  # type: ignore[assignment]

import numpy as np
from PIL import Image

try:
    from PIL import ImageTk
except Exception:  # pragma: no cover
    ImageTk = None  # type: ignore[assignment]

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.abruptness import (  # noqa: E402
    TrackAbruptnessStats,
    compute_abruptness_scores,
    filter_annotations_by_alpha,
    row_abruptness,
)
from src.evaluation import evaluate_annotations  # noqa: E402
from src.sdd_format import (  # noqa: E402
    CLASS_COLORS,
    CLASS_NAMES,
    AnnotationRow,
    build_track_motion_map,
    group_by_frame,
    read_annotations,
    write_annotations,
)
from src.video_io import VideoReader  # noqa: E402
from visualize_results import DiscoveredRun, discover_results  # noqa: E402


def render_gui_frame(
    frame_rgb: np.ndarray,
    kept_rows: Sequence[AnnotationRow],
    removed_rows: Sequence[AnnotationRow],
    *,
    stats: dict[int, TrackAbruptnessStats],
    track_motion: dict[int, str],
    trails: dict[int, list[tuple[float, float]]] | None = None,
    gt_rows: Sequence[AnnotationRow] | None = None,
    alpha: float = 0.0,
    filter_mode: str = "track",
    show_ghost: bool = True,
    show_gt: bool = False,
    show_trails: bool = True,
    show_labels: bool = True,
    show_scores: bool = True,
    category_filter: str = "ALL",
) -> np.ndarray:
    """Render annotated frame with kept boxes (colored) and optional ghosted alpha-removed boxes."""
    import cv2

    canvas = np.asarray(frame_rgb, dtype=np.uint8).copy()
    H, W = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    s_fac = max(0.55, min(1.30, max(H, W) / 1400.0))
    thick = max(2, int(round(2.4 * s_fac)))
    f_scale = 0.48 * s_fac
    f_thick = max(1, int(round(s_fac)))

    # 1. Optional Ground Truth overlay (crisp thin white boxes)
    if show_gt and gt_rows:
        for gt in gt_rows:
            if gt.lost != 0:
                continue
            if category_filter != "ALL" and gt.label != category_filter:
                continue
            cv2.rectangle(canvas, (gt.xmin, gt.ymin), (gt.xmax, gt.ymax), (255, 255, 255), max(1, thick - 1))

    # 2. Optional Ghost overlay of objects filtered out by alpha (dashed-look crimson/gray)
    if show_ghost and removed_rows:
        for r in removed_rows:
            if category_filter != "ALL" and r.label != category_filter:
                continue
            x1 = max(0, min(W - 1, r.xmin))
            y1 = max(0, min(H - 1, r.ymin))
            x2 = max(x1 + 1, min(W, r.xmax))
            y2 = max(y1 + 1, min(H, r.ymax))
            ghost_col = (210, 80, 95)
            # Draw corner ticks + faint interior wash to visually distinguish removed abrupt objects
            roi = canvas[y1:y2, x1:x2]
            if roi.size > 0:
                wash = np.full_like(roi, (140, 45, 55))
                cv2.addWeighted(wash, 0.18, roi, 0.82, 0.0, roi)
            # Dashed border effect
            seg = max(6, int(10 * s_fac))
            for x in range(x1, x2, seg * 2):
                cv2.line(canvas, (x, y1), (min(x2, x + seg), y1), ghost_col, 1)
                cv2.line(canvas, (x, y2), (min(x2, x + seg), y2), ghost_col, 1)
            for y in range(y1, y2, seg * 2):
                cv2.line(canvas, (x1, y), (x1, min(y2, y + seg)), ghost_col, 1)
                cv2.line(canvas, (x2, y), (x2, min(y2, y + seg)), ghost_col, 1)
            if show_labels and show_scores:
                b_val = row_abruptness(r, stats, mode=filter_mode)
                tag = f"x #{r.track_id} B={b_val:.2f}"
                cv2.putText(canvas, tag, (x1 + 2, max(12, y1 - 3)), font, 0.40 * s_fac, (235, 130, 140), 1, cv2.LINE_AA)

    # 3. Trajectory trails for kept objects
    if show_trails and trails:
        active_kept = {
            r.track_id: r for r in kept_rows
            if category_filter == "ALL" or r.label == category_filter
        }
        for tid, r in active_kept.items():
            pts = trails.get(tid)
            if not pts or len(pts) < 2:
                continue
            rgb = CLASS_COLORS.get(r.label, (255, 255, 255))
            arr_pts = np.array(pts[-35:], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [arr_pts], False, rgb, max(1, thick - 1), lineType=cv2.LINE_AA)

    # 4. Kept objects (colored by SDD category)
    for r in kept_rows:
        if category_filter != "ALL" and r.label != category_filter:
            continue
        rgb = CLASS_COLORS.get(r.label, (255, 255, 255))
        is_occ = r.occluded != 0
        col = (255, 195, 0) if is_occ else rgb

        x1 = max(0, min(W - 1, r.xmin))
        y1 = max(0, min(H - 1, r.ymin))
        x2 = max(x1 + 1, min(W, r.xmax))
        y2 = max(y1 + 1, min(H, r.ymax))
        roi = canvas[y1:y2, x1:x2]
        if roi.size > 0:
            tint = np.full_like(roi, col)
            cv2.addWeighted(tint, 0.16, roi, 0.84, 0.0, roi)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thick)

        if show_labels:
            b_val = row_abruptness(r, stats, mode=filter_mode)
            mtag = "S" if track_motion.get(r.track_id) == "stationary" else "M"
            score_part = f" B={b_val:.2f}" if show_scores else ""
            occ_part = " OCC" if is_occ else ""
            tag = f"#{r.track_id} {r.label} [{mtag}{occ_part}]{score_part}"
            (tw, th), _ = cv2.getTextSize(tag, font, f_scale, f_thick)
            tx = max(0, min(x1, W - tw - 8))
            ty = max(th + 8, y1 - 3)
            cv2.rectangle(canvas, (tx, ty - th - 5), (tx + tw + 8, ty + 2), (14, 18, 26), -1)
            cv2.rectangle(canvas, (tx, ty - th - 5), (tx + tw + 8, ty + 2), col, 1)
            cv2.putText(canvas, tag, (tx + 4, ty - 2), font, f_scale, col, f_thick, cv2.LINE_AA)

    return canvas


class SDDAnnotatorGUI:
    """Native Tkinter Desktop Player with real-time Alpha abrupt-motion filtering."""

    BG_DARK = "#0f141c"
    BG_PANEL = "#171e29"
    BG_CARD = "#1e2736"
    FG_TEXT = "#e6edf3"
    FG_MUTED = "#94a3b8"
    ACCENT = "#3b82f6"
    ACCENT_GREEN = "#22c55e"
    ACCENT_RED = "#ef4444"

    def __init__(
        self,
        root: tk.Tk,
        *,
        discovered_runs: Sequence[DiscoveredRun],
        initial_video: Path | None = None,
        initial_annotations: Path | None = None,
        initial_gt: Path | None = None,
        initial_run_key: str | None = None,
        initial_alpha: float = 0.0,
    ) -> None:
        self.root = root
        self.root.title("Syn²Pre SDD Video Annotator — Player & Filtro Movimenti Bruschi (α)")
        self.root.geometry("1380x860")
        self.root.minsize(1020, 680)
        self.root.configure(bg=self.BG_DARK)

        self.runs = list(discovered_runs)
        self.run_map = {r.key: r for r in self.runs}

        # Active media & annotation state
        self.reader: VideoReader | None = None
        self.video_path: Path | None = None
        self.annotations_path: Path | None = None
        self.gt_path: Path | None = None

        self.all_rows: list[AnnotationRow] = []
        self.by_frame: dict[int, list[AnnotationRow]] = {}
        self.gt_rows: list[AnnotationRow] = []
        self.gt_by_frame: dict[int, list[AnnotationRow]] = {}
        self.track_motion: dict[int, str] = {}
        self.abrupt_stats: dict[int, TrackAbruptnessStats] = {}
        self.frame_indices: list[int] = []
        self.frame_cache: dict[int, np.ndarray] = {}

        # Playback state
        self.pos = 0
        self.playing = False
        self.after_id: str | None = None
        self._photo_ref: ImageTk.PhotoImage | None = None
        self._last_rendered_rgb: np.ndarray | None = None
        self._slider_internal = False

        # Tk control variables
        self.run_var = tk.StringVar()
        self.alpha_var = tk.DoubleVar(value=float(np.clip(initial_alpha, 0.0, 1.0)))
        self.filter_mode_var = tk.StringVar(value="track")
        self.cat_var = tk.StringVar(value="ALL")
        self.speed_var = tk.StringVar(value="1.0x")
        self.show_ghost_var = tk.BooleanVar(value=True)
        self.show_gt_var = tk.BooleanVar(value=False)
        self.show_trails_var = tk.BooleanVar(value=True)
        self.show_labels_var = tk.BooleanVar(value=True)
        self.show_scores_var = tk.BooleanVar(value=True)

        self._build_ui()
        self._bind_shortcuts()

        # Load initial run or custom video+annotations
        if initial_video and initial_annotations:
            self.load_files(initial_video, initial_annotations, initial_gt)
        elif initial_run_key and initial_run_key in self.run_map:
            self.run_var.set(initial_run_key)
            self._on_select_run()
        elif self.runs:
            default_run = next((r for r in self.runs if "real_sdd" in r.experiment_name), self.runs[0])
            self.run_var.set(default_run.key)
            self._on_select_run()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TCombobox", fieldbackground=self.BG_CARD, background=self.BG_CARD, foreground=self.FG_TEXT)

        # ---- Top Toolbar ----
        top = tk.Frame(self.root, bg=self.BG_PANEL, padx=10, pady=8)
        top.pack(side=tk.TOP, fill=tk.X)

        tk.Label(top, text="Risultato:", bg=self.BG_PANEL, fg=self.FG_TEXT, font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(0, 6))
        self.run_combo = ttk.Combobox(top, textvariable=self.run_var, values=[r.key for r in self.runs], state="readonly", width=36)
        self.run_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.run_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_select_run())

        self._mk_btn(top, "Apri Video...", self._pick_video).pack(side=tk.LEFT, padx=3)
        self._mk_btn(top, "Apri annotations.txt...", self._pick_annotations).pack(side=tk.LEFT, padx=3)
        self._mk_btn(top, "Apri GT...", self._pick_gt).pack(side=tk.LEFT, padx=3)

        tk.Frame(top, width=16, bg=self.BG_PANEL).pack(side=tk.LEFT)
        self._mk_btn(top, "Esporta annotations.txt (α)", self._export_filtered_annotations, bg="#1d4ed8").pack(side=tk.RIGHT, padx=4)
        self._mk_btn(top, "Salva PNG", self._save_screenshot).pack(side=tk.RIGHT, padx=4)

        # ---- Main Area: Video Canvas (Left) + Control/Metrics Sidebar (Right) ----
        main = tk.Frame(self.root, bg=self.BG_DARK)
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(8, 4))

        # Left: Canvas container
        self.canvas_frame = tk.Frame(main, bg="#05070b", highlightbackground="#263143", highlightthickness=1)
        self.canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas_label = tk.Label(self.canvas_frame, bg="#05070b", text="Carica un video e un file annotations.txt", fg=self.FG_MUTED, font=("Segoe UI", 12))
        self.canvas_label.pack(fill=tk.BOTH, expand=True)
        self.canvas_frame.bind("<Configure>", lambda _e: self._render_current_frame())

        # Right: Sidebar
        side = tk.Frame(main, bg=self.BG_PANEL, width=345, padx=12, pady=10)
        side.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        side.pack_propagate(False)

        # --- Alpha Slider Card (Primary Feature) ---
        alpha_card = tk.Frame(side, bg=self.BG_CARD, padx=12, pady=10, highlightbackground=self.ACCENT, highlightthickness=1)
        alpha_card.pack(fill=tk.X, pady=(0, 10))

        hdr = tk.Frame(alpha_card, bg=self.BG_CARD)
        hdr.pack(fill=tk.X)
        tk.Label(hdr, text="Filtro Movimenti Bruschi (α)", bg=self.BG_CARD, fg=self.FG_TEXT, font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT)
        self.alpha_val_lbl = tk.Label(hdr, text="α = 0.00", bg=self.BG_CARD, fg="#60a5fa", font=("Consolas", 12, "bold"))
        self.alpha_val_lbl.pack(side=tk.RIGHT)

        self.alpha_scale = tk.Scale(
            alpha_card,
            from_=0.0,
            to=1.0,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            variable=self.alpha_var,
            bg=self.BG_CARD,
            fg=self.FG_TEXT,
            troughcolor="#0f172a",
            activebackground=self.ACCENT,
            highlightthickness=0,
            showvalue=False,
            command=self._on_alpha_change,
        )
        self.alpha_scale.pack(fill=tk.X, pady=(6, 2))
        self.alpha_scale.bind("<ButtonRelease-1>", lambda _e: self._refresh_gt_metrics())

        ticks_row = tk.Frame(alpha_card, bg=self.BG_CARD)
        ticks_row.pack(fill=tk.X)
        tk.Label(ticks_row, text="0.00 (tutto)", bg=self.BG_CARD, fg=self.FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self.bmax_lbl = tk.Label(ticks_row, text="Soglia B ≤ 1.00", bg=self.BG_CARD, fg="#cbd5e1", font=("Consolas", 9))
        self.bmax_lbl.pack(side=tk.LEFT, expand=True)
        tk.Label(ticks_row, text="1.00 (rigido)", bg=self.BG_CARD, fg=self.FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.RIGHT)

        # Quick preset buttons for alpha
        presets = tk.Frame(alpha_card, bg=self.BG_CARD)
        presets.pack(fill=tk.X, pady=(8, 4))
        for val, lbl in ((0.0, "Off"), (0.25, "0.25"), (0.45, "0.45"), (0.65, "0.65"), (0.80, "0.80")):
            self._mk_btn(presets, lbl, lambda v=val: self._set_alpha(v), padx=6, pady=2, font_size=8).pack(side=tk.LEFT, expand=True, padx=2)

        # Filter scope radio buttons (Track vs Local Window)
        scope_row = tk.Frame(alpha_card, bg=self.BG_CARD)
        scope_row.pack(fill=tk.X, pady=(6, 0))
        tk.Label(scope_row, text="Ambito:", bg=self.BG_CARD, fg=self.FG_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 6))
        for mode_val, txt in (("track", "Intera traccia"), ("local", "Finestra locale")):
            tk.Radiobutton(
                scope_row,
                text=txt,
                variable=self.filter_mode_var,
                value=mode_val,
                bg=self.BG_CARD,
                fg=self.FG_TEXT,
                selectcolor="#0f172a",
                activebackground=self.BG_CARD,
                activeforeground=self.FG_TEXT,
                font=("Segoe UI", 9),
                command=self._on_filter_option_change,
            ).pack(side=tk.LEFT, padx=3)

        tk.Label(
            alpha_card,
            text="B = 1 - exp(-(0.30·Accel + 0.25·Spike + 0.30·Turn + 0.15·Scale))\nRimuove gli oggetti con bruscheria B > 1 - α.",
            bg=self.BG_CARD,
            fg=self.FG_MUTED,
            justify=tk.LEFT,
            font=("Segoe UI", 8),
        ).pack(anchor=tk.W, pady=(6, 0))

        # --- Visual Options Card ---
        opt_card = tk.Frame(side, bg=self.BG_CARD, padx=12, pady=8)
        opt_card.pack(fill=tk.X, pady=(0, 10))
        tk.Label(opt_card, text="Visualizzazione & Filtri", bg=self.BG_CARD, fg=self.FG_TEXT, font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 4))

        cat_row = tk.Frame(opt_card, bg=self.BG_CARD)
        cat_row.pack(fill=tk.X, pady=2)
        tk.Label(cat_row, text="Categoria:", bg=self.BG_CARD, fg=self.FG_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        cat_cb = ttk.Combobox(cat_row, textvariable=self.cat_var, values=["ALL"] + list(CLASS_NAMES), state="readonly", width=16)
        cat_cb.pack(side=tk.RIGHT)
        cat_cb.bind("<<ComboboxSelected>>", lambda _e: self._render_current_frame())

        for var, txt in (
            (self.show_ghost_var, "Mostra rimossi da α (tratteggiati rossi)"),
            (self.show_gt_var, "Mostra Ground Truth (riquadri bianchi)"),
            (self.show_trails_var, "Mostra scie traiettorie"),
            (self.show_labels_var, "Mostra etichette categoria & ID"),
            (self.show_scores_var, "Mostra indice bruscheria B sui box"),
        ):
            tk.Checkbutton(
                opt_card,
                text=txt,
                variable=var,
                bg=self.BG_CARD,
                fg=self.FG_TEXT,
                selectcolor="#0f172a",
                activebackground=self.BG_CARD,
                activeforeground=self.FG_TEXT,
                font=("Segoe UI", 9),
                command=self._render_current_frame,
            ).pack(anchor=tk.W, pady=1)

        # --- Live Statistics Card ---
        stats_card = tk.Frame(side, bg=self.BG_CARD, padx=12, pady=8)
        stats_card.pack(fill=tk.X, pady=(0, 10))
        tk.Label(stats_card, text="Statistiche Live (Filtro α)", bg=self.BG_CARD, fg=self.FG_TEXT, font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 4))
        self.frame_stats_lbl = tk.Label(stats_card, text="Frame: -", bg=self.BG_CARD, fg="#e2e8f0", justify=tk.LEFT, font=("Consolas", 9))
        self.frame_stats_lbl.pack(anchor=tk.W)
        self.track_stats_lbl = tk.Label(stats_card, text="Tracce: -", bg=self.BG_CARD, fg="#93c5fd", justify=tk.LEFT, font=("Consolas", 9))
        self.track_stats_lbl.pack(anchor=tk.W, pady=(2, 0))
        self.gt_metrics_lbl = tk.Label(stats_card, text="GT: non caricato", bg=self.BG_CARD, fg="#86efac", justify=tk.LEFT, font=("Consolas", 9))
        self.gt_metrics_lbl.pack(anchor=tk.W, pady=(4, 0))

        # --- Category Color Legend ---
        leg_card = tk.Frame(side, bg=self.BG_CARD, padx=12, pady=8)
        leg_card.pack(fill=tk.X)
        tk.Label(leg_card, text="Legenda Categorie SDD", bg=self.BG_CARD, fg=self.FG_TEXT, font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(0, 4))
        grid = tk.Frame(leg_card, bg=self.BG_CARD)
        grid.pack(fill=tk.X)
        for idx, cname in enumerate(CLASS_NAMES):
            r_g, c_g = divmod(idx, 2)
            r, g, b = CLASS_COLORS[cname]
            hx = f"#{r:02x}{g:02x}{b:02x}"
            cell = tk.Frame(grid, bg=self.BG_CARD)
            cell.grid(row=r_g, column=c_g, sticky="w", padx=4, pady=1)
            tk.Label(cell, text="  ", bg=hx, width=2).pack(side=tk.LEFT, padx=(0, 5))
            tk.Label(cell, text=cname, bg=self.BG_CARD, fg=self.FG_TEXT, font=("Segoe UI", 9)).pack(side=tk.LEFT)

        # ---- Bottom Playback Bar ----
        bar = tk.Frame(self.root, bg=self.BG_PANEL, padx=12, pady=8)
        bar.pack(side=tk.BOTTOM, fill=tk.X)

        self.play_btn = self._mk_btn(bar, "▶ Play", self._toggle_play, bg="#15803d", padx=12)
        self.play_btn.pack(side=tk.LEFT, padx=(0, 6))
        self._mk_btn(bar, "⏮ -15", lambda: self._step(-15)).pack(side=tk.LEFT, padx=2)
        self._mk_btn(bar, "◀ -1", lambda: self._step(-1)).pack(side=tk.LEFT, padx=2)
        self._mk_btn(bar, "+1 ▶", lambda: self._step(1)).pack(side=tk.LEFT, padx=2)
        self._mk_btn(bar, "+15 ⏭", lambda: self._step(15)).pack(side=tk.LEFT, padx=(2, 10))

        self.timeline = tk.Scale(
            bar,
            from_=0,
            to=0,
            orient=tk.HORIZONTAL,
            bg=self.BG_PANEL,
            fg=self.FG_TEXT,
            troughcolor="#0f172a",
            activebackground=self.ACCENT,
            highlightthickness=0,
            showvalue=False,
            command=self._on_timeline_drag,
        )
        self.timeline.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)

        self.frame_pos_lbl = tk.Label(bar, text="Frame 0 / 0", bg=self.BG_PANEL, fg=self.FG_TEXT, font=("Consolas", 10), width=17)
        self.frame_pos_lbl.pack(side=tk.LEFT, padx=6)

        tk.Label(bar, text="Vel:", bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(4, 2))
        spd_cb = ttk.Combobox(bar, textvariable=self.speed_var, values=["0.25x", "0.5x", "1.0x", "2.0x", "4.0x"], state="readonly", width=6)
        spd_cb.pack(side=tk.LEFT)

    def _mk_btn(self, parent, text: str, cmd, *, bg: str = "#263244", padx: int = 8, pady: int = 4, font_size: int = 9) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=self.FG_TEXT,
            activebackground="#334155",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=padx,
            pady=pady,
            cursor="hand2",
            font=("Segoe UI", font_size, "bold"),
        )

    def _bind_shortcuts(self) -> None:
        self.root.bind("<space>", lambda _e: self._toggle_play())
        self.root.bind("<Left>", lambda _e: self._step(-1))
        self.root.bind("<Right>", lambda _e: self._step(1))
        self.root.bind("a", lambda _e: self._step(-1))
        self.root.bind("d", lambda _e: self._step(1))
        self.root.bind("b", lambda _e: self._step(-15))
        self.root.bind("f", lambda _e: self._step(15))
        self.root.bind("<Escape>", lambda _e: self._on_close())

    # ---- Loading & Data Management ----

    def _on_select_run(self) -> None:
        key = self.run_var.get()
        run = self.run_map.get(key)
        if run is None:
            return
        self.load_files(run.video_path, run.annotations_path, run.gt_path, frame_range=run.frame_range)

    def _pick_video(self) -> None:
        p = filedialog.askopenfilename(
            title="Seleziona video",
            initialdir=str(PROJ_DIR.parents[1] / "SDD" / "videos"),
            filetypes=[("Video files", "*.mov *.mp4 *.avi *.mkv *.gif *.npz"), ("All files", "*.*")],
        )
        if p:
            self.video_path = Path(p)
            if self.annotations_path and self.annotations_path.is_file():
                self.load_files(self.video_path, self.annotations_path, self.gt_path)

    def _pick_annotations(self) -> None:
        p = filedialog.askopenfilename(
            title="Seleziona annotations.txt (formato SDD)",
            initialdir=str(PROJ_DIR / "results"),
            filetypes=[("Annotations TXT", "*.txt"), ("All files", "*.*")],
        )
        if p:
            self.annotations_path = Path(p)
            if self.video_path and self.video_path.exists():
                self.load_files(self.video_path, self.annotations_path, self.gt_path)

    def _pick_gt(self) -> None:
        p = filedialog.askopenfilename(
            title="Seleziona Ground Truth annotations.txt (opzionale)",
            initialdir=str(PROJ_DIR.parents[1] / "SDD" / "annotations"),
            filetypes=[("Annotations TXT", "*.txt"), ("All files", "*.*")],
        )
        if p:
            self.gt_path = Path(p)
            self.gt_rows = read_annotations(self.gt_path, keep_lost=False)
            self.gt_by_frame = group_by_frame(self.gt_rows, include_lost=False)
            self.show_gt_var.set(True)
            self._refresh_gt_metrics()
            self._render_current_frame()

    def load_files(
        self,
        video_path: Path,
        annotations_path: Path,
        gt_path: Path | None = None,
        *,
        frame_range: tuple[int, int] | None = None,
    ) -> None:
        self._stop_play()
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        self.frame_cache.clear()

        self.video_path = Path(video_path)
        self.annotations_path = Path(annotations_path)
        self.gt_path = Path(gt_path) if (gt_path and Path(gt_path).is_file()) else None

        self.reader = VideoReader(self.video_path)
        self.all_rows = read_annotations(self.annotations_path, keep_lost=False)
        self.by_frame = group_by_frame(self.all_rows, include_lost=False)
        self.track_motion = build_track_motion_map(self.all_rows)
        self.abrupt_stats = compute_abruptness_scores(self.all_rows)

        if self.gt_path is not None:
            self.gt_rows = read_annotations(self.gt_path, keep_lost=False)
            self.gt_by_frame = group_by_frame(self.gt_rows, include_lost=False)
        else:
            self.gt_rows = []
            self.gt_by_frame = {}

        if frame_range is not None:
            s_f, e_f = frame_range
        elif self.by_frame:
            s_f, e_f = min(self.by_frame.keys()), max(self.by_frame.keys())
        else:
            s_f, e_f = 0, max(0, self.reader.meta.frame_count - 1)
        if self.reader.meta.frame_count > 0:
            e_f = min(e_f, self.reader.meta.frame_count - 1)

        self.frame_indices = list(range(s_f, e_f + 1))
        self.pos = 0
        self._slider_internal = True
        self.timeline.configure(from_=0, to=max(0, len(self.frame_indices) - 1))
        self.timeline.set(0)
        self._slider_internal = False

        self._update_alpha_labels()
        self._refresh_gt_metrics()
        self._render_current_frame()

    # ---- Alpha Slider & Filter Callbacks ----

    def _set_alpha(self, val: float) -> None:
        self.alpha_var.set(round(float(val), 2))
        self._update_alpha_labels()
        self._render_current_frame()
        self._refresh_gt_metrics()

    def _on_alpha_change(self, _val: str) -> None:
        self._update_alpha_labels()
        self._render_current_frame()

    def _on_filter_option_change(self) -> None:
        self._render_current_frame()
        self._refresh_gt_metrics()

    def _update_alpha_labels(self) -> None:
        a = float(self.alpha_var.get())
        bmax = max(0.0, 1.0 - a)
        self.alpha_val_lbl.configure(text=f"α = {a:.2f}")
        self.bmax_lbl.configure(text=f"Soglia B ≤ {bmax:.2f}")

    def _refresh_gt_metrics(self) -> None:
        if not self.all_rows:
            self.gt_metrics_lbl.configure(text="GT: nessuna annotazione")
            return
        a = float(self.alpha_var.get())
        fmode = self.filter_mode_var.get()
        kept_all, rem_all = filter_annotations_by_alpha(self.all_rows, self.abrupt_stats, a, mode=fmode)
        tot_tracks = len(self.abrupt_stats)
        kept_tracks = len({r.track_id for r in kept_all})
        self.track_stats_lbl.configure(
            text=f"Tracce : {kept_tracks}/{tot_tracks} mantenute (-{tot_tracks - kept_tracks})\n"
                 f"Righe  : {len(kept_all)}/{len(self.all_rows)} (-{len(rem_all)})"
        )
        if self.gt_rows and self.frame_indices:
            ev = evaluate_annotations(
                self.gt_rows,
                kept_all,
                iou_thresh=0.30,
                frame_range=(self.frame_indices[0], self.frame_indices[-1]),
            )
            ov = ev["overall"]
            self.gt_metrics_lbl.configure(
                text=f"Metriche vs GT (IoU≥0.30):\n"
                     f"  Prec={ov['precision']*100:5.1f}%  Rec={ov['recall']*100:5.1f}%\n"
                     f"  F1  ={ov['f1']*100:5.1f}%  Ctr={ov['center_hit_recall']*100:5.1f}%\n"
                     f"  IoU ={ov['mean_iou']:.3f}   Cls={ov['class_accuracy_on_matched']*100:5.1f}%"
            )
        else:
            self.gt_metrics_lbl.configure(text="GT: non caricato (usa 'Apri GT...')")

    # ---- Playback & Rendering ----

    def _toggle_play(self) -> None:
        if self.playing:
            self._stop_play()
        else:
            if not self.frame_indices:
                return
            self.playing = True
            self.play_btn.configure(text="⏸ Pausa", bg="#b45309")
            self._tick()

    def _stop_play(self) -> None:
        self.playing = False
        self.play_btn.configure(text="▶ Play", bg="#15803d")
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def _step(self, delta: int) -> None:
        self._stop_play()
        if not self.frame_indices:
            return
        self.pos = max(0, min(len(self.frame_indices) - 1, self.pos + delta))
        self._slider_internal = True
        self.timeline.set(self.pos)
        self._slider_internal = False
        self._render_current_frame()

    def _on_timeline_drag(self, val: str) -> None:
        if self._slider_internal or not self.frame_indices:
            return
        self.pos = max(0, min(len(self.frame_indices) - 1, int(float(val))))
        self._render_current_frame()

    def _tick(self) -> None:
        if not self.playing or not self.frame_indices:
            return
        self._render_current_frame()
        self.pos = (self.pos + 1) % len(self.frame_indices)
        self._slider_internal = True
        self.timeline.set(self.pos)
        self._slider_internal = False

        fps = self.reader.meta.fps if self.reader else 30.0
        spd = float(self.speed_var.get().rstrip("x"))
        delay_ms = max(12, int(round(1000.0 / max(fps * spd, 1.0))))
        self.after_id = self.root.after(delay_ms, self._tick)

    def _get_frame(self, fidx: int) -> np.ndarray | None:
        if self.reader is None:
            return None
        if fidx not in self.frame_cache:
            fr = self.reader.read_frame(fidx)
            if fr is None:
                return None
            if len(self.frame_cache) > 90:
                self.frame_cache.pop(next(iter(self.frame_cache)))
            self.frame_cache[fidx] = fr
        return self.frame_cache[fidx]

    def _build_local_trails(self, max_len: int = 35) -> dict[int, list[tuple[float, float]]]:
        lo = max(0, self.pos - max_len + 1)
        trails: dict[int, list[tuple[float, float]]] = {}
        for p in range(lo, self.pos + 1):
            fi = self.frame_indices[p]
            for r in self.by_frame.get(fi, ()):
                if r.lost == 0:
                    trails.setdefault(r.track_id, []).append((r.cx, r.cy))
        return trails

    def _render_current_frame(self) -> None:
        if not self.frame_indices or self.reader is None:
            return
        fidx = self.frame_indices[self.pos]
        fr = self._get_frame(fidx)
        if fr is None:
            return

        a = float(self.alpha_var.get())
        fmode = self.filter_mode_var.get()
        frame_rows = self.by_frame.get(fidx, ())
        kept, removed = filter_annotations_by_alpha(frame_rows, self.abrupt_stats, a, mode=fmode)
        trails = self._build_local_trails() if self.show_trails_var.get() else None

        rendered = render_gui_frame(
            fr,
            kept,
            removed,
            stats=self.abrupt_stats,
            track_motion=self.track_motion,
            trails=trails,
            gt_rows=self.gt_by_frame.get(fidx, ()) if self.gt_by_frame else None,
            alpha=a,
            filter_mode=fmode,
            show_ghost=self.show_ghost_var.get(),
            show_gt=self.show_gt_var.get(),
            show_trails=self.show_trails_var.get(),
            show_labels=self.show_labels_var.get(),
            show_scores=self.show_scores_var.get(),
            category_filter=self.cat_var.get(),
        )
        self._last_rendered_rgb = rendered

        # Fit smoothly inside canvas_frame preserving aspect ratio
        cw = max(320, self.canvas_frame.winfo_width() - 4)
        ch = max(240, self.canvas_frame.winfo_height() - 4)
        H, W = rendered.shape[:2]
        scale = min(cw / float(W), ch / float(H))
        nw = max(1, int(round(W * scale)))
        nh = max(1, int(round(H * scale)))
        im = Image.fromarray(rendered).resize((nw, nh), Image.BILINEAR)
        photo = ImageTk.PhotoImage(im)
        self._photo_ref = photo
        self.canvas_label.configure(image=photo, text="")

        # Update live counters
        self.frame_pos_lbl.configure(text=f"Frame {fidx} / {self.frame_indices[-1]}")
        mean_b_kept = float(np.mean([row_abruptness(r, self.abrupt_stats, mode=fmode) for r in kept])) if kept else 0.0
        mean_b_rem = float(np.mean([row_abruptness(r, self.abrupt_stats, mode=fmode) for r in removed])) if removed else 0.0
        self.frame_stats_lbl.configure(
            text=f"Frame {fidx}: {len(kept)} ok | {len(removed)} rimossi\n"
                 f"B medio: ok={mean_b_kept:.2f} | rim={mean_b_rem:.2f}"
        )

    # ---- Export Actions ----

    def _export_filtered_annotations(self) -> None:
        if not self.all_rows:
            return
        a = float(self.alpha_var.get())
        fmode = self.filter_mode_var.get()
        kept, rem = filter_annotations_by_alpha(self.all_rows, self.abrupt_stats, a, mode=fmode)
        default_name = f"annotations_alpha_{a:.2f}_{fmode}.txt"
        init_dir = str(self.annotations_path.parent) if self.annotations_path else str(PROJ_DIR / "results")
        out = filedialog.asksaveasfilename(
            title="Salva annotations.txt filtrato",
            initialdir=init_dir,
            initialfile=default_name,
            defaultextension=".txt",
            filetypes=[("SDD Annotations TXT", "*.txt")],
        )
        if out:
            write_annotations(out, kept)
            messagebox.showinfo(
                "Esportazione completata",
                f"Salvato: {out}\n\nRighe mantenute: {len(kept)}\nRighe rimosse da α={a:.2f}: {len(rem)}",
            )

    def _save_screenshot(self) -> None:
        if self._last_rendered_rgb is None or not self.frame_indices:
            return
        fidx = self.frame_indices[self.pos]
        a = float(self.alpha_var.get())
        init_dir = str(self.annotations_path.parent) if self.annotations_path else str(PROJ_DIR / "results")
        out = filedialog.asksaveasfilename(
            title="Salva screenshot PNG",
            initialdir=init_dir,
            initialfile=f"frame_{fidx:06d}_alpha_{a:.2f}.png",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")],
        )
        if out:
            Image.fromarray(self._last_rendered_rgb).save(out)
            messagebox.showinfo("Screenshot salvato", f"Immagine salvata in:\n{out}")

    def _on_close(self) -> None:
        self._stop_play()
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        self.root.destroy()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Web GUI (default) per video + annotazioni SDD con slider α anti-movimenti bruschi.")
    p.add_argument("--result", type=str, default=None, help="Cartella esperimento in results/ (es. progetti/sdd_video_annotator/results/strict_v2_little_video0).")
    p.add_argument("--mode", type=str, default=None, help="Modalità/stage da aprire dentro --result (es. S3_strict_v2_d06, E4_strict_gate, sharp_diff).")
    p.add_argument("--video", type=str, default=None, help="Percorso diretto al video (.mov/.mp4/...).")
    p.add_argument("--annotations", type=str, default=None, help="Percorso diretto ad annotations.txt.")
    p.add_argument("--gt", type=str, default=None, help="Percorso opzionale al Ground Truth annotations.txt.")
    p.add_argument("--alpha", type=float, default=0.0, help="Valore iniziale del coefficiente alpha [0.0..1.0].")
    p.add_argument("--filter-scope", choices=("track", "local"), default="track", help="Ambito filtro alpha per export headless.")
    p.add_argument("--export-filtered", type=str, default=None, help="Modalità headless: esporta annotations.txt filtrato con --alpha ed esce.")
    p.add_argument("--host", type=str, default="127.0.0.1", help="Indirizzo di bind per la Web GUI (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8790, help="Porta locale per la Web GUI (default: 8790).")
    p.add_argument("--no-browser", action="store_true", help="Avvia il server Web GUI senza aprire automaticamente il browser.")
    p.add_argument("--tk", action="store_true", help="Usa la vecchia finestra desktop Tkinter anziché la pagina Web.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs = discover_results()

    # Optional headless export mode
    if args.export_filtered:
        if args.annotations:
            ann_p = Path(args.annotations)
        elif args.result:
            rname = Path(args.result).name
            if args.mode:
                match = next((r for r in runs if r.experiment_name == rname and r.mode == args.mode), None)
            else:
                match = next((r for r in runs if r.experiment_name == rname), None)
            if match is None:
                raise SystemExit(f"Run non trovato per {args.result} ({args.mode})")
            ann_p = match.annotations_path
        else:
            raise SystemExit("Specifica --annotations oppure --result per --export-filtered.")
        rows = read_annotations(ann_p, keep_lost=False)
        stats = compute_abruptness_scores(rows)
        kept, rem = filter_annotations_by_alpha(rows, stats, args.alpha, mode=args.filter_scope)
        out_p = write_annotations(args.export_filtered, kept)
        print(f"[Alpha Filter] Saved {out_p} | alpha={args.alpha:.2f} ({args.filter_scope}) | kept={len(kept)} rows, removed={len(rem)} rows")
        return

    init_key = None
    if args.result:
        rname = Path(args.result).name
        if args.mode:
            cand = f"{rname}/{args.mode}"
            if any(r.key == cand for r in runs):
                init_key = cand
        if init_key is None:
            match = next((r for r in runs if r.experiment_name == rname), None)
            if match is not None:
                init_key = match.key

    if args.tk:
        if tk is None:
            raise SystemExit("Tkinter non è disponibile in questo ambiente Python; avvia senza --tk per usare la Web GUI.")
        root = tk.Tk()
        SDDAnnotatorGUI(
            root,
            discovered_runs=runs,
            initial_video=Path(args.video) if args.video else None,
            initial_annotations=Path(args.annotations) if args.annotations else None,
            initial_gt=Path(args.gt) if args.gt else None,
            initial_run_key=init_key,
            initial_alpha=args.alpha,
        )
        root.mainloop()
        return

    from web_gui import run_web_gui

    run_web_gui(
        runs,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        initial_video=Path(args.video) if args.video else None,
        initial_annotations=Path(args.annotations) if args.annotations else None,
        initial_gt=Path(args.gt) if args.gt else None,
        initial_run_key=init_key,
        initial_alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
