#!/usr/bin/env python3
"""End-to-End Experimental Pipeline Orchestrator for SDD Syn²Pre Study.

Orchestrates every stage developed in `Progetti/esame`:
  00_download       -> syn2pre.py                  (optional SDD download via kagglehub)
  01_eda            -> src/01_eda_sdd.py           (EDA across 60 SDD videos / 10.6M rows)
  02_preprocess     -> src/02_preprocess_sdd.py    (Zero-leakage 2.5Hz windows & TrajNet split)
  02b_verify_feat   -> src/sdd_features.py         (Roundtrip inverse-transform & Core speed check)
  03_ablations      -> src/03_ablations_val.py     (Validation ablations: repr, T, memory N)
  04_syn2pre_test   -> src/04_eval_syn2pre_test.py (83,825 live Core.execute() ticks: Task A/B/C)
  05_baselines      -> src/05_eval_baselines.py    (9 local baselines on identical split & masks)
  06_stats_plots    -> src/06_stats_and_plots.py   (Bootstrap/McNemar/Wilcoxon, 4 CSVs, fig1..fig6)
  07_slides         -> src/07_build_slides_html.py (Self-contained HTML slide deck from Markdown)
  08_pipeline_fig   -> src/00_plot_pipeline.py     (Publication-grade pipeline diagram fig0)

Usage examples:
  python3 run_pipeline.py --list
  python3 run_pipeline.py --verify-only
  python3 run_pipeline.py --dry-run
  python3 run_pipeline.py --skip-existing
  python3 run_pipeline.py --from-step 06_stats_plots
  python3 run_pipeline.py --only 06_stats_plots 07_slides
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"


@dataclass(frozen=True)
class Stage:
    id: str
    title: str
    script: Path
    description: str
    inputs: tuple[Path, ...] = field(default_factory=tuple)
    outputs: tuple[Path, ...] = field(default_factory=tuple)
    optional_default_off: bool = False
    extra_args: tuple[str, ...] = field(default_factory=tuple)


STAGES: tuple[Stage, ...] = (
    Stage(
        id="00_download",
        title="Download SDD Dataset (kagglehub)",
        script=BASE_DIR / "syn2pre.py",
        description="Downloads Stanford Drone Dataset (aryashah2k/stanford-drone-dataset) via kagglehub.",
        inputs=(),
        outputs=(),
        optional_default_off=True,
    ),
    Stage(
        id="01_eda",
        title="Exploratory Data Analysis (SDD)",
        script=SRC_DIR / "01_eda_sdd.py",
        description="Inspects all 60 annotations.txt files (8 scenes, 10.6M rows, 10,300 tracks, real occlusion runs).",
        inputs=(),
        outputs=(RESULTS_DIR / "sdd_eda.json",),
    ),
    Stage(
        id="02_preprocess",
        title="Zero-Leakage Preprocessing & TrajNet Split",
        script=SRC_DIR / "02_preprocess_sdd.py",
        description="Filters lost==1, subsamples to 2.5 Hz (dt=0.4s), extracts non-overlapping 20-step windows, assigns 5 deterministic maneuvers, builds video-disjoint Train(37)/Val(6)/Test(17).",
        inputs=(),
        outputs=(
            RESULTS_DIR / "sdd_processed.npz",
            RESULTS_DIR / "sdd_processed_meta.json",
        ),
    ),
    Stage(
        id="02_preprocess_auto",
        title="Preprocess sdd_video_annotator Test Annotations",
        script=SRC_DIR / "02_preprocess_sdd.py",
        description="Builds results/sdd_processed_auto.npz replacing Test windows with sdd_video_annotator predictions while keeping GT Train/Val identical.",
        inputs=(RESULTS_DIR / "sdd_processed.npz",),
        outputs=(
            RESULTS_DIR / "sdd_processed_auto.npz",
            RESULTS_DIR / "sdd_processed_auto_meta.json",
        ),
        extra_args=("--auto-test",),
    ),
    Stage(
        id="04b_compare_gt_auto",
        title="Compare Oracle GT vs sdd_video_annotator (End-to-End Syn²Pre)",
        script=SRC_DIR / "compare_gt_vs_annotator.py",
        description="Runs esame's exact unified Syn²Pre model on matched Oracle GT vs sdd_video_annotator tracks, evaluating both against true GT future & labels.",
        inputs=(
            RESULTS_DIR / "sdd_processed.npz",
            RESULTS_DIR / "sdd_processed_auto.npz",
        ),
        outputs=(
            RESULTS_DIR / "comparison_gt_vs_annotator.json",
            RESULTS_DIR / "comparison_gt_vs_annotator.md",
            FIGURES_DIR / "fig_gt_vs_annotator_comparison.png",
        ),
    ),
    Stage(
        id="02b_verify_feat",
        title="Feature Representation & Roundtrip Check",
        script=SRC_DIR / "sdd_features.py",
        description="Verifies exact inverse transform (<1e-4 px, measured 2.27e-13 px) for rot_bbox_bal (d-=116, d+=11) and benchmarks live Core.execute() latency.",
        inputs=(RESULTS_DIR / "sdd_processed.npz",),
        outputs=(),
    ),
    Stage(
        id="03_ablations",
        title="Validation Ablation Studies (N_val=3,272)",
        script=SRC_DIR / "03_ablations_val.py",
        description="Runs representation, temperature (fixed vs adaptive T_eff=T0*|M|/d), and memory-size N vs Core.execute() latency ablations strictly on Val.",
        inputs=(RESULTS_DIR / "sdd_processed.npz",),
        outputs=(RESULTS_DIR / "ablations_val.json",),
    ),
    Stage(
        id="04_syn2pre_test",
        title="Unified Syn²Pre Test Evaluation (CoreISA 0.1)",
        script=SRC_DIR / "04_eval_syn2pre_test.py",
        description="Executes 83,825 live Core.execute(mode='exact') ticks across Task A (11 masks), Task B1 (8->12 K=1 & K=20), Task B2 (infilling + real occ), Task C (joint, class-cond, inverse hard=True).",
        inputs=(
            RESULTS_DIR / "sdd_processed.npz",
            RESULTS_DIR / "ablations_val.json",
        ),
        outputs=(
            RESULTS_DIR / "syn2pre_test_results.json",
            RESULTS_DIR / "syn2pre_test_preds.npz",
        ),
    ),
    Stage(
        id="05_baselines",
        title="9 Local Baselines Evaluation (Identical Splits)",
        script=SRC_DIR / "05_eval_baselines.py",
        description="Trains & evaluates CV (last/smooth), Linear & Cubic Spline, 1-NN/5-NN (obs), and PyTorch MLP/BiGRU (Clean-Imp vs End-Mask ID/OOD).",
        inputs=(RESULTS_DIR / "sdd_processed.npz",),
        outputs=(
            RESULTS_DIR / "baselines_test_results.json",
            RESULTS_DIR / "baselines_test_preds.npz",
        ),
    ),
    Stage(
        id="06_stats_plots",
        title="Statistical Tests, CSV Tables & Figures (fig1..fig6)",
        script=SRC_DIR / "06_stats_and_plots.py",
        description="Computes paired 2,000-resample Bootstrap 95% CIs, McNemar & Wilcoxon tests, exports 4 CSV tables and 6 publication figures.",
        inputs=(
            RESULTS_DIR / "sdd_eda.json",
            RESULTS_DIR / "sdd_processed.npz",
            RESULTS_DIR / "sdd_processed_meta.json",
            RESULTS_DIR / "ablations_val.json",
            RESULTS_DIR / "syn2pre_test_results.json",
            RESULTS_DIR / "syn2pre_test_preds.npz",
            RESULTS_DIR / "baselines_test_results.json",
            RESULTS_DIR / "baselines_test_preds.npz",
        ),
        outputs=(
            RESULTS_DIR / "statistical_tests.json",
            RESULTS_DIR / "table_task_a_class.csv",
            RESULTS_DIR / "table_task_a_maneuver.csv",
            RESULTS_DIR / "table_task_b_forecast.csv",
            RESULTS_DIR / "table_task_b_infill.csv",
            FIGURES_DIR / "fig1_eda_sdd.png",
            FIGURES_DIR / "fig2_task_a_occlusion_robustness.png",
            FIGURES_DIR / "fig3_task_b_forecast_infill.png",
            FIGURES_DIR / "fig4_ablations.png",
            FIGURES_DIR / "fig5_qualitative_trajectories.png",
            FIGURES_DIR / "fig6_task_c_inverse_queries.png",
        ),
    ),
    Stage(
        id="07_slides",
        title="Build Self-Contained HTML Slide Deck",
        script=SRC_DIR / "07_build_slides_html.py",
        description="Converts Slides_SDD_Syn2Pre.md into offline-ready 16:9 presentation Slides_SDD_Syn2Pre.html.",
        inputs=(
            BASE_DIR / "Slides_SDD_Syn2Pre.md",
            FIGURES_DIR / "fig1_eda_sdd.png",
            FIGURES_DIR / "fig6_task_c_inverse_queries.png",
        ),
        outputs=(BASE_DIR / "Slides_SDD_Syn2Pre.html",),
    ),
    Stage(
        id="08_pipeline_fig",
        title="Generate End-to-End Pipeline Diagram (fig0)",
        script=SRC_DIR / "00_plot_pipeline.py",
        description="Renders publication-grade architecture & workflow diagram figures/fig0_pipeline.png and .svg.",
        inputs=(),
        outputs=(
            FIGURES_DIR / "fig0_pipeline.png",
            FIGURES_DIR / "fig0_pipeline.svg",
        ),
    ),
)

STAGE_MAP = {s.id: s for s in STAGES}
STAGE_IDS = [s.id for s in STAGES]


def _fmt_size(path: Path) -> str:
    size = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1024.0
    return f"{size:.1f} GB"


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(BASE_DIR))
    except ValueError:
        return str(path)


def print_stage_list() -> None:
    print("SDD Syn²Pre Experimental Pipeline — Stages & Artifact Status")
    print("=" * 78)
    for idx, st in enumerate(STAGES, 1):
        opt = " [optional]" if st.optional_default_off else ""
        print(f"{idx:2d}. {st.id:16s} | {st.title}{opt}")
        print(f"    Script : {_rel(st.script)} ({'OK' if st.script.exists() else 'MISSING'})")
        if st.outputs:
            status_parts = []
            for out in st.outputs:
                if out.exists():
                    status_parts.append(f"[OK {_fmt_size(out)}] {_rel(out)}")
                else:
                    status_parts.append(f"[MISSING] {_rel(out)}")
            print(f"    Outputs: " + "\n             ".join(status_parts))
        else:
            print("    Outputs: (stdout verification / external cache)")
        print()


def verify_artifacts() -> int:
    print("Verifying all pipeline scripts and generated artifacts...")
    print("=" * 78)
    missing = 0
    checked = 0
    for st in STAGES:
        if not st.script.exists():
            print(f"[FAIL] Missing script: {_rel(st.script)}")
            missing += 1
        for out in st.outputs:
            checked += 1
            if not out.exists() or out.stat().st_size == 0:
                print(f"[FAIL] Missing or empty output ({st.id}): {_rel(out)}")
                missing += 1
            else:
                print(f"[ OK ] {st.id:16s} -> {_rel(out):48s} ({_fmt_size(out)})")

    # Quick semantic sanity check on key JSON outputs if present
    syn_json = RESULTS_DIR / "syn2pre_test_results.json"
    meta_json = RESULTS_DIR / "sdd_processed_meta.json"
    if meta_json.exists() and syn_json.exists():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        syn = json.loads(syn_json.read_text(encoding="utf-8"))
        tr_n = meta["splits"]["train"]["num_windows"]
        va_n = meta["splits"]["val"]["num_windows"]
        te_n = meta["splits"]["test"]["num_windows"]
        ticks = syn.get("total_core_execute_ticks", 0)
        print("-" * 78)
        print(
            f"Integrity summary: Train={tr_n:,} | Val={va_n:,} | Test={te_n:,} windows | "
            f"Live Core.execute() ticks={ticks:,}"
        )

    print("=" * 78)
    if missing == 0:
        print(f"ALL CHECKS PASSED ({checked}/{checked} output artifacts verified).")
        return 0
    print(f"VERIFICATION FAILED ({missing} missing/empty item(s)).")
    return 1


def select_stages(args: argparse.Namespace) -> list[Stage]:
    if args.only:
        unknown = [s for s in args.only if s not in STAGE_MAP]
        if unknown:
            raise SystemExit(f"Unknown stage(s): {unknown}. Valid stages: {STAGE_IDS}")
        return [STAGE_MAP[s] for s in args.only]

    selected = [
        s for s in STAGES
        if (not s.optional_default_off) or args.with_download
    ]
    ids = [s.id for s in selected]

    if args.from_step:
        if args.from_step not in STAGE_MAP:
            raise SystemExit(f"Unknown --from-step '{args.from_step}'. Valid: {STAGE_IDS}")
        if args.from_step == "00_download" and "00_download" not in ids:
            selected.insert(0, STAGE_MAP["00_download"])
            ids = [s.id for s in selected]
        selected = selected[ids.index(args.from_step):]
        ids = [s.id for s in selected]

    if args.to_step:
        if args.to_step not in STAGE_MAP:
            raise SystemExit(f"Unknown --to-step '{args.to_step}'. Valid: {STAGE_IDS}")
        if args.to_step not in ids:
            raise SystemExit(f"--to-step '{args.to_step}' is before --from-step '{args.from_step}'.")
        selected = selected[: ids.index(args.to_step) + 1]

    return selected


def run_stages(stages: list[Stage], python_bin: str, dry_run: bool, skip_existing: bool) -> int:
    print("SDD Syn²Pre Experimental Pipeline Execution")
    print("=" * 78)
    print(f"Workspace : {BASE_DIR}")
    print(f"Python    : {python_bin}")
    print(f"Stages    : {', '.join(s.id for s in stages)}")
    print("=" * 78)

    t_total = time.perf_counter()
    summary: list[tuple[str, str, float]] = []

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_sdd_syn2pre")

    for idx, st in enumerate(stages, 1):
        if skip_existing and st.outputs and all(o.exists() and o.stat().st_size > 0 for o in st.outputs):
            print(f"[{idx}/{len(stages)}] SKIP  {st.id:16s} (all {len(st.outputs)} outputs already exist)")
            summary.append((st.id, "SKIPPED", 0.0))
            continue

        if not st.script.exists():
            print(f"[{idx}/{len(stages)}] ERROR {st.id:16s} — missing script {_rel(st.script)}")
            return 1

        missing_in = [inp for inp in st.inputs if not inp.exists()]
        if missing_in and not dry_run:
            rel_miss = ", ".join(_rel(p) for p in missing_in)
            print(f"[{idx}/{len(stages)}] ERROR {st.id:16s} — missing required input(s): {rel_miss}")
            return 1

        cmd = [python_bin, str(st.script), *st.extra_args]
        print(f"\n[{idx}/{len(stages)}] RUN   {st.id:16s} — {st.title}")
        print(f"        CMD: {' '.join(cmd)}")

        if dry_run:
            summary.append((st.id, "DRY-RUN", 0.0))
            continue

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(BASE_DIR), env=env)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"        FAILED (exit code {proc.returncode}) after {dt:.2f}s")
            summary.append((st.id, f"FAIL({proc.returncode})", dt))
            return proc.returncode

        missing_out = [out for out in st.outputs if not out.exists() or out.stat().st_size == 0]
        if missing_out:
            rel_out = ", ".join(_rel(p) for p in missing_out)
            print(f"        WARNING: expected output(s) missing after run: {rel_out}")
            summary.append((st.id, "WARN", dt))
        else:
            print(f"        DONE in {dt:.2f}s")
            summary.append((st.id, "OK", dt))

    total_sec = time.perf_counter() - t_total
    print("\n" + "=" * 78)
    print("Pipeline Summary:")
    for sid, status, dt in summary:
        print(f"  - {sid:16s} : {status:10s} ({dt:6.2f}s)")
    print(f"Total elapsed: {total_sec:.2f}s")
    print("=" * 78)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="End-to-end experimental pipeline orchestrator for SDD Syn²Pre (Progetti/esame)."
    )
    p.add_argument("--list", action="store_true", help="List all stages and artifact status.")
    p.add_argument("--verify-only", action="store_true", help="Verify all scripts and generated outputs without executing.")
    p.add_argument("--dry-run", action="store_true", help="Show execution plan without running scripts.")
    p.add_argument("--skip-existing", action="store_true", help="Skip stages whose output artifacts already exist.")
    p.add_argument("--with-download", action="store_true", help="Include 00_download (syn2pre.py / kagglehub).")
    p.add_argument("--only", nargs="+", metavar="STAGE", help="Run only the specified stage ID(s).")
    p.add_argument("--from-step", metavar="STAGE", help="Start execution from this stage ID.")
    p.add_argument("--to-step", metavar="STAGE", help="Stop execution after this stage ID.")
    p.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter to invoke for stage scripts (default: current interpreter).",
    )
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.list:
        print_stage_list()
        return 0
    if args.verify_only:
        return verify_artifacts()

    stages = select_stages(args)
    return run_stages(stages, python_bin=args.python, dry_run=args.dry_run, skip_existing=args.skip_existing)


if __name__ == "__main__":
    raise SystemExit(main())
