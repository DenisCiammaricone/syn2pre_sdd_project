"""Automated Unit & Integration Tests for Syn²Pre SDD Video Annotator.

Verifies:
1. Exact 10-column SDD ``annotations.txt`` parsing & writing round-trip.
2. Zero external neural libraries imported & live ``BipolarOS`` tick accounting.
3. Exactness of Syn²Pre bipolar Conv2D (Sobel/Laplacian) inside ``Syn2PreVisualBank``.
4. Unified ``Syn2PreSDDModel`` education, persistence (save/load), missing motion
   coordinate marginalization (``None``), and BOTH ``compat`` and ``lf3`` kernels.
5. End-to-end Moving vs Stationary comparison (``motion`` vs ``single_frame`` vs ``hybrid``)
   producing valid SDD ``annotations.txt`` + viewable annotated video!
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJ_DIR = Path(__file__).resolve().parents[1]
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.abruptness import compute_abruptness_scores, filter_annotations_by_alpha  # noqa: E402
from src.evaluation import evaluate_files  # noqa: E402
from src.pipeline import AnnotationConfig, annotate_video, educate_from_sdd  # noqa: E402
from src.sdd_format import (  # noqa: E402
    AnnotationRow,
    discover_sdd_videos,
    read_annotations,
    write_annotations,
)
from src.syn2pre_bridge import BipolarOS, verify_no_neural_libraries  # noqa: E402
from src.syn2pre_models import Syn2PreSDDModel  # noqa: E402
from src.synthetic_sdd import generate_synthetic_sdd_dataset  # noqa: E402
from src.visual_features import _BIPOLAR_KERNELS, Syn2PreVisualBank  # noqa: E402


class TestSDDVideoAnnotator(unittest.TestCase):
    def test_01_no_neural_libraries(self) -> None:
        self.assertEqual(verify_no_neural_libraries(), [])

    def test_02_sdd_annotations_roundtrip(self) -> None:
        rows = [
            AnnotationRow(0, 10, 20, 40, 55, 0, 0, 0, 0, "Pedestrian"),
            AnnotationRow(0, 12, 21, 42, 56, 1, 0, 1, 1, "Pedestrian"),
            AnnotationRow(1, 100, 200, 170, 240, 0, 0, 0, 0, "Car"),
            AnnotationRow(1, 100, 200, 170, 240, 10, 1, 0, 1, "Car"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "annotations.txt"
            write_annotations(p, rows)
            lines = p.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 4)
            # Check exact 10-column quoted format
            self.assertTrue(lines[0].endswith('"Pedestrian"'))
            self.assertEqual(len(lines[0].split()), 10)
            loaded = read_annotations(p, keep_lost=True)
            self.assertEqual(loaded, rows)

    def test_03_bipolar_conv2d_exactness(self) -> None:
        os_inst = BipolarOS()
        vb = Syn2PreVisualBank(os_inst, n_learned_filters=4)
        rng = np.random.default_rng(7)
        luma8 = rng.uniform(0.0, 1.0, size=(8, 8))
        ticks0 = os_inst.core.ticks
        gx, gy, lap = vb._run_bipolar_grid(luma8)
        self.assertEqual(os_inst.core.ticks - ticks0, 27)  # 3x3 grid * 3 filters

        # Verify against analytical reference convolution
        for r_i, r0 in enumerate((0, 2, 4)):
            for c_i, c0 in enumerate((0, 2, 4)):
                patch = luma8[r0 : r0 + 3, c0 : c0 + 3]
                self.assertAlmostEqual(gx[r_i, c_i], float(np.sum(patch * _BIPOLAR_KERNELS["sobel_x"])), places=5)
                self.assertAlmostEqual(gy[r_i, c_i], float(np.sum(patch * _BIPOLAR_KERNELS["sobel_y"])), places=5)
                self.assertAlmostEqual(lap[r_i, c_i], float(np.sum(patch * _BIPOLAR_KERNELS["laplacian"])), places=5)

    def test_04_end_to_end_moving_vs_stationary_and_lf3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdd_dir = generate_synthetic_sdd_dataset(
                tmp_path / "synth_sdd",
                width=480,
                height=340,
                n_frames=40,
                fps=15.0,
                seed=11,
            )
            entries = discover_sdd_videos(sdd_dir)
            self.assertEqual(len(entries), 2)
            train_e = [e for e in entries if e.scene == "synth_train"]
            test_e = next(e for e in entries if e.scene == "synth_test")

            # 1) Educate compat model, save & reload checkpoint
            model, summary = educate_from_sdd(
                train_e,
                kernel_mode="compat",
                frames_per_video=12,
                max_visual_witnesses=300,
                max_kinematic_witnesses=300,
                seed=11,
            )
            self.assertGreater(summary["syn2pre_audit"]["ticks"], 100)
            self.assertEqual(summary["forbidden_neural_modules"], [])

            ckpt = model.save(tmp_path / "ckpt_compat.json")
            loaded = Syn2PreSDDModel.load(ckpt)
            self.assertIn(Syn2PreSDDModel.VISUAL_INSTR_NAME, loaded.os.instructions)
            self.assertIn(Syn2PreSDDModel.KINEMATIC_INSTR_NAME, loaded.os.instructions)

            # 2) Run all 3 modes on unseen test scene with moving + stationary objects
            evals = {}
            for mode in ("motion", "single_frame", "hybrid"):
                cfg = AnnotationConfig(
                    mode=mode,
                    frame_stride=2,
                    max_frames=18,
                    static_scan_interval=6,
                    static_max_proposals=65,
                    render_video=(mode == "hybrid"),
                )
                run_info = annotate_video(
                    loaded,
                    test_e.video_path,
                    tmp_path / f"out_{mode}",
                    config=cfg,
                    gt_annotations_path=test_e.annotations_path,
                )
                self.assertGreater(run_info["syn2pre_ticks_run"], 0)
                self.assertTrue(Path(run_info["annotations_path"]).is_file())
                if mode == "hybrid":
                    self.assertIsNotNone(run_info["annotated_video_path"])
                    self.assertTrue(Path(run_info["annotated_video_path"]).is_file())
                ev = evaluate_files(
                    test_e.annotations_path,
                    run_info["annotations_path"],
                    iou_thresh=0.25,
                    frame_range=tuple(run_info["frame_range"]),
                )
                evals[mode] = ev

            # Motion detects moving objects well; hybrid detects BOTH moving AND stationary objects
            self.assertGreater(evals["motion"]["moving"]["recall"], 0.40)
            self.assertGreater(evals["hybrid"]["moving"]["recall"], 0.40)
            self.assertGreater(evals["hybrid"]["stationary"]["recall"], evals["motion"]["stationary"]["recall"])

            # 3) Verify Core 3 LF3 residual-gated plasticity kernel also works end-to-end
            model_lf3, summary_lf3 = educate_from_sdd(
                train_e,
                kernel_mode="lf3",
                frames_per_video=8,
                max_visual_witnesses=80,
                max_kinematic_witnesses=120,
                seed=11,
            )
            self.assertTrue(model_lf3.os.instructions[Syn2PreSDDModel.VISUAL_INSTR_NAME].dyad_state is not None)
            lf3_run = annotate_video(
                model_lf3,
                test_e.video_path,
                tmp_path / "out_lf3",
                config=AnnotationConfig(mode="motion", frame_stride=4, max_frames=8, render_video=False),
            )
            self.assertGreater(lf3_run["syn2pre_ticks_run"], 0)
            self.assertEqual(verify_no_neural_libraries(), [])

    def test_05_abruptness_alpha_filter(self) -> None:
        rows: list[AnnotationRow] = []
        # Track 0: smooth linear pedestrian (constant velocity 2 px/frame)
        for f in range(0, 50, 5):
            cx, cy = 100 + 2 * f, 200 + f
            rows.append(AnnotationRow(0, cx - 15, cy - 15, cx + 15, cy + 15, f, 0, 0, 0, "Pedestrian"))
        # Track 1: fast smooth car (constant velocity 8 px/frame -> fast, NOT abrupt!)
        for f in range(0, 50, 5):
            cx, cy = 50 + 8 * f, 320
            rows.append(AnnotationRow(1, cx - 40, cy - 22, cx + 40, cy + 22, f, 0, 0, 0, "Car"))
        # Track 2: stationary parked car
        for f in range(0, 50, 5):
            rows.append(AnnotationRow(2, 400, 400, 470, 440, f, 0, 0, 0, "Car"))
        # Track 3: erratic jerky noise track (teleports, 180-deg reversals, wild box scale jumps)
        jerky_pts = [
            (200, 100, 20, 20), (265, 115, 45, 30), (210, 95, 18, 22), (280, 140, 52, 26),
            (215, 105, 22, 18), (275, 90, 48, 38), (220, 130, 19, 20), (290, 100, 55, 32),
            (205, 110, 24, 24), (270, 135, 50, 28),
        ]
        for idx, (cx, cy, bw, bh) in enumerate(jerky_pts):
            f = idx * 5
            rows.append(AnnotationRow(3, cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2, f, 0, 0, 0, "Pedestrian"))

        stats = compute_abruptness_scores(rows)
        self.assertLess(stats[0].abruptness, 0.15)
        self.assertLess(stats[1].abruptness, 0.15)
        self.assertLess(stats[2].abruptness, 0.05)
        self.assertGreater(stats[3].abruptness, 0.70)

        # alpha=0.0 keeps everything; alpha=0.45 filters out ONLY the jerky track!
        kept0, rem0 = filter_annotations_by_alpha(rows, stats, 0.0, mode="track")
        self.assertEqual(len(rem0), 0)
        self.assertEqual(len(kept0), len(rows))

        kept45, rem45 = filter_annotations_by_alpha(rows, stats, 0.45, mode="track")
        kept_ids = {r.track_id for r in kept45}
        rem_ids = {r.track_id for r in rem45}
        self.assertEqual(kept_ids, {0, 1, 2})
        self.assertEqual(rem_ids, {3})

        # Local window mode also separates jerky segments from smooth tracks
        kept_loc, rem_loc = filter_annotations_by_alpha(rows, stats, 0.45, mode="local")
        self.assertIn(3, {r.track_id for r in rem_loc})
        self.assertTrue({0, 1, 2}.issubset({r.track_id for r in kept_loc}))

    def test_06_sharp_diff_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdd_dir = generate_synthetic_sdd_dataset(
                tmp_path / "synth_sdd",
                width=480,
                height=340,
                n_frames=45,
                fps=15.0,
                camera_jitter_px=1.5,
                seed=23,
            )
            entries = discover_sdd_videos(sdd_dir)
            train_e = [e for e in entries if e.scene == "synth_train"]
            test_e = next(e for e in entries if e.scene == "synth_test")

            model, summary = educate_from_sdd(
                train_e,
                kernel_mode="compat",
                input_domain="sharp_diff",
                frames_per_video=12,
                max_visual_witnesses=260,
                max_kinematic_witnesses=260,
                seed=23,
            )
            self.assertEqual(model.input_domain, "sharp_diff")
            self.assertEqual(summary["forbidden_neural_modules"], [])
            ckpt = model.save(tmp_path / "ckpt_sharp.json")
            loaded = Syn2PreSDDModel.load(ckpt)
            self.assertEqual(loaded.input_domain, "sharp_diff")

            run_info = annotate_video(
                loaded,
                test_e.video_path,
                tmp_path / "out_sharp",
                config=AnnotationConfig(
                    mode="sharp_diff",
                    frame_stride=2,
                    max_frames=18,
                    abruptness_alpha=0.25,
                    render_video=False,
                ),
            )
            self.assertGreater(run_info["syn2pre_ticks_run"], 0)
            self.assertEqual(run_info["input_domain"], "sharp_diff")
            ev = evaluate_files(
                test_e.annotations_path,
                run_info["annotations_path"],
                iou_thresh=0.25,
                frame_range=tuple(run_info["frame_range"]),
            )
            # Even WITH +-1.5px drone camera jitter, sharp_diff cleanly tracks moving objects!
            self.assertGreater(ev["moving"]["recall"], 0.45)
            self.assertGreater(ev["moving"]["precision"], 0.50)
            self.assertEqual(verify_no_neural_libraries(), [])

    def test_07_strict_preset_binary_gate_and_shadow_dedup(self) -> None:
        from src.tracker import Detection, Syn2PreTracker

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdd_dir = generate_synthetic_sdd_dataset(
                tmp_path / "synth_sdd",
                width=480,
                height=340,
                n_frames=45,
                fps=15.0,
                camera_jitter_px=1.2,
                seed=31,
            )
            entries = discover_sdd_videos(sdd_dir)
            train_e = [e for e in entries if e.scene == "synth_train"]
            test_e = next(e for e in entries if e.scene == "synth_test")

            model, summary = educate_from_sdd(
                train_e,
                kernel_mode="compat",
                input_domain="sharp_diff",
                frames_per_video=12,
                max_visual_witnesses=220,
                max_kinematic_witnesses=220,
                seed=31,
            )
            self.assertTrue(model.has_objectness_gate())
            self.assertIn("objectness_gate", summary)

            # Save & reload preserves binary gate + OOD positive manifold
            ckpt = model.save(tmp_path / "ckpt_strict.json")
            loaded = Syn2PreSDDModel.load(ckpt)
            self.assertTrue(loaded.has_objectness_gate())

            # Test live scoring through binary gate + OOD manifold
            raw_dim = loaded.visual_scaler.mean.shape[0]
            ticks0 = loaded.os.core.ticks
            p_real, pos_en, en_ratio = loaded.score_objectness_gate(
                np.zeros(raw_dim, dtype=np.float64),
                [0.85, 1.2, 0.30, 0.95],
            )
            self.assertGreater(loaded.os.core.ticks, ticks0)
            self.assertGreaterEqual(p_real, 0.0)
            self.assertLessEqual(p_real, 1.0)
            self.assertGreaterEqual(pos_en, 0.0)
            self.assertGreaterEqual(en_ratio, 0.0)

            # Run AnnotationConfig.strict_preset() end-to-end
            cfg = AnnotationConfig.strict_preset(
                frame_stride=2,
                max_frames=18,
                min_chroma_contrast=0.05,
                gate_thresh=0.35,
                ood_energy_mult=2.5,
                render_video=False,
            )
            run_info = annotate_video(
                loaded,
                test_e.video_path,
                tmp_path / "out_strict",
                config=cfg,
                gt_annotations_path=test_e.annotations_path,
            )
            self.assertGreater(run_info["syn2pre_ticks_run"], 0)
            self.assertEqual(verify_no_neural_libraries(), [])

            # Verify lockstep shadow-clone deduplication removes weaker parallel twin
            trk = Syn2PreTracker(
                loaded,
                img_w=480,
                img_h=340,
                fps=15.0,
                max_occlusion_steps=2,
                min_hits=4,
            )
            cls_p = np.array([0.9, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float64)
            for step in range(6):
                f = step * 2
                dx = step * 8.0
                real_det = Detection(
                    box=(100.0 + dx, 120.0, 124.0 + dx, 144.0),
                    p_object=0.92,
                    label="Pedestrian",
                    class_probs=cls_p,
                    source="sharp_diff",
                    chroma_contrast=0.45,
                )
                shadow_clone = Detection(
                    box=(134.0 + dx, 134.0, 158.0 + dx, 158.0),
                    p_object=0.70,
                    label="Pedestrian",
                    class_probs=cls_p,
                    source="sharp_diff",
                    chroma_contrast=0.08,
                )
                trk.update(f, [real_det, shadow_clone])
            rows_dedup = trk.finalize(
                interpolate_skipped_frames=False,
                strict_confirm=True,
                max_occ_frac=0.25,
                dedup_shadow_clones=True,
            )
            self.assertEqual(len({r.track_id for r in rows_dedup}), 1)
            self.assertEqual(verify_no_neural_libraries(), [])

    def test_08_directional_shadow_tail_trimming(self) -> None:
        from src.sharp_change import peel_shadow_tail_directional

        # 1) Sunlit person at bottom-left (x=0..10, y=14..26) with long NE cast shadow tail (x=10..26, y=0..14)
        H, W = 26, 26
        comp_mask = np.zeros((H, W), dtype=bool)
        shadow_px = np.zeros((H, W), dtype=bool)
        body_energy = np.full((H, W), 0.12, dtype=np.float32)
        luma_r = np.full((H, W), 0.55, dtype=np.float32)

        # Body core at bottom-left
        comp_mask[14:26, 0:10] = True
        body_energy[14:26, 0:10] = 2.4
        luma_r[14:26, 0:10] = 1.15
        # Attached cast-shadow tail stretching toward top-right (NE)
        for k in range(14):
            y0 = max(0, 14 - k)
            x0 = min(W - 4, 8 + k)
            comp_mask[y0 : min(H, y0 + 5), x0 : min(W, x0 + 5)] = True
            shadow_px[y0 : min(H, y0 + 5), x0 : min(W, x0 + 5)] = True
        shadow_px[14:26, 0:10] = False

        y1, y2, x1, x2, trimmed = peel_shadow_tail_directional(
            comp_mask, shadow_px, body_energy, luma_r, consensus_sun_dir=(0.707, -0.707)
        )
        self.assertTrue(trimmed)
        # Shadow tail on top and right peeled cleanly while bottom-left body core stays intact!
        self.assertGreaterEqual(y1, 10)
        self.assertLessEqual(x2, 14)
        self.assertEqual(x1, 0)
        self.assertEqual(y2, H)

        # 2) Safety invariant: dark-clothed pedestrian in shaded courtyard (no sunlit core) MUST NOT be trimmed
        luma_shaded = np.full((H, W), 0.72, dtype=np.float32)
        y1s, y2s, x1s, x2s, trimmed_s = peel_shadow_tail_directional(
            comp_mask, shadow_px, body_energy, luma_shaded
        )
        self.assertFalse(trimmed_s)
        self.assertEqual((y1s, y2s, x1s, x2s), (0, H, 0, W))

    def test_09_web_gui_endpoints(self) -> None:
        import io
        import json
        import threading
        import urllib.parse
        import urllib.request
        from PIL import Image
        from visualize_results import DiscoveredRun
        from web_gui import create_web_server

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdd_dir = generate_synthetic_sdd_dataset(
                tmp_path / "synth_sdd",
                width=320,
                height=240,
                n_frames=20,
                fps=15.0,
                seed=41,
            )
            test_e = next(e for e in discover_sdd_videos(sdd_dir) if e.scene == "synth_test")
            assert test_e.annotations_path is not None

            # Create a predicted annotations file combining smooth GT + one jerky noise track
            gt_rows = read_annotations(test_e.annotations_path, keep_lost=False)
            pred_rows = list(gt_rows)
            max_tid = max((r.track_id for r in pred_rows), default=0) + 1
            for f in range(0, 20, 2):
                dx = 55 if (f // 2) % 2 == 0 else -55
                pred_rows.append(
                    AnnotationRow(max_tid, 120 + dx, 90, 145 + dx, 118, f, 0, 0, 0, "Pedestrian")
                )
            pred_path = tmp_path / "pred_annotations.txt"
            write_annotations(pred_path, pred_rows)

            run = DiscoveredRun(
                key="synth_demo/strict_v2",
                experiment_name="synth_demo",
                mode="strict_v2",
                video_path=test_e.video_path,
                annotations_path=pred_path,
                gt_path=test_e.annotations_path,
                frame_range=(0, 19),
                summary={},
            )

            server, state = create_web_server([run], host="127.0.0.1", port=0, initial_alpha=0.25)
            port = server.server_address[1]
            base = f"http://127.0.0.1:{port}"
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                # 1. GET /
                with urllib.request.urlopen(f"{base}/") as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                    self.assertIn("alphaSlider", html)
                    self.assertIn("videoCanvas", html)
                    self.assertIn("histCanvas", html)

                # 2. GET /api/runs
                with urllib.request.urlopen(f"{base}/api/runs") as resp:
                    runs_j = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(runs_j["initial_run_key"], "synth_demo/strict_v2")
                    self.assertAlmostEqual(runs_j["initial_alpha"], 0.25, places=2)

                key_q = urllib.parse.quote("synth_demo/strict_v2", safe="")

                # 3. GET /api/run_data
                with urllib.request.urlopen(f"{base}/api/run_data?key={key_q}") as resp:
                    rd = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(rd["width"], 320)
                    self.assertEqual(rd["height"], 240)
                    self.assertTrue(rd["has_gt"])
                    self.assertIn("0", rd["by_frame"])

                # 4. GET /api/raw_frame.jpg
                with urllib.request.urlopen(f"{base}/api/raw_frame.jpg?key={key_q}&frame=0") as resp:
                    self.assertEqual(resp.headers.get_content_type(), "image/jpeg")
                    im = Image.open(io.BytesIO(resp.read()))
                    self.assertEqual(im.size, (320, 240))

                # 5. GET /api/metrics at alpha=0.0 vs alpha=0.50 (jerky track removed -> fewer rows!)
                with urllib.request.urlopen(f"{base}/api/metrics?key={key_q}&alpha=0.00&scope=track") as resp:
                    m0 = json.loads(resp.read().decode("utf-8"))
                with urllib.request.urlopen(f"{base}/api/metrics?key={key_q}&alpha=0.50&scope=track") as resp:
                    m50 = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(m0["has_gt"] and m0["gt"] is not None)
                self.assertLess(m50["kept_rows"], m0["kept_rows"])
                self.assertGreater(m50["removed_rows"], 0)

                # 6. GET /api/export_annotations
                with urllib.request.urlopen(f"{base}/api/export_annotations?key={key_q}&alpha=0.50&scope=track") as resp:
                    txt = resp.read().decode("utf-8").strip().splitlines()
                    self.assertEqual(len(txt), m50["kept_rows"])
                    self.assertEqual(len(txt[0].split()), 10)

                # 7. GET /api/export_png
                with urllib.request.urlopen(f"{base}/api/export_png?key={key_q}&frame=0&alpha=0.50&ghost=1&gt=1") as resp:
                    self.assertEqual(resp.headers.get_content_type(), "image/png")
                    png_im = Image.open(io.BytesIO(resp.read()))
                    self.assertEqual(png_im.size, (320, 240))

                # 8. POST /api/load_custom
                req = urllib.request.Request(
                    f"{base}/api/load_custom",
                    data=json.dumps({
                        "video": str(test_e.video_path),
                        "annotations": str(pred_path),
                        "gt": str(test_e.annotations_path),
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    cj = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(cj["key"].startswith("custom/"))
            finally:
                server.shutdown()
                server.server_close()
                state.close()

            self.assertEqual(verify_no_neural_libraries(), [])


if __name__ == "__main__":
    unittest.main()
