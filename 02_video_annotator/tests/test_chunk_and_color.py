"""Unit & Integration Tests for Parallel Chunk Scanning & Color-Invariant Preprocessing."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJ_DIR = Path(__file__).resolve().parents[1]
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.chunk_scanner import (  # noqa: E402
    ChunkDetection,
    ChunkScanConfig,
    annotate_video_chunked,
    build_chunk_grid,
    educate_preprocessed_sdd,
    reconstruct_frame_detections,
)
from src.color_preprocess import (  # noqa: E402
    PREPROCESS_METHODS,
    apply_color_perturbation,
    measure_invariance_drift,
    preprocess_frame,
)
from src.sdd_format import CLASS_NAMES, discover_sdd_videos, read_annotations  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.synthetic_sdd import generate_synthetic_sdd_dataset  # noqa: E402


class TestChunkAndColorInvariance(unittest.TestCase):
    def test_01_exact_channel_permutation_and_hue_invariance(self) -> None:
        rng = np.random.default_rng(7)
        # Smooth colorful synthetic aerial patch (stays strictly inside [30, 225] to avoid gamut clip)
        H, W = 128, 160
        yy, xx = np.indices((H, W), dtype=np.float32)
        r = 120.0 + 45.0 * np.sin(xx / 18.0) + rng.normal(0, 3, (H, W))
        g = 125.0 + 40.0 * np.cos(yy / 15.0) + rng.normal(0, 3, (H, W))
        b = 118.0 + 35.0 * np.sin((xx + yy) / 22.0) + rng.normal(0, 3, (H, W))
        img = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)

        # Exact permutation invariance for orthonormal opponent methods!
        for method in ("luma_clahe", "opponent_invariant", "canonical_struct"):
            drift_gbr = measure_invariance_drift(img, method, "channel_swap_gbr")
            drift_brg = measure_invariance_drift(img, method, "channel_swap_brg")
            self.assertAlmostEqual(drift_gbr["mae"], 0.0, places=5, msg=f"{method} GBR swap drift")
            self.assertAlmostEqual(drift_brg["mae"], 0.0, places=5, msg=f"{method} BRG swap drift")

        # Strong hue-rotation invariance compared to raw_rgb
        d_raw = measure_invariance_drift(img, "raw_rgb", "hue_shift_120")
        d_can = measure_invariance_drift(img, "canonical_struct", "hue_shift_120")
        d_opp = measure_invariance_drift(img, "opponent_invariant", "hue_shift_120")
        self.assertGreater(d_can["corr"], 0.99)
        self.assertGreater(d_opp["corr"], 0.99)
        self.assertGreater(d_can["corr"], d_raw["corr"] + 0.30)

        # Verify all preprocessors output exact (H, W, 3) uint8
        for m in PREPROCESS_METHODS:
            out = preprocess_frame(img, method=m)
            self.assertEqual(out.shape, img.shape)
            self.assertEqual(out.dtype, np.uint8)

    def test_02_isoluminant_object_preserved_over_grayscale(self) -> None:
        # Green-teal background (mean = 128) with red square (mean = 128!) -> zero grayscale contrast!
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        img[:, :] = (86, 170, 128)  # mean = 128.0
        img[44:84, 44:84] = (210, 84, 90)  # mean = 128.0!

        gray_out = preprocess_frame(img, method="luma_clahe")
        opp_out = preprocess_frame(img, method="opponent_invariant")
        can_out = preprocess_frame(img, method="canonical_struct")

        # Grayscale cannot see the isoluminant square at all
        gray_contrast = abs(float(gray_out[50:78, 50:78, 0].mean()) - float(gray_out[4:30, 4:30, 0].mean()))
        self.assertLess(gray_contrast, 2.0)

        # Opponent & canonical_struct strongly light up Channel 2 (local chromatic surprise) and Channel 1 (edges)!
        opp_c2_contrast = float(opp_out[50:78, 50:78, 2].mean()) - float(opp_out[4:30, 4:30, 2].mean())
        can_c2_contrast = float(can_out[50:78, 50:78, 2].mean()) - float(can_out[4:30, 4:30, 2].mean())
        self.assertGreater(opp_c2_contrast, 40.0)
        self.assertGreater(can_c2_contrast, 35.0)

    def test_03_chunk_grid_full_coverage(self) -> None:
        H, W = 2019, 1417
        for cs in (32, 64, 96, 128, 256):
            chunks = build_chunk_grid(H, W, cs, overlap_frac=0.25)
            self.assertGreater(len(chunks), 0)
            cov = np.zeros((H, W), dtype=np.uint8)
            for ch in chunks:
                self.assertGreaterEqual(ch.x0, 0)
                self.assertGreaterEqual(ch.y0, 0)
                self.assertLessEqual(ch.x1, W)
                self.assertLessEqual(ch.y1, H)
                self.assertGreaterEqual(ch.hx0, 0)
                self.assertGreaterEqual(ch.hy0, 0)
                self.assertLessEqual(ch.hx1, W)
                self.assertLessEqual(ch.hy1, H)
                cov[ch.y0 : ch.y1, ch.x0 : ch.x1] = 1
            # 100% pixel coverage, zero missed edge strips
            self.assertTrue(bool(cov.all()), f"Uncovered pixels for chunk_size={cs}")

    def test_04_border_stitching_and_parallel_vs_sequential_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_root = generate_synthetic_sdd_dataset(tmp_path / "synth_sdd", n_frames=18, width=320, height=240)
            entries = {e.key: e for e in discover_sdd_videos(ds_root)}
            train_e = entries["synth_train/video0"]
            test_e = entries["synth_test/video0"]

            model, edu = educate_preprocessed_sdd(
                [train_e],
                preprocess_method="canonical_struct",
                frames_per_video=8,
                max_visual_witnesses=220,
                max_kinematic_witnesses=180,
                seed=7,
            )
            self.assertEqual(edu["preprocess_method"], "canonical_struct")
            self.assertEqual(edu["forbidden_neural_modules"], [])

            # Test direct border-fragment stitching on a split car across two 32x32 chunks
            dummy_frame = np.full((240, 320, 3), 128, dtype=np.uint8)
            dummy_frame[80:115, 70:130] = (200, 180, 160)
            probs = np.array([0.05, 0.05, 0.05, 0.15, 0.65, 0.05], dtype=np.float64)
            f1 = ChunkDetection(
                box=(70.0, 80.0, 96.0, 112.0),
                p_object=0.82,
                class_probs=probs,
                label="Car",
                energy=1.0,
                source="chunk_sharp",
                chunk_id=1,
                chunk_size=32,
                chunk_box=(64, 80, 96, 112),
                touches_left=False,
                touches_top=True,
                touches_right=True,
                touches_bottom=True,
            )
            f2 = ChunkDetection(
                box=(96.0, 82.0, 128.0, 114.0),
                p_object=0.80,
                class_probs=probs,
                label="Car",
                energy=1.1,
                source="chunk_sharp",
                chunk_id=2,
                chunk_size=32,
                chunk_box=(96, 80, 128, 112),
                touches_left=True,
                touches_top=True,
                touches_right=False,
                touches_bottom=True,
            )
            stitched, sinfo = reconstruct_frame_detections(
                model,
                [f1, f2],
                global_img_rgb=preprocess_frame(dummy_frame, "canonical_struct"),
                enable_stitching=True,
                stitched_obj_thresh=0.0,
                obj_thresh=0.0,
            )
            self.assertEqual(sinfo["stitched_groups"], 1)
            self.assertEqual(len(stitched), 1)
            self.assertGreater(stitched[0].box[2] - stitched[0].box[0], 40.0)

            # End-to-end Sequential vs Parallel (process x2 & thread x2) with unseen hue shift!
            common = dict(
                chunk_sizes=(64,),
                overlap_frac=0.25,
                scan_mode="chunk_sharp",
                preprocess_method="canonical_struct",
                test_color_perturbation="hue_shift_120",
                frame_stride=2,
                max_frames=6,
                sharp_lag=2,
                min_sharp_thresh=10.0,
                obj_thresh=0.40,
                min_hits=1,
                render_video=False,
            )
            res_seq = annotate_video_chunked(
                model,
                test_e.video_path,
                tmp_path / "out_seq",
                config=ChunkScanConfig(n_workers=1, parallel_backend="sequential", **common),
            )
            res_proc = annotate_video_chunked(
                model,
                test_e.video_path,
                tmp_path / "out_proc",
                config=ChunkScanConfig(n_workers=2, parallel_backend="process", **common),
            )
            res_thr = annotate_video_chunked(
                model,
                test_e.video_path,
                tmp_path / "out_thr",
                config=ChunkScanConfig(n_workers=2, parallel_backend="thread", **common),
            )

            # Exact SDD format check & coordinate bounds check
            rows_seq = read_annotations(res_seq["annotations_path"])
            rows_proc = read_annotations(res_proc["annotations_path"])
            rows_thr = read_annotations(res_thr["annotations_path"])
            self.assertEqual(len(rows_seq), len(rows_proc))
            self.assertEqual(len(rows_seq), len(rows_thr))
            self.assertGreater(res_proc["syn2pre_ticks_run"], 0)
            self.assertEqual(res_proc["syn2pre_ticks_run"], res_seq["syn2pre_ticks_run"])
            for r in rows_proc:
                self.assertGreaterEqual(r.xmin, 0)
                self.assertGreaterEqual(r.ymin, 0)
                self.assertLessEqual(r.xmax, 320)
                self.assertLessEqual(r.ymax, 240)
                self.assertIn(r.label, CLASS_NAMES)

            self.assertEqual(verify_no_neural_libraries(), [])

    def test_05_chunk_web_viewer_endpoints(self) -> None:
        import json
        import threading
        import urllib.parse
        import urllib.request
        from chunk_web_viewer import create_server

        server, vstate = create_server("127.0.0.1", 0)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/") as r:
                self.assertEqual(r.status, 200)
                html = r.read().decode("utf-8")
                self.assertIn("Syn²Pre", html)
                self.assertIn("videoCanvas", html)

            with urllib.request.urlopen(f"{base}/api/runs") as r:
                self.assertEqual(r.status, 200)
                runs = json.loads(r.read().decode("utf-8"))["runs"]

            if runs:
                key_q = urllib.parse.quote(runs[0]["key"], safe="")
                with urllib.request.urlopen(f"{base}/api/run_data?key={key_q}") as r:
                    self.assertEqual(r.status, 200)
                    rd = json.loads(r.read().decode("utf-8"))
                    self.assertGreater(rd["width"], 0)
                    self.assertIn("track_uncertainty", rd)
                    self.assertGreater(len(rd["track_uncertainty"]), 0)
                    sf = rd["start_frame"]

                # Test uncertainty slider live metrics & filtered annotations export
                with urllib.request.urlopen(f"{base}/api/metrics?key={key_q}&u_max=1.0&u_mode=combined") as r:
                    self.assertEqual(r.status, 200)
                    m_all = json.loads(r.read().decode("utf-8"))
                with urllib.request.urlopen(f"{base}/api/metrics?key={key_q}&u_max=0.45&u_mode=combined") as r:
                    self.assertEqual(r.status, 200)
                    m_filt = json.loads(r.read().decode("utf-8"))
                self.assertLessEqual(m_filt["kept_rows"], m_all["kept_rows"])
                self.assertEqual(m_filt["kept_rows"] + m_filt["removed_rows"], m_all["kept_rows"])

                # Test raw RGB + live preprocessed canonical_struct + hue perturbation frame endpoints
                for view, pert in [("raw_rgb", "none"), ("canonical_struct", "hue_shift_120")]:
                    with urllib.request.urlopen(
                        f"{base}/api/frame?key={key_q}&frame={sf}&view={view}&perturb={pert}&max_w=640"
                    ) as r:
                        self.assertEqual(r.status, 200)
                        jpg = r.read()
                        self.assertTrue(jpg.startswith(b"\xff\xd8"))

                with urllib.request.urlopen(f"{base}/api/annotations_text?key={key_q}&u_max=1.0") as r:
                    self.assertEqual(r.status, 200)
                    txt_all = r.read().decode("utf-8")
                with urllib.request.urlopen(f"{base}/api/annotations_text?key={key_q}&u_max=0.45&u_mode=epistemic") as r:
                    self.assertEqual(r.status, 200)
                    txt_filt = r.read().decode("utf-8")
                self.assertLessEqual(len(txt_filt), len(txt_all))

            with urllib.request.urlopen(f"{base}/api/charts") as r:
                self.assertEqual(r.status, 200)
                charts = json.loads(r.read().decode("utf-8"))["charts"]
                for ch in charts:
                    with urllib.request.urlopen(f"{base}/api/chart?name={ch}") as rc:
                        self.assertEqual(rc.status, 200)
                        self.assertTrue(rc.read().startswith(b"\x89PNG"))
        finally:
            server.shutdown()
            server.server_close()
            vstate.close_all()


if __name__ == "__main__":
    unittest.main()
