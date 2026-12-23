"""Unit tests for Spectral & Harmonic Space Pure-Syn²Pre SDD Annotator."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJ_DIR = Path(__file__).resolve().parents[1]
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.color_preprocess import apply_color_perturbation, preprocess_frame
from src.sdd_format import discover_sdd_videos, read_annotations
from src.spectral_syn2pre import (
    SPECTRAL_MODES,
    SpectralAnnotateConfig,
    SpectralSyn2PreModel,
    annotate_video_spectral,
    compute_fourier_mellin_descriptor,
    compute_object_spectrum_preview,
    compute_wavelet_scattering_descriptor,
    educate_spectral_suite_parallel,
)
from src.syn2pre_bridge import verify_no_neural_libraries
from src.synthetic_sdd import generate_synthetic_sdd_dataset


class TestSpectralSyn2Pre(unittest.TestCase):
    def test_descriptors_and_spectrum_preview(self) -> None:
        rng = np.random.default_rng(7)
        img = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)
        img[44:84, 50:78] = (235, 60, 45)
        can = preprocess_frame(img, method="canonical_struct")
        patch = can[48:80, 48:80].astype(np.float64) / 255.0

        fm = compute_fourier_mellin_descriptor(patch)
        ws = compute_wavelet_scattering_descriptor(patch)
        self.assertEqual(fm.shape, (93,))
        self.assertEqual(ws.shape, (81,))
        self.assertTrue(np.all(np.isfinite(fm)))
        self.assertTrue(np.all(np.isfinite(ws)))

        # Color swap invariance under canonical_struct + Fourier-Mellin
        swapped = apply_color_perturbation(img, "channel_swap_gbr")
        can_sw = preprocess_frame(swapped, method="canonical_struct")
        fm_sw = compute_fourier_mellin_descriptor(can_sw[48:80, 48:80].astype(np.float64) / 255.0)
        cos_sim = float(np.dot(fm, fm_sw) / (np.linalg.norm(fm) * np.linalg.norm(fm_sw)))
        self.assertGreater(cos_sim, 0.995)

        prev = compute_object_spectrum_preview(img, (48, 42, 80, 86))
        self.assertEqual(len(prev["fft2_grid_32"]), 32)
        self.assertEqual(len(prev["fft2_grid_32"][0]), 32)
        self.assertEqual(len(prev["radial_bands"]), 6)
        self.assertEqual(len(prev["orientation_energy_deg"]), 6)

    def test_educate_save_load_and_annotate_both_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdd_dir = generate_synthetic_sdd_dataset(root / "syn_sdd", n_frames=36, seed=19)
            entries = discover_sdd_videos(sdd_dir)
            self.assertGreaterEqual(len(entries), 2)

            models, summary = educate_spectral_suite_parallel(
                entries[:2],
                frames_per_video=8,
                n_workers=1,
                max_witnesses=240,
                seed=19,
            )
            self.assertEqual(set(models.keys()), set(SPECTRAL_MODES))
            self.assertGreater(summary["n_samples"], 20)

            best = models["harmonic_fisher"]
            ckpt = best.save(root / "harmonic_fisher.json")
            reloaded = SpectralSyn2PreModel.load(ckpt)

            # Bit-exact score equivalence after reload
            test_img = np.full((200, 200, 3), 128, dtype=np.uint8)
            test_img[70:115, 80:112] = (40, 200, 90)
            can = preprocess_frame(test_img, method="canonical_struct")
            s1 = best.score_box(can, (78, 68, 114, 117))
            s2 = reloaded.score_box(can, (78, 68, 114, 117))
            self.assertAlmostEqual(s1["p_object"], s2["p_object"], places=9)
            self.assertAlmostEqual(s1["energy"], s2["energy"], places=9)
            self.assertEqual(s1["label"], s2["label"])

            # Also verify bit-exact save/load & annotation for new `quad_sphere_shadow`
            qs = models["quad_sphere_shadow"]
            qs_ckpt = qs.save(root / "quad_sphere_shadow.json")
            qs_reloaded = SpectralSyn2PreModel.load(qs_ckpt)
            qs1 = qs.score_box(can, (78, 68, 114, 117))
            qs2 = qs_reloaded.score_box(can, (78, 68, 114, 117))
            self.assertAlmostEqual(qs1["p_object"], qs2["p_object"], places=9)
            self.assertAlmostEqual(qs1["energy"], qs2["energy"], places=9)
            self.assertEqual(qs1["label"], qs2["label"])
            self.assertEqual(qs1["refined_box"], qs2["refined_box"])

            # End-to-end annotation in sharp_whole and chunk_sharp modes
            for pmode in ("sharp_whole", "chunk_sharp"):
                cfg = SpectralAnnotateConfig(
                    proposal_mode=pmode,
                    chunk_size=96,
                    frame_stride=3,
                    start_frame=0,
                    max_frames=10,
                    obj_thresh=0.35,
                    min_hits=2,
                    strict_confirm=False,
                    abruptness_alpha=0.0,
                    render_video=False,
                )
                out_d = root / f"out_{pmode}"
                info = annotate_video_spectral(
                    reloaded,
                    entries[0].video_path,
                    out_d,
                    config=cfg,
                    gt_annotations_path=entries[0].annotations_path,
                )
                self.assertEqual(info["forbidden_neural_modules"], [])
                self.assertGreater(info["syn2pre_ticks_run"], 0)
                ann_p = Path(info["annotations_path"])
                self.assertTrue(ann_p.is_file())
                unc_p = out_d / "uncertainty_syn2pre.json"
                self.assertTrue(unc_p.is_file())
                unc_d = json.loads(unc_p.read_text(encoding="utf-8"))
                self.assertTrue(unc_d["has_syn2pre"])
                rows = read_annotations(ann_p)
                self.assertGreaterEqual(len(rows), 1)

        self.assertEqual(verify_no_neural_libraries(), [])

    def test_web_viewer_spectral_discovery_and_spectrum_endpoint(self) -> None:
        import threading
        import urllib.parse
        import urllib.request

        from chunk_web_viewer import create_server

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdd_dir = generate_synthetic_sdd_dataset(root / "syn_sdd", n_frames=30, seed=23)
            entries = discover_sdd_videos(sdd_dir)
            models, _ = educate_spectral_suite_parallel(
                entries[:1], frames_per_video=6, n_workers=1, max_witnesses=160, seed=23
            )
            best = models["harmonic_fisher"]
            res_dir = root / "results"
            bench_dir = res_dir / "spectral_benchmark_syn"
            info = annotate_video_spectral(
                best,
                entries[0].video_path,
                bench_dir / "mode_spectral_harmonic_fisher",
                config=SpectralAnnotateConfig(
                    proposal_mode="sharp_whole",
                    frame_stride=3,
                    start_frame=0,
                    max_frames=8,
                    obj_thresh=0.35,
                    min_hits=2,
                    strict_confirm=False,
                    abruptness_alpha=0.0,
                ),
                gt_annotations_path=entries[0].annotations_path,
            )
            (bench_dir / "experiment_results.json").write_text(
                json.dumps(
                    {
                        "test_video": entries[0].key,
                        "modes": {
                            "spectral_harmonic_fisher": {
                                "run": info,
                                "evaluation": {"overall": {"f1": 0.65, "precision": 0.80, "recall": 0.55}},
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            srv, vstate = create_server("127.0.0.1", 0, results_dir=res_dir, sdd_root=sdd_dir)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base = f"http://127.0.0.1:{port}"
                html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("Impronta Spettrale 2D Live", html)

                runs = json.loads(urllib.request.urlopen(f"{base}/api/runs").read().decode("utf-8"))["runs"]
                self.assertEqual(len(runs), 1)
                rkey = runs[0]["key"]
                self.assertIn("spectral_benchmark_syn", rkey)

                qk = urllib.parse.quote(rkey)
                sp = json.loads(
                    urllib.request.urlopen(
                        f"{base}/api/spectrum?key={qk}&frame=3&x1=30&y1=30&x2=90&y2=90&perturb=channel_swap_gbr"
                    ).read().decode("utf-8")
                )
                self.assertEqual(len(sp["fft2_grid_32"]), 32)
                self.assertEqual(len(sp["radial_bands"]), 6)
                self.assertIn("90", sp["orientation_energy_deg"])
            finally:
                srv.shutdown()
                srv.server_close()
                vstate.close_all()


if __name__ == "__main__":
    unittest.main()
