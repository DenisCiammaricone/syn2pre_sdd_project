"""Unit tests for Parallel 1-FPS Syn²Pre Feature Extraction & Scaling Education."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parents[1]
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.parallel_educate import (  # noqa: E402
    ParallelEducateConfig,
    educate_model_from_extracted,
    extract_features_parallel_1fps,
    load_extracted_1fps_cache,
)
from src.sdd_format import discover_sdd_videos  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402
from src.synthetic_sdd import generate_synthetic_sdd_dataset  # noqa: E402


class TestParallelEducate1FPS(unittest.TestCase):
    def test_parallel_1fps_extract_cache_and_educate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_root = generate_synthetic_sdd_dataset(tmp_path / "synth_sdd", n_frames=36, width=320, height=240)
            entries = discover_sdd_videos(ds_root)
            self.assertGreaterEqual(len(entries), 2)

            cache_p = tmp_path / "cache_1fps.npz"
            cfg = ParallelEducateConfig(
                input_domain="sharp_diff",
                sample_fps=3.0,
                work_max_dim=320,
                negatives_per_frame=4,
                n_workers=2,
                seed=7,
            )
            bundle = extract_features_parallel_1fps(entries, cfg=cfg, cache_npz_path=cache_p)
            self.assertGreater(len(bundle["y_cls"]), 0)
            self.assertGreater(bundle["extraction_ticks"], 0)
            self.assertTrue(cache_p.is_file())
            self.assertTrue(cache_p.with_suffix(".meta.json").is_file())

            # Reload cache and educate two different witness capacities
            reloaded = load_extracted_1fps_cache(cache_p)
            self.assertEqual(len(reloaded["y_cls"]), len(bundle["y_cls"]))

            m_small, s_small = educate_model_from_extracted(
                reloaded, video_indices=[0], max_visual_witnesses=40, max_gate_witnesses=40, seed=7
            )
            m_full, s_full = educate_model_from_extracted(
                reloaded, video_indices=None, max_visual_witnesses=80, max_gate_witnesses=60, seed=7
            )
            self.assertTrue(m_small.has_objectness_gate())
            self.assertTrue(m_full.has_objectness_gate())
            self.assertEqual(s_small["n_videos"], 1)
            self.assertEqual(s_full["n_videos"], len(entries))
            self.assertEqual(verify_no_neural_libraries(), [])


if __name__ == "__main__":
    unittest.main()
