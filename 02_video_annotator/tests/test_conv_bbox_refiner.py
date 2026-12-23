"""Unit & integration tests for ConvBBoxRefiner integrated into 02_video_annotator."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJ_DIR = Path(__file__).resolve().parents[1]
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.conv_bbox_refiner import VALID_REFINE_MODES, ConvBBoxRefiner  # noqa: E402
from src.pipeline import AnnotationConfig  # noqa: E402
from src.syn2pre_bridge import verify_no_neural_libraries  # noqa: E402


def _make_synthetic_records(n: int = 12, seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    recs = []
    for _ in range(n):
        frame = np.full((120, 160, 3), 180, dtype=np.uint8)
        x1 = int(rng.integers(25, 85))
        y1 = int(rng.integers(25, 65))
        w = int(rng.integers(24, 40))
        h = int(rng.integers(24, 40))
        x2, y2 = x1 + w, y1 + h
        frame[y1:y2, x1:x2] = (40, 120, 220)
        # Shadow tail to lower right on half of the examples
        is_shadow = bool(rng.random() < 0.5)
        if is_shadow:
            sx2, sy2 = min(158, x2 + 10), min(118, y2 + 10)
            frame[y2:sy2, x2:sx2] = (120, 120, 120)
            prop = (float(x1), float(y1), float(sx2), float(sy2))
        else:
            prop = (float(x1 - 4), float(y1 - 3), float(x2 + 5), float(y2 + 4))
        recs.append({
            "frame": frame,
            "W": 160,
            "H": 120,
            "gt_box": (float(x1), float(y1), float(x2), float(y2)),
            "prop_box": prop,
            "is_shadow": is_shadow,
        })
    return recs


class TestConvBBoxRefiner(unittest.TestCase):
    def test_01_no_neural_libraries(self) -> None:
        self.assertEqual(verify_no_neural_libraries(), [])

    def test_02_fit_save_load_roundtrip_all_modes(self) -> None:
        recs = _make_synthetic_records(n=12, seed=42)
        ref = ConvBBoxRefiner()
        info = ref.fit_from_records(recs, seed=42)
        self.assertEqual(info["n_train_boxes"], 12)
        self.assertEqual(info["n_side_witnesses"], 48)
        self.assertTrue(ref.is_fitted)

        sample_fr = recs[0]["frame"]
        sample_box = recs[0]["prop_box"]
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "conv_refiner.json"
            ref.save(ckpt)
            self.assertTrue(ckpt.is_file())
            loaded = ConvBBoxRefiner.load(ckpt)
            self.assertTrue(loaded.is_fitted)

            for mode in VALID_REFINE_MODES:
                t0 = loaded.os.core.ticks
                b_orig = ref.refine_box(sample_fr, sample_box, mode=mode)
                b_load = loaded.refine_box(sample_fr, sample_box, mode=mode)
                self.assertGreater(loaded.os.core.ticks, t0)
                self.assertEqual(len(b_load), 4)
                self.assertLess(b_load[0], b_load[2])
                self.assertLess(b_load[1], b_load[3])
                for a, b in zip(b_orig, b_load):
                    self.assertAlmostEqual(a, b, places=6)

    def test_03_annotation_config_defaults_backward_compatible(self) -> None:
        cfg = AnnotationConfig()
        self.assertIsNone(cfg.conv_bbox_refiner_path)
        self.assertEqual(cfg.conv_refine_mode, "shadow_gated_consensus")
        strict_cfg = AnnotationConfig.strict_preset(conv_bbox_refiner_path="dummy.json")
        self.assertEqual(strict_cfg.conv_bbox_refiner_path, "dummy.json")


if __name__ == "__main__":
    unittest.main()
