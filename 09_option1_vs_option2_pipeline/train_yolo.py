"""Fine-tune pretrained ``yolo11n.pt`` strictly on the 4 SDD training videos
(ZERO test-scene leakage) using RTX 2060 GPU."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from ultralytics import YOLO

from common import EXP_DIR

DATASET_YAML = EXP_DIR / "yolo_sdd_dataset" / "sdd4.yaml"
WEIGHTS_DIR = EXP_DIR / "weights"


def main(epochs: int = 40, imgsz: int = 960, batch: int = 8) -> Path:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    assert DATASET_YAML.is_file(), f"Run prepare_yolo_dataset.py first! Missing {DATASET_YAML}"

    # Download/cache base pretrained weights inside WEIGHTS_DIR (also reused for zero-shot eval!)
    base_pt = WEIGHTS_DIR / "yolo11n.pt"
    model = YOLO(str(base_pt))

    results = model.train(
        data=str(DATASET_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=2,
        project=str(EXP_DIR / "yolo_runs"),
        name="sdd4_yolo11n",
        exist_ok=True,
        patience=15,
        verbose=False,
        plots=False,
        seed=42,
        mosaic=0.8,
        degrees=15.0,  # mild top-down drone rotation invariance
        flipud=0.5,    # vertical flip is physically valid in top-down drone view!
        fliplr=0.5,
        scale=0.35,
    )
    best_src = Path(results.save_dir) / "weights" / "best.pt"
    best_dst = WEIGHTS_DIR / "yolo11n_sdd4_best.pt"
    shutil.copy2(best_src, best_dst)
    print(f"[DONE] Fine-tuned weights saved -> {best_dst}", flush=True)
    return best_dst


if __name__ == "__main__":
    main()
