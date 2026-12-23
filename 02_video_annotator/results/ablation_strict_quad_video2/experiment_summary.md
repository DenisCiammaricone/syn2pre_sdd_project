# High-Precision Anti-FP Ablation — `quad/video2` (100% Pure Syn²Pre)

- **Model:** `progetti\sdd_video_annotator\checkpoints\sdd_real_sharp_strict.json` (`has_objectness_gate=True`)

| Stage | Precision | FP Boxes | Recall (IoU≥0.3) | CtrHit | F1 | IoU | Cls Acc | MOTA | Tracks | ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1_sharp_base` | **21.4%** | 607 | 4.9% | 8.6% | **8.0%** | 0.363 | 31.5% | -13.3% | 7 | 300.9 |
| `E2_antighost` | **35.1%** | 273 | 4.4% | 8.1% | **7.9%** | 0.372 | 6.8% | -3.8% | 6 | 288.3 |
| `E3_physics` | **31.4%** | 94 | 1.3% | 1.6% | **2.5%** | 0.339 | 100.0% | -1.5% | 2 | 416.8 |
| `E4_strict_gate` | **0.0%** | 22 | 0.0% | 0.1% | **0.0%** | 0.000 | 0.0% | -0.7% | 2 | 423.9 |
| `E5_strict_alpha` | **0.0%** | 6 | 0.0% | 0.0% | **0.0%** | 0.000 | 0.0% | -0.2% | 1 | 429.0 |
