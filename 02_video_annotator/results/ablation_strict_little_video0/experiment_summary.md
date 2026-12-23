# High-Precision Anti-FP Ablation — `little/video0` (100% Pure Syn²Pre)

- **Model:** `progetti\sdd_video_annotator\checkpoints\sdd_real_sharp_strict.json` (`has_objectness_gate=True`)

| Stage | Precision | FP Boxes | Recall (IoU≥0.3) | CtrHit | F1 | IoU | Cls Acc | MOTA | Tracks | ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1_sharp_base` | **17.2%** | 4,748 | 34.3% | 63.8% | **22.9%** | 0.389 | 66.7% | -131.9% | 49 | 410.4 |
| `E2_antighost` | **25.2%** | 2,047 | 24.0% | 41.3% | **24.6%** | 0.359 | 43.2% | -47.7% | 27 | 402.2 |
| `E3_physics` | **27.5%** | 2,020 | 26.6% | 41.3% | **27.1%** | 0.366 | 35.9% | -43.9% | 25 | 674.1 |
| `E4_strict_gate` | **29.2%** | 1,857 | 26.6% | 40.1% | **27.9%** | 0.368 | 37.2% | -38.2% | 22 | 736.4 |
| `E5_strict_alpha` | **29.4%** | 1,836 | 26.6% | 40.1% | **28.0%** | 0.368 | 37.2% | -37.5% | 21 | 761.5 |
