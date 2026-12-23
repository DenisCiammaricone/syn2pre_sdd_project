# High-Precision Anti-FP Ablation — `nexus/video5` (100% Pure Syn²Pre)

- **Model:** `progetti\sdd_video_annotator\checkpoints\sdd_real_sharp_strict.json` (`has_objectness_gate=True`)

| Stage | Precision | FP Boxes | Recall (IoU≥0.3) | CtrHit | F1 | IoU | Cls Acc | MOTA | Tracks | ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1_sharp_base` | **50.4%** | 1,034 | 14.9% | 19.9% | **23.0%** | 0.455 | 63.4% | +0.1% | 41 | 414.9 |
| `E2_antighost` | **72.6%** | 359 | 13.5% | 16.2% | **22.8%** | 0.461 | 77.3% | +8.4% | 22 | 442.2 |
| `E3_physics` | **62.1%** | 399 | 9.2% | 12.2% | **16.1%** | 0.462 | 72.1% | +3.5% | 17 | 550.0 |
| `E4_strict_gate` | **95.2%** | 23 | 6.5% | 6.7% | **12.2%** | 0.454 | 71.2% | +6.2% | 4 | 569.3 |
| `E5_strict_alpha` | **95.2%** | 23 | 6.5% | 6.7% | **12.2%** | 0.454 | 71.2% | +6.2% | 4 | 553.6 |
