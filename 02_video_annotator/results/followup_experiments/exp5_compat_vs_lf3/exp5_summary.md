# Experiment 5 — CoreISA `compat` vs Core 3 `lf3` Residual-Gated Plasticity (`sharp_diff`)

- **LF3 Checkpoint:** `H:\MachineLearning\Syn2Pre_Core3_LF3\progetti\sdd_video_annotator\checkpoints\sdd_real_sharp_lf3.json` (educated in 94.5s, vis witnesses=235, gate={'enabled': True, 'pos_witnesses': 101, 'neg_witnesses': 139, 'energy_p85': 28.9, 'energy_p90': 37.112, 'energy_p95': 91.669}, neural libs=`[]`)

## `little/video0` (start_frame=0)

| Config | Precision | FP Boxes | Recall (IoU≥0.3) | CtrHit | F1 | IoU | Cls Acc | MOTA | Tracks | ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `compat_antighost` | **25.2%** | 2,047 | 24.0% | 41.3% | **24.6%** | 0.359 | 43.2% | -47.7% | 27 | 552.7 |
| `compat_strict_gate` | **29.2%** | 1,857 | 26.6% | 40.1% | **27.9%** | 0.368 | 37.2% | -38.2% | 22 | 825.6 |
| `lf3_antighost` | **21.9%** | 2,233 | 21.8% | 39.2% | **21.8%** | 0.355 | 76.0% | -56.2% | 28 | 522.6 |
| `lf3_strict_gate` | **21.7%** | 1,984 | 19.1% | 38.6% | **20.3%** | 0.358 | 53.5% | -50.2% | 23 | 730.6 |

## `nexus/video5` (start_frame=500)

| Config | Precision | FP Boxes | Recall (IoU≥0.3) | CtrHit | F1 | IoU | Cls Acc | MOTA | Tracks | ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `compat_antighost` | **72.6%** | 359 | 13.5% | 16.2% | **22.8%** | 0.461 | 77.3% | +8.4% | 22 | 403.4 |
| `compat_strict_gate` | **95.2%** | 23 | 6.5% | 6.7% | **12.2%** | 0.454 | 71.2% | +6.2% | 4 | 503.9 |
| `lf3_antighost` | **68.6%** | 364 | 11.3% | 13.6% | **19.3%** | 0.460 | 21.5% | +6.1% | 19 | 421.6 |
| `lf3_strict_gate` | **100.0%** | 0 | 4.9% | 4.9% | **9.3%** | 0.468 | 46.9% | +4.9% | 3 | 517.8 |
