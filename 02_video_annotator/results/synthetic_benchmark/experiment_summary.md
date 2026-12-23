# Syn²Pre SDD Video Annotator — Moving vs Stationary Experiment

- **Dataset:** `synthetic_sdd`
- **Train videos:** `['synth_train/video0']`
- **Test video (unseen):** `synth_test/video0`
- **Kernel:** `compat` (100% pure `synpre`, forbidden neural libs = `[]`)

## Mode Comparison (`IoU >= 0.3`)

| Mode | Overall F1 | Prec | Rec | IoU | Cls Acc | MOTA | Moving Rec | Stationary Rec | Occ Rec | ms/frame | Syn2Pre Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `motion` | **69.5%** | 98.5% | 53.7% | 0.543 | 91.6% | 52.7% | 85.9% | **0.0%** | 73.7% | 77.0 | 5,812 |
| `single_frame` | **42.7%** | 33.7% | 58.2% | 0.598 | 91.7% | -61.3% | 54.1% | **64.9%** | 0.0% | 548.9 | 112,357 |
| `hybrid` | **78.9%** | 77.8% | 80.0% | 0.521 | 100.0% | 56.3% | 88.0% | **66.7%** | 100.0% | 140.5 | 18,606 |
