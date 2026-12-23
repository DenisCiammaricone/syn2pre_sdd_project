# Syn²Pre SDD Video Annotator — Moving vs Stationary Experiment

- **Dataset:** `progetti\SDD`
- **Train videos:** `['bookstore/video0', 'bookstore/video1', 'bookstore/video2', 'bookstore/video3']`
- **Test video (unseen):** `quad/video2`
- **Kernel:** `compat` (100% pure `synpre`, forbidden neural libs = `[]`)

## Mode Comparison (`IoU >= 0.3`)

| Mode | Overall F1 | Prec | Rec | CtrHit | IoU | Cls Acc | MOTA | Moving Rec | Stationary Rec | Occ Rec | ms/frame | Syn2Pre Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sharp_diff` | **2.2%** | 8.1% | 1.3% | 3.0% | 0.442 | 14.3% | -13.1% | 2.6% | **0.0%** | n/a | 384.1 | 11,003 |
