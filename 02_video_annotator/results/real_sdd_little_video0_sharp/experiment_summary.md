# Syn²Pre SDD Video Annotator — Moving vs Stationary Experiment

- **Dataset:** `progetti\SDD`
- **Train videos:** `['bookstore/video0', 'bookstore/video1', 'bookstore/video2', 'bookstore/video3']`
- **Test video (unseen):** `little/video0`
- **Kernel:** `compat` (100% pure `synpre`, forbidden neural libs = `[]`)

## Mode Comparison (`IoU >= 0.3`)

| Mode | Overall F1 | Prec | Rec | CtrHit | IoU | Cls Acc | MOTA | Moving Rec | Stationary Rec | Occ Rec | ms/frame | Syn2Pre Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sharp_diff` | **22.8%** | 17.4% | 32.9% | 59.0% | 0.383 | 58.0% | -123.5% | 32.9% | **0.0%** | n/a | 481.1 | 32,323 |
