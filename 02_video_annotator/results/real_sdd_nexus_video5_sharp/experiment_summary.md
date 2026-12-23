# Syn²Pre SDD Video Annotator — Moving vs Stationary Experiment

- **Dataset:** `progetti\SDD`
- **Train videos:** `['bookstore/video0', 'bookstore/video1', 'bookstore/video2', 'bookstore/video3']`
- **Test video (unseen):** `nexus/video5`
- **Kernel:** `compat` (100% pure `synpre`, forbidden neural libs = `[]`)

## Mode Comparison (`IoU >= 0.3`)

| Mode | Overall F1 | Prec | Rec | CtrHit | IoU | Cls Acc | MOTA | Moving Rec | Stationary Rec | Occ Rec | ms/frame | Syn2Pre Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sharp_diff` | **23.7%** | 46.9% | 15.9% | 20.0% | 0.468 | 71.5% | -2.3% | 16.3% | **2.6%** | 0.0% | 487.1 | 32,950 |
