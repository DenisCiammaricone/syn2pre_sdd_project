# Syn²Pre SDD Video Annotator — Moving vs Stationary Experiment

- **Dataset:** `progetti\SDD`
- **Train videos:** `['bookstore/video0', 'bookstore/video1', 'bookstore/video2', 'bookstore/video3']`
- **Test video (unseen):** `nexus/video5`
- **Kernel:** `compat` (100% pure `synpre`, forbidden neural libs = `[]`)

## Mode Comparison (`IoU >= 0.3`)

| Mode | Overall F1 | Prec | Rec | CtrHit | IoU | Cls Acc | MOTA | Moving Rec | Stationary Rec | Occ Rec | ms/frame | Syn2Pre Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `motion` | **16.2%** | 16.3% | 16.1% | 26.5% | 0.482 | 58.2% | -66.7% | 16.6% | **0.0%** | 0.0% | 913.3 | 93,570 |
| `single_frame` | **16.2%** | 20.0% | 13.7% | 15.8% | 0.496 | 63.1% | -41.5% | 14.1% | **0.0%** | 0.0% | 1027.8 | 157,907 |
| `hybrid` | **15.1%** | 14.2% | 16.1% | 26.4% | 0.480 | 55.3% | -81.1% | 16.6% | **0.0%** | 0.0% | 1072.5 | 113,625 |
