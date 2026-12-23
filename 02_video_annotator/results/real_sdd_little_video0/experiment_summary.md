# Syn²Pre SDD Video Annotator — Moving vs Stationary Experiment

- **Dataset:** `progetti\SDD`
- **Train videos:** `['bookstore/video0', 'bookstore/video1', 'bookstore/video2', 'bookstore/video3']`
- **Test video (unseen):** `little/video0`
- **Kernel:** `compat` (100% pure `synpre`, forbidden neural libs = `[]`)

## Mode Comparison (`IoU >= 0.3`)

| Mode | Overall F1 | Prec | Rec | CtrHit | IoU | Cls Acc | MOTA | Moving Rec | Stationary Rec | Occ Rec | ms/frame | Syn2Pre Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `motion` | **13.7%** | 8.9% | 29.1% | 41.9% | 0.415 | 63.0% | -267.9% | 29.1% | **0.0%** | n/a | 879.4 | 95,367 |
| `single_frame` | **0.5%** | 0.5% | 0.6% | 2.6% | 0.354 | 22.2% | -127.3% | 0.6% | **0.0%** | n/a | 1014.9 | 152,660 |
| `hybrid` | **12.7%** | 8.1% | 29.1% | 40.8% | 0.415 | 63.0% | -301.7% | 29.1% | **0.0%** | n/a | 1155.5 | 116,229 |
