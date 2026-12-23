# Syn²Pre SDD Video Annotator — Moving vs Stationary Experiment

- **Dataset:** `progetti\SDD`
- **Train videos:** `['bookstore/video0', 'bookstore/video1', 'bookstore/video2', 'bookstore/video3']`
- **Test video (unseen):** `quad/video2`
- **Kernel:** `compat` (100% pure `synpre`, forbidden neural libs = `[]`)

## Mode Comparison (`IoU >= 0.3`)

| Mode | Overall F1 | Prec | Rec | CtrHit | IoU | Cls Acc | MOTA | Moving Rec | Stationary Rec | Occ Rec | ms/frame | Syn2Pre Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `motion` | **3.2%** | 2.0% | 7.8% | 9.1% | 0.540 | 92.0% | -371.3% | 9.1% | **6.7%** | n/a | 908.0 | 106,641 |
| `single_frame` | **0.0%** | 0.0% | 0.0% | 0.0% | 0.000 | 0.0% | -178.2% | 0.0% | **0.0%** | n/a | 1010.4 | 159,766 |
| `hybrid` | **2.6%** | 1.5% | 7.8% | 8.9% | 0.539 | 92.3% | -489.3% | 9.0% | **6.7%** | n/a | 1423.9 | 150,275 |
