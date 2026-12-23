# False-Positive Anatomy Diagnostic (Real Object Near-Miss vs True Nothing)

| Run | Total Pred | TP (IoU≥0.3) | FP Near-Miss (0.1≤IoU<0.3) | FP Halo / Center≤45px | FP Pure Background / Unannotated | Track Count |
|---|---:|---:|---:|---:|---:|---:|
| `little/video0` | 2,601 | 765 (29.4%) | 1,257 (48.3%) | 256 (9.8%) | 323 (12.4%) | 21 |
| `nexus/video5` | 484 | 461 (95.2%) | 15 (3.1%) | 4 (0.8%) | 4 (0.8%) | 4 |
| `nexus/video5_E2` | 1,312 | 953 (72.6%) | 278 (21.2%) | 35 (2.7%) | 46 (3.5%) | 22 |
