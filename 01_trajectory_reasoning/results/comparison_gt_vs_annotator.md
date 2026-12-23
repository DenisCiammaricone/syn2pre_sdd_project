# Confronto `progetti/esame`: Annotazioni GT (Oracolo) vs `sdd_video_annotator` (100% Syn²Pre End-to-End)

- **Modello cinematico:** identico a `progetti/esame` (`N=16.019` testimoni Train, `d-=116`, `d+=11`, `T0=1.0`, `564` tick live `Core.execute(mode='exact')`).
- **Finestre GT accoppiate (strictly on observed `t=0..7`):** `92` su `203` finestre mobili in span (errore medio centro input: `42.72 px`, mediano: `35.44 px`, IoU medio osservato: `0.2`).

## 1. Benchmark A — Valutazione Accoppiata contro il VERO Ground Truth (`t=8..19` e label GT)

| Input fornito a `esame` Syn²Pre | Class Acc | Class F1 | Maneuver Acc | ADE@1 Mean (px) | FDE@1 Mean (px) | Top-20 ADE (px) | Top-20 FDE (px) | Div-20 ADE (px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Solo visual `sdd_video_annotator` (senza `esame`) | 44.57% | 22.11% | — | — | — | — | — | — |
| **`sdd_video_annotator` → `esame` (End-to-End Auto)** | **83.70%** | **41.87%** | **64.13%** | **107.32** | **186.79** | **56.76** | **77.96** | **51.00** |
| Human GT → `esame` (Oracolo) | 88.04% | 58.51% | 70.65% | 66.15 | 143.12 | 31.07 | 53.23 | 29.65 |
| **Delta (`Auto − Oracolo`)** | -4.34 pp | -16.64 pp | -6.52 pp | +41.17 px | +43.67 px | +25.69 px | +24.73 px | +21.35 px |

### Robustezza a Occlusione Simulata 50% della storia (`t=2..5` mascherati come `None`)

| Input (`Occ50`) | N | Class Acc | Maneuver Acc | ADE@1 Mean (px) | Top-20 ADE (px) |
|---|---:|---:|---:|---:|---:|
| `sdd_video_annotator` (Occ50) → `esame` | 75 | 73.33% | 72.00% | 98.91 | 51.82 |
| Human GT (Occ50) → `esame` | 75 | 89.33% | 73.33% | 67.59 | 31.22 |

## 2. Breakdown per Video di Test TrajNet

| Video | Matched | Obs Err (px) | Cls Visual | Cls Auto→`esame` | Cls GT→`esame` | ADE@1 Auto | ADE@1 GT | Top-20 Auto | Top-20 GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `coupa/video0` | 21 | 29.3 | 19.1% | **85.7%** | 90.5% | **82.3** | 39.1 | **30.0** | 13.7 |
| `gates/video2` | 10 | 24.6 | 50.0% | **100.0%** | 100.0% | **50.6** | 15.8 | **25.2** | 8.7 |
| `little/video0` | 55 | 52.1 | 47.3% | **78.2%** | 83.6% | **130.5** | 88.9 | **72.0** | 42.2 |
| `nexus/video5` | 6 | 33.5 | 100.0% | **100.0%** | 100.0% | **76.6** | 36.6 | **63.2** | 27.3 |

## 3. Benchmark B — Self-Consistency su tutte le finestre 20-step di `sdd_processed_auto.npz`

| Maschera | Finestre Auto | Accordo Classe (Kin vs Vis) | Maneuver Acc | ADE (px) | FDE (px) | Top-20 ADE (px) |
|---|---:|---:|---:|---:|---:|---:|
| `complete` | 45 | 37.8% | 86.7% | — | — | — |
| `early_40` | 45 | 35.6% | 64.4% | 139.52 | 284.83 | 70.25 |
| `center_25` | 45 | 33.3% | 80.0% | 54.25 | 66.69 | — |
| `center_50` | 45 | 37.8% | 84.4% | 69.68 | 108.49 | — |
| `end_50` | 45 | 37.8% | 62.2% | — | — | — |
