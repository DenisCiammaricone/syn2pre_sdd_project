# Esperimento 10 — Backpropagation Puro NumPy per Imparare i Kernel Convoluzionali su SDD

Strumento completo di **backpropagation analitica scritta a mano in puro NumPy** (zero `PyTorch`/`TensorFlow`/`SciPy`/`scikit-learn`) che impara kernel convoluzionali `3×3` su **12 video vari di `TRAIN`** (6/6 scene ufficiali), li **esporta esattamente dentro `BipolarOS`** come `Instruction` a 2 testimoni (`tanh`), e li valuta su **tutti e 6 i video ufficiali di `VAL`** (`bookstore/video3`, `coupa/video2`, `deathCircle/video3`, `gates/video1`, `hyang/video5`, `nexus/video7`, zero data leakage).

## Verifiche Matematiche
- **Gradient check (differenze finite centrali):**
  - `BackpropConvClassifier` (`Conv2D + tanh + QuadPool Avg/Max + BCE/CE`): `rel_err = 3.23 × 10⁻⁶`
  - `BackpropConvBBoxRegressor` (`Conv2D + tanh + Profili 1D + Huber`): `rel_err = 2.23 × 10⁻⁸`
- **Equivalenza esatta dentro `BipolarOS.execute(tanh)`:**
  - `Backprop_4Ch`: `max_err = 6.52 × 10⁻¹⁶`
  - `Backprop_Luma`: `max_err = 5.69 × 10⁻¹⁶`
  - `Backprop_BBox`: `max_err = 1.39 × 10⁻¹⁶`
- **Librerie neurali vietate:** `[]` (zero).

## Dataset Estratto (`20×20×4`: `[luma_centered, diff_bg, luma_rel, chroma_dist]`)
- **`TRAIN` (12 video, 6 scene):** `2,132` crop (`980` pos, `1,152` neg) · `703` box perturbati (50% ombra, 50% shift+scala).
- **`VAL` (6 video unseen):** `753` crop (`333` pos, `420` neg) · `260` box perturbati.

## Risultati su `VAL`

### A. Oggetto/Sfondo & 6 Classi (`n = 753`)
| Modello | `AUROC` | `Precision` | `Recall` | `Obj-F1` | `6-Cls Acc` | `Macro-F1` |
|---|---:|---:|---:|---:|---:|---:|
| `Fixed_Analytic_Luma` (6 kernel fissi) | 86.0% | 74.9% | 76.0% | 75.4% | **64.3%** | 13.0% |
| `Backprop_Luma` (6 kernel appresi) | 91.1% | 77.2% | **88.6%** | **82.5%** | 63.4% | **19.9%** |
| **`Backprop_4Ch` (8 kernel `3×3×4` appresi)** | **92.4%** | **79.1%** | 86.2% | **82.5%** | 62.8% | 16.6% |
| `BipolarOS_Backprop_4Ch` (`BipolarOS` sopra kernel appresi) | 88.5% | 64.5% | **94.3%** | 76.6% | 38.7% | 18.0% |

**Breakdown `AUROC` per scena `VAL` (`Backprop_4Ch`):**
`nexus: 96.9%` · `coupa: 95.5%` · `bookstore: 92.3%` · `hyang: 92.2%` · `deathCircle: 91.3%` · `gates: 90.9%`.

*(Nota diagnostica: la classificazione fine a 6 classi collassa quasi interamente su `Pedestrian` (`n=215`, recall `96.7%`, `Biker` `n=109`, recall `0.0%`) a causa dello sbilanciamento di classe e della risoluzione/profondità limitata di un singolo layer `3×3` senza pesi di classe.)*

### B. Raffinamento Bounding Box (`n = 260` su `VAL`)
| Modello | `ALL IoU` | `IoU ≥ 0.50` | `Err Centro` | Ombre (`SH`) | Shift+Scala (`SS`) |
|---|---:|---:|---:|---:|---:|
| `Raw_Proposal` | 0.5620 | 72.3% | 13.35 px | 0.5358 | 0.5855 |
| `Fixed_Sobel_DoG_Sep` (kernel fissi) | 0.6082 | 80.0% | 11.20 px | **0.6797** | 0.5441 *(peggiora!)* |
| `Backprop_BBox_Kernels` (6 kernel appresi) | 0.6266 | 85.8% | 10.13 px | 0.6674 | 0.5899 |
| **`Backprop_BBox_Plus_Cue24`** | **0.6417** | **87.7%** | **9.82 px** | 0.6737 | **0.6129** |
| `BipolarOS_Backprop_BBox` (regressore `BipolarOS`) | 0.6240 | 83.1% | 10.16 px | 0.6700 | 0.5827 |

### C. Test Reale di Annotazione Video (`coupa/video2` + `gates/video1`, `40` frame `VAL`)
| Pipeline | `TP` | `FP` | `P` | `R` | `F1` | `Mean IoU` | `Prop AUROC` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline_24VID_SG` | 178 | 121 | 59.5% | 43.2% | 50.1% | 0.491 | 60.4% |
| `Baseline_24VID_BP_BBox` (stesso detector + `BP-BBox`) | 173 | 126 | 57.9% | 42.0% | 48.7% | **0.503** | 60.4% |
| **`Backprop_4Ch_Only`** | **197** | 133 | **59.7%** | **47.8%** | **53.1%** | 0.498 | **70.5%** |
| **`Fusion_24VID_Plus_BP4Ch`** | **198** | 138 | 58.9% | **48.1%** | **52.9%** | 0.499 | 66.3% |

## File Generati
- Engine di backpropagation + export `BipolarOS`: `backprop_kernels.py`
- Script sperimentale completo: `run_experiment.py`
- Dati completi analizzabili (curve per epoca, matrici di confusione, per-scena, per-classe, kernel appresi): `results/experiment_results.json`
- Checkpoint dei kernel appresi: `results/learned_kernels_checkpoint.json`
- Grafico riassuntivo 4 pannelli: `figures/fig_backprop_kernels_val.png`

## Esecuzione
```powershell
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\10_backprop_kernel_learning\run_experiment.py
```
