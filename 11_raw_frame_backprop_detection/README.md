# Esperimento 11 — Raw-Frame Single-Shot Object Detection via Backpropagation (Zero Pre-Detection, Zero Preprocessing)

Detector **completamente convoluzionale** addestrato in **100% puro NumPy** (zero `PyTorch`/`TensorFlow`/`SciPy`/`scikit-learn`) direttamente sui **frame RGB originali (`/ 255.0`)**, senza:
- nessuna pre-detection dei bounding box,
- nessun resize del frame,
- nessuna differenza tra frame,
- nessuna sottrazione di sfondo o optical flow.

I filtri `Conv1` appresi vengono esportati esattamente dentro **`BipolarOS`** come `Instruction` a 2 testimoni (`tanh`).

## Verifiche Matematiche
- **Gradient check (differenze finite centrali):** `1L = 7.93 × 10⁻⁸`, `2L = 5.09 × 10⁻⁸`
- **Equivalenza esatta `BipolarOS.execute(Conv1 tanh)`:** `max_err = 1.44 × 10⁻¹⁵`
- **Librerie neurali vietate:** `[]` (zero)

## Risultati su Frame Interi Originali `VAL` (6 scene unseen, `~1400×1900`)
| Modello | Tempo / Frame | `Cell AUROC` | `TP@0.30` | `FP` | `FN` | `Precision` | `Recall` | `F1@0.30` | `Mean IoU` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Fixed_Sobel_RawRGB` *(fissi)* | 470 ms | 50.1% | 3 | 717 | 100 | 0.4% | 2.9% | 0.7% | 0.425 |
| **`Backprop_1L_RawRGB`** *(`12×7×7×3`)* | 467 ms | **85.8%** | **37** | **403** | 66 | **8.4%** | **35.9%** | **13.6%** | 0.431 |
| **`Backprop_2L_FCN`** *(`12×5×5×3 → 16×3×3×12`)* | **341 ms** | **85.6%** | **37** | 423 | 66 | 8.0% | **35.9%** | 13.1% | **0.468** |

### Breakdown `AUROC` per scena `VAL`
- **`coupa/video2` (`1968×1088`):** `1L = 97.8%` (`IoU = 0.651`), `2L = 96.5%` (`TP = 4/6`)
- **`hyang/video5` (`1440×1984`):** `1L = 95.2%` (`F1 = 25.0%`), `2L = 92.2%` (`IoU = 0.508`)
- **`nexus/video7` (`1424×1952`):** `2L = 91.5%` (`F1 = 19.4%`, `IoU = 0.515`)
- **`bookstore/video3` (`1312×1072`):** `1L = 82.6%` (`F1 = 27.3%`), `2L = 80.9%` (`IoU = 0.561`)
- **`deathCircle/video3` (`1392×1904`):** `2L = 81.5%`
- **`gates/video1` (`1424×1968`):** `1L = 77.9%`

## Interpretazione
- I **filtri fissi `Sobel/DoG` su RGB grezzo** non distinguono affatto gli oggetti dallo sfondo (**`50.1%` AUROC = caso puro**).
- Con la **backpropagation su appena `12` filtri RGB**, lo stesso detector balza all'**`85.8%` AUROC** e **`35.9%` Recall** (più del doppio del recall di `sharp_diff`), con **`Mean IoU = 0.468`** su `2L FCN` in soli **`341 ms`** per un intero frame `~1400×1900`.
- Il limite principale su **singolo frame grezzo** è la **precisione bassa (`8.4%`)**: senza informazione di movimento né campo recettivo ampio, i pochi filtri locali si attivano anche su oggetti statici/arredi urbani/ombre che somigliano a un pedone.

## File Generati
- Motore FCN puro NumPy + export `BipolarOS`: `fcn_backprop.py`
- Script sperimentale: `run_experiment.py`
- Dati completi JSON: `results/experiment_results.json`
- Checkpoint filtri appresi: `results/raw_rgb_kernels_checkpoint.json`
- Figura 4 pannelli (filtri RGB, curve, frame intero `VAL`, per-scena): `figures/fig_raw_frame_backprop_detection.png`
