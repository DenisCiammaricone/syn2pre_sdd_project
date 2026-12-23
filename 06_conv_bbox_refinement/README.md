# Esperimento 06 — Convoluzione Nativa `Syn²Pre` per il Raffinamento delle Bounding Box

Suite sperimentale in **100% puro `Syn²Pre` (`BipolarOS` + `Instruction`, zero reti neurali, zero `torch`/`scipy`/`sklearn`)** valutata sullo stesso identico split SDD dell'Esperimento 05 (`TRAIN`: `bookstore/video0`, `coupa/video2`, `deathCircle/video0`, `gates/video8` [`n=278`]; `TEST UNSEEN`: `little/video0`, `nexus/video5`, `quad/video2` [`n=179`: `85` code d'ombra, `94` shift+scala]).

## Idee Convoluzionali Implementate in `BipolarOS`

1. **`Conv-Sep` (Convoluzione 2D→1D separabile)**:
   - Installa in `BipolarOS` un banco di istruzioni bipolari esatte a 2 testimoni (`conv2d.sobel_x`, `conv2d.sobel_y`, `conv2d.dog`, `conv1d.rise`, `conv1d.fall`) applicate con **condivisione dei pesi** tramite `BipolarOS.execute`.
   - Proietta le mappe 2D su profili 1D `X`/`Y` e applica convoluzione 1D `step-edge` per localizzare i bordi di salita (`x1`, `y1`) e discesa (`x2`, `y2`).
2. **`Conv-Heatmap` (Sliding-Window densa `7×7` oggetto/ombra/sfondo)**:
   - Un'unica `Instruction` condivisa (`conv_obj_shadow`) fatta scorrere su griglia `7×7` nella finestra espansa `1.65×`. Produce una mappa equivariante alla traslazione usata come descrittore compatto per `BipolarOS`.
3. **`Conv-Side` (Votatore bilaterale 4-lati con peso condiviso — `4×` efficienza dati)**:
   - Un'unica `Instruction` (`reg_conv_side`) condivisa su tutti e 4 i lati (`L, R, T, B`) dopo rotazione/flip nel sistema canonico `esterno → interno`. Moltiplica per `4×` i testimoni di addestramento (`1112` profili su `278` box).
4. **Cascata 2-Stadi Out-of-Fold (`Conv-Side` sui residui reali)**:
   - Secondo stadio dedicato addestrato sui residui *out-of-fold* per scena del primo stadio, evitando il *distribution shift* dell'iterazione ingenua.
5. **Shadow-Gate nativo in `BipolarOS` (`run_conv_bbox_v2.py`)**:
   - Classificatore `BipolarOS` che dosa dinamicamente il peso tra lo specialista ombra (`3-Sfere + Cue`) e lo specialista equivariante 4-lati (`Conv-Side`), risolvendo il degrado sui box `Shift+Scala` senza ombra.

## Risultati Principali (Scene Unseen, `n=179`)

| Metodo | ALL IoU | IoU ≥ 0.50 | IoU ≥ 0.70 | Err. Centro | Ombre (`n=85`) | Shift+Scala (`n=94`) |
|---|---:|---:|---:|---:|---:|---:|
| 0. Proposta Grezza | 0.5740 | 77.6% | 11.7% | 12.96 px | 0.5358 | **0.6086** |
| 1. Baseline Exp 05 (24 Cue) | 0.6321 | 82.7% | 35.2% | 9.78 px | 0.7050 | 0.5662 |
| 2. `Conv-Sep` (2D Sobel/DoG + 1D Edge) | 0.6341 | 83.8% | 31.3% | 10.12 px | 0.6925 | 0.5812 |
| 3. `Conv-Heatmap` Diretta (`7×7`) | 0.4945 | 50.3% | 8.9% | 14.34 px | 0.4312 | 0.5517 |
| 4. `Conv-Heatmap` Regressore (`7×7`) | 0.6182 | 79.9% | 25.7% | 10.72 px | 0.6682 | 0.5731 |
| 5. `Conv-Side` (4-Lati Condivisi, `4×`) | 0.6018 | 86.6% | 17.3% | 11.80 px | 0.6005 | **0.6030** |
| 6. `Conv 3-Sfere` (Cue+Sep+Heatmap) | 0.6369 | 87.2% | **37.4%** | 9.64 px | 0.6965 | 0.5830 |
| 7. `Conv Fusion` (3-Sfere+Side) | 0.6432 | 84.9% | 34.6% | 9.42 px | **0.7082** | 0.5844 |
| 8. Consenso (Cue+Side+3-Sfere) | 0.6447 | 88.3% | 34.6% | 9.59 px | 0.6942 | 0.6000 |
| 9. Cascata 2-Stadi OOF (`3S → Conv-Side`) | 0.6401 | 87.2% | 33.5% | **9.20 px** | 0.6888 | 0.5960 |
| 10. **Shadow-Gate `BipolarOS` (`06b`)** | 0.6463 | **90.5%** | 33.0% | 9.54 px | 0.6949 | 0.6024 |
| 11. **Shadow-Gate + Consenso (`06b`)** | **0.6473** | 89.9% | 31.3% | 9.49 px | 0.6978 | 0.6017 |

## Esecuzione
```powershell
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\06_conv_bbox_refinement\run_conv_bbox_experiments.py
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\06_conv_bbox_refinement\run_conv_bbox_v2.py
```
