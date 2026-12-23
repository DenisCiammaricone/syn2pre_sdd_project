# Esperimento 05 — Suite per Migliorare l'Accuratezza dei Bounding Box (100% Puro Syn²Pre)

Tre esperimenti controllati in **100% puro Syn²Pre (`BipolarOS` + `Instruction`, zero reti neurali)** progettati per migliorare l'accuratezza geometrica (`IoU`, errore sul centro) e di rilevamento (`AUROC`, `F1`, `6-Classi`) dei bounding box sullo **Stanford Drone Dataset (SDD)** con split rigoroso per scena (`TRAIN`: `bookstore/video0`, `coupa/video2`, `deathCircle/video0`, `gates/video8`; `TEST UNSEEN`: `little/video0`, `nexus/video5`, `quad/video2`).

---

## Risultati Principali

### Esperimento A — Raffinamento del Bounding Box & Regressore Coda d'Ombra
Proposte reali SDD perturbate (50% shift+scala, 50% allungamento direzionale da coda d'ombra; `Train=278`, `Test unseen=179`):

| Strategia di Raffinamento (`BipolarOS`) | Mean IoU | Median IoU | IoU ≥ 0.50 | Errore Centro (px) |
|---|---:|---:|---:|---:|
| 1. Proposta Grezza (nessun raffinamento) | 0.5740 | 0.5572 | 77.6% | 12.96 |
| 2. Concat. Grezza 1-Step (Stretch) | 0.6215 | 0.6304 | 82.7% | 10.76 |
| 3. Doppia Sfera + Cue Bordi 1-Step (Stretch) | 0.6224 | 0.6277 | **83.8%** | 10.55 |
| 4. Sfera + Letterbox + Multi-Scala 1-Step | 0.6114 | 0.6123 | 79.9% | 10.65 |
| 5. Sfera + Letterbox + Multi-Scala 2-Step Iterativo | 0.5753 | 0.5828 | 69.3% | 11.77 |
| **6. Solo Regressore Coda d'Ombra (24 cue bordi su sfera)** | **0.6321** | **0.6567** | 82.7% | **9.78** |

Sul **sottoinsieme Solo Code d'Ombra (`n=85`)**:
- Proposta Grezza: `IoU = 0.5358`, `IoU ≥ 0.50 = 68.2%`, `ErrCentro = 13.94 px`
- **Regressore Coda d'Ombra (24 cue bordi)**: **`IoU = 0.7050` (+0.169)**, **`IoU ≥ 0.50 = 97.7%` (+29.5 pp)**, **`ErrCentro = 6.54 px` (−53.1%)**

### Esperimento B — Ablation Multi-Sfera Unitaria (`863` ritagli SDD mai visti, zero taglia box)

| Rappresentazione in `BipolarOS` | AUROC Ogg./Sfondo | Obj F1 | Acc. 6 Classi | Macro-F1 6 Classi |
|---|---:|---:|---:|---:|
| 1. Solo Immagine (z-score) | 68.9% | 76.1% | 11.9% | 10.9% |
| 2. Solo Wavelet+Fisher+Sfera | 81.6% | 78.5% | 44.0% | 35.4% |
| **3. Solo Fourier–Mellin+Fisher+Sfera** | 80.6% | 77.1% | **45.3%** | 34.4% |
| 4. Solo HOG+Fisher+Sfera | 79.4% | 74.9% | 37.2% | 22.7% |
| **5. Doppia Sfera (Img + WS/Fisher)** | 85.0% | 79.7% | 44.7% | **35.9%** |
| 6. Tripla Sfera (Img + FM/F + WS/F) | 84.6% | 79.6% | 43.4% | **35.9%** |
| **7. Quadrupla Sfera (Img + FM + WS + HOG)** | **87.3%** | **81.9%** | 40.7% | 32.2% |

### Esperimento C — Feedback Cinematico *Back-to-Box* sulle Tracce Reali Auto-Annotate

| Metodo su `auto_annotations/` | Mean IoU | IoU ≥ 0.50 | Errore Centro (px) |
|---|---:|---:|---:|
| 1. Box Grezzi Annotatore Auto | 0.2579 | 5.2% | 31.22 |
| 2. Mediana Temporale + EMA | 0.2551 | 4.6% | 31.86 |
| 3. Filtro Velocità + Rigetto Salti Ombra | 0.2547 | 4.6% | 32.04 |
| **4. Feedback Back-to-Box (Taglia Canonica TRAIN)** | **0.2760** | **9.2% (+77% rel.)** | 32.04 |

---

## Cosa abbiamo imparato
1. **Separare la regressione del box dalla classificazione** e usare **24 cue fisici di bordo/luminanza/baricentro su sfera unitaria** è la leva più forte contro le code d'ombra (**`0.536 → 0.705` IoU**, **`−53%` errore centro**).
2. **Lo smoothing temporale da solo non basta** perché l'ombra si sposta insieme all'oggetto (bias sistematico, non rumore); la **taglia canonica stimata su TRAIN** quasi raddoppia i box con `IoU ≥ 0.50` (`5.2% → 9.2%`).
3. **Il 2-step iterativo con la stessa tabella** peggiora per *distribution shift* sul passo 2; servirebbe una seconda `Instruction` dedicata addestrata sui residui del passo 1.
4. **La Quadrupla Sfera** porta l'AUROC oggetto/sfondo all'**`87.3%`** (`+18.4` punti sui pixel grezzi), mentre **`Fourier–Mellin + Fisher`** (`45.3%`) e **`Doppia Sfera`** (`44.7%`, Macro-F1 **`35.9%`**) sono migliori per la classificazione fine a 6 classi.

## Esecuzione
```powershell
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_SDD_project\05_bbox_accuracy_experiments\run_bbox_experiments.py
```
