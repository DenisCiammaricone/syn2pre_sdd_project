# Documentazione degli Esperimenti 10, 11 e 12 (Syn²Pre su SDD)

Questo documento riassume in modo completo e verificato tutti i risultati sperimentali, le scelte progettuali, i limiti scientifici e gli strumenti interattivi realizzati negli **Esperimenti 10, 11 e 12 (12a–12g)** del progetto `Syn²Pre` su **Stanford Drone Dataset (SDD)**.

---

## 1. Setup comune e split zero-leakage

Tutti gli esperimenti condividono lo stesso split ufficiale **zero-leakage** (nessuna sovrapposizione di video tra train e validation):

- **`TRAIN_12` (12 video):** `bookstore/video0,4`, `coupa/video3`, `deathCircle/video0,2`, `gates/video0,8`, `hyang/video2,7,11`, `nexus/video1,8`.
- **`VAL_6` (6 video unseen):** `bookstore/video3`, `coupa/video2`, `deathCircle/video3`, `gates/video1`, `hyang/video5`, `nexus/video7`.
- **Valutazione full-frame (`Exp 11` e `Exp 12`):** sui 6 frame centrali di `VAL_6` a risoluzione piena (`~1400×1900`, arrotondati al multiplo di `16`), per un totale di **`103` oggetti Ground Truth** (`Pedestrian`, `Biker`, `Skater`, `Cart`, `Car`, `Bus`).
- **Metrica `F1@0.3`:** `F1` calcolato considerando un rilevamento come **True Positive (TP)** se ha `IoU ≥ 0.30` con una box Ground Truth non ancora abbinata.
- **Onestà metodologica (confine tra approcci):**
  - **Pure `Syn²Pre` (zero neural libs, zero backprop):** esperimenti `05_`, `06_`, `02_video_annotator`.
  - **Ibrido Backpropagation pura NumPy + export esatto in `BipolarOS`:** esperimenti **`10_`** e **`11_`** (nessuna libreria neurale: né PyTorch, né TensorFlow, né sklearn).
  - **Baseline / ablazioni GPU in PyTorch (operatori `BipolarOS`-compatibili `tanh`/`sigmoid` + `BN` folded + `MaxPool`):** esperimento **`12_`** (confronto rigoroso con `CNN ReLU` classica).

---

## 2. Esperimento 10 — Apprendimento dei kernel con Backpropagation su crop/proposte

- **Cartella:** `progetti/syn2pre_sdd_project/10_backprop_kernel_learning/`
- **Obiettivo:** imparare i migliori kernel convoluzionali tramite **backpropagation analitica scritta in puro NumPy** (con verifica numerica alle differenze finite), partendo da crop/proposte di bounding box, e riesportarli esattamente in `BipolarOS`.
- **Dataset:** `TRAIN` = `2,132` crop (cls) / `703` (bbox); `VAL` = `753` crop (cls) / `260` (bbox).
- **Verifica gradienti ed equivalenza `BipolarOS`:**
  - Errore relativo gradient check: `classifier = 3.23e-06`, `bbox_regressor = 2.23e-08`.
  - Errore massimo export `BipolarOS`: `bp_4ch = 6.52e-16`, `bp_luma = 5.69e-16`, `bp_bbox = 1.39e-16`.

### 2.1 Classificazione oggetto/sfondo e 6 classi (`VAL`, `n = 753`)
| Modello | AUROC | Precision | Recall | Obj-F1 | 6-Cls Acc | Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Fixed_Analytic_Luma` | `0.8603` | `0.7485` | `0.7598` | `0.7541` | **`0.6426`** | `0.1304` |
| `Backprop_Luma` | `0.9105` | `0.7723` | **`0.8859`** | **`0.8252`** | `0.6336` | **`0.1988`** |
| **`Backprop_4Ch`** | **`0.9238`** | **`0.7906`** | `0.8619` | `0.8247` | `0.6276` | `0.1661` |
| `BipolarOS_Backprop_4Ch` | `0.8850` | `0.6448` | `0.9429` | `0.7659` | `0.3874` | `0.1798` |

### 2.2 Raffinamento Bounding Box (`VAL`, `n = 260`)
| Metodo | Mean IoU | `IoU ≥ 0.50` | `IoU ≥ 0.70` | Err centro (px) | Shadow IoU | Shift/Scale IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw_Proposal` | `0.5620` | `72.3%` | `7.7%` | `13.35` | `0.5358` | `0.5855` |
| `Fixed_Sobel_DoG_Sep` | `0.6082` | `80.0%` | `24.2%` | `11.20` | **`0.6797`** | `0.5441` |
| `Backprop_BBox_Kernels` | `0.6266` | `85.8%` | `30.4%` | `10.13` | `0.6674` | `0.5899` |
| **`Backprop_BBox_Plus_Cue24`** | **`0.6417`** | **`87.7%`** | **`31.9%`** | **`9.82`** | `0.6737` | **`0.6129`** |
| `BipolarOS_Backprop_BBox` | `0.6240` | `83.1%` | `27.7%` | `10.16` | `0.6700` | `0.5827` |

### 2.3 Test reale su annotazione video (`40` frame `VAL`)
| Pipeline | TP | FP | FN | Precision | Recall | **F1** | Mean IoU | Cls Acc | Prop AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Baseline_24VID_SG` | `178` | `121` | `234` | `0.5953` | `0.4320` | `0.5007` | `0.4909` | `0.3764` | `0.6044` |
| `Baseline_24VID_BP_BBox` | `173` | `126` | `239` | `0.5786` | `0.4199` | `0.4866` | **`0.5033`** | `0.3757` | `0.6044` |
| **`Backprop_4Ch_Only`** | `197` | `133` | `215` | **`0.5970`** | `0.4782` | **`0.5310`** | `0.4983` | **`0.4619`** | **`0.7053`** |
| `Fusion_24VID_Plus_BP4Ch` | `198` | `138` | `214` | `0.5893` | `0.4806` | `0.5294` | `0.4988` | `0.3586` | `0.6633` |

**Conclusione Exp 10:** i kernel appresi via backpropagation analitica superano nettamente i filtri fissi (`AUROC 86.0% → 92.4%`, `Obj-F1 75.4% → 82.5%`, `IoU 0.608 → 0.642`) e migliorano anche la pipeline di annotazione video reale (`F1 50.1% → 53.1%`, `Prop AUROC 60.4% → 70.5%`).

---

## 3. Esperimento 11 — Raw-Frame Detection senza pre-detection né preprocessing

- **Cartella:** `progetti/syn2pre_sdd_project/11_raw_frame_backprop_detection/`
- **Obiettivo:** rimuovere **completamente** qualsiasi pre-detection delle bounding box e qualsiasi preprocessing. Rete Fully Convolutional (FCN) in puro NumPy che legge direttamente i pixel **RGB grezzi** e produce una mappa densa di probabilità oggetto + offset box a `stride = 16`.
- **Training:** tile `128×128` estratti da `TRAIN_12` (`490` tile train, `156` tile val).
- **Verifica gradienti ed equivalenza `BipolarOS`:**
  - Gradient check: `fcn_1l = 7.93e-08`, `fcn_2l = 5.09e-08`.
  - Equivalenza `BipolarOS` su `conv1`: `max_err = 1.44e-15`.

### 3.1 Risultati full-frame su `VAL_6` (`103` GT)
| Modello (zero preprocessing) | Soglia | Global AUROC | TP@0.3 | FP@0.3 | FN@0.3 | Precision | Recall | **F1@0.3** | Mean IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Fixed_Sobel_RawRGB` | `0.15` | `0.5014` | `3` | `717` | `100` | `0.0042` | `0.0291` | `0.0073` | `0.4251` |
| **`Backprop_1L_RawRGB`** | `0.25` | **`0.8576`** | `37` | `403` | `66` | `0.0841` | `0.3592` | **`0.1363`** | `0.4308` |
| **`Backprop_2L_RawRGB_FCN`** (`2,741` params) | `0.50` | `0.8563` | `37` | `423` | `66` | `0.0804` | `0.3592` | `0.1314` | **`0.4676`** |

**Conclusione Exp 11:** passare da filtri fissi (`AUROC 50.1%`, `F1 0.7%`) a filtri appresi end-to-end sui frame grezzi fa fare un salto enorme (`AUROC 85.8%`, `F1 13.6%`), ma **2,741 parametri in RGB statico** generano ancora moltissimi falsi positivi (`>400` FP su 6 frame) soprattutto su alberi, ombre e texture urbane.

---

## 4. Esperimento 12 (12a–12g) — Confronto con CNN classiche, scaling, kernel grandi, TempDiff e rimozione ombre

- **Cartella:** `progetti/syn2pre_sdd_project/12_classic_cnn_baseline/`
- **Hardware:** GPU `cuda` (PyTorch `2.11.0+cu128`).

### 4.1 `Exp 12a` — Baseline CNN classica (`ReLU`) vs `Exp 11` (`run_cnn_baseline.py`)
| Modello | Parametri | AUROC | TP / FP / FN | Precision | Recall | **F1@0.3** | Mean IoU | ms/frame |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `ClassicCNN_Small_ReLU` | `2,741` | `0.8449` | `40 / 611 / 63` | `0.0614` | `0.3883` | `0.1061` | `0.4153` | `9.8` |
| **`ClassicCNN_Standard_4L` (`ReLU`)** | `66,085` | **`0.8959`** | `42 / 109 / 61` | **`0.2781`** | **`0.4078`** | **`0.3307`** | **`0.4492`** | `12.6` |

- A parità di capacità minima (`2,741` parametri), **`Syn²Pre Backprop_2L_FCN` (`F1 0.131`, `AUROC 0.856`)** regge e supera leggermente la `CNN Small ReLU` (`F1 0.106`, `AUROC 0.845`).
- Il vero salto di `ClassicCNN_Standard_4L` (`F1 0.331`) era quindi dovuto soprattutto alla **maggiore capacità (`66k` vs `2.7k`)**, non solo alla `ReLU`.

### 4.2 `Exp 12b` — Scaling di `Syn²Pre CNN 4L` con `tanh` (`run_scaled_syn2pre_cnn.py`)
| Modello (`tanh` + `BN` folded + `MaxPool`) | Parametri | AUROC | TP / FP / FN | **F1@0.3** | Mean IoU | ms/frame | `BipolarOS` err |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `Syn2Pre_CNN_4L_Tanh_32_64` | `66,085` | `0.9048` | `50 / 258 / 53` | **`0.2433`** | **`0.4566`** | `13.2` | `1.52e-06` |
| `Syn2Pre_CNN_4L_Tanh_48_96` | `147,509` | **`0.9073`** | `44 / 281 / 59` | `0.2056` | `0.4449` | `18.7` | `7.87e-07` |

- Portare `Syn²Pre CNN` a `66k` parametri porta l'AUROC oltre la `ReLU` (`0.9048` vs `0.8959`), ma con `pos_weight=14` genera ancora troppi falsi positivi (`258` FP).

### 4.3 `Exp 12c` — Ablazione riduzione falsi positivi (`run_fp_reduction_ablation.py`)
Tutti i modelli qui sotto hanno **`66,085` parametri** (solo RGB statico):

| Esperimento | Configurazione | `th` | AUROC | TP / FP / FN | Precision | Recall | **F1@0.3** | Mean IoU |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `A0` | `tanh`, `pw=14`, `th=0.60` | `0.60` | **`0.9244`** | `48 / 354 / 55` | `0.1194` | `0.4660` | `0.1901` | `0.4672` |
| `A1` | `tanh`, `pw=14`, soglia calibrata | `0.82` | **`0.9244`** | `31 / 88 / 72` | `0.2605` | `0.3010` | `0.2793` | `0.4341` |
| `A2` | `tanh`, `pw=4` | `0.68` | `0.9098` | `27 / 66 / 76` | `0.2903` | `0.2621` | `0.2755` | `0.4316` |
| `A3` | `tanh`, `pw=4` + più tile + **OHEM** | `0.75` | `0.9122` | `47 / 116 / 56` | `0.2883` | `0.4563` | `0.3534` | `0.4363` |
| **`A4`** | **`sigmoid`, `pw=4` + più tile + OHEM** | `0.30` | `0.8985` | **`49`** / `110` / `54` | **`0.3082`** | **`0.4757`** | **`0.3740`** | `0.4848` |
| `REF_ReLU` | `ReLU`, `pw=4` + più tile + OHEM | `0.50` | `0.9103` | `29 / 75 / 74` | `0.2788` | `0.2816` | `0.2802` | **`0.4886`** |

*(Nel successivo salvataggio checkpoint per la GUI live, [syn2pre_4l_sigmoid_ohem.pt](file:///h:/MachineLearning/Syn2Pre_Core3_LF3/progetti/syn2pre_sdd_project/12_classic_cnn_baseline/results/syn2pre_4l_sigmoid_ohem.pt) ha ottenuto `AUROC=0.9055`, `TP=54`, `FP=97`, `F1=0.4252`, `IoU=0.4792` a `th=0.30`.)*

### 4.4 `Exp 12d` — Kernel di dimensione maggiore per il contesto alberi (`run_large_kernel_ablation.py`)
Confronto controllato (`sigmoid`, `pw=4`, `OHEM`, `seed=42`, `TRAIN=1,173` tile, `VAL=156` tile):

| Modello | Kernel / Struttura | RF | Parametri | ms/frame | AUROC | `F1 @0.60` | **`Best F1`** (`th`) | TP / FP / FN | Mean IoU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `A4_baseline_3x3` | `3×3` ovunque | `41 px` | `66,085` | `9.38` | **`0.9039`** | `0.3030` | `0.3645` (`0.50`) | `39 / 72 / 64` | `0.4676` |
| **`L1_deep_5x5`** ⭐ | `conv3/4 = 5×5` | `65 px` | `164,389` | `9.71` | `0.8901` | **`0.4021`** | **`0.4078`** (`0.50`) | **`52`** / `100` / **`51`** | **`0.4870`** |
| `L2_deep_dilated_3x3` | `conv3 d=2, conv4 d=3` | `81 px` | `66,085` | `9.89` | `0.8757` | `0.2206` | `0.2500` (`0.75`) | `25 / 72 / 78` | `0.4597` |
| `L3_ctx_7x7_branch` | `3×3` + ramo **`7×7`** | `137 px` | `116,373` | **`8.84`** | `0.9020` | `0.3515` | `0.3636` (`0.68`) | `38 / 68 / 65` | `0.4831` |

- I kernel densi **`5×5`** negli strati profondi battono chiaramente la baseline `3×3` (`+4.3 pp` Best F1, `+9.9 pp` @0.60).
- Le convoluzioni dilatate soffrono di artefatti a griglia sui pedoni piccoli dall'alto (`F1 0.2500`).
- Il ramo `7×7` riduce leggermente i FP (`68` vs `72`) e alza la Precision (`35.9%`), ma è limitato dai tile di training da `128×128 px` (inferiori al campo recettivo di `137 px`).

### 4.5 `Exp 12e` — Aggiunta del 4° canale temporale `TempDiff` (`run_temporal_diff_experiment.py`)
Input a **4 canali:** `[R, G, B, |gray(t) - gray(t-6)|]` (`dt = 6` frame ≈ `0.2 s` a 30 fps; `TRAIN=1,169`, `VAL=165`, `seed=42`).

| Modello | Kernel | RF | Parametri | ms/frame | AUROC *(pre-OHEM)* | `F1 @0.60` | **`Best F1`** (`th`) | TP / FP / FN | Precision | Recall | Mean IoU |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **`T1_3x3_tempdiff`** ⭐ | `3×3` | `41 px` | `66,373` | **`9.40`** | `0.9196` *(**0.9453**)* | **`0.4746`** | **`0.4746`** (`0.60`) | `42` / **`32`** / `61` | **`56.8%`** | `40.8%` | `0.4537` |
| **`T2_5x5_tempdiff`** ⭐ | `conv3/4=5×5` | `65 px` | `164,677` | `12.35` | **`0.9235`** *(0.9413)* | `0.3770` | `0.4398` (`0.50`) | **`53`** / `85` / **`50`** | `38.4%` | **`51.5%`** | **`0.4892`** |

- Il movimento è la **leva #1 contro gli alberi statici:** su `3×3` i **falsi positivi crollano da `72` a `32` (`-56%`)**, la Precision sale dal `35.1%` al **`56.8%`** e `F1@0.60` schizza da `0.3030` a **`0.4746` (`+17.2 pp`)**.

### 4.6 `Exp 12f` — Confronto 1-a-1 `Syn²Pre (sigmoid)` vs `Classic CNN (ReLU)` con `TempDiff` (`run_cnn_relu_tempdiff.py`)
Identica architettura, **identici `66,373` parametri**, stessi 4 canali, stessi tile e `seed=42`.

| Modello (`66,373` params) | Attivazione | ms/frame | AUROC *(pre-OHEM)* | **`F1 @0.60`** | TP / FP / FN | Precision | Recall | Mean IoU |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `T1_3x3_tempdiff` (`Syn²Pre`) | `sigmoid` | `9.40` | `0.9196` *(**0.9453**)* | `0.4746` | `42` / **`32`** / `61` | **`56.8%`** | `40.8%` | `0.4537` |
| **`ClassicCNN_4L_ReLU_TempDiff`** | `ReLU` | `9.39` | **`0.9416`** *(0.9308)* | **`0.4952`** | **`52`** / `55` / **`51`** | `48.6%` | **`50.5%`** | **`0.4613`** |

- Divario ridotto a soli **`+2.06` pp di F1**: **`Syn²Pre (sigmoid)`** produce **`-42%` di falsi positivi (`32` vs `55`)** e `+8.2 pp` di Precision, mentre **`ReLU`** ottiene più Recall (`50.5%` vs `40.8%`).

### 4.7 `Exp 12g` — Protocollo di Rimozione Ombre (`run_shadow_protocol_experiment.py`)
Applicazione deterministica di compensazione luminanza locale **Retinex-morbida** (`cv2.GaussianBlur`, `sigma=25`, `strength=0.75`) sia sui canali RGB sia sul 4° canale `|Δgray|` (zero parametri extra, sempre **`66,373` parametri**):

| Modello (`66,373` params) | Ombre rimosse | ms/frame | AUROC *(pre-OHEM)* | `F1 @0.60` | **`Best F1`** (`th`) | TP / FP / FN | Precision | Recall | Mean IoU |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `Syn²Pre 4L Sigmoid + TempDiff` | ❌ No | `9.40` | `0.9196` *(0.9453)* | `0.4746` | `0.4746` (`0.60`) | `42 / 32 / 61` | **`56.8%`** | `40.8%` | `0.4537` |
| **`Syn²Pre 4L Sigmoid + TD + Shadow`** ⭐ | ✅ **Sì** | `9.63` | **`0.9419`** *(**0.9486**)* | **`0.4876`** | **`0.4918`** (`0.68`) | `45` / **`35`** / `58` | `56.3%` | `43.7%` | **`0.4680`** |
| `Classic CNN 4L ReLU + TempDiff` | ❌ No | `9.39` | `0.9416` *(0.9308)* | `0.4952` | `0.4952` (`0.60`) | `52 / 55 / 51` | `48.6%` | `50.5%` | `0.4613` |
| **`Classic CNN 4L ReLU + TD + Shadow`** ⭐ | ✅ **Sì** | **`8.47`** | `0.9370` *(0.9293)* | **`0.5274`** | **`0.5274`** (`0.60`) | **`53`** / `45` / **`50`** | `54.1%` | **`51.5%`** | `0.4563` |

- **Miglioramento netto su entrambi:**
  - `Syn²Pre`: **`F1 0.4746 → 0.4918 (+1.72 pp)`**, **`AUROC 0.9196 → 0.9419 (+2.23 pp, picco pre-OHEM 0.9486)`**, **`IoU 0.4537 → 0.4680`**.
  - `Classic CNN ReLU`: **`F1 0.4952 → 0.5274 (+3.22 pp)`**, **`FP 55 → 45 (-18%)`**, **`Precision 48.6% → 54.1%`**.

---

## 5. GUI Video Live Interattiva (`:8808`)

- **File:** [learned_kernels_web_gui.py](file:///h:/MachineLearning/Syn2Pre_Core3_LF3/progetti/syn2pre_sdd_project/11_raw_frame_backprop_detection/learned_kernels_web_gui.py)
- **URL locale:** `http://127.0.0.1:8808/`
- **Funzionalità principali:**
  - Riproduzione di **6 video `VAL` reali** (`60` frame contigui per video, `stride = 6`) con **Play/Pause**, `◀ / ▶` e scrubber frame.
  - Inferenza **LIVE su GPU (`cuda`, `~9–13 ms/frame`)** con cache LRU lato server per JPEG e mappe predette.
  - Confronto diretto dal menu a tendina tra `temporal_T1_3x3` (`Syn²Pre sigmoid 66k`), `cnn_relu_T1_3x3` (`Classic CNN ReLU 66k`), `temporal_T2_5x5` (`5×5 + TempDiff`), `large_L1_5x5` (`5×5` statico), `syn2pre_4l_sigmoid_ohem` (`3×3` statico) e i 3 modelli CPU di `Exp 11`.
  - **Controlli real-time** su `score_thresh`, `nms_iou`, opacità heatmap e toggle GT / TP / FP / Heatmap.
  - **Visualizzazione dinamica dei kernel appresi** del modello selezionato:
    - `Conv1` (`12` filtri `3×3` RGB)
    - `Conv3` (`12` filtri **`5×5`** bipolari rosso/blu per `temporal_T2_5x5` e `large_L1_5x5`)
    - `Conv1` canale 4 **`|Δgray|` (TempDiff)** per i modelli temporali.
  - **Tab 2 (`Exp 10`):** tabelle metriche complete, curve di apprendimento SVG e kernel `3×3` di luminanza.

---

## 6. Mappa dei file e checkpoint generati

- **Esperimento 10:** `progetti/syn2pre_sdd_project/10_backprop_kernel_learning/`
  - `backprop_kernels.py`, `run_experiment.py`
  - `results/experiment_results.json`, `results/learned_kernels_checkpoint.json`
- **Esperimento 11:** `progetti/syn2pre_sdd_project/11_raw_frame_backprop_detection/`
  - `fcn_backprop.py`, `run_experiment.py`, `learned_kernels_web_gui.py`
  - `results/experiment_results.json`, `results/raw_rgb_kernels_checkpoint.json`
- **Esperimento 12:** `progetti/syn2pre_sdd_project/12_classic_cnn_baseline/`
  - Script: `run_cnn_baseline.py`, `run_scaled_syn2pre_cnn.py`, `run_fp_reduction_ablation.py`, `run_large_kernel_ablation.py`, `run_temporal_diff_experiment.py`, `run_cnn_relu_tempdiff.py`, `run_shadow_protocol_experiment.py`
  - Risultati JSON: `classic_cnn_val_results.json`, `scaled_syn2pre_cnn_results.json`, `fp_reduction_ablation_results.json`, `large_kernel_ablation_results.json`, `temporal_diff_experiment_results.json`, `cnn_relu_tempdiff_results.json`, `shadow_protocol_experiment_results.json`
  - Checkpoint GPU (`.pt`): `syn2pre_4l_sigmoid_ohem.pt`, `best_large_kernel_L1_deep_5x5.pt`, `temporal_T1_3x3.pt`, `temporal_T2_5x5.pt`, `cnn_relu_T1_3x3.pt`, `syn2pre_T1_shadow.pt`, `cnn_relu_T1_shadow.pt`

---

## 7. Limiti e nota sulla varianza sperimentale

- `VAL_6` valuta **`103` oggetti Ground Truth** su 6 frame centrali: uno scarto di `2–3` detection sposta il `F1` di circa `1–3` punti percentuali. I trend principali (**OHEM + `pw=4` > `pw=14`**, **`5×5` > `3×3` statico**, **`TempDiff` abbatte i FP sugli alberi**, **rimozione ombre migliora entrambi**) sono comunque coerenti su tutte le varianti.
- Per una validazione finale più solida si consiglia di estendere la valutazione a molti frame distribuiti per ogni video `VAL_6` e testare i due modelli `+ Shadow` nella GUI video live (e in futuro verificare il `export` completo in `BipolarOS` anche sui layer profondi `conv2..conv4`).
