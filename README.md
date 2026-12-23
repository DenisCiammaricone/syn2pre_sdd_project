# Syn²Pre sullo Stanford Drone Dataset — Progetto Unificato (`syn2pre_sdd_project`)

Questo progetto unifica in una sola struttura modulare e riproducibile l'intero percorso sperimentale su **Syn²Pre (`BipolarOS` + `Instruction`)** applicato allo **Stanford Drone Dataset (SDD)**: dai sistemi **100% puro Syn²Pre** senza reti neurali (moduli `01`–`08`), al confronto diretto con una pipeline ibrida **YOLO11n + Syn²Pre** (`09`), fino all'apprendimento dei kernel via **backpropagation analitica in puro NumPy** con esportazione esatta in `BipolarOS` (`10`–`11`) e al benchmark controllato su GPU contro **CNN classiche ReLU** (`12`, incluse ablazioni su kernel grandi, `TempDiff`, rimozione ombre Retinex e filtri spettrali).

---

## Documentazione Principale, Report & Presentazioni

### Documenti di Sintesi e Consegna
- **[RESOCONTO_DOCENTE_SYN2PRE_SDD.html](docs/RESOCONTO_DOCENTE_SYN2PRE_SDD.html)** | **[PDF](docs/RESOCONTO_DOCENTE_SYN2PRE_SDD.pdf)** — Resoconto completo pensato per la presentazione/consegna al docente.
- **[ARTICOLO_CONCLUSIONI_SYN2PRE_SDD.html](docs/ARTICOLO_CONCLUSIONI_SYN2PRE_SDD.html)** | **[PDF](docs/ARTICOLO_CONCLUSIONI_SYN2PRE_SDD.pdf)** — Articolo conclusivo del progetto Syn²Pre su SDD.
- **[DOCUMENTAZIONE_COMPLETA.md](docs/DOCUMENTAZIONE_COMPLETA.md)** | **[LaTeX (.tex)](docs/DOCUMENTAZIONE_COMPLETA.tex)** | **[PDF](docs/DOCUMENTAZIONE_COMPLETA.pdf)** — Documento tecnico-scientifico dettagliato su `01_trajectory_reasoning`, `02_video_annotator` e `03_vision_limits_diagnostics`.
- **[DOCUMENTAZIONE_ESPERIMENTI_10_11_12.md](DOCUMENTAZIONE_ESPERIMENTI_10_11_12.md)** — Resoconto verificato degli esperimenti di backpropagation, detection raw-frame e confronto CNN classica (`10`, `11`, `12a`–`12g`).

### Approfondimenti Tecnici sulla Pipeline Puro Syn²Pre
- **[FLUSSO_PIPELINE_SYN2PRE.md](FLUSSO_PIPELINE_SYN2PRE.md)** — Schema end-to-end dei 7 passaggi dal frame originale al *trajectory reasoning*.
- **[PIPELINE_CONV_BBOX_RESOCONTO.md](PIPELINE_CONV_BBOX_RESOCONTO.md)** — Spiegazione della pipeline convoluzionale per il raffinamento delle bounding box (`Cue24`, `Conv-Sep`, `Conv-Heatmap`, `Conv-Side`, `Shadow-Gate`).
- **[SPIEGAZIONE_CONVOLUZIONE_SYN2PRE.md](SPIEGAZIONE_CONVOLUZIONE_SYN2PRE.md)** — Spiegazione intuitiva e matematica della convoluzione nativa in `BipolarOS` (trucco della bilancia a 2 testimoni opposti).

### Presentazioni (HTML 16:9 & Markdown)
- **[PRESENTAZIONE_4_5_MIN.md](docs/PRESENTAZIONE_4_5_MIN.md)** | **[HTML 16:9](docs/PRESENTAZIONE_4_5_MIN.html)** — Pitch rapido (8 slide, ~4:45 minuti).
- **[PRESENTAZIONE_10_MIN.md](docs/PRESENTAZIONE_10_MIN.md)** | **[HTML 16:9](docs/PRESENTAZIONE_10_MIN.html)** — Versione estesa (13 slide, ~10:00 minuti).
- **[PRESENTAZIONE_15_MIN_CHIARA.md](docs/PRESENTAZIONE_15_MIN_CHIARA.md)** | **[HTML 16:9](docs/PRESENTAZIONE_15_MIN_CHIARA.html)** — Versione divulgativa dettagliata **senza acronimi** (17 slide, ~15:30 minuti).

---

## Mappa dei Moduli Sperimentali e Risultati Chiave

| Modulo | Approccio | Obiettivo | Risultato Principale Verificato |
| :--- | :--- | :--- | :--- |
| **`01_trajectory_reasoning`** | Pure Syn²Pre | Ragionamento su traiettorie, occlusioni `None` e ponte end-to-end | `N=16.019` testimoni Train (`d-=116, d+=11`); su `Occ50` il Top-20 minADE resta stabile (`47,33 → 47,30 px`) |
| **`02_video_annotator`** | Pure Syn²Pre | Annotatore video 100% senza reti neurali (`educate`, `chunk`, `spectral`, `conv24`) | Suite di 18 test, benchmark multi-scena, calibrazione ombra e GUI web |
| **`03_vision_limits_diagnostics`** | Pure Syn²Pre | 7 esperimenti controllati sulle cause strutturali dei limiti visivi | Analisi spazi armonici/spettrali 2D e giustificazione dell'architettura ibrida |
| **`04_image_plus_fisher_experiment`** | Pure Syn²Pre | Educazione congiunta `Immagine + (Wavelet+Fisher+Sfera)` | **Doppia Sfera 1:1:** `AUROC = 85,0%`, `Acc 6-classi = 44,7%`, stress test `90,6%` (vs `11,5%` concat. diretta) |
| **`05_bbox_accuracy_experiments`** | Pure Syn²Pre | Raffinamento bbox, multi-sfera unitaria e feedback *back-to-box* | Regressore ombra (24 cue): `IoU 0.536 → 0.705` (**`−53%`** errore centro); Quadrupla Sfera `AUROC = 87,3%` |
| **`06_conv_bbox_refinement`** | Pure Syn²Pre | Convoluzione nativa `BipolarOS` (`Conv-Sep`, `Conv-Heatmap`, `Conv-Side`, `Shadow-Gate`) | **Shadow-Gate + Consenso:** `IoU = 0.6473`, `IoU ≥ 0.50 = 89,9%` (`90,5%` senza consenso) su scene unseen |
| **`07_rgb_plus_spectral_video_annotation`** | Pure Syn²Pre | Bilanciamento `RGB + Fourier–Mellin + Wavelet + Zernike + Fisher` | Budget parametrico esplicito e benchmark end-to-end su `little/video0`, `nexus/video5`, `quad/video2` |
| **`08_full_frame_object_discovery`** | Pure Syn²Pre | Scoperta oggetti dal frame intero senza `SharpChange` né pre-box | Confronto griglia densa `16×16` vs scansione *sliding-window* `RGB + FM + WS + Fisher` |
| **`09_option1_vs_option2_pipeline`** | Ibrido vs Pure | Confronto end-to-end `YOLO11n + ByteKalman + Syn²Pre` vs `Pure Syn²Pre` | **Opzione 1 (YOLO11n FT):** `F1@0.30 = 25,8%`, `Class Acc = 90,2%`, `30,6 FPS` (vs Opz. 2: `21,2%`, `53,6%`, `0,3 FPS`) |
| **`10_backprop_kernel_learning`** | NumPy Backprop + `BipolarOS` | Apprendimento kernel `3×3` su crop/proposte con export esatto `BipolarOS` | `Backprop_4Ch`: **`AUROC = 92,4%`** (`Obj-F1 = 82,5%`); `BP-BBox + Cue24`: **`IoU = 0.6417`**; video `F1 = 53,1%` |
| **`11_raw_frame_backprop_detection`** | NumPy Backprop + `BipolarOS` | Detection FCN single-shot su frame RGB grezzi (zero pre-detection) | `Backprop_1L`: `AUROC = 85,8%`, `F1@0.30 = 13,6%` (vs `Sobel` fisso `50,1%` / `0,7%`); `2L FCN`: `IoU = 0.468`, `341 ms` |
| **`12_classic_cnn_baseline`** | PyTorch GPU (`BipolarOS`-compat vs `ReLU`) | Scaling, reduction FP (`OHEM`), kernel `5×5`/`7×7`, `TempDiff`, ombre Retinex, spettrale e *full fusion* | **`T1 + Shadow`:** `Syn²Pre F1 = 0.4918` (`AUROC 0.9419`) vs `ReLU F1 = 0.5274`; **`S2`/`F1` (Spettrale + TD + Shadow):** `Syn²Pre` picco **`AUROC = 0.9560`** (`0.9534` OHEM, `F1 = 0.4778` @`0.68`) |

> **Confine metodologico:**
> - **100% Pure `Syn²Pre` (zero librerie neurali, zero backpropagation):** moduli `01`–`08` e ramo *Opzione 2* in `09`.
> - **Ibrido Backpropagation analitica pura NumPy + export esatto in `BipolarOS`:** moduli `10` e `11` (`max_err ≈ 10⁻¹⁶–10⁻¹⁵`, zero `torch`/`tf`/`sklearn`).
> - **Ablazioni controllate GPU (PyTorch):** modulo `12` (`tanh`/`sigmoid` + `BN` folded + `MaxPool` vs `CNN ReLU`).

### Dettaglio Recente — `12_classic_cnn_baseline` (Spettrale & Full Fusion)
Oltre agli esperimenti `12a`–`12g` documentati in [DOCUMENTAZIONE_ESPERIMENTI_10_11_12.md](DOCUMENTAZIONE_ESPERIMENTI_10_11_12.md), sono stati aggiunti due esperimenti a `6–7` canali con bande spettrali (`S_low`, `S_mid`, `S_high`, tagli `f1=0.015`, `f2=0.08`):

- **`run_spectral_experiment.py`** ([spectral_experiment_results.json](12_classic_cnn_baseline/results/spectral_experiment_results.json)):
  - `S1_Syn2Pre_RGB_Spec` (`6 ch`, `sigmoid`, `66.949` param.): `AUROC = 0.9170` (`0.9232` pre-OHEM), `F1 = 0.2857` (`@0.50`).
  - `S2_Syn2Pre_RGB_TD_Spec` (`7 ch`, `sigmoid`, `67.237` param.): **`AUROC = 0.9478`** (`0.9502` pre-OHEM), **`F1 = 0.4828`** (`@0.60`), `TP=49, FP=51`, `8,37 ms/frame`.
  - `S3_ReLU_RGB_TD_Spec` (`7 ch`, `relu`, `67.237` param.): `AUROC = 0.9324` pre-OHEM, `F1 = 0.3725` pre-OHEM (`@0.60`).
- **`run_full_fusion_experiment.py`** ([full_fusion_experiment_results.json](12_classic_cnn_baseline/results/full_fusion_experiment_results.json)) — `RGB + TempDiff + Spettrale + Retinex (σ=25, str=0.75)`:
  - **`F1_Syn2Pre_FullFusion`** (`7 ch`, `sigmoid`, `67.237` param.): **`AUROC = 0.9534`** (`0.9560` pre-OHEM), **`F1 = 0.4778`** (`@0.68`, `TP=43, FP=34, Prec=55,8%, IoU=0.4752`), `9,39 ms/frame`.
  - `F2_ReLU_FullFusion` (`7 ch`, `relu`, `67.237` param.): `AUROC = 0.8994` (`0.9149` pre-OHEM), `F1 = 0.4408` (`@0.50`, `TP=54, FP=88`).

---

## Struttura del Progetto

```text
progetti/syn2pre_sdd_project/
├── README.md                                  # Questa guida
├── DOCUMENTAZIONE_ESPERIMENTI_10_11_12.md     # Report completo Exp 10, 11 e 12 (12a–12g)
├── FLUSSO_PIPELINE_SYN2PRE.md                 # Flusso end-to-end dei 7 passaggi
├── PIPELINE_CONV_BBOX_RESOCONTO.md            # Pipeline convoluzionale per le bounding box
├── SPIEGAZIONE_CONVOLUZIONE_SYN2PRE.md        # Spiegazione della convoluzione in BipolarOS
├── docs/
│   ├── RESOCONTO_DOCENTE_SYN2PRE_SDD.{html,pdf}
│   ├── ARTICOLO_CONCLUSIONI_SYN2PRE_SDD.{html,pdf}
│   ├── DOCUMENTAZIONE_COMPLETA.{md,tex,pdf}
│   ├── PRESENTAZIONE_4_5_MIN.{md,html}
│   ├── PRESENTAZIONE_10_MIN.{md,html}
│   ├── PRESENTAZIONE_15_MIN_CHIARA.{md,html}
│   ├── fig_bw_vs_wb_intuition.png
│   └── build_presentation_html.py
├── 01_trajectory_reasoning/                   # Traiettorie, occlusioni None e ponte end-to-end
│   ├── run_pipeline.py / syn2pre.py / syn2pre_video_gui.py / shadow_gated_traj_web_gui.py
│   ├── Report_SDD_Syn2Pre.md / Slides_SDD_Syn2Pre.{md,html}
│   ├── auto_annotations/ / auto_annotations_conv/ / auto_annotations_conv24/
│   └── src/ / results/ / figures/
├── 02_video_annotator/                        # Annotatore video 100% pure Syn²Pre + suite GUI/test
│   ├── educate*.py / annotate_*.py / calibrate_*.py / evaluate.py / validate_strict_v2.py
│   ├── run_*.py / annotator_gui.py / web_gui.py / chunk_web_viewer.py / conv*_web_gui.py
│   └── src/ / tests/ (18 test) / checkpoints/ / results/
├── 03_vision_limits_diagnostics/              # 7 esperimenti diagnostici sui limiti visivi
│   ├── run_all_experiments.py / RESOCONTO_LIMITI_SYN2PRE_IMMAGINI.md
│   └── diagnostics/ / results/ / figures/
├── 04_image_plus_fisher_experiment/           # Educazione congiunta su Doppia Sfera (Immagine + Fisher)
│   ├── run_experiment.py / web_gui.py / README.md
│   └── results/ / figures/
├── 05_bbox_accuracy_experiments/              # Regressore ombra 24 cue, multi-sfera e back-to-box
│   ├── run_bbox_experiments.py / run_multiscale_64_experiment.py / README.md
│   └── results/ / figures/
├── 06_conv_bbox_refinement/                   # Conv-Sep, Conv-Heatmap, Conv-Side, Shadow-Gate
│   ├── run_conv_bbox_experiments.py / run_conv_bbox_v2.py / compare_4_vs_24vid.py / README.md
│   └── results/ / figures/
├── 07_rgb_plus_spectral_video_annotation/     # RGB + filtri spettrali + budget parametri
│   ├── run_experiment.py / REPORT_RGB_PLUS_SPECTRAL_VIDEO_ANNOTATION.md / README.md
│   └── annotations/ / results/ / figures/
├── 08_full_frame_object_discovery/            # Scoperta oggetti dal frame intero senza pre-box
│   ├── run_experiment.py / REPORT_FULL_FRAME_OBJECT_DISCOVERY.md / README.md
│   └── results/ / figures/
├── 09_option1_vs_option2_pipeline/            # Confronto YOLO11n+Syn²Pre vs 100% Pure Syn²Pre
│   ├── run_comparison.py / option1_pipeline.py / option2_pipeline.py / train_yolo.py
│   ├── REPORT_OPTION1_VS_OPTION2.md
│   └── annotations/ / weights/ / yolo_runs/ / yolo_sdd_dataset/ / results/ / figures/
├── 10_backprop_kernel_learning/               # Backprop puro NumPy su crop/bbox + export BipolarOS
│   ├── backprop_kernels.py / run_experiment.py / README.md
│   └── results/ / figures/
├── 11_raw_frame_backprop_detection/           # Detection FCN single-shot + GUI video live (:8808)
│   ├── fcn_backprop.py / run_experiment.py / learned_kernels_web_gui.py / README.md
│   └── results/ / figures/
└── 12_classic_cnn_baseline/                   # Ablazioni GPU PyTorch (ReLU vs Syn²Pre compat.)
    ├── run_cnn_baseline.py / run_scaled_syn2pre_cnn.py / run_fp_reduction_ablation.py
    ├── run_large_kernel_ablation.py / run_temporal_diff_experiment.py / run_cnn_relu_tempdiff.py
    ├── run_shadow_protocol_experiment.py / run_spectral_experiment.py / run_full_fusion_experiment.py
    ├── export_gui_cache.py
    └── results/ (*.json, *.pt)
```

---

## Comandi Rapidi (dalla root del workspace)

```powershell
# --- Documentazione ---
# Rigenerare le presentazioni HTML dopo modifiche al Markdown
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\docs\build_presentation_html.py

# --- Verifiche & Test ---
# Verificare tutti i 27 artefatti di 01_trajectory_reasoning
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\01_trajectory_reasoning\run_pipeline.py --verify-only

# Eseguire la suite dei 18 test di 02_video_annotator
C:\Users\dciam\anaconda3\python.exe -m unittest discover -s progetti\syn2pre_sdd_project\02_video_annotator\tests -v

# --- GUI Web Interattive ---
# GUI End-to-End (Auto Annotator vs Oracolo GT)
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\01_trajectory_reasoning\syn2pre_video_gui.py --port 8765

# Visualizzatore chunk + spettrale di 02_video_annotator
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\02_video_annotator\chunk_web_viewer.py --port 8795

# GUI Doppia Sfera (Esperimento 04)
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\04_image_plus_fisher_experiment\web_gui.py --port 8798

# GUI Video Live con inferenza GPU e kernel appresi (Esperimenti 10, 11 e 12)
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\11_raw_frame_backprop_detection\learned_kernels_web_gui.py

# --- Esecuzione Esperimenti Principali ---
C:\Users\dciam\anaconda3\python.exe -u progetti\syn2pre_sdd_project\03_vision_limits_diagnostics\run_all_experiments.py
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\04_image_plus_fisher_experiment\run_experiment.py
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\05_bbox_accuracy_experiments\run_bbox_experiments.py
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\06_conv_bbox_refinement\run_conv_bbox_v2.py
C:\Users\dciam\anaconda3\python.exe -u progetti\syn2pre_sdd_project\07_rgb_plus_spectral_video_annotation\run_experiment.py
C:\Users\dciam\anaconda3\python.exe -u progetti\syn2pre_sdd_project\08_full_frame_object_discovery\run_experiment.py
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\10_backprop_kernel_learning\run_experiment.py
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\11_raw_frame_backprop_detection\run_experiment.py
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\12_classic_cnn_baseline\run_full_fusion_experiment.py
```
