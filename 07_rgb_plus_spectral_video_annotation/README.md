# Esperimento 07 — Video Annotation con Immagine RGB + Filtri Spettrali

Esperimento 100% puro **Syn²Pre (`BipolarOS`)** senza reti neurali che misura:
1. **Esattamente quanti parametri** entrano in Syn²Pre (`d_minus` per testimone + parametri totali di tabella/z-score/Fisher);
2. **Quale combinazione** tra pixel RGB (`16×16×3`, `8×8×3`) e filtri spettrali analitici (**Fourier–Mellin 2D**, **Wavelet Scattering 2D**, **Zernike**, **Fisher**) funziona meglio su ritagli reali SDD mai visti;
3. **Performance end-to-end di video annotation** (`annotations.txt` 10 colonne) su `little/video0`, `nexus/video5` e `quad/video2`.

- Report completo: **[REPORT_RGB_PLUS_SPECTRAL_VIDEO_ANNOTATION.md](REPORT_RGB_PLUS_SPECTRAL_VIDEO_ANNOTATION.md)**
- Dati completi: `results/experiment_results.json`
- Figure: `figures/fig01_params_and_crop_accuracy.png`, `figures/fig02_rgb_weight_sweep_and_color_robustness.png`, `figures/fig03_video_annotation_benchmark.png`

## Riproduzione

```powershell
C:\Users\dciam\anaconda3\python.exe -u progetti\syn2pre_sdd_project\07_rgb_plus_spectral_video_annotation\run_experiment.py
```
