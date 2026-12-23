# Syn²Pre Vision Limits — Suite Diagnostica Riproducibile

Sottocartella dedicata agli esperimenti controllati che dimostrano, con metodologie scientifiche standard (100% puro kernel `synpre`, zero librerie neurali), i limiti strutturali di Syn²Pre sulle immagini naturali dello Stanford Drone Dataset (SDD).

## Struttura

```text
progetti/syn2pre_vision_limits/
├── RESOCONTO_LIMITI_SYN2PRE_IMMAGINI.md  # Resoconto dettagliato e intuitivo in italiano
├── run_all_experiments.py                # Esegue tutti e 6 gli esperimenti in sequenza
├── diagnostics/
│   ├── data_loader.py                    # Estrazione/cache crop SDD reali (train vs unseen test)
│   ├── exp01_dimensionality.py           # Maledizione dimensionalità & concentrazione distanze
│   ├── exp02_invariance.py               # Stress test traslazione, rotazione, scala, sfondo, colore
│   ├── exp03_ablation_shortcuts.py       # Ablation & "test degli occhi bendati" (solo taglia box)
│   ├── exp04_pr_geometry.py              # Curve PR complete, calibrazione ECE & overlap PCA
│   ├── exp05_error_anatomy.py            # Anatomia errori stile TIDE & cecità oggetti fermi
│   └── exp06_scaling_pareto.py           # Latenza O(W·D), scaling 75% SDD & Pareto vs Lineare/HOG
├── results/                              # Output JSON di tutti gli esperimenti
└── figures/                              # 6 grafici ad alta risoluzione (fig01..fig06)
```

## Riesecuzione completa

```powershell
C:\Users\dciam\anaconda3\python.exe -u progetti\syn2pre_vision_limits\run_all_experiments.py
```
