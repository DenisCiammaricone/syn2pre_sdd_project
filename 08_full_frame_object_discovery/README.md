# Esperimento 08 — Scoperta di Oggetti dal Frame Intero in Syn²Pre Puro

Esperimento **100% pure Syn²Pre (`BipolarOS`)**, **zero bounding box in partenza**, **zero `SharpChangeProposalEngine`**, **zero reti neurali**:
- **Approccio A:** frame intero (`64×64×3` RGB + FM + Wavelet) → griglia densa `16×16` di occupazione;
- **Approccio B:** scansione densa *sliding-window* regolare sull'intero frame con `RGB + Fourier–Mellin + Wavelet + Fisher` → heatmap e bounding box estratti.

- Report completo: **[REPORT_FULL_FRAME_OBJECT_DISCOVERY.md](REPORT_FULL_FRAME_OBJECT_DISCOVERY.md)**
- Dati completi: `results/experiment_results.json`
- Figure: `figures/fig01_approach_comparison.png`, `figures/fig02_visual_discovery_maps.png`, `figures/fig03_parameter_budget.png`

## Riproduzione

```powershell
C:\Users\dciam\anaconda3\python.exe -u progetti\syn2pre_sdd_project\08_full_frame_object_discovery\run_experiment.py
```
