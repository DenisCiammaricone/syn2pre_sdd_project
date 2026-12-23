# Esperimento 04 — Educazione Congiunta `Immagine Classica` + `Onde Localizzate + Fisher + Sfera Unitaria`

Questo modulo introduce un esperimento controllato in **100% puro Syn²Pre (`BipolarOS` + `Instruction`, zero reti neurali)** che confronta, sugli **stessi identici 439 testimoni** e sullo stesso split rigoroso per scena dello **Stanford Drone Dataset (SDD)**:

1. **Solo Immagine Classica (`only_image`)** — Pixel RGB `16×16×3` (`768` coordinate su SDD reale; `24×24×3 = 1728` sullo Stress Test) standardizzati z-score.
2. **Solo Onde Localizzate + Fisher + Sfera Unitaria (`only_fisher_sphere`)** — Trasformata Wavelet Log-Scattering 2D di Mallat (`J=3` scale, `L=6` orientamenti, ordini 0–1–2 → `81` descrittori) proiettata nel sottospazio discriminante lineare chiuso di Fisher (1936, `6` coordinate per le 7 classi SDD) e normalizzata `L2` sulla sfera unitaria (`‖z‖₂ = 1`).
3. **Educazione Congiunta Diretta (`joint_raw_concat`)** — Concatenazione diretta `[Immagine Classica std, Onde+Fisher+Sfera]` (`768 + 6 = 774` coordinate) dentro ciascun testimone `BipolarOS`.
4. **Educazione Congiunta Bilanciata 1:1 su Doppia Sfera (`joint_balanced_sphere`)** — Entrambi i blocchi vengono proiettati sulla propria sfera unitaria `L2` e affiancati con pari budget energetico `[1/√2 · Immagine_Sfera, 1/√2 · (Onde+Fisher+Sfera)]` (vettore totale ancora sulla sfera unitaria `‖v‖₂ = 1`).

---

## Risultati Principali

| Regime di Educazione in `BipolarOS` | Dim. `minus` | SDD Reale Unseen: AUROC Ogg./Sfondo | SDD Reale Unseen: F1 Ogg./Sfondo | SDD Reale Unseen: **Acc. 6 Classi** | SDD Reale Unseen: **Macro-F1** | Stress Test: **Media 9 Perturbazioni** |
|---|---:|---:|---:|---:|---:|---:|
| **1. Solo Immagine Classica** | 768 | 68,9% | 76,1% | **11,9%** | 10,9% | **37,4%** *(+6px: 21,7%)* |
| **2. Solo Onde Localizzate + Fisher + Sfera** | 6 | 81,6% | 78,6% | **44,0%** | 35,4% | **90,7%** *(+6px: 100,0%)* |
| **3. Congiunto Diretto (Concatenazione)** | 774 | 69,6% | 75,8% | **11,5%** | 10,6% | **37,8%** *(+6px: 21,7%)* |
| **4. Congiunto Bilanciato 1:1 (Doppia Sfera)** | 774 | **85,0%** | **79,7%** | **44,7%** | **35,9%** | **90,6%** *(+6px: 100,0%)* |

### Cosa dimostra l'esperimento
1. **Perché la concatenazione diretta fallisce (`11,5%`)**: poiché Syn²Pre somma gli scarti quadratici su tutte le coordinate (`E = E_immagine + E_fisher`), i `768` pixel standardizzati generano un'energia media di **`163,49`** contro **`1,37`** dei `6` assi unitari di Fisher (**il `98,15%` dell'energia totale proviene dai pixel!**), soffocando completamente l'informazione invariante di forma.
2. **Perché il Congiunto Bilanciato su Doppia Sfera crea sinergia (`85,0%` AUROC, `44,7%` 6-classi, picco `51,4%` ad `α = 0,25`)**: normalizzando anche il blocco immagine sulla sfera unitaria `L2` (eliminando l'esplosione della norma dovuta a contrasto ed esposizione) e bilanciando l'energia con `Onde + Fisher + Sfera`, i due domini collaborano: la texture/contrasto globale su sfera migliora la separazione oggetto/sfondo (`+3,4` punti AUROC rispetto a solo Fisher) e la distinzione `Pedestrian` / `Car`, mentre sotto traslazioni (`+6px`, `+8px`) e rotazioni (`45°`, `90°`) la distanza del blocco pixel diventa quasi uniforme verso tutti i testimoni lasciando guidare la decisione dalla componente invariante di Fisher (**`90,6%`** sullo stress test!).
3. **Interrogazioni parziali native (`None`)**: la singola tabella congiunta `BipolarOS` può essere interrogata a tempo di test anche mascherando con `None` tutti i `768` pixel (recuperando esattamente il `44,0%` di solo Fisher e ricostruendo il prototipo visivo `16×16×3`) oppure mascherando con `None` i `6` assi di Fisher (`38,0%`, ricostruendo le coordinate di Fisher dai soli pixel).

---

## Comandi di Esecuzione (dalla root del workspace)

```powershell
# 1. Rieseguire l'intero esperimento e rigenerare JSON, cache .npz e grafico PNG
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_SDD_project\04_image_plus_fisher_experiment\run_experiment.py

# 2. Avviare la GUI Web interattiva (apre automaticamente http://127.0.0.1:8798/)
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_SDD_project\04_image_plus_fisher_experiment\web_gui.py --port 8798
```
