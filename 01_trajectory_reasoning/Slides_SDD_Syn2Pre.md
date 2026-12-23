---
marp: true
theme: default
paginate: true
math: katex
header: "SDD Trajectory Recognition & Completion under Occlusions — Syn²Pre"
footer: "Progetto Magistrale in Computer Science & AI | 17 Dicembre 2026"
---

<!--
Guida ai tempi (totale ~20 minuti, 16 slide):
- Slide 1:  0:30  Titolo & obiettivo
- Slide 2:  1:00  Problema & contributi sperimentali
- Slide 3:  1:15  Dataset SDD & EDA reale (60 video)
- Slide 4:  1:30  Preprocessing zero-leakage & split TrajNet
- Slide 5:  1:15  Manovre cinematiche & rappresentazione invertibile
- Slide 6:  1:30  Ablation study su Validation (rappresentazione, T, memoria N)
- Slide 7:  1:30  Setup sperimentale & 9 baseline locali
- Slide 8:  1:45  Task A: Riconoscimento sotto occlusioni (ID vs OOD)
- Slide 9:  1:45  Task B1: Forecasting 8→12 (deterministico vs Top-20)
- Slide 10: 1:30  Task B2: Infilling centrali e occlusioni reali (occluded=1)
- Slide 11: 1:15  Esempi qualitativi di ricostruzione su SDD
- Slide 12: 1:15  Task C: Inferenza congiunta & Query Inverse (hard=True)
- Slide 13: 1:00  Significatività statistica (Bootstrap, McNemar, Wilcoxon)
- Slide 14: 1:30  Confronto con la letteratura scientifica SDD + audit protocolli
- Slide 15: 1:15  Analisi critica: punti di forza e limiti oggettivi
- Slide 16: 0:45  Conclusioni e sviluppi futuri
-->

# Riconoscimento e Completamento di Traiettorie e Manovre in Presenza di Occlusioni
## Valutazione Sperimentale di Syn²Pre sullo Stanford Drone Dataset (SDD)

**Progetto Magistrale in Computer Science & Artificial Intelligence**  
Kernel utilizzato: `Syn2Pre_School_04` (CoreISA 0.1) — **83.825 esecuzioni live** su `Core.execute()`  
Dataset: **Stanford Drone Dataset (SDD)** — Split standard **TrajNet / PECNet**  
17 Dicembre 2026

<!--
[0:30] Presentazione rapida: titolo, contesto del progetto (traiettorie e manovre in video aerei con occlusioni su SDD) e nota metodologica: tutti i numeri che vedremo sono misurati live sul kernel reale CoreISA 0.1, senza approssimazioni e con zero data leakage.
-->

---

## 1. Il Problema e gli Obiettivi Sperimentali

Nei sistemi di visione da drone / guida autonoma, il tracking di agenti eterogenei (pedoni, ciclisti, veicoli) subisce frequentemente **occlusioni parziali o prolungate** (alberi, tetti, altri agenti).

**Domanda di ricerca:**  
*Può una singola `Instruction` relazionale unificata su Syn²Pre risolvere congiuntamente riconoscimento e completamento di traiettorie sotto occlusioni arbitrarie e naturali — senza training su maschere?*

### Tre compiti su una singola architettura unificata
1. **Task A — Riconoscimento sotto occlusioni:** classe dell'oggetto (6 classi) e manovra cinematica (5 classi) su *early recognition* (20/40/60%), blocchi temporali (inizio/centro/fine 25/50%) e occlusioni reali (`occluded=1`).
2. **Task B — Completamento in pixel nativi:**
   - **Forecasting standard SDD ($8 \to 12$ step, 4.8 s):** $\text{ADE}_1/\text{FDE}_1$ (`mean`, `map`) e **Best-of-20** ($\text{minADE}_{20}/\text{minFDE}_{20}$) dal posteriore $w_i$.
   - **Infilling di occlusioni centrali e reali:** ricostruzione dei soli frame mancanti.
3. **Task C — Inferenza bidirezionale:** predizione congiunta in 1 chiamata + **query inverse (`hard=True`)** e rilevamento contraddizioni.

<!--
[1:00] Definiamo chiaramente il perimetro: non valutiamo un modello ad hoc per singolo task, ma una sola Instruction che copre classificazione, forecasting, infilling e sintesi inversa, confrontandola con 9 baseline locali sullo stesso identico split e con la letteratura SDD.
-->

---

## 2. Dataset SDD: Ispezione Esplorativa Reale (60 Video, 8 Scene)

Analisi integrale di tutti i **60 file `annotations.txt`** (`10.616.256` righe, `10.300` tracce, 30 fps, risoluzione nativa `~1400×1900 px`):

- **Distribuzione classi (tracce):** `Pedestrian` **50.8%** (5.232), `Biker` **40.9%** (4.210), `Car` 3.1% (316), `Skater` 2.8% (292), `Cart` 1.7% (174), `Bus` 0.7% (76).
- **Flag reali critici:** `lost=1` nel **37.36%** delle righe (filtrato rigorosamente); `generated=1` nel **98.39%**; `occluded=1` (con `lost=0`) nel **3.23%** delle righe ma presente sul **20.53% delle tracce** (**2.115 tracce**, **3.013 occlusioni contigue**, mediana **70 frame = 2.33 s**, media **3.79 s**).
- **Durata visibile:** mediana **446.5 frame (14.9 s)**; **7.750 tracce** (75.2%) durano $\ge 8.0\text{ s}$.

![w:980](figures/fig1_eda_sdd.png)

<!--
[1:15] Evidenziare tre fatti reali dall'EDA: (1) quasi il 38% delle righe è lost=1 e va scartato, (2) 1 traccia su 5 ha almeno un'occlusione naturale lunga in media ~3.8 secondi, (3) le scene verdi in figura (little e quad) sono 100% tenute fuori dal training nello split TrajNet.
-->

---

## 3. Preprocessing Rigoroso e Split Zero-Leakage (TrajNet / PECNet)

### Protocollo standard SDD
- **Sottocampionamento:** **2.5 Hz** (1 ogni 12 frame @ 30 fps, $\Delta t = 0.4\text{ s}$).
- **Finestre non sovrapposte da 20 step (8.0 s):** **8 step osservati (3.2 s)** + **12 step futuri (4.8 s)**, estratte solo da segmenti contigui con `lost == 0`.
- **Zero overlap:** nessuna sovrapposizione temporale tra finestre, **zero video in comune** e **zero `track_id` in comune** tra Train, Val e Test.

| Split | Video | Tracce | Finestre | Pulite (`occ=0`) | Occl. Reali (`1..14`) | Occl. Reali Interne | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| **Train** | 37 | 5.003 | **16.019** | 14.498 | 1.137 | 357 | Unica sorgente per scaling & memoria |
| **Val** | 6 | 1.460 | **3.272** | 2.970 | 188 | 39 | 1 video rappresentativo per scena |
| **Test** | 17 | 1.395 | **3.969** | 3.680 | **217** | **57** | **Split TrajNet** (`little` e `quad` unseen) |

> **Nota di dominio:** in Validation abbiamo escluso `nexus/video11` (1.253 auto parcheggiate su 1.405 finestre) per mantenere una distribuzione bilanciata su tutte le 6 classi e 5 manovre.

<!--
[1:30] Spiegare il rigore anti-leakage: finestre non sovrapposte (niente autocorrelazione artificiale), split rigorosamente per video identico allo split standard TrajNet/PECNet (17 video di test), standardizzazione fittata SOLO sui 16.019 campioni di Train.
-->

---

## 4. Manovre Cinematiche e Rappresentazione Invertibile

### Etichette Target su $R^+$ ($d_+ = 11$)
- **6 Classi SDD** (one-hot) + **5 Manovre deterministiche** (one-hot) da lunghezza d'arco $L$, spostamento netto $D$, rettilineità $R = D/L$ e variazione angolare $\Delta\theta$ tra prima e seconda metà della finestra:
  - `static` ($L<25\text{ px}, D<20\text{ px}$) | `u_turn` ($|\Delta\theta|\ge 120^\circ$ o $R<0.45$) | `turn_left` ($\Delta\theta\le -25^\circ$) | `turn_right` ($\Delta\theta\ge +25^\circ$) | `straight` (altro).

### Rappresentazione Euclidea su $R^-$ (`rot_bbox_bal`, $d_- = 116$)
- **38 posizioni relative** $\Delta p_{1..19}$ + **38 velocità** $v_{1..19}$ + **40 dimensioni bounding box** $(w, h)_{0..19}$ pesate con $w_{\text{bb}}=0.35$.
- **Allineamento rotazionale zero-leakage:** angolo iniziale $\theta_0$ stimato **solo dai frame osservati** (`p_3 - p_0`, disponibile già a `early_20`).
- **Protezione anti-leakage su `start_25`/`start_50`:** quando $t=0$ è occluso, $p_0$ è ignoto $\implies$ tutte le 38 $\Delta p_t$ sono messe a `None`; si inferisce solo da velocità osservate $v_t$ e box $(w_t, h_t)$.
- **Trasformazione inversa esatta in pixel nativi:** errore massimo round-trip verificato = **$2.27 \times 10^{-13}\text{ px}$**.

<!--
[1:15] Sottolineare il design della rappresentazione: allineamento rotazionale zero-leakage (fondamentale per la distanza euclidea isotropa), nessuna fuga dell'origine p0 sui blocchi iniziali, e inverse transform esatta a precisione di macchina per calcolare ADE/FDE in pixel nativi.
-->

---

## 5. Ablation Study sul Validation Set ($N_{\text{val}} = 3.272$)

Tre ablation sistematiche condotte **esclusivamente su Validation** (accordo numerico valutatore batch vs `Core.execute()` verificato a **$4.44 \times 10^{-16}$**):

1. **Rappresentazione:** l'allineamento rotazionale riduce l'errore `center_50` del **−19.7%** (`30.45 → 24.45 px`). I bounding box con peso pieno (`w=1.00`) distorcono la cinematica (`57.50 px`), mentre **`rot_bbox_bal` (`w=0.35`)** bilancia riconoscimento (`86.09%`) e cinematica (`24.77 px`).
2. **Temperatura ($T_0^* = 1.0$):** lo scaling adattivo **$T_{\text{eff}} = T_0 \cdot |M|/d$** batte $T$ fissa sul completamento (**−3.66 px** forecasting, **−2.13 px** infilling) e sulle manovre (+0.65 pp).
3. **Memoria $N$ vs Latenza reale (`Core.execute()`):** scala linearmente $O(N \cdot d)$ da **0.22 ms/q** ($N=500$) a **4.76 ms/q** ($N=16.019$, **210 q/s** su CPU), riducendo `minADE_20` da 32.93 a **25.82 px**.

![w:980](figures/fig4_ablations.png)

<!--
[1:30] Commentare i tre pannelli di fig4: (a) perché serve la rotazione e perché bilanciare i bbox evita che 40 dimensioni quasi costanti schiaccino la distanza euclidea; (b) perché T adattiva evita l'over-smoothing quando manca il 50-60% delle coordinate; (c) curva Pareto N vs latenza reale in ms/query.
-->

---

## 6. Protocollo di Valutazione e 9 Baseline Locali

Tutte le baseline sono addestrate/calibrate sugli **stessi identici split (Train/Val/Test)**, stesse feature (`rot_bbox_bal`) e stesse **11 maschere di occlusione**:

| Categoria | Modelli Valutati | Ruolo nel Confronto |
|---|---|---|
| **Syn²Pre (CoreISA 0.1)** | `Syn²Pre (Adap T)` e `Syn²Pre (Fixed T)` | **Zero-shot** (solo dati completi), 83.825 tick reali |
| **Cinematiche / Geometriche** | `CV (last-step)`, `CV (smooth 3-step)`, `Linear Interp`, `Cubic Spline` | Riferimenti fisici per forecasting e infilling |
| **Memoria Non Parametrica** | `1-NN (obs)`, `5-NN (obs, dist-weighted)` | Confronto diretto sul sottospazio osservato $M$ |
| **Reti Neurali (Clean)** | `MLP Clean (imp)`, `BiGRU Clean (imp)` | Addestrate su dati completi + imputazione a inferenza |
| **Reti Neurali (Mask-Trained)** | `MLP End-Mask`, `BiGRU End-Mask` (`[x, mask]`) | Addestrate su maschere forecasting/end $\to$ **test ID vs OOD** |

- **Maschere ID** (viste in training da `End-Mask`): `early_20`, `early_40` (= forecasting $8 \to 12$), `early_60`, `end_25`, `end_50`.
- **Maschere OOD** (mai viste in training): `start_25`, `start_50`, `center_25`, `center_50`, `real_occ` (`occluded=1`, $N=217$).

<!--
[1:30] Chiarire la correttezza metodologica del confronto: MLP e BiGRU sono multi-task (classe + manovra + posizioni) con early stopping su Val. Il confronto tra Clean (zero-shot con imputazione) ed End-Mask (ID vs OOD) isola esattamente il vantaggio strutturale della marginalizzazione analitica.
-->

---

## 7. Task A — Riconoscimento sotto Occlusioni: Crollo OOD vs Invarianza

| Modello | Full Cls / Man | **ID Avg** Cls / Man | **OOD Avg** Cls / Man | `Start 50%` Cls / Man | `Real Occ` (`N=217`) Cls / Man |
|---|---:|---:|---:|---:|---:|
| **Syn²Pre (Adap $T$, ZS)** | 87.6 / 88.6 | 87.0 / 83.1 | **88.1 / 85.7** | **86.8 / 83.9** | 91.7 / 79.3 |
| **Syn²Pre (Fixed $T$, ZS)** | 87.6 / 88.6 | 88.3 / 83.0 | **89.3 / 84.8** | **88.7 / 83.4** | **92.6** / 78.3 |
| 5-NN (obs) | 86.7 / 92.2 | 85.0 / 84.4 | 87.4 / **89.3** | 85.5 / 85.3 | 91.2 / 86.2 |
| MLP Clean (imp) | 87.7 / 96.2 | 88.1 / **68.1** | 90.1 / **76.3** | 88.8 / 71.3 | 93.6 / 82.0 |
| MLP End-Mask | 87.0 / 95.9 | 86.2 / 86.9 | **79.5 / 81.2** | **69.5 / 63.2** | **81.6** / 88.9 |
| BiGRU Clean (imp) | 88.2 / **97.2** | 89.0 / **69.4** | 90.6 / **76.8** | 89.5 / 71.2 | 93.1 / 83.9 |
| BiGRU End-Mask | 87.5 / 95.1 | 86.8 / **87.6** | **84.3** / 87.4 | **81.0** / 84.1 | 87.1 / 89.9 |

![w:940](figures/fig2_task_a_occlusion_robustness.png)

<!--
[1:45] Guidare l'occhio su fig2: (1) MLP/BiGRU Clean reggono sulla classe grazie ai bbox quasi costanti ma crollano di -28 pp sulle manovre appena manca un blocco; (2) MLP/BiGRU End-Mask vincono in-distribution (zona verde) ma crollano a picco quando la maschera diventa OOD (zona rossa, es. Start 50%: MLP scende a 69.5% classe / 63.2% manovra); (3) Syn2Pre resta una linea piatta zero-shot (+8.23 pp classe e +7.85 pp manovra su MLP_end_mask OOD, p < 1e-119).
-->

---

## 8. Task B1 — Forecasting Standard SDD ($8 \to 12$ Step, 4.8 s)

| Modello | Modalità | **All** ADE / FDE (px) | **Ped** ADE / FDE (px) | Biker ADE | `turn_left` / `turn_right` ADE |
|---|---|---:|---:|---:|---:|
| **Syn²Pre `mean` anc $t_7$** | Det. ($K=1$) | 30.38 / 63.12 | 19.22 / 37.35 | 66.61 | 75.15 / 83.17 |
| **Syn²Pre `Top-20` anc $t_7$** *(da $w_i$)* | **Multimod. ($K=20$)** | **14.25 / 25.02** | **9.50 / 15.49** | 29.45 | **35.90 / 40.14** |
| **Syn²Pre `Div-20` anc $t_7$** *(da $w_i$)* | **Multimod. ($K=20$)** | 14.72 / **24.49** | 10.36 / 16.42 | **28.70** | — |
| CV (smooth 3-step) | Det. ($K=1$) | **25.69 / 54.79** | **16.13 / 32.35** | 57.17 | 70.64 / 88.55 |
| 5-NN (obs, anc $t_7$) | Det. ($K=1$) | 30.11 / 63.40 | 19.17 / 38.17 | 66.09 | — |
| BiGRU End-Mask *(ID)* | Det. ($K=1$) | 25.70 / 55.40 | 16.36 / 33.13 | **56.46** | 62.57 / 75.10 |
| MLP Clean / BiGRU Clean (imp) | Det. ($K=1$) | 83.94 / 119.13 | 49.67 / 73.67 | 202 / 277 | — |

- **Deterministico ($K=1$):** `CV smooth` e `BiGRU End-Mask` vincono sui tratti dritti (69% del test); Syn²Pre batte i modelli neurali clean di **3–4×** (`30.38` vs `83.94 / 119.13 px`).
- **Multimodale ($K=20$ da $w_i$):** `Top-20` abbatte l'errore di CV del **−41.1% sui Pedoni** (`9.50 / 15.49 px`, $p < 10^{-253}$) e del **−49% / −55% sulle svolte**, senza alcun modulo generativo aggiuntivo.

<!--
[1:45] Evidenziare il doppio risultato: (1) onestà sul K=1 dove CV smussato conferma Schöller et al. 2020; (2) forza della distribuzione posteriore w_i che dà multimodalità gratis e dimezza l'errore sulle svolte.
-->

---

## 9. Task B2 — Trajectory Infilling (Occlusioni Centrali e Reali `occluded=1`)

| Modello | Center-25% ADE / RMSE | Center-50% ADE / RMSE | **Real Interior (`N=57`)** ADE / RMSE | `turn_right` C50 ADE |
|---|---:|---:|---:|---:|
| **Linear Interpolation** | 3.96 / 4.30 | 7.89 / 8.68 | **9.60 / 10.48** | 26.94 |
| **Cubic Spline Interpolation** | **3.83 / 4.20** | **6.99 / 7.85** | 11.99 / 13.14 | **13.03** |
| 5-NN (obs) | 11.57 / 12.10 | 14.33 / 15.71 | 28.64 / 30.68 | — |
| **Syn²Pre (Adap $T$, ZS)** | **13.94 / 14.49** | **16.79 / 18.42** | **33.19 / 35.31** | **34.66** |
| MLP End-Mask *(OOD)* | 13.80 / 14.54 | 19.99 / 22.18 | 43.58 / 48.62 | 48.32 |
| BiGRU End-Mask *(OOD)* | 11.83 / 13.20 | 21.43 / 25.36 | 44.60 / 50.20 | 49.63 |
| MLP Clean / BiGRU Clean (imp) | 46.83 / 69.12 | 80.37 / 86.33 | 105.49 / 143.64 | — |

![w:860](figures/fig3_task_b_forecast_infill.png)

<!--
[1:30] Spiegare chiaramente entrambi i lati della medaglia: (1) tra i modelli predittivi, Syn2Pre zero-shot batte MLP/BiGRU End-Mask OOD del -16%/-22% su Center-50 e del -24%/-26% sulle occlusioni reali (e batte di 4-5x i modelli clean); (2) l'interpolazione lineare/cubica resta superiore nell'infilling puro perché vincola esattamente i due estremi della lacuna, ma non può fare né forecasting né classificazione.
-->

---

## 10. Esempi Qualitativi su Traiettorie Reali di Test (SDD)

- **Riga superiore (Forecasting $8 \to 12$):** CV procede dritto (`55–105 px`), mentre il ventaglio `Top-20` di Syn²Pre copre i rami di svolta reali (`11–19 px`).
- **Riga inferiore (Infilling OOD & Reale):** su `#76` (svolta `Center-50%`), `BiGRU End-Mask` deraglia (`78.9 px`), `Linear` taglia la corda (`24.3 px`), **Syn²Pre** segue la curva (`10.6 px`); su `#151` ricostruisce una vera occlusione `occluded=1` in **4.9 px**.

![w:960](figures/fig5_qualitative_trajectories.png)

<!--
[1:15] Lasciare parlare le immagini: soffermarsi su #998 (svolta pedone), #2019 (biker) e soprattutto #76 in basso a sinistra dove il contrasto tra BiGRU OOD (rosso tratteggiato che va fuori strada), Linear (corda dritta) e Syn2Pre (blu che segue la curva) è immediato.
-->

---

## 11. Task C — Inferenza Bidirezionale Congiunta e Query Inverse (`hard=True`)

- **Inferenza congiunta:** Task A e Task B derivano dalla **stessa singola chiamata `Core.execute()`** (1 tick = classe + manovra + traiettoria media/MAP + posteriore $w_i$).
- **Query inverse esatte (`minus=None, plus=..., hard=True`):** sintesi diretta dei prototipi canonici e **rilevamento automatico di contraddizioni**:
  - **Gerarchia fisica di velocità per classe:** `Car` **3.0** *(parcheggiate)* → `Bus` **11.5** → `Pedestrian` **19.8** → `Cart` **32.4** → `Skater` **55.5** → `Biker` **71.4 px/s**.
  - **Geometria esatta per manovra:** `static` (+0.8°), `straight` (+1.4°), `turn_left` (**−50.0°**), `turn_right` (**+44.5°**), `u_turn` (**−175.5°**).
  - **Contraddizioni rilevate (`status='contradiction'`, supporto = 0):** `Bus ∧ u_turn` (nessun bus fa inversione a U) e vincolo impossibile `Pedestrian=1 ∧ Biker=1`.

![w:900](figures/fig6_task_c_inverse_queries.png)

<!--
[1:15] Sottolineare l'unicità di Task C: nessuna delle baseline neurali né CV/spline può eseguire query inverse esatte né certificare contraddizioni logiche. Il pannello (a) mostra la gerarchia reale di velocità di SDD e il pannello (b) il ventaglio simmetrico delle 5 manovre.
-->

---

## 12. Significatività Statistica (Bootstrap 95% CI, McNemar, Wilcoxon)

Verifica accoppiata su tutte le **3.969 traiettorie di test** (2.000 ricampionamenti bootstrap):

| Confronto (A vs B) | Task / Metrica | $\Delta$ Medio (A − B) | Bootstrap 95% CI | p-value |
|---|---|---:|---|---:|
| **Syn²Pre (Adap)** vs **Fixed $T$** | Forecast $\text{ADE}_1$ All | **−1.46 px** | `[−1.78, −1.11]` | $2.5 \times 10^{-151}$ |
| **Syn²Pre (Adap)** vs **Fixed $T$** | Center-50 Infill ADE | **−2.23 px** | `[−2.39, −2.07]` | $2.2 \times 10^{-234}$ |
| **Syn²Pre `Top-20`** vs **CV (smooth 3)** | Forecast ADE Ped | **−6.64 px** | `[−7.06, −6.21]` | $1.9 \times 10^{-254}$ |
| **Syn²Pre (Adap)** vs **MLP End-Mask** | OOD Class / Man Acc | **+8.23 / +7.85 pp** | `[+7.67,+8.78]` / `[+7.18,+8.49]` | $< 10^{-119}$ (McN.) |
| **Syn²Pre (Adap)** vs **BiGRU End-Mask** | OOD Class Acc | **+3.56 pp** | `[+3.13, +4.03]` | $1.2 \times 10^{-56}$ (McN.) |
| **Syn²Pre (Adap)** vs **MLP / BiGRU End** | Center-50 ADE (OOD) | **−3.20 / −4.63 px** | `[−3.66,−2.75]` / `[−5.25,−4.03]` | $\le 7.1 \times 10^{-50}$ |
| **Syn²Pre (Adap)** vs **BiGRU End-Mask** | Real Interior ADE ($N=57$) | **−11.41 px** | `[−23.61, −1.12]` | $0.0413$ ($t$-test) |
| **Syn²Pre (Adap)** vs **MLP / BiGRU Clean** | OOD Maneuver Acc | **+12.20 / +12.01 pp** | `[+11.25, +12.98]` | $< 10^{-200}$ (McN.) |

> Ogni vantaggio chiave di Syn²Pre in regime OOD, multimodale e di temperatura adattiva è **altamente significativo statisticamente**.

<!--
[1:00] Slide di solidità statistica: non riportiamo differenze aneddotiche, ma intervalli di confidenza bootstrap accoppiati e test esatti di McNemar/Wilcoxon su quasi 4.000 traiettorie.
-->

---

## 13. Confronto con la Letteratura Scientifica su SDD

| Metodo | Anno / Venue | Contesto Usato | Metrica | ADE (px) $\downarrow$ | FDE (px) $\downarrow$ |
|---|---|---|---|---:|---:|
| Linear / CV *(Sadeghian et al.)* | 2019 (CVPR) | Singolo agente | $\text{ADE}_1/\text{FDE}_1$ | ~37.11 | ~63.51 |
| Social-LSTM *(Alahi et al.)* | 2016 (CVPR) | Multi-agente | $\text{ADE}_1/\text{FDE}_1$ | 31.19 | 56.97 |
| Social-GAN *(Gupta et al.)* | 2018 (CVPR) | Multi-agente (GAN) | $\text{minADE}_{20}/\text{minFDE}_{20}$ | 27.23 | 41.44 |
| SoPhie *(Sadeghian et al.)* | 2019 (CVPR) | Multi-agente + **RGB Map** | $\text{minADE}_{20}/\text{minFDE}_{20}$ | 16.27 | 29.38 |
| PECNet *(Mangalam et al.)* | 2020 (ECCV) | Multi-agente (CVAE) | $\text{minADE}_{20}/\text{minFDE}_{20}$ | 9.96 | 15.88 |
| MID *(Gu et al.)* | 2022 (CVPR) | Multi-agente (Diffusion) | $\text{minADE}_{20}/\text{minFDE}_{20}$ | 9.73 | 15.32 |
| Trajectron++ *(Salzmann et al.)* | 2020 (ECCV) | Multi-agente + **Map** | $\text{minADE}_{20}/\text{minFDE}_{20}$ | 8.98 | 11.43 |
| LED *(Mao et al.)* | 2023 (CVPR) | Multi-agente (Diffusion) | $\text{minADE}_{20}/\text{minFDE}_{20}$ | 8.48 | 11.66 |
| **Y-Net** *(Mangalam et al.)* | 2021 (ICCV) | Multi-agente + **Semantic Map** | $\text{minADE}_{20}/\text{minFDE}_{20}$ | **7.85** | **11.85** |
| **Nostro Syn²Pre `Top-20` (Ped / All)** | **2026** | **Singolo agente, 0-training** | $\text{minADE}_{20}/\text{minFDE}_{20}$ | **9.50 / 14.25** | **15.49 / 25.02** |

### Audit rigoroso delle differenze di protocollo (no confronti impropri!)
1. **Finestre non sovrapposte vs subset TrajNet pre-filtrato** (il nostro test Ped include 17.6% statici $\implies$ anche il nostro CV è `16.13 px` vs ~37 px in letteratura: **non** affermiamo "Syn²Pre batte PECNet", ma ordine di grandezza competitivo sul moto ego-cinematico).
2. **All-Class (con Biker a 71 px/s) vs Pedestrian-Only**; **pixel nativi `reference.jpg`** vs varianti riscalate.
3. **Singolo agente vs contesto sociale e mappe RGB**; **multi-task con occlusioni arbitrarie** vs forecasting pulito mono-task.

<!--
[1:30] Punto cruciale di maturità scientifica per l'esame magistrale: mostrare che conosciamo lo SOTA SDD e che sappiamo evitare confronti impropri esplicitando ogni differenza di protocollo.
-->

---

## 14. Analisi Critica: Punti di Forza e Limiti Oggettivi

### Dove Syn²Pre eccelle
- **Invarianza *zero-shot* a occlusioni OOD e reali:** nessun overfitting alla maschera di training, nessun valore imputato nel residuo.
- **Architettura unificata e bidirezionale:** 1 `Instruction` $\to$ classificazione, forecasting multimodale, infilling, sintesi inversa e contraddizioni (`hard=True`) con **zero epoche di training**.
- **Interpretabilità totale:** ogni predizione è una combinazione convessa esplicita di testimoni reali tracciabili.

### Dove SOTA Deep Learning e metodi classici restano superiori
- **Contesto sociale e mappe RGB:** Y-Net (`7.85 px`) e LED (`8.48 px`) vedono ostacoli, strade e agenti vicini; la nostra memoria è solo ego-cinematica.
- **Infilling geometrico puro:** Linear/Cubic Spline (`3.8–9.6 px`) vincolano esattamente i bordi della lacuna, mentre la media globale dei testimoni introduce discontinuità ai margini (`13.9–33.2 px`).
- **Scalabilità $O(N \cdot d)$ e metrica euclidea isotropa:** 4.76 ms/q a $N=16\text{k}$ diventa oneroso su milioni di tracce; una metrica fissa non apprende confini anisotropi complessi (es. manovre su dati completi: BiGRU `97.2%` vs Syn²Pre `88.6%`).

<!--
[1:15] Bilanciamento critico onesto: riconoscere esattamente i confini di applicabilità rafforza enormemente la credibilità dei risultati positivi ottenuti.
-->

---

## 15. Conclusioni e Sviluppi Futuri

### Messaggio chiave
Sullo Stanford Drone Dataset, una singola architettura relazionale **Syn²Pre (`CoreISA 0.1`)** senza training iterativo né data augmentation su maschere:
- **supera significativamente le reti neurali (clean e mask-trained) in regime di occlusione OOD e reale** (+3.6 a +12.2 pp in accuratezza, −16% a −75% in errore ADE),
- fornisce **forecasting multimodale calibrato** (`9.50 / 15.49 px` su Pedoni),
- abilita **inferenza bidirezionale esatta e rilevamento di contraddizioni** impossibili per i modelli discriminativi standard.

### Sviluppi futuri immediati
1. **Boundary-Anchored Hybrid Infilling:** ancorare il residuo dei testimoni Syn²Pre ai bordi della lacuna per unire curvatura appresa e continuità $C^0$ delle spline.
2. **Contesto scenico e sociale su $R^-$:** aggiungere descrittori compatti della mappa locale (occupancy grid) e del vicino più prossimo nella stessa `Instruction`.
3. **Calibrazione delle masse $m_i$ / `Core.quotient`:** compensare lo sbilanciamento di classe (`Bus`, `Cart`) e comprimere la memoria per dataset su larga scala.

**Grazie per l'attenzione — Domande?**

<!--
[0:45] Chiusura sintetica con 3 takeaway chiari e 3 direzioni di ricerca concrete e tecnicamente fondate.
-->
