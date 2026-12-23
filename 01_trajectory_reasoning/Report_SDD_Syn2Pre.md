# Riconoscimento e Completamento di Traiettorie e Manovre in Video in Presenza di Occlusioni con Syn²Pre sullo Stanford Drone Dataset (SDD)

**Corso di Laurea Magistrale in Computer Science & Artificial Intelligence — Progetto di Ricerca Sperimentale**  
**Data:** 17 Dicembre 2026  
**Kernel Eseguito:** `Syn2Pre_School_04` / CoreISA 0.1 ([core.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Syn2Pre_School_04/synpre/core.py), [primitives.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Syn2Pre_School_04/synpre/primitives.py))  
**Codice Riproducibile:** [01_eda_sdd.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/01_eda_sdd.py), [02_preprocess_sdd.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/02_preprocess_sdd.py), [sdd_features.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/sdd_features.py), [03_ablations_val.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/03_ablations_val.py), [04_eval_syn2pre_test.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/04_eval_syn2pre_test.py), [05_eval_baselines.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/05_eval_baselines.py), [06_stats_and_plots.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/06_stats_and_plots.py)  
**Output Grezzi & Tabelle:** [sdd_eda.json](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/sdd_eda.json), [sdd_processed_meta.json](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/sdd_processed_meta.json), [ablations_val.json](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/ablations_val.json), [syn2pre_test_results.json](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/syn2pre_test_results.json), [baselines_test_results.json](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/baselines_test_results.json), [statistical_tests.json](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/statistical_tests.json), [table_task_a_class.csv](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/table_task_a_class.csv), [table_task_a_maneuver.csv](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/table_task_a_maneuver.csv), [table_task_b_forecast.csv](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/table_task_b_forecast.csv), [table_task_b_infill.csv](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/table_task_b_infill.csv)

---

## Sintesi Esecutiva

Questo studio progetta, implementa e valuta sperimentalmente **una singola architettura relazionale unificata** sul kernel reale **Syn²Pre (`Syn2Pre_School_04` / CoreISA 0.1)** applicata allo **Stanford Drone Dataset (SDD)** per risolvere congiuntamente tre compiti in presenza di occlusioni sintetiche e naturali: **(Task A)** riconoscimento di classe d'oggetto (6 classi) e manovra cinematica (5 classi), **(Task B)** completamento di traiettorie in pixel nativi (forecasting standard $8 \to 12$ step e infilling di occlusioni centrali/reali) e **(Task C)** inferenza bidirezionale congiunta e query inverse (`hard=True`).

Tutti gli esperimenti di test su Syn²Pre sono stati eseguiti **direttamente attraverso `Core.execute(..., mode='exact')`** per un totale di **83.825 chiamate reali al kernel** (nessuna approssimazione surrogata), sullo **split standard TrajNet/PECNet a 17 video di test** (che include due intere scene campus mai viste in training: `little` e `quad`), con zero data leakage e confronto rigoroso contro **9 baseline locali** (Constant Velocity istantaneo e smussato, interpolazione lineare e spline cubica naturale, 1-NN/5-NN sul sottospazio osservato, MLP residuo e BiGRU multi-task in PyTorch in due regimi di training) e contro lo **stato dell'arte pubblicato su SDD**.

### Risultati Principali Misurati

1. **Invarianza *zero-shot* alla geometria delle maschere (OOD Mask Transfer):** Senza mai vedere una sola occlusione in fase di educazione (memoria composta unicamente da $N = 16.019$ traiettorie complete), Syn²Pre batte nettamente le reti neurali addestrate su dati completi con imputazione a inferenza (`MLP_clean` e `BiGRU_clean`) sul riconoscimento di manovre sotto occlusione (**+12.01 / +12.20 pp** sulle maschere OOD, $p < 10^{-200}$; **+13.76 / +15.01 pp** sulle maschere di forecasting/finali) e riduce l'errore di completamento traiettoria di **3–5 volte** (Forecasting $\text{ADE}_1$: **30.38 px** vs 83.94 / 119.13 px; Infilling Center-50%: **16.79 px** vs 80.37 / 86.33 px; Occlusioni reali interne: **33.19 px** vs 105.49 / 143.64 px, $p \le 1.6 \times 10^{-9}$).
2. **Superiorità sulle reti neurali *mask-trained* in regime Out-of-Distribution (OOD):** Anche quando `MLP_end_mask` e `BiGRU_end_mask` vengono esplicitamente addestrate con maschere condizionate `[x, mask]` sulla famiglia forecasting/end-block, esse sovra-adattano la geometria di training e degradano drasticamente quando testate su occlusioni iniziali (`start_25`/`start_50`), centrali (`center_50`) o reali (`occluded=1`). In regime OOD, Syn²Pre *zero-shot* supera `MLP_end_mask` di **+8.23 pp** in accuratezza di classe ($p = 1.0 \times 10^{-179}$) e **+7.85 pp** in accuratezza di manovra ($p = 5.0 \times 10^{-120}$), supera `BiGRU_end_mask` di **+3.56 pp** sulla classe ($p = 1.2 \times 10^{-56}$), e riduce l'ADE di infilling del **−16.0% / −21.7%** su `center_50` (**16.79 px** vs 19.99 / 21.43 px, $p \le 2.1 \times 10^{-43}$) e del **−23.8% / −25.6%** sulle occlusioni reali naturali (**33.19 px** vs 43.58 / 44.60 px, bootstrap 95% CI vs BiGRU `[−23.61, −1.12] px`, $p = 0.041$).
3. **Forecasting multimodale nativo dal posteriore sui testimoni ($w_i$):** Sullo split standard $8 \to 12$ (4.8 s futuri, pixel nativi), il readout deterministico `mean` di Syn²Pre (ancorato $C^0$ a $t=7$) ottiene $\text{ADE}_1 / \text{FDE}_1 = \mathbf{30.38 / 63.12\text{ px}}$ su tutte le 6 classi e $\mathbf{19.22 / 37.35\text{ px}}$ sui Pedoni. Estraendo direttamente i Top-20 testimoni dal posteriore $w_i$ restituito da `Core.execute()`, Syn²Pre raggiunge **$\text{minADE}_{20} / \text{minFDE}_{20} = \mathbf{14.25 / 25.02\text{ px}}$** su tutte le classi e **$\mathbf{9.50 / 15.49\text{ px}}$ sui Pedoni ($N=3.022$)** — riducendo l'errore di Constant Velocity (`16.13 / 32.35 px`) del **−41.1% / −52.1%** ($p < 10^{-208}$) e collocandosi nella fascia di modelli generativi deep learning dedicati come PECNet (`9.96 / 15.88 px`) e MID (`9.73 / 15.32 px`), pur operando *senza training iterativo, senza interazioni sociali e senza mappe RGB* (con tutte le differenze di protocollo analizzate criticamente in Sezione 7).
4. **Inferenza bidirezionale unificata e query inverse esatte (`hard=True`):** Nella **medesima chiamata `Core.execute()`**, Syn²Pre esegue riconoscimento di classe, riconoscimento di manovra e ricostruzione della traiettoria con costo medio di **4.76 ms/query** su CPU ($N=16.019$). In direzione inversa (`minus=None, hard=True`), recupera esattamente i prototipi cinematici canonici per tutte le 6 classi (gerarchia fisica di velocità: `Car` 3.0 → `Bus` 11.5 → `Pedestrian` 19.8 → `Cart` 32.4 → `Skater` 55.5 → `Biker` 71.4 px/s) e le 5 manovre (`static` +0.8°, `straight` +1.4°, `turn_left` −50.0°, `turn_right` +44.5°, `u_turn` −175.5°), rilevando automaticamente le contraddizioni logiche (`Bus ∧ u_turn` e `Pedestrian ∧ Biker` $\to$ `status='contradiction'`).
5. **Condizioni al contorno e limiti oggettivi:** L'analisi evidenzia con rigore anche dove Syn²Pre **non** domina: nell'infilling puramente geometrico tra due estremi noti, l'interpolazione lineare (`3.96–9.60 px`) e la spline cubica (`3.83–11.99 px`) restano nettamente superiori perché impongono continuità esatta ai bordi della lacuna; nel forecasting deterministico $K=1$, `CV (smooth 3-step)` (`25.69 px` All / `16.13 px` Ped) e `BiGRU_end_mask` (`25.70 px` / `16.36 px`) battono il readout deterministico `mean` di Syn²Pre (`30.38 px` / `19.22 px`); infine, i modelli SOTA deep learning con mappe semantiche RGB (Y-Net `7.85 / 11.85 px`, LED `8.48 / 11.66 px`) restano superiori grazie all'accesso a contesto sociale e geometria fisica della scena.

---

## 1. Accesso al Dataset e Ispezione Esplorativa (SDD)

### 1.1 Verifica dei Percorsi e Struttura dei File
La cartella `Progetti/esame/dataset/` non era presente/popolata nel workspace; ispezionando [syn2pre.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/syn2pre.py), lo script utilizza `kagglehub.dataset_download("aryashah2k/stanford-drone-dataset")`. Il dataset completo è stato individuato nella cache locale `kagglehub`:

```text
/Users/denis/.cache/kagglehub/datasets/aryashah2k/stanford-drone-dataset/versions/2/
├── annotations/<scene>/<video>/
│   ├── annotations.txt      # annotazioni frame-by-frame a 30 fps
│   └── reference.jpg        # immagine aerea di riferimento (risoluzione nativa ~1400×1900 px)
└── video/<scene>/<video>/video.mov
```

Ogni riga di `annotations.txt` contiene esattamente 10 campi separati da spazi:
```text
track_id  xmin  ymin  xmax  ymax  frame  lost  occluded  generated  "label"
0         213   1038  241   1072  10000  1     0         0          "Biker"
```
dove $(x_{\min}, y_{\min}, x_{\max}, y_{\max})$ è il bounding box in pixel nativi del frame di riferimento (`+x` destra, `+y` basso), `lost=1` indica che l'oggetto è uscito dalla scena, `occluded=1` indica occlusione visiva (es. sotto alberi o tetti, con posizione annotata dal tracker/annotatore), e `generated=1` indica che il box è interpolato tra keyframe annotati manualmente.

### 1.2 Statistiche Esplorative Reali (60 Video, 8 Scene)
L'esecuzione completa di [01_eda_sdd.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/01_eda_sdd.py) su tutti i **60 file `annotations.txt`** ([sdd_eda.json](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/sdd_eda.json)) restituisce **10.616.256 righe** e **10.300 tracce distinte**:

| Scena Campus | Video | Tracce | Righe Totali | `lost=1` (%) | `occluded=1` (%) | Risoluzione ref. (px) | Ruolo nello Split TrajNet |
|---|---:|---:|---:|---:|---:|---:|---|
| `bookstore` | 7 | 1.645 | 1.644.901 | 41.26% | 4.91% | 1424 × 1088 | Train (6) / Val (1) |
| `coupa` | 4 | 425 | 603.762 | 30.15% | 2.65% | 1980 × 1093 | Train (1) / Val (1) / **Test (2)** |
| `deathCircle` | 5 | 2.811 | 1.720.237 | 47.41% | 3.68% | 1400 × 1904 | Train (4) / Val (1) |
| `gates` | 9 | 1.251 | 1.156.924 | 31.33% | 9.93% | 1334 × 1982 | Train (7) / Val (1) / **Test (1)** |
| `hyang` | 15 | 1.981 | 2.132.423 | 34.48% | 3.01% | 1435 × 1945 | Train (10) / Val (1) / **Test (4)** |
| `little` | 4 | 665 | 1.015.490 | 32.33% | 4.89% | 1417 × 2019 | **Test (4 — scena 100% unseen)** |
| `nexus` | 12 | 1.456 | 2.266.849 | 35.11% | 3.24% | 1330 × 1945 | Train (9) / Val (1) / **Test (2)** |
| `quad` | 4 | 66 | 75.670 | 20.69% | 0.00% | 1983 × 1088 | **Test (4 — scena 100% unseen)** |
| **Totale** | **60** | **10.300** | **10.616.256** | **37.36%** | **4.24%** | — | **37 Train / 6 Val / 17 Test** |

**Distribuzione delle 6 classi SDD (tracce e righe):**

| Classe SDD | Tracce | Quota Tracce (%) | Righe Totali | Righe Visibili (`lost=0`) | Righe Occluse (`occluded=1`) |
|---|---:|---:|---:|---:|---:|
| `Pedestrian` | 5.232 | 50.80% | 5.936.065 | 4.094.713 | 321.016 |
| `Biker` | 4.210 | 40.87% | 3.636.291 | 1.699.020 | 120.484 |
| `Car` | 316 | 3.07% | 724.311 | 667.719 | 853 |
| `Skater` | 292 | 2.83% | 161.556 | 83.071 | 5.994 |
| `Cart` | 174 | 1.69% | 102.957 | 63.007 | 1.634 |
| `Bus` | 76 | 0.74% | 55.076 | 42.513 | 70 |

**Flag e durata delle tracce:**
- **`lost=1`:** 3.966.213 righe (**37.36%**) — confermando l'assoluta necessità di filtrare rigorosamente `lost=1` per evitare coordinate stazionarie fittizie fuori scena.
- **`generated=1`:** 10.445.131 righe (**98.39%**) — le annotazioni SDD sono prevalentemente interpolate tra keyframe manuali.
- **`occluded=1`:** 450.051 righe (**4.24%**) complessive, di cui **342.454 righe (3.23%)** hanno `lost=0 ∧ occluded=1` distribuite su **2.115 tracce (20.53% del dataset!)** in **3.013 blocchi contigui di occlusione naturale** con lunghezza mediana di **70 frame (2.33 s)**, media **113.66 frame (3.79 s)**, 75° percentile **150 frame (5.0 s)** e 95° percentile **392 frame (13.1 s)**.
- **Durata visibile (`lost=0`) delle tracce a 30 fps:** media **645.64 frame (21.5 s)**, mediana **446.5 frame (14.9 s)**, 25° percentile **240.0 frame (8.0 s)**, 75° percentile **729.0 frame (24.3 s)**; ben **7.750 tracce su 10.300 (75.2%)** possiedono almeno 240 frame visibili ($\ge 8.0\text{ s}$).

![Analisi esplorativa dello Stanford Drone Dataset](figures/fig1_eda_sdd.png)

---

## 2. Preprocessing Rigoroso e Prevenzione del Data Leakage

L'intera pipeline è implementata in [02_preprocess_sdd.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/02_preprocess_sdd.py) e [sdd_features.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/sdd_features.py).

### 2.1 Estrazione delle Finestre Standard SDD (2.5 Hz, 8 → 12 Step)
1. **Filtraggio `lost=1`:** vengono scartate tutte le righe con `lost != 0`. Per ogni `track_id`, le righe visibili vengono partizionate in segmenti contigui massimali (frame consecutivi a 30 fps senza buchi).
2. **Sottocampionamento a 2.5 Hz:** ogni segmento contiguo viene sottocampionato con passo **12 frame** ($\Delta t = 12/30 = 0.4\text{ s}$).
3. **Finestre non sovrapposte da 20 timestep (8.0 s):** vengono estratte finestre **disgiunte (non-overlapping)** di lunghezza $T = 20$ step ($t \in \{0,\dots,19\}$, span esatto $19 \times 12 = 228$ frame): i primi **8 step ($t=0\dots 7$, 3.2 s)** costituiscono l'orizzonte osservato standard e i successivi **12 step ($t=8\dots 19$, 4.8 s)** l'orizzonte futuro. L'assenza di sovrapposizione elimina l'autocorrelazione artificiale tra campioni adiacenti. Per ogni finestra vengono salvati il centroide $(x_t, y_t)$, le dimensioni del box $(w_t, h_t)$ e il vettore binario reale `occ[t]`.

### 2.2 Split Disgiunto TrajNet/PECNet (Zero Leakage)
- **Test Set (17 video — split standard TrajNet / PECNet / Y-Net):** `coupa/video{0,1}`, `gates/video2`, `hyang/video{0,1,3,8}`, `little/video{0,1,2,3}` (intera scena mai vista), `nexus/video{5,6}`, `quad/video{0,1,2,3}` (intera scena mai vista).
- **Validation Set (6 video — 1 video rappresentativo per ciascuna delle 6 scene rimanenti):** `bookstore/video3`, `coupa/video2`, `deathCircle/video3`, `gates/video1`, `hyang/video5`, `nexus/video7`. Questa selezione evita lo sbilanciamento patologico dei parcheggi statici di `nexus/video11` (1.253 auto ferme su 1.405 finestre) e garantisce copertura di tutte le 6 classi e 5 manovre.
- **Train Set (37 video):** tutti i restanti 37 video.

La verifica automatica (`assert isdisjoint`) garantisce **zero sovrapposizione di video e zero sovrapposizione di `track_id`** fra Train, Val e Test:

| Split | Video | Tracce | Finestre Totali | Pulite (`occ=0`) | Occl. Reali Parziali (`1..14`) | Occl. Reali Interne (`t=0,19` vis.) | Classi `[Ped, Bik, Ska, Crt, Car, Bus]` | Manovre `[Stat, Str, TL, TR, UT]` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **Train** | 37 | 5.003 | **16.019** | 14.498 | 1.137 | 357 | `[9864, 3118, 174, 164, 2581, 118]` | `[5032, 8896, 974, 938, 179]` |
| **Val** | 6 | 1.460 | **3.272** | 2.970 | 188 | 39 | `[1974, 1174, 34, 28, 37, 25]` | `[434, 2096, 370, 311, 61]` |
| **Test** | 17 | 1.395 | **3.969** | 3.680 | **217** | **57** | `[3022, 860, 23, 10, 44, 10]` | `[699, 2736, 227, 232, 75]` |

*Nota di dominio:* nel Test set TrajNet, `Pedestrian` (76.1%) e `Biker` (21.7%) rappresentano il 97.8% delle finestre, mentre `Cart` (10) e `Bus` (10) sono molto rari; per questo riportiamo sia **Accuracy** sia **Macro-F1**, e per il forecasting sia i risultati **All-Class ($N=3.969$)** sia quelli **Pedestrian-Only ($N=3.022$)** e **Biker-Only ($N=860$)**.

### 2.3 Definizione Deterministica delle 5 Manovre Cinematiche
Per ogni traiettoria $(p_0, \dots, p_{19})$ in pixel nativi si calcolano lunghezza d'arco $L = \sum_{t=0}^{18}\|p_{t+1}-p_t\|_2$, spostamento netto $D = \|p_{19}-p_0\|_2$, rapporto di rettilineità $R = D/\max(L, 10^{-6})$, vettore di direzione iniziale $u_{\text{start}} = p_9 - p_0$ e finale $u_{\text{end}} = p_{19} - p_{10}$. In coordinate immagine (`+x` destra, `+y` basso), l'angolo di virata con segno è:
$$\Delta\theta = \operatorname{atan2}(u_{\text{start},x} u_{\text{end},y} - u_{\text{start},y} u_{\text{end},x},\; u_{\text{start}} \cdot u_{\text{end}}) \in (-180^\circ, 180^\circ]$$
dove $\Delta\theta < 0$ corrisponde a una svolta antioraria nel piano immagine (**svolta a sinistra** dalla prospettiva dell'agente) e $\Delta\theta > 0$ a una **svolta a destra** (se $\|u_{\text{start}}\| < 8\text{ px}$ o $\|u_{\text{end}}\| < 8\text{ px}$ si pone $\Delta\theta = 0^\circ$). Le 5 classi sono assegnate con regole gerarchiche trasparenti e deterministiche:
1. **`static`**: $L < 25\text{ px}$ e $D < 20\text{ px}$ (velocità media $< 3.1\text{ px/s}$, tipica di pedoni fermi o veicoli parcheggiati);
2. **`u_turn`**: non statico e ($|\Delta\theta| \ge 120^\circ$ oppure ($L \ge 50\text{ px}$ e $R < 0.45$)) — inversioni a U o ritorni bruschi;
3. **`turn_left`**: non statico/`u_turn` e $\Delta\theta \le -25^\circ$;
4. **`turn_right`**: non statico/`u_turn` e $\Delta\theta \ge +25^\circ$;
5. **`straight`**: altrimenti ($|\Delta\theta| < 25^\circ$ e $R \ge 0.45$).

### 2.4 Rappresentazione Euclidea, Invarianza e Trasformazione Inversa Esatta
Per conciliare la distanza euclidea isotropa di Syn²Pre con la geometria del moto in video:
- **Centratura ed allineamento rotazionale zero-leakage:** si centra la traiettoria sull'origine $p_0=(x_0, y_0)$ e si ruotano posizioni relative $\Delta p_t = R(-\theta_0)(p_t - p_0)$ e velocità $v_t = R(-\theta_0)(p_t - p_{t-1})/\Delta t$ rispetto alla direzione iniziale $\theta_0$. A inferenza, $\theta_0$ viene stimato **esclusivamente dai frame osservati** (`p_3 - p_0` se $t=0,3$ sono osservati e $\|p_3-p_0\|\ge 3\text{ px}$, altrimenti `p_7 - p_0` o prima corda osservata $\ge 3$ step; $0$ se statico).
- **Prevenzione assoluta del leakage su `start_25`/`start_50`:** quando il frame iniziale $t=0$ è occluso (`obs_t[0] == False`), l'origine $p_0$ non è osservabile; pertanto **tutte** le 38 coordinate di posizione relativa $\Delta p_t$ vengono impostate a `None` (escluse dal residuo), e l'inferenza utilizza esclusivamente le velocità osservate $v_t$ (intrinsecamente invarianti alla traslazione) e le dimensioni del bounding box osservate $(w_t, h_t)$.
- **Vettore finale (`rot_bbox_bal`, $d_- = 116$):** 38 coordinate di posizione ($t=1\dots 19$) + 38 di velocità ($t=1\dots 19$) + 40 di bounding box $(w_t, h_t)_{t=0\dots 19}$.
- **Standardizzazione isotropa train-only:** fit esclusivamente sui 16.019 campioni di Train, usando una scala isotropa condivisa per ogni coppia 2D $(\Delta x_t, \Delta y_t)$ e $(v_{x,t}, v_{y,t})$ così da preservare la geometria euclidea 2D; le 40 coordinate di bounding box sono pesate con $w_{\text{bbox}} = 0.35$ (selezionato in ablation su Validation per bilanciare informazione di classe senza distorcere la cinematica).
- **Trasformazione inversa esatta in pixel nativi:** dato un vettore ricostruito $\hat{z}^- \in \mathbb{R}^{116}$, `decode_positions_to_pixels()` inverte standardizzazione, rotazione $R(+\theta_0)$ e traslazione $+p_0$. Il test di round-trip su 200 traiettorie di test ([sdd_features.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/sdd_features.py)) conferma un errore massimo di **$1.14 \times 10^{-13}\text{ px}$** (`align_rot=False`) e **$2.27 \times 10^{-13}\text{ px}$** (`align_rot=True`).

---

## 3. Architettura Relazionale Unificata su Syn²Pre (`CoreISA 0.1`)

Nel kernel reale [core.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Syn2Pre_School_04/synpre/core.py) e [primitives.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Syn2Pre_School_04/synpre/primitives.py), una singola `Instruction` memorizza tutti gli $N=16.019$ testimoni di training completi:
- **Confine sinistro $R^-$ (`minus`, $d_- = 116$):** il vettore cinematica+box standardizzato $y_i^- \in \mathbb{R}^{116}$;
- **Confine destro $R^+$ (`plus`, $d_+ = 11$):** la concatenazione dei due one-hot semantici $y_i^+ = [\mathbf{e}_{\text{cls}(i)} \in \{0,1\}^6 \;\|\; \mathbf{e}_{\text{man}(i)} \in \{0,1\}^5]$;
- **Massa e costo:** $m_i = 1$, $c_i = 0$.

Data una query parziale $(v^-, v^+)$ con insieme di coordinate osservate $M$ (le coordinate occluse o future sono passate come `None`), `Core.execute(I, minus, plus, temperature=T, mode='exact', hard=...)` valuta:
$$E_i(v, M) = \sum_{k \in M} (Y_{i,k} - v_k)^2, \qquad w_i(v, M; T) = \frac{m_i \exp\!\left(-\frac{E_i - E_{\min}}{2T}\right)}{\sum_{j} m_j \exp\!\left(-\frac{E_j - E_{\min}}{2T}\right)}, \qquad (\hat{y}^-, \hat{y}^+) = \sum_{i=1}^N w_i Y_i$$

**Proprietà di marginalizzazione analitica esatta:** interpretando ogni testimone come una componente gaussiana isotropa $\mathcal{N}(Y_i, T I_d)$, l'integrale marginale rispetto a *qualunque* sottoinsieme di coordinate mancanti $\bar{M}$ è esattamente $\mathcal{N}(v_M; Y_{i,M}, T I_{|M|}) \propto \exp(-E_i(v, M)/2T)$. Ne derivano quattro proprietà strutturali uniche:
1. **Zero-shot mask invariance:** nessuna maschera è mai vista in training e nessun valore fittizio di imputazione contamina il residuo;
2. **Completamento e classificazione congiunti in una singola chiamata:** `res['minus']` ricostruisce la traiettoria mancante (`mean`), `res['map_minus']` fornisce il testimone MAP, `res['plus'][:6]` e `res['plus'][6:]` forniscono le distribuzioni a posteriori su classi e manovre;
3. **Multimodalità nativa dal posteriore $w_i$:** `res['weights']` è una distribuzione non parametrica esatta sui $16.019$ testimoni, da cui estraiamo previsioni Best-of-20 ($\text{minADE}_{20}, \text{minFDE}_{20}$) tramite Top-20 testimoni a peso massimo (`top20`), campionamento stocastico da $w_i$ (`samp20`), e selezione deterministica pesata per diversità (`div20`);
4. **Inferenza inversa e rilevamento di contraddizioni (`hard=True`):** fissando $R^+$ e lasciando `minus=None`, `reflect` filtra esattamente i testimoni compatibili entro `tolerance=1e-8` e restituisce `status='contradiction'` se il supporto è vuoto.

---

## 4. Ablation Study sul Validation Set ($N_{\text{val}} = 3.272$)

Tutti gli iperparametri e le scelte architetturali sono stati fissati **esclusivamente sul Validation Set** ([03_ablations_val.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/03_ablations_val.py), [ablations_val.json](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/ablations_val.json)). La verifica preliminare ha confermato accordo numerico a precisione di macchina (**max abs diff = $4.441 \times 10^{-16}$**) tra il valutatore vettorizzato di validation e il kernel `Core.execute()`.

### 4.1 Ablation 1: Rappresentazione (Traslazionale vs Rotazionale + Bounding Box)

| Configurazione | Dim $d_-$ | $T_0^*$ (Val) | Complete Cls Acc | Complete Man Acc | Fore $\text{ADE}_1$ raw (anc $t_7$) | Fore $\text{minADE}_{20}$ raw (anc $t_7$) | Center-50 ADE (px) | Center-50 Cls Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `trans_no_bbox` (solo trasl.) | 76 | 0.50 | 85.12% | 85.51% | 53.84 (47.45) | 27.13 (23.06) | 30.45 | 84.32% |
| `rot_no_bbox` (rotazionale) | 76 | 1.00 | 85.94% | **86.61%** | **52.19 (47.44)** | **25.02 (23.19)** | **24.45** | 85.94% |
| **`rot_bbox_bal` ($w_{\text{bb}}=0.35$)** | **116** | **1.00** | **86.09%** | **86.31%** | **52.95 (48.19)** | **25.82 (23.53)** | **24.77** | **86.25%** |
| `rot_bbox_raw` ($w_{\text{bb}}=1.00$) | 116 | 2.00 | **86.34%** | 84.72% | 57.50 (50.55) | 27.51 (24.15) | 28.16 | **86.61%** |

**Osservazioni chiave:**
- L'**allineamento rotazionale** (`rot_no_bbox` vs `trans_no_bbox`) abbatte l'errore di infilling `center_50` da 30.45 a **24.45 px (−19.7%)**, riduce il `minADE_20` grezzo da 27.13 a **25.02 px (−7.8%)** e aumenta sia la classificazione di manovra (+1.10 pp) sia quella di classe (+0.82 pp).
- Aggiungere 40 dimensioni di bounding box con peso pieno (`w=1.00`) degrada gravemente la cinematica (Forecasting +5.31 px, Center-50 +3.71 px, Manovra −1.89 pp) perché le 40 copie quasi costanti di $(w_t, h_t)$ dominano la distanza euclidea isotropa. Il bilanciamento **`rot_bbox_bal` ($w_{\text{bb}}=0.35$)** recupera quasi interamente la precisione cinematica di `rot_no_bbox` (entro 0.32 px su `center_50`) guadagnando al contempo sul riconoscimento d'oggetto (`86.09%` / `86.25%`). Viene dunque selezionato come **unica architettura unificata** per tutti i test.

### 4.2 Ablation 2: Temperatura $T_0$ Fissa vs Scaling Adattivo $T_{\text{eff}} = T_0 \cdot |M|/d$

| $T_0$ | Fixed $T$: MaskAvg Cls | Fixed $T$: MaskAvg Man | Fixed $T$: Fore $\text{ADE}_1$ | Fixed $T$: C50 ADE | Adaptive $T_{\text{eff}}$: MaskAvg Cls | Adaptive $T_{\text{eff}}$: MaskAvg Man | Adaptive $T_{\text{eff}}$: Fore $\text{ADE}_1$ | Adaptive $T_{\text{eff}}$: C50 ADE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 82.38% | 80.05% | 54.96 | 24.65 | 80.99% | 79.99% | 57.79 | 25.34 |
| 0.25 | 84.35% | **80.25%** | **52.90** | **24.26** | 82.66% | 80.04% | 55.12 | 24.53 |
| 0.50 | 85.75% | 79.87% | 53.48 | 24.89 | 84.11% | **80.06%** | 53.29 | **24.25** |
| **1.00*** | **86.56%** | 79.19% | 56.61 | 26.90 | 85.55% | **79.84%** | **52.95** | **24.77** |
| 2.00 | 87.42% | 78.32% | 62.15 | 30.49 | 86.61% | 79.10% | 55.07 | 26.63 |
| 4.00 | 87.43% | 77.58% | 70.90 | 36.84 | 87.32% | 78.04% | 59.64 | 30.03 |
| 8.00 | 86.25% | 76.41% | 83.89 | 48.05 | **87.65%** | 77.27% | 66.93 | 35.99 |

*\*Sia il criterio zero-shot sui soli dati completi sia il criterio congiunto su validation selezionano esattamente **$T_0 = 1.0$**.*

A $T_0 = 1.0$, lo **scaling adattivo $T_{\text{eff}} = T_0 \cdot |M|/d$** riduce l'errore di forecasting da 56.61 a **52.95 px (−3.66 px)**, l'errore di infilling `center_50` da 26.90 a **24.77 px (−2.13 px)** e migliora il riconoscimento di manovra (+0.65 pp), evitando il sovra-smussamento della distribuzione di Boltzmann quando il 50–60% delle coordinate è assente. Viceversa, per la classificazione dell'oggetto (dominata da pochi parametri di scala), una temperatura leggermente più calda (`fixed T = 1.0`) riduce la varianza di etichetta (+1.01 pp). Sul Test Set valuteremo pertanto entrambe le modalità.

### 4.3 Ablation 3: Dimensione della Memoria $N$ vs Accuratezza e Latenza Reale (`Core.execute()`)

| Testimoni $N$ | Latenza `Core.execute()` (ms/query) | Throughput (q/s) | Complete Cls Acc | Complete Man Acc | Fore $\text{ADE}_1$ (px) | Fore $\text{minADE}_{20}$ (px) | Center-50 ADE (px) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | **0.22** | 4.545 | 84.87% | 84.08% | 59.49 | 32.93 | 33.11 |
| 1.000 | **0.30** | 3.333 | 84.87% | 83.68% | 61.37 | 31.91 | 32.06 |
| 2.000 | **0.54** | 1.852 | 84.66% | 85.36% | 56.57 | 30.42 | 30.16 |
| 4.000 | **1.03** | 971 | 85.70% | 84.84% | 56.27 | 27.85 | 28.31 |
| 8.000 | **2.12** | 472 | 85.24% | 86.31% | 53.33 | 26.50 | 25.70 |
| **16.019 (full)** | **4.76** | **210** | **86.09%** | **86.31%** | **52.95** | **25.82** | **24.77** |

La latenza di `Core.execute()` scala linearmente in $O(N \cdot d)$ da **0.22 ms/query** ($N=500$) a **4.76 ms/query** ($N=16.019$, oltre 210 inferenze/s su singolo core CPU Apple), mentre gli errori di traiettoria migliorano monotonicamente all'aumentare della densità di copertura del manifold di memoria (da 32.93 a 25.82 px in `minADE_20`, −21.6%, e da 33.11 a 24.77 px su `center_50`, −25.2%).

![Ablation studies su rappresentazione, temperatura adattiva e dimensione memoria](figures/fig4_ablations.png)

---

## 5. Risultati Sperimentali sul Test Set TrajNet ($N_{\text{test}} = 3.969$)

Tutte le predizioni di Syn²Pre in questa sezione sono prodotte da **83.825 esecuzioni live di `Core.execute()`** ([04_eval_syn2pre_test.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/04_eval_syn2pre_test.py)); tutte le baseline locali sono addestrate e valutate sugli stessi identici split, feature e maschere ([05_eval_baselines.py](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/src/05_eval_baselines.py)).

### 5.1 Task A — Riconoscimento di Classe e Manovra sotto Occlusioni

#### Accuratezza di Classe dell'Oggetto (6 classi, %)

| Modello | Full | Early 20% | Early 40% | Early 60% | End 25% | End 50% | **ID Avg** *(End/Early)* | Start 25% | Start 50% | Ctr 25% | Ctr 50% | Real Occ (`N=217`) | **OOD Avg** *(St/Ctr/Real)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Syn²Pre (Adap $T$, ZS)** | 87.63 | 85.69 | 87.08 | 87.33 | 87.43 | 87.28 | 86.96 | 87.40 | 86.80 | 87.33 | 87.25 | 91.70 | **88.10** |
| **Syn²Pre (Fixed $T$, ZS)** | 87.63 | **88.33** | 88.16 | 88.44 | 88.16 | 88.26 | 88.27 | 88.76 | 88.74 | 87.88 | 88.28 | 92.63 | **89.26** |
| 1-NN (obs) | 81.46 | 78.66 | 80.50 | 80.27 | 81.46 | 80.05 | 80.19 | 80.75 | 79.36 | 81.58 | 81.88 | 81.11 | 80.94 |
| 5-NN (obs) | 86.67 | 83.22 | 85.29 | 85.26 | 86.27 | 85.14 | 85.03 | 86.62 | 85.51 | 86.90 | 86.75 | 91.24 | 87.40 |
| MLP Clean (imp) | 87.73 | 85.41 | 87.65 | 89.29 | 89.17 | 88.86 | 88.08 | 89.19 | 88.76 | 89.67 | 89.44 | **93.55** | 90.12 |
| MLP End-Mask | 86.95 | 85.16 | 86.04 | 86.55 | 86.77 | 86.57 | 86.22 | **73.27** | **69.49** | 86.39 | 86.82 | **81.57** | **79.51** |
| BiGRU Clean (imp) | **88.18** | 87.02 | **88.89** | **89.80** | **89.87** | **89.32** | **88.98** | **90.20** | **89.54** | **90.30** | **90.00** | 93.09 | **90.63** |
| BiGRU End-Mask | 87.50 | 86.02 | 86.92 | 86.82 | 87.15 | 86.95 | 86.77 | **80.45** | **81.00** | 87.00 | 86.14 | 87.10 | **84.34** |

#### Accuratezza di Manovra Cinematica (5 classi, %)

| Modello | Full | Early 20% | Early 40% | Early 60% | End 25% | End 50% | **ID Avg** *(End/Early)* | Start 25% | Start 50% | Ctr 25% | Ctr 50% | Real Occ (`N=217`) | **OOD Avg** *(St/Ctr/Real)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Syn²Pre (Adap $T$, ZS)** | 88.64 | 81.36 | 81.83 | 83.93 | 85.64 | 82.92 | 83.13 | 86.87 | 83.93 | 89.22 | 89.27 | 79.26 | **85.71** |
| **Syn²Pre (Fixed $T$, ZS)** | 88.64 | 81.81 | 82.16 | 83.52 | 85.11 | 82.54 | 83.03 | 86.07 | 83.35 | 88.46 | 87.91 | 78.34 | 84.82 |
| 1-NN (obs) | 91.96 | 72.54 | 76.49 | 82.69 | 87.58 | 79.44 | 79.75 | 89.75 | 84.05 | 91.74 | 91.08 | 83.41 | 88.00 |
| 5-NN (obs) | 92.22 | 80.52 | 82.69 | 85.66 | 89.09 | 84.05 | 84.40 | **90.15** | **85.26** | 92.64 | 92.16 | 86.17 | **89.28** |
| MLP Clean (imp) | 96.17 | **68.83** | **68.25** | **67.25** | **71.05** | **65.20** | **68.12** | 76.11 | 71.28 | 77.02 | 75.23 | 82.03 | **76.34** |
| MLP End-Mask | 95.89 | 83.30 | 84.73 | 88.23 | 92.09 | 86.12 | 86.89 | **66.92** | **63.21** | **94.56** | **92.24** | 88.94 | **81.17** |
| BiGRU Clean (imp) | **97.20** | **68.93** | **68.56** | **68.61** | **72.41** | **68.36** | **69.37** | 76.42 | 71.20 | 77.65 | 75.06 | 83.87 | **76.84** |
| BiGRU End-Mask | 95.14 | **83.80** | **85.49** | **89.22** | **92.82** | **86.57** | **87.58** | **80.30** | 84.08 | 92.97 | 89.97 | **89.86** | 87.44 |

**Analisi diagnostica del Task A:**
1. **Perché `MLP_clean` e `BiGRU_clean` reggono sulla classe ma crollano sulle manovre:** la classe d'oggetto dipende fortemente dalla scala statica del bounding box $(w_t, h_t)$ e dalla velocità scalare, invarianti sui frame superstiti; al contrario, la **manovra cinematica** è una proprietà geometrica spazio-temporale globale: sostituire i blocchi mancanti con zeri fa precipitare `MLP_clean` da 96.17% a **68.12% (−28.05 pp)** e `BiGRU_clean` da 97.20% a **69.37% (−27.83 pp)**. Syn²Pre *zero-shot* supera entrambi di **+12.01 / +12.20 pp** sulle maschere OOD ($p < 10^{-200}$).
2. **Overfitting alla geometria delle maschere nei modelli *mask-trained*:** `MLP_end_mask` e `BiGRU_end_mask` vincono in-distribution sulle maschere finali (`ID Avg` manovra 86.89% / 87.58% vs Syn²Pre 83.13%), ma quando la maschera passa al blocco iniziale (`start_25`/`start_50`, dove $p_0$ è occluso) o alle occlusioni reali (`real_occ`), `MLP_end_mask` crolla a **69.49% classe / 63.21% manovra** su `start_50` e **81.57% classe** su `real_occ`, mentre `BiGRU_end_mask` scende a **80.45% classe / 80.30% manovra** su `start_25`. Syn²Pre mantiene **86.80%–92.63% classe** e **83.93%–89.27% manovra** con un profilo pressoché piatto su ogni geometria di occlusione (**+8.23 pp** classe e **+7.85 pp** manovra su `MLP_end_mask` OOD, $p < 10^{-119}$; **+3.56 pp** classe su `BiGRU_end_mask` OOD, $p = 1.2 \times 10^{-56}$).
3. **Confronto con k-NN e calibrazione:** Syn²Pre batte nettamente `1-NN` (+6.36 pp classe OOD, $p < 10^{-169}$; +3.39 pp manovra ID, $p < 10^{-54}$) e supera `5-NN` sulla classe (+0.75 pp OOD, $p = 1.45 \times 10^{-6}$; +1.93 pp ID, $p < 10^{-33}$), mantenendo un'ottima calibrazione probabilistica (`NLL` su `early_40`: `0.576` classe / `0.808` manovra con Adaptive $T$; `0.457` / `0.682` con Fixed $T$). `5-NN` conserva un leggero vantaggio di accuratezza sulle manovre OOD (89.28% vs 85.71%) perché la scelta di $T_0=1.0$ media su più testimoni intorno ai confini netti delle soglie angolari ($\pm 25^\circ$).

![Robustezza al riconoscimento sotto 11 geometrie di occlusione](figures/fig2_task_a_occlusion_robustness.png)

---

### 5.2 Task B — Completamento di Traiettorie (Forecasting 8 → 12 & Occlusion Infilling)

#### Task B1: Forecasting Standard SDD ($8 \to 12$ step, 4.8 s, pixel nativi)

| Modello | Modalità | All $\text{ADE}$ (px) | All $\text{FDE}$ (px) | **Ped $\text{ADE}$** (px) | **Ped $\text{FDE}$** (px) | Biker $\text{ADE}$ (px) |
|---|---|---:|---:|---:|---:|---:|
| **Syn²Pre (Adap $T$) `mean` raw** | Det. ($K=1$) | 34.97 | 66.80 | 23.49 | 40.89 | 71.43 |
| **Syn²Pre (Adap $T$) `mean` anc $t_7$** | Det. ($K=1$) | **30.38** | **63.12** | **19.22** | **37.35** | 66.61 |
| Syn²Pre (Adap $T$) `map` anc $t_7$ | Det. ($K=1$) | 37.36 | 78.16 | 24.60 | 49.27 | 79.67 |
| Syn²Pre (Fixed $T$) `mean` anc $t_7$ | Det. ($K=1$) | 31.83 | 65.45 | 21.20 | 40.92 | 66.61 |
| **Syn²Pre `Top-20` raw** *(da $w_i$)* | Multimod. ($K=20$) | 16.03 | 25.66 | 10.76 | 16.20 | 33.06 |
| **Syn²Pre `Top-20` anc $t_7$** *(da $w_i$)* | Multimod. ($K=20$) | **14.25** | 25.02 | **9.50** | **15.49** | 29.45 |
| Syn²Pre `Samp-20` anc $t_7$ *(camp. da $w_i$)* | Multimod. ($K=20$) | 18.50 | 34.28 | 10.77 | 17.88 | 42.58 |
| Syn²Pre `Div-20` anc $t_7$ *(diversi da $w_i$)* | Multimod. ($K=20$) | 14.72 | **24.49** | 10.36 | 16.42 | **28.70** |
| CV (last-step) | Det. ($K=1$) | 27.31 | 58.22 | 18.47 | 36.94 | **56.21** |
| **CV (smooth 3-step)** | Det. ($K=1$) | **25.69** | **54.79** | **16.13** | **32.35** | 57.17 |
| 1-NN (obs, anc $t_7$) | Det. ($K=1$) | 37.35 | 78.15 | 24.59 | 49.25 | 79.67 |
| 5-NN (obs, anc $t_7$) | Det. ($K=1$) | 30.11 | 63.40 | 19.17 | 38.17 | 66.09 |
| MLP Clean (imp, anc $t_7$) | Det. ($K=1$) | 83.94 | 158.68 | 49.67 | 93.85 | 202.24 |
| MLP End-Mask (ID, anc $t_7$) | Det. ($K=1$) | 26.43 | 55.50 | 16.92 | 33.17 | 57.37 |
| BiGRU Clean (imp, anc $t_7$) | Det. ($K=1$) | 119.13 | 190.48 | 73.67 | 116.43 | 277.04 |
| BiGRU End-Mask (ID, anc $t_7$) | Det. ($K=1$) | 25.70 | 55.40 | 16.36 | 33.13 | 56.46 |

**Breakdown del Forecasting per tipo di manovra (ADE in pixel nativi):**

| Manovra (Test $N$) | CV (smooth 3-step) | BiGRU End-Mask (ID) | Syn²Pre `mean` ($K=1$) | **Syn²Pre `Top-20` ($K=20$)** | Riduzione vs CV |
|---|---:|---:|---:|---:|---:|
| `static` ($N=699$) | 1.79 | 2.48 | 2.40 | **0.84** | −53.1% |
| `straight` ($N=2.736$) | 21.94 | 23.68 | 28.50 | **13.21** | −39.8% |
| `turn_left` ($N=227$) | 70.64 | 62.57 | 75.15 | **35.90** | **−49.2%** |
| `turn_right` ($N=232$) | 88.55 | 75.10 | 83.17 | **40.14** | **−54.7%** |
| `u_turn` ($N=75$) | 54.63 | 50.98 | 60.49 | **31.87** | **−41.7%** |

- L'ancoraggio $C^0$ all'ultimo punto osservato $p_7$ (zero leakage) riduce l'errore `mean` di Syn²Pre di **−4.60 px** (da 34.97 a 30.38 px) e conferma la superiorità dello scaling adattivo sul fisso (**−1.46 px**, 95% CI `[−1.78, −1.11]`, $p = 1.6 \times 10^{-17}$).
- Sul piano deterministico ($K=1$), `CV (smooth 3-step)` e `BiGRU_end_mask` risultano imbattibili sui tratti rettilinei (`straight`, 69% del test set), confermando il celebre risultato di Schöller et al. (IEEE RA-L 2020). Tuttavia, sui biforcamenti e sulle svolte (`turn_left`, `turn_right`, `u_turn`), **ogni predittore deterministico unimodale è costretto a mediare traiettorie incompatibili** (`CV`: 70.6–88.6 px; `BiGRU`: 62.6–75.1 px; `Syn²Pre mean`: 75.2–83.2 px), mentre il **posteriore multimodale `Top-20` di Syn²Pre** cattura nativamente i rami alternativi e dimezza l'errore (`35.9–40.1 px`, **−49% / −55%** rispetto a CV).

#### Task B2: Trajectory Infilling (Occlusioni Centrali 25%, 50% e Occlusioni Reali Interne `occluded=1`)

| Modello | Center-25% ADE (px) | Center-25% RMSE (px) | Center-50% ADE (px) | Center-50% RMSE (px) | Real Interior (`N=57`) ADE (px) | Real Interior (`N=57`) RMSE (px) |
|---|---:|---:|---:|---:|---:|---:|
| **Linear Interpolation** | 3.96 | 4.30 | 7.89 | 8.68 | **9.60** | **10.48** |
| **Cubic Spline Interpolation** | **3.83** | **4.20** | **6.99** | **7.85** | 11.99 | 13.14 |
| 5-NN (obs) | 11.57 | 12.10 | 14.33 | 15.71 | 28.64 | 30.68 |
| **Syn²Pre (Adap $T$, ZS) `mean`** | **13.94** | **14.49** | **16.79** | **18.42** | **33.19** | **35.31** |
| Syn²Pre (Adap $T$, ZS) `map` | 14.10 | 14.73 | 17.65 | 19.38 | 37.26 | 39.48 |
| Syn²Pre (Fixed $T$, ZS) `mean` | 14.75 | 15.31 | 19.03 | 20.78 | 35.12 | 37.37 |
| 1-NN (obs) | 14.10 | 14.73 | 17.65 | 19.38 | 37.26 | 39.48 |
| MLP End-Mask *(OOD)* | 13.80 | 14.54 | 19.99 | 22.18 | 43.58 | 48.62 |
| BiGRU End-Mask *(OOD)* | 11.83 | 13.20 | 21.43 | 25.36 | 44.60 | 50.20 |
| MLP Clean (imp) | 46.83 | 48.30 | 80.37 | 86.23 | 105.49 | 113.26 |
| BiGRU Clean (imp) | 69.12 | 71.38 | 86.33 | 92.06 | 143.64 | 151.86 |

**Breakdown dell'infilling `center_50` per manovra (ADE in px):** `static` (Lin 0.52 / Cub 1.01 / Syn 2.15 / BiGRU_end 4.87), `straight` (Lin 6.78 / Cub 7.25 / Syn 17.41 / BiGRU_end 21.17), `turn_left` (Lin 22.46 / Cub 11.92 / Syn **30.62** vs BiGRU_end 38.28 / MLP_end 38.73), `turn_right` (Lin 26.94 / Cub 13.03 / Syn **34.66** vs BiGRU_end 49.63 / MLP_end 48.32), `u_turn` (Lin 14.13 / Cub 19.72 / Syn **33.66** vs BiGRU_end 47.00).

**Due lezioni scientifiche nitide emergono dal Task B2:**
1. **Tra modelli predittivi/apprendimento:** Syn²Pre *zero-shot* domina tutti i modelli neurali su occlusioni centrali ampie (`center_50`: **−3.20 px** vs `MLP_end_mask`, $p = 2.1 \times 10^{-43}$; **−4.63 px** vs `BiGRU_end_mask`, $p = 2.5 \times 10^{-48}$; **−63.6 / −69.5 px** vs `MLP/BiGRU_clean`, $p = 0$) e sulle **occlusioni naturali reali** (`33.19 px` vs `43.58 / 44.60 px` dei modelli mask-trained e `105.5 / 143.6 px` dei modelli clean). L'adaptive temperature batte la temperatura fissa su tutti e tre i test di infilling (`center_50`: −2.23 px, $p = 3.9 \times 10^{-174}$; `real_occ_interior`: −1.93 px, Wilcoxon $p = 0.0086$).
2. **Confronto onesto con l'interpolazione geometrica:** quando entrambi i bordi della lacuna sono noti e privi di rumore estremo, l'interpolazione lineare/spline sfrutta direttamente il vincolo di passaggio per i due estremi osservati (`3.83–9.60 px`), mentre Syn²Pre ricostruisce la traiettoria globale mediando i testimoni senza *clamping* ai bordi della lacuna (anche se nelle curve strette come `#76` in Figura 5 l'interpolazione lineare taglia la corda mentre Syn²Pre segue la curvatura). D'altro canto, l'interpolazione è strutturalmente incapace di effettuare forecasting, di gestire occlusioni aperte (`start`/`end`) o di classificare classe e manovra.

![Benchmark di Forecasting e Infilling su SDD](figures/fig3_task_b_forecast_infill.png)

![Esempi qualitativi di traiettorie ricostruite su SDD (Forecasting, Infilling e Occlusione Reale)](figures/fig5_qualitative_trajectories.png)

---

### 5.3 Task C — Inferenza Bidirezionale Congiunta e Query Inverse (`hard=True`)

1. **Inferenza congiunta in una singola chiamata:** Tutti i risultati di Task A (`early_40`, `center_25`, `center_50`, `real_occ`) e di Task B (`forecast_8_12`, `center_25`, `center_50`, `real_occ_interior`) derivano **esattamente dalla stessa singola chiamata `Core.execute()`** per campione: un unico passaggio di riflessione/realizzazione produce simultaneamente classe, manovra, traiettoria media, testimone MAP e distribuzione multimodale $w_i$.
2. **Clamping bilaterale (`Class-Conditioned Forecasting`):** Fissando congiuntamente la classe vera dell'agente sul confine $R^+$ (`plus=[onehot_class, None*5]`, `hard=False`) e gli 8 step osservati su $R^-$, `Core.execute()` restringe il potenziale energetico ai testimoni coerenti con la classe (`ADE_1` anc $t_7$: `30.64 px` All, `19.65 px` Ped, `66.46 px` Biker — con un leggero miglioramento sui `Biker`, −0.16 px, e una lieve riduzione del numero effettivo di vicini su classi dense come `Pedestrian` perché la penalità di energia $+2$ su $R^+$ riduce i testimoni di altre classi con cinematica simile).
3. **Query Inverse Esatte (`minus=None, plus=..., hard=True, tolerance=1e-8`):**

| Query Inversa su $R^+$ (`hard=True`) | Status | Supporto $N_{\text{compat}}$ | Velocità Media Canonica (px/s) | Lunghezza Arco (px) | Spostamento Netto (px) | Angolo Virata $\Delta\theta$ |
|---|---|---:|---:|---:|---:|---:|
| Classe = `Pedestrian` | `compatible` | 9.864 | **19.8** | 150.8 | 150.8 | +0.0° |
| Classe = `Biker` | `compatible` | 3.118 | **71.4** | 542.9 | 542.6 | +1.7° |
| Classe = `Skater` | `compatible` | 174 | **55.5** | 422.9 | 421.5 | +6.9° |
| Classe = `Cart` | `compatible` | 164 | **32.4** | 246.3 | 245.8 | −2.0° |
| Classe = `Car` *(molte auto parcheggiate in `nexus`)* | `compatible` | 2.581 | **3.0** | 22.5 | 22.4 | −1.2° |
| Classe = `Bus` | `compatible` | 118 | **11.5** | 87.5 | 87.2 | −4.4° |
| Manovra = `static` | `compatible` | 5.032 | 0.4 | **2.9** | **2.9** | **+0.8°** |
| Manovra = `straight` | `compatible` | 8.896 | 42.0 | **319.2** | **319.1** | **+1.4°** |
| Manovra = `turn_left` | `compatible` | 974 | 43.5 | **330.3** | **297.4** | **−50.0°** |
| Manovra = `turn_right` | `compatible` | 938 | 44.6 | **338.7** | **311.5** | **+44.5°** |
| Manovra = `u_turn` | `compatible` | 179 | 10.2 | **77.3** | **15.7** | **−175.5°** |
| Coppia (`Bus` $\land$ `u_turn`) | **`contradiction`** | **0** | — | — | — | *(nessun bus fa inversione a U)* |
| Vincolo impossibile (`Pedestrian=1` $\land$ `Biker=1`) | **`contradiction`** | **0** | — | — | — | *(mutuamente esclusivi)* |

La Figura 6 mostra come le query inverse `hard=True` sintetizzino prototipi cinematici perfettamente interpretabili sia lungo l'asse di velocità delle 6 classi, sia nella geometria simmetrica delle 5 manovre, rilevando senza eccezioni le 2 contraddizioni (`Bus ∧ u_turn` tra le 30 coppie `(classe, manovra)` e il vincolo mutuamente esclusivo `Pedestrian ∧ Biker`).

![Prototipi cinematici canonici estratti tramite query inverse hard=True](figures/fig6_task_c_inverse_queries.png)

---

## 6. Significatività Statistica (Bootstrap 95% CI, McNemar e Wilcoxon)

Tutti i confronti chiave sul Test Set sono stati verificati con **bootstrap accoppiato a 2.000 ricampionamenti**, **test di McNemar** (classificazione binaria accoppiata) e **test $t$ accoppiato + Wilcoxon signed-rank** (errori continui di traiettoria), salvati integralmente in [statistical_tests.json](file:///Users/denis/Documents/Universit%C3%A0/Machine%20Learning/Syn2Pre_Student_Research_Pack_2026-12-10_Basic/Progetti/esame/results/statistical_tests.json):

| Confronto (A vs B) | Metrica / Task | $\Delta$ Medio (A − B) | Bootstrap 95% CI | p-value (McNemar / Wilcoxon) | Esito |
|---|---|---:|---|---:|---|
| **Syn²Pre (Adap)** vs **Syn²Pre (Fixed)** | Forecast $\text{ADE}_1$ All (px) | **−1.46 px** | `[−1.78, −1.11]` | $2.5 \times 10^{-151}$ (Wilc.) | Adap vince ($p \ll 10^{-15}$) |
| **Syn²Pre (Adap)** vs **Syn²Pre (Fixed)** | Center-50 Infill ADE (px) | **−2.23 px** | `[−2.39, −2.07]` | $2.2 \times 10^{-234}$ (Wilc.) | Adap vince ($p \ll 10^{-15}$) |
| **Syn²Pre (Adap)** vs **Syn²Pre (Fixed)** | Real Interior Infill ADE (px) | **−1.93 px** | `[−3.66, −0.31]` | $0.0086$ (Wilc.) | Adap vince ($p < 0.01$) |
| **Syn²Pre `Top-20`** vs **CV (smooth 3)** | Forecast ADE All (px) | **−11.43 px** | `[−12.18, −10.65]` | $< 10^{-300}$ (Wilc.) | Syn²Pre $K=20$ vince |
| **Syn²Pre `Top-20`** vs **CV (smooth 3)** | Forecast ADE Ped (px) | **−6.64 px** | `[−7.06, −6.21]` | $1.9 \times 10^{-254}$ (Wilc.) | Syn²Pre $K=20$ vince |
| **Syn²Pre `mean`** vs **CV (smooth 3)** | Forecast $\text{ADE}_1$ All (px) | **+4.69 px** | `[+3.95, +5.44]` | $2.4 \times 10^{-71}$ (Wilc.) | CV vince ($K=1$) |
| **Syn²Pre `mean`** vs **MLP Clean** | Forecast $\text{ADE}_1$ All (px) | **−53.57 px** | `[−55.85, −51.43]` | $< 10^{-300}$ (Wilc.) | Syn²Pre vince |
| **Syn²Pre `mean`** vs **BiGRU Clean** | Forecast $\text{ADE}_1$ All (px) | **−88.76 px** | `[−92.08, −85.71]` | $< 10^{-300}$ (Wilc.) | Syn²Pre vince |
| **Syn²Pre (Adap)** vs **MLP End-Mask** | Center-50 Infill ADE (px, OOD) | **−3.20 px** | `[−3.66, −2.75]` | $7.1 \times 10^{-50}$ (Wilc.) | Syn²Pre vince (OOD) |
| **Syn²Pre (Adap)** vs **BiGRU End-Mask** | Center-50 Infill ADE (px, OOD) | **−4.63 px** | `[−5.25, −4.03]` | $8.3 \times 10^{-70}$ (Wilc.) | Syn²Pre vince (OOD) |
| **Syn²Pre (Adap)** vs **BiGRU End-Mask** | Real Interior ADE (px, $N=57$) | **−11.41 px** | `[−23.61, −1.12]` | $0.0413$ ($t$-test) | Syn²Pre vince (OOD) |
| **Syn²Pre (Adap)** vs **Linear Interp** | Center-50 Infill ADE (px) | **+8.91 px** | `[+8.49, +9.30]` | $< 10^{-300}$ (Wilc.) | Linear Interp vince |
| **Syn²Pre (Adap)** vs **MLP End-Mask** | OOD Class Acc (pooled) | **+8.23 pp** | `[+7.67, +8.78]` | $1.0 \times 10^{-179}$ (McN.) | Syn²Pre vince (OOD) |
| **Syn²Pre (Adap)** vs **MLP End-Mask** | OOD Maneuver Acc (pooled) | **+7.85 pp** | `[+7.18, +8.49]` | $5.0 \times 10^{-120}$ (McN.) | Syn²Pre vince (OOD) |
| **Syn²Pre (Adap)** vs **BiGRU End-Mask** | OOD Class Acc (pooled) | **+3.56 pp** | `[+3.13, +4.03]` | $1.2 \times 10^{-56}$ (McN.) | Syn²Pre vince (OOD) |
| **Syn²Pre (Adap)** vs **MLP Clean** | OOD Maneuver Acc (pooled) | **+12.20 pp** | `[+11.47, +12.98]` | $7.1 \times 10^{-211}$ (McN.) | Syn²Pre vince |
| **Syn²Pre (Adap)** vs **BiGRU Clean** | OOD Maneuver Acc (pooled) | **+12.01 pp** | `[+11.25, +12.78]` | $1.1 \times 10^{-201}$ (McN.) | Syn²Pre vince |
| **Syn²Pre (Adap)** vs **1-NN (obs)** | OOD Class Acc (pooled) | **+6.36 pp** | `[+5.92, +6.80]` | $6.7 \times 10^{-170}$ (McN.) | Syn²Pre vince |

---

## 7. Confronto Approfondito con la Letteratura Scientifica su SDD

### 7.1 Tabella Comparativa con i Benchmark Pubblicati su SDD ($8 \to 12$ Step, 4.8 s, Pixel)

| Metodo | Anno / Venue | Tipo / Contesto Usato | Metrica Esatta | ADE (px) $\downarrow$ | FDE (px) $\downarrow$ | Note di Protocollo |
|---|---|---|---|---:|---:|---|
| **Linear / CV** *(Alahi et al. / Sadeghian et al.)* | 2016–2019 (CVPR) | Cinematico, singolo agente | $\text{ADE}_1 / \text{FDE}_1$ ($K=1$) | ~37.11 | ~63.51 | SDD TrajNet standard (riportato in SoPhie/PECNet) |
| **Social-LSTM** *(Alahi et al.)* | 2016 (CVPR) | LSTM + Social Pooling | $\text{ADE}_1 / \text{FDE}_1$ ($K=1$) | 31.19 | 56.97 | Multi-agente, senza mappa RGB |
| **Social-GAN** *(Gupta et al.)* | 2018 (CVPR) | GAN + Social Pooling | $\text{minADE}_{20} / \text{minFDE}_{20}$ | 27.23 | 41.44 | Multi-agente, Best-of-20, senza mappa RGB |
| **SoPhie** *(Sadeghian et al.)* | 2019 (CVPR) | Attentive GAN + Social + **RGB Map** | $\text{minADE}_{20} / \text{minFDE}_{20}$ | 16.27 | 29.38 | Multi-agente + CNN su immagine aerea |
| **PECNet** *(Mangalam et al.)* | 2020 (ECCV) | CVAE Endpoint + Non-local Social | $\text{minADE}_{20} / \text{minFDE}_{20}$ | 9.96 | 15.88 | Multi-agente, TrajNet SDD split, senza mappa RGB |
| **Trajectron++** *(Salzmann et al.)* | 2020 (ECCV) | Graph CVAE + Dinamica + **Mappa** | $\text{minADE}_{20} / \text{minFDE}_{20}$ | 8.98 | 11.43 | Multi-agente + eterogeneità + mappa (riportato in Y-Net/MID) |
| **MID** *(Gu et al.)* | 2022 (CVPR) | Diffusion Model + Social Encoder | $\text{minADE}_{20} / \text{minFDE}_{20}$ | 9.73 | 15.32 | Multi-agente, diffusione iterativa, senza mappa RGB |
| **LED** *(Mao et al.)* | 2023 (CVPR) | Leapfrog Diffusion + Social | $\text{minADE}_{20} / \text{minFDE}_{20}$ | 8.48 | 11.66 | Multi-agente, diffusione accelerata, senza mappa RGB |
| **Y-Net** *(Mangalam et al.)* | 2021 (ICCV) | U-Net Heatmap + **Semantic RGB Map** | $\text{minADE}_{20} / \text{minFDE}_{20}$ | **7.85** | **11.85** | Multi-agente + mappa semantica segmentata + TTST |
| --- | --- | --- | --- |---:|---:|---|
| *Nostro CV (smooth 3-step) — All / Ped* | 2026 (locale) | Cinematico, singolo agente | $\text{ADE}_1 / \text{FDE}_1$ ($K=1$) | 25.69 / 16.13 | 54.79 / 32.35 | Nostro split TrajNet 17 video (non-overlapping) |
| *Nostro BiGRU End-Mask — All / Ped* | 2026 (locale) | BiGRU multi-task, singolo agente | $\text{ADE}_1 / \text{FDE}_1$ ($K=1$) | 25.70 / 16.36 | 55.40 / 33.13 | Stesso split, addestrato su maschere forecasting |
| **Nostro Syn²Pre `mean` anc — All / Ped** | **2026 (questo studio)** | **CoreISA 0.1, singolo agente, 0-training** | $\text{ADE}_1 / \text{FDE}_1$ ($K=1$) | **30.38 / 19.22** | **63.12 / 37.35** | Stesso split, singola `Instruction` unificata |
| **Nostro Syn²Pre `Top-20` anc — All / Ped** | **2026 (questo studio)** | **CoreISA 0.1, posteriore $w_i$, 0-training** | $\text{minADE}_{20} / \text{minFDE}_{20}$ | **14.25 / 9.50** | **25.02 / 15.49** | Stesso split, $K=20$ testimoni dal posteriore $w_i$ |
| **Nostro Syn²Pre `Div-20` anc — All / Ped** | **2026 (questo studio)** | **CoreISA 0.1, diversi da $w_i$, 0-training** | $\text{minADE}_{20} / \text{minFDE}_{20}$ | **14.72 / 10.36** | **24.49 / 16.42** | Stesso split, selezione pesata per diversità |

### 7.2 Audit Rigoroso delle Differenze di Protocollo (Evitare Confronti Impropri)
Confrontare numeri grezzi tra lavori su SDD senza esplicitare le differenze di protocollo è una fonte classica di bias in letteratura. Evidenziamo esplicitamente **cinque differenze metodologiche sostanziali** tra il nostro protocollo e i paper citati:

1. **Finestre non sovrapposte vs subset TrajNet pre-filtrato:** PECNet, Y-Net, MID e LED utilizzano tipicamente i file pre-processati di TrajNet (che filtrano una quota di tracce statiche/molto brevi e impiegano finestre con campionamenti leggermente differenti rispetto alle nostre finestre strettamente non sovrapposte da 20 step). Ciò si riflette già nel nostro `CV (smooth 3-step)` sui Pedoni (`16.13 / 32.35 px`, che include 17.6% di finestre statiche in Test), più basso rispetto al `Linear` classico (~37.11 / 63.51 px) riportato sui sottoinsiemi TrajNet a maggiore mobilità. Di conseguenza, il nostro `9.50 / 15.49 px` sui Pedoni **non va interpretato come "Syn²Pre batte PECNet (9.96 / 15.88 px)"**, bensì come evidenza che una memoria non parametrica allineata rotazionalmente e priva di training iterativo raggiunge un ordine di grandezza competitivo sul solo moto ego-cinematico, mentre il confronto strettamente *apples-to-apples* è quello contro le nostre 9 baseline locali sullo stesso identico test set.
2. **All-Class (6 classi, inclusi Biker veloci) vs Pedestrian-Only:** gran parte della letteratura SDD (Social-LSTM, Social-GAN, PECNet, Y-Net, MID, LED) valuta principalmente o esclusivamente pedoni. Includere `Biker` (velocità media canonica **71.4 px/s** vs `Pedestrian` **19.8 px/s**, fattore $3.6\times$) alza inevitabilmente l'ADE aggregato (`14.25 px` All vs `9.50 px` Ped per Syn²Pre `Top-20`; `25.69 px` All vs `16.13 px` Ped per CV). Riportare entrambi gli strati garantisce piena trasparenza.
3. **Scala dei pixel:** in letteratura convivono storicamente due convenzioni su SDD — pixel nativi dell'immagine `reference.jpg` (~1400×1900 px, usati in PECNet, Y-Net, MID, LED e nel nostro studio) e coordinate ridimensionate a $1/5$ in alcuni lavori precoci (e conversioni in metri tramite omografie approssimate in alcuni fork di Trajectron++). Nel nostro lavoro tutte le metriche sono **strettamente in pixel nativi di `reference.jpg`**.
4. **Agente singolo vs contesto sociale e mappe semantiche RGB:** Y-Net (`7.85 / 11.85 px`), SoPhie (`16.27 / 29.38 px`) e Trajectron++ (`8.98 / 11.43 px`) ricevono in ingresso **mappe semantiche dell'ambiente** (marciapiedi, strade, edifici, alberi) e/o **le traiettorie simultanee degli agenti vicini** (social pooling / graph attention). La nostra `Instruction` Syn²Pre osserva **unicamente la cinematica e il bounding box del singolo agente target**, senza alcuna informazione su ostacoli fisici o altri agenti.
5. **Traiettorie pulite vs regime unificato multi-task con occlusioni arbitrarie:** tutti i benchmark citati addestrano reti specializzate **esclusivamente** sul task di forecasting $8 \to 12$ su traiettorie osservate pulite. Nessuno di questi modelli può, senza ri-addestramento o architetture ad hoc, eseguire simultaneamente *early recognition*, *infilling* di occlusioni centrali/reali (`occluded=1`), classificazione di classe/manovra e query inverse `hard=True` con un singolo oggetto di memoria.

### 7.3 Analisi Critica: Punti di Forza e Limiti Strutturali di Syn²Pre rispetto allo SOTA

#### Dove Syn²Pre eccelle o integra lo stato dell'arte
- **Invarianza *zero-shot* alla geometria delle occlusioni (OOD Mask Invariance):** la marginalizzazione analitica in `reflect` elimina per costruzione il problema del *distribution shift* tra maschere di training e maschere reali di test (come dimostrato dal crollo di `MLP_end_mask` e `BiGRU_end_mask` su `start_25/50`, `center_50` e `real_occ`, dove Syn²Pre guadagna fino a +8.23 pp in accuratezza e −25.6% in errore ADE).
- **Unificazione multi-task e bidirezionalità autentica:** una singola `Instruction` risolve 4 famiglie di compiti (riconoscimento, forecasting, infilling, sintesi inversa) con **zero epoch di training iterativo** (costruzione della tabella in $< 1\text{ s}$) e controllo esplicito delle contraddizioni (`hard=True`).
- **Multimodalità calibrata e interpretabilità totale:** a differenza di GAN/Diffusion black-box, ogni previsione di Syn²Pre è una combinazione convessa esplicita di testimoni reali tracciabili (`res['support']`, `res['weights']`). La distribuzione $w_i$ produce senza alcun modulo generativo aggiuntivo un ventaglio multimodale (`Top-20`) che dimezza l'errore sulle svolte rispetto ai predittori deterministici.

#### Dove i modelli SOTA Deep Learning (e metodi geometrici classici) restano superiori
1. **Assenza di contesto scenico (mappe RGB) e interazioni sociali:** senza accesso alla mappa semantica della scena (`Y-Net`, `Trajectron++`), Syn²Pre non può sapere se davanti a un pedone vi sia un edificio, un incrocio o un ostacolo, né può anticipare manovre di evitamento collisione tra agenti (`PECNet`, `MID`, `LED`). Questo spiega il divario residuo rispetto a Y-Net (`7.85 / 11.85 px`) e LED (`8.48 / 11.66 px`).
2. **Scalabilità $O(N \cdot d)$ in memoria e latenza:** la ricerca esatta in `Core.execute(mode='exact')` richiede $O(N \cdot d)$ operazioni per query (**4.76 ms/q** a $N=16.019$). Su dataset con milioni di tracce (es. Argoverse / Waymo), la ricerca esaustiva diventa proibitiva senza indici ANN, quantizzazione/quotient (`Core.quotient`) o consolidamento prototipale — compromettendo però in parte l'esattezza della marginalizzazione su maschere arbitrarie.
3. **Metrica euclidea isotropa non appresa:** Syn²Pre pesa uniformemente tutte le coordinate osservate (salvo il peso manuale $w_{\text{bbox}}=0.35$). Come emerso nell'Ablation 1 (`rot_bbox_raw` vs `rot_bbox_bal`) e nel confronto con `BiGRU_end_mask` sulle manovre complete (`97.20%` vs `88.64%`), una metrica euclidea fissa è sensibile a feature ridondanti e non apprende confini decisionali anisotropi non lineari.
4. **Mancanza di vincoli al contorno nell'infilling puro:** nell'infilling di occlusioni interne tra due estremi visibili (`center_25`, `center_50`, `real_occ_interior`), l'interpolazione lineare (`3.96–9.60 px`) e le spline cubiche (`3.83–11.99 px`) restano nettamente superiori perché impongono continuità geometrica esatta ai bordi della lacuna, mentre la media globale dei testimoni Syn²Pre introduce un residuo di discontinuità ai margini (`13.94–33.19 px`). Un'integrazione ibrida (*boundary-anchored Syn²Pre infilling* o *residual interpolation* attorno al testimone Syn²Pre) rappresenta un naturale sviluppo futuro.
5. **Sensibilità allo sbilanciamento delle masse a priori:** con massa uniforme $m_i = 1$, la distribuzione di classe nel training set (es. 9.864 `Pedestrian` vs 118 `Bus` e 2.581 `Car` spesso ferme) induce un prior forte che favorisce l'accuratezza globale ma limita la Macro-F1 sulle classi minoritarie (`37%–44%` su 6 classi). Calibrare le masse $m_i$ (o introdurre costi intrinseci $c_i$) per compensare lo sbilanciamento senza alterare la cinematica è un'ulteriore direzione di ricerca diretta in CoreISA 0.1.

---

## 8. Conclusione e Riproducibilità

Questo progetto dimostra rigorosamente sul benchmark reale dello **Stanford Drone Dataset** che la macchina relazionale **Syn²Pre (`Syn2Pre_School_04` / CoreISA 0.1)** costituisce un'alternativa metodologicamente unica nel panorama della comprensione di traiettorie in video: pur non sostituendo le architetture deep learning scene-aware quando la geometria del task è fissa e sono disponibili mappe RGB e interazioni sociali, **Syn²Pre supera significativamente le reti neurali (sia clean-imputed sia mask-trained) in regime di occlusione Out-of-Distribution e su occlusioni reali**, offrendo al contempo *forecasting multimodale nativo*, *riconoscimento congiunto di classe e manovra*, *query inverse esatte* e *rilevamento formale di contraddizioni* all'interno di un'unica rappresentazione priva di training iterativo.

### Comandi per la Riproduzione Integrale
Tutti i risultati e le figure del presente report sono riproducibili in sequenza dalla root del workspace:
```bash
/usr/local/bin/python3 Progetti/esame/src/01_eda_sdd.py
/usr/local/bin/python3 Progetti/esame/src/02_preprocess_sdd.py
/usr/local/bin/python3 Progetti/esame/src/03_ablations_val.py
/usr/local/bin/python3 Progetti/esame/src/04_eval_syn2pre_test.py
/usr/local/bin/python3 Progetti/esame/src/05_eval_baselines.py
/usr/local/bin/python3 Progetti/esame/src/06_stats_and_plots.py
```
