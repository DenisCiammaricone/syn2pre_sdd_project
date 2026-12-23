# Esperimento 08 — Scoperta di Oggetti dal Frame Intero in Syn²Pre Puro

**Modulo:** `progetti/syn2pre_sdd_project/08_full_frame_object_discovery`  
**Vincoli:** **ZERO bounding box in partenza**, **ZERO `SharpChangeProposalEngine`**, **ZERO informazioni di movimento (singolo frame statico)**, **ZERO reti neurali** (`verify_no_neural_libraries() == []`).  
**Motore:** 100% nativo `BipolarOS` (`synpre.core.Instruction`).  
**Split rigoroso per scena SDD:**
- **Training:** `bookstore/video0`, `coupa/video2`, `deathCircle/video0`, `gates/video8`
- **Test (scene MAI viste):** `little/video0` (`start=0`), `nexus/video5` (`start=500`), `quad/video2` (`start=0`)

---

## 1. Domanda di ricerca e costo parametrico del frame nativo (>1000×1000)

In questo esperimento Syn²Pre deve **trovare da solo** dove sono gli oggetti partendo dall'immagine, senza alcun detector esterno. Un frame nativo SDD misura circa **`1400 × 1900 × 3` ≈ `7.980.000` valori RGB**:

| Risoluzione frame intero | `d_minus` (solo RGB) | RAM tabella con 100 testimoni | RAM tabella con 1.000 testimoni |
|---|---:|---:|---:|
| **`1400 × 1900 × 3` (nativo)** | **7.980.000** | ~6,4 GB *(~800M param.)* | ~64 GB *(~8B param.)* |
| `1024 × 1024 × 3` | **3.145.728** | ~2,5 GB *(~315M param.)* | ~25 GB *(~3,1B param.)* |
| **`64 × 64 × 3` (Approccio A)** | **12.288** | ~9,8 MB *(~1,2M param.)* | ~98 MB *(~12M param.)* |
| **Finestra densa `RGB8+FM+WS+Fis` (Approccio B)** | **372** | ~0,3 MB *(~38k param.)* | ~3,0 MB *(~380k param.)* |

---

## 2. Approccio A — Frame intero → Griglia densa `16×16` (1 sola chiamata/frame)

Syn²Pre riceve in input **l'intero frame** (`64×64×3` RGB + `Fourier–Mellin 93` + `Wavelet Scattering 81`) e predice direttamente in output (`plus`) una griglia di occupazione **`16×16 = 256` celle**.

| Modello | `d_minus` | `d_plus` | Param. Tabella ($N_{\text{wit}}=56$) | **Same-Scene AUROC** | Same-Scene F1 | **Cross-Scene AUROC** | Cross-Scene F1 | ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1. Intero Frame RGB `64×64×3` (Sfera) | 12.288 | 256 | 702.520 | **82,5%** | 2,4% | **58,4%** | 0,5% | 21,6 |
| A2. Intero Frame FM + Wavelet (Doppia Sfera) | 174 | 256 | 24.136 | **83,9%** | 1,2% | **48,2%** | 0,0% | **0,3** |
| A3. Intero Frame RGB64 + FM + WS *(Concat Grezza)* | 12.462 | 256 | 712.264 | 81,7% | 1,8% | **54,7%** | 0,5% | 19,7 |
| A4. Intero Frame RGB64 + FM + WS *(Tri-Sfera)* | 12.462 | 256 | 712.264 | 82,2% | 3,1% | **49,7%** | 0,8% | 21,9 |

### Perché l'Approccio A fallisce sulle scene mai viste?
- **Overfitting spaziale della camera:** sulla stessa camera (*same-scene*), Syn²Pre riconosce l'angolazione statica dello sfondo e ricorda dove tendono a trovarsi le auto e i pedoni (**AUROC 82–84%**).
- **Sulle scene mai viste (*cross-scene*), crolla a `48–58%` (quasi tiro di moneta, F1 `0,0–0,8%`).** Alzare la risoluzione del frame intero a `1400×1900×3` aumenterebbe la memoria di **~650×** senza risolvere il problema geometrico: un pedone resta meno dello **0,03%** dell'energia della distanza euclidea globale.

---

## 3. Approccio B — Scansione Densa *Sliding-Window* (ZERO proposal esterne, singolo frame statico)

L'intero frame viene coperto al **100%** da una griglia regolare di finestre (`work_width = 640`, finestra `32×32 px`, passo `24 px`, **`12.555` finestre** valutate su **`15` frame mai visti** di `little/video0`, `nexus/video5`, `quad/video2`). Nessun `SharpChangeProposalEngine` e nessun movimento: ogni finestra è valutata da `BipolarOS` con **`225` testimoni** (`{Bg: 80, Ped: 45, Biker: 45, Skater: 2, Cart: 3, Car: 41, Bus: 9}`).

| Modello | `d_minus` | Param. Tabella ($N_{\text{wit}}=225$) | **Win AUROC** | $p_{\text{obj}}$ GT vs BG | **Box F1** *(IoU≥0.25)* | Precision | Recall | **Class Acc (match)** | ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1. RGB `8×8×3` (Sfera) | 192 | 45.000 | 71,7% | 0,62 vs 0,47 | 5,8% | 5,1% | 6,7% | 50,0% | 302 |
| B2. RGB `16×16×3` (Sfera) | 768 | 174.600 | 72,0% | 0,60 vs 0,45 | 10,7% | 9,6% | 12,2% | 57,6% | 2.454 |
| **B3. FM + Wavelet (Doppia Sfera)** | **174** | **40.950** | 73,9% | 0,59 vs 0,30 | **14,9%** | **13,0%** | **17,4%** | 44,7% | 284 |
| B4. Fisher(FM + WS) (Sfera) | **6** | **3.150** | **78,6%** | **0,66 vs 0,24** | 5,1% | 4,1% | 6,7% | 55,6% | **166** |
| B5. RGB8 + FM + WS + Fis *(Concat Grezza)* | 372 | 85.500 | 76,5% | 0,68 vs 0,32 | 6,9% | 6,0% | 8,1% | **22,7%** | 761 |
| **B6. RGB8 + FM + WS + Fis *(35/65)*** | **372** | **85.500** | **79,2%** | **0,67 vs 0,29** | 9,4% | 7,9% | 11,5% | **64,5%** | **435** |
| **B7. RGB16 + FM + WS + Fis *(35/65)*** | **948** | **215.100** | **79,2%** | **0,67 vs 0,29** | 9,4% | 7,9% | 11,5% | **67,7%** | 3.589 |

> **Nota sui pesi di B6/B7:** `35% RGB + 16,25% Fourier–Mellin + 16,25% Wavelet Scattering + 32,5% Fisher` (l'ottimo energetico emerso dall'Esperimento 07).

---

## 4. Figure e mappe visive di scoperta

![Confronto Approccio A vs Approccio B](figures/fig01_approach_comparison.png)
![Mappe visive di scoperta su 3 scene mai viste](figures/fig02_visual_discovery_maps.png)
![Budget parametrico a confronto](figures/fig03_parameter_budget.png)

### Cosa mostrano le mappe visive (`fig02_visual_discovery_maps.png`)
- **`nexus/video5 (f=500)`:** **Approccio B (`RGB8+FM+WS+Fisher`)** illumina chiaramente le **auto parcheggiate** e diversi **pedoni**, pur senza alcun rilevatore di movimento! L'Approccio A invece disegna una macchia generica al centro del frame.
- **`quad/video2 (f=0)`:** Approccio B individua gruppi di persone sul piazzale con pochissima attivazione sull'asfalto uniforme.
- **`little/video0 (f=0)`:** Approccio B individua i pedoni ma genera falsi positivi su texture statiche ad alto contrasto (chiome delle palme, strisce pedonali, scritta `SLOW` sull'asfalto) — esattamente ciò che il filtro temporale di movimento elimina nei video.

---

## 5. Conclusioni Principali

1. **Dare il frame intero piatto a Syn²Pre (`Approccio A`) NON generalizza tra scene diverse:** anche con `12.288` pixel RGB + filtri spettrali, il modello memorizza la geometria della camera (`82–84%` *same-scene*, **`48–58%` *cross-scene***). Salire a `1400×1900×3` (~8 milioni di coordinate) è impraticabile in memoria (~6,4 GB per 100 testimoni) e non risolve il problema.
2. **La scansione densa *sliding-window* (`Approccio B`) permette davvero a Syn²Pre di trovare oggetti da zero senza `SharpChangeProposalEngine`:**
   - **Miglior AUROC & Classificazione:** **`RGB8 + FM + WS + Fisher (35/65, d=372)`** → **AUROC = 79,2%**, **Class Acc = 64,5%** (**~2,8×** la concat grezza `22,7%`!), **435 ms/frame**.
   - **Massima Class Accuracy:** **`RGB16 + FM + WS + Fisher (35/65, d=948)`** → **Class Acc = 67,7%**, stessa AUROC (`79,2%`), ma **8,2× più lento** (`3.589 ms/frame`).
   - **Miglior Box F1 raw da singolo frame:** **`FM + Wavelet (d=174)`** → **Box F1 = 14,9%**, `284 ms/frame`.
3. **Il passo successivo più promettente per la video annotation vera:** usare la scansione densa **`B6 (RGB8+FM+WS+Fisher, d=372)`** (che trova davvero gli oggetti anche statici!) e aggiungere un **semplice vincolo di coerenza temporale multi-frame / tracking** o un piccolo canale di *differenza temporale locale* per sopprimere le texture statiche ad alto contrasto come le palme e le scritte stradali (`SLOW`).
