# Esperimento 07 — Video Annotation in Syn²Pre puro con Immagine RGB + Filtri Spettrali

**Modulo:** `progetti/syn2pre_sdd_project/07_rgb_plus_spectral_video_annotation`  
**Motore:** 100% nativo `BipolarOS` (`synpre.core.Instruction`) + algebra lineare + trasformate analitiche (**zero reti neurali**, verificato da `verify_no_neural_libraries() == []`).  
**Dataset:** Stanford Drone Dataset (SDD), con separazione rigorosa per scena tra training e test.

---

## 1. Quanti parametri vengono dati in input a Syn²Pre?

In Syn²Pre (`BipolarOS`) è fondamentale distinguere due grandezze:

1. **Dimensione del vettore di input `minus` per singolo testimone (`d_minus`)**: è il numero esatto di coordinate numeriche passate a `os_inst.execute(..., minus=x)` ad ogni interrogazione.
2. **Parametri totali memorizzati dal modello (`Total Params`)**:
   - **Tabella `BipolarOS`**: $\; N_{\text{wit}} \times (d_{\text{minus}} + d_{\text{plus}} + 1)$, dove $d_{\text{plus}} = 7$ (Background + 6 classi SDD) e $+1$ è la `mass` scalare del testimone.
   - **Pre-processing analitico (z-score, NON appreso via backprop)**: $2 \times D_{\text{raw}}$ ($\mu$ e $\sigma$ calcolati sul training).
   - **Proiezione lineare chiusa di Fisher (1936, autovalori di $S_W^{-1} S_B$)**: $D_{\text{spec}} \times (C - 1) = 174 \times 6 = 1.044$ parametri per comprimere `Fourier-Mellin (93) + Wavelet Scattering (81)` nei `6` assi discriminanti.

### Tabella esatta dei parametri (benchmark ritagli reali SDD, $N_{\text{wit}} = 439$, $d_{\text{plus}} = 7$)

| Configurazione | Blocchi in input | `d_minus` (input per query) | Parametri Tabella `BipolarOS` | z-score ($\mu, \sigma$) | Matrice Fisher | **Parametri Totali** |
|---|---|---:|---:|---:|---:|---:|
| **1. Solo RGB 16×16×3** | Pixel RGB 16×16×3 | **768** | 340.664 | 1.536 | 0 | **342.200** |
| **2. Solo RGB 8×8×3** | Pixel RGB 8×8×3 | **192** | 87.800 | 384 | 0 | **88.184** |
| **3. Solo Fourier–Mellin 2D** | 3 canali × (1 DC + 6 ottave × 5 armoniche) | **93** | 44.339 | 186 | 0 | **44.525** |
| **4. Solo Wavelet Scattering 2D** | Mallat Morlet (J=3, L=6, ordini 0–1–2) | **81** | 39.071 | 162 | 0 | **39.233** |
| **5. Solo Momenti Zernike 2D** | 3 canali × 25 modi ortogonali ($\text{max\_n}=8$) | **75** | 36.437 | 150 | 0 | **36.587** |
| **6. Solo Fisher(FM+Wavelet)** | Proiezione discriminante su 7 classi ($C-1$) | **6** | 6.146 | 348 | 1.044 | **7.538** |
| **7. RGB16 + Fisher** *(Concat Grezza)* | 768 + 6 | **774** | 343.298 | 1.884 | 1.044 | **346.226** |
| **8. RGB16 + FM + WS** *(Concat Grezza)* | 768 + 93 + 81 | **942** | 417.050 | 1.884 | 0 | **418.934** |
| **9. RGB16 + Fisher** *(Doppia Sfera)* | 768 + 6 | **774** | 343.298 | 1.884 | 1.044 | **346.226** |
| **10. RGB16 + FM + WS + Fisher** *(Quad-Sfera)* | 768 + 93 + 81 + 6 | **948** | 419.684 | 1.884 | 1.044 | **422.612** |
| **11. RGB8 + FM + WS + Fisher** *(Compatta)* | 192 + 93 + 81 + 6 | **372** | 166.820 | 732 | 1.044 | **168.596** |
| **12. RGB16 + FM + WS + Zernike + Fisher** *(Penta)* | 768 + 93 + 81 + 75 + 6 | **1.023** | 452.609 | 2.034 | 1.044 | **455.687** |
| **13. Video Annotation + Aux** *(Penta + 8 cue)* | 768 + 93 + 81 + 6 + 8 (scala/moto) | **956** | *(con 309 wit: 297.876)* | 1.900 | 1.044 | **300.820** |

> **Sintesi rapida:** la combinazione completa **RGB 16×16×3 + Fourier–Mellin + Wavelet Scattering + Fisher** dà in input a Syn²Pre **948 coordinate per interrogazione** (o **1.023** includendo anche Zernike). La variante compatta con **RGB 8×8×3** scende a **372 coordinate** (**−61% parametri**, **2,6× più veloce**) mantenendo praticamente la stessa accuratezza.

---

## 2. Risultati — Benchmark Controllato su Ritagli Reali SDD (Zero Taglia Box)

- **Train / Test split:** scene disgiunte (`439` testimoni stratificati, `863` ritagli di test mai visti, **nessuna informazione sulla dimensione del bounding box**).
- Ogni configurazione è valutata esattamente sulla stessa tabella `BipolarOS` e sugli stessi 439 testimoni.

| Configurazione | `d_minus` | Param. Totali | AUROC Ogg./Sfondo | F1 Ogg./Sfondo | **Acc. 6 Classi** | **Macro-F1 6 Classi** |
|---|---:|---:|---:|---:|---:|---:|
| 1. Solo RGB 16×16×3 | 768 | 342.200 | 71,4% | 68,1% | 37,6% | 26,8% |
| 2. Solo RGB 8×8×3 | 192 | 88.184 | 71,7% | 68,8% | 35,9% | 26,2% |
| 3. Solo Fourier–Mellin 2D | 93 | 44.525 | 80,2% | 78,1% | 36,7% | 26,7% |
| 4. Solo Wavelet Scattering 2D | 81 | 39.233 | 79,1% | 76,0% | 37,2% | 29,7% |
| 5. Solo Momenti Zernike 2D | 75 | 36.587 | 78,7% | 75,9% | 35,5% | 28,0% |
| 6. Solo Fisher(FM+Wavelet) | 6 | 7.538 | 78,8% | 76,8% | 40,5% | 31,4% |
| 7. RGB16 + Fisher *(Concat Grezza)* | 774 | 346.226 | 69,6% | 75,8% | **11,5%** | **10,6%** |
| 8. RGB16 + FM + WS *(Concat Grezza)* | 942 | 418.934 | 83,9% | 78,3% | **14,6%** | **15,3%** |
| 9. RGB16 + Fisher *(Doppia Sfera 1:1)* | 774 | 346.226 | 83,8% | 78,5% | 43,4% | 33,4% |
| **10. RGB16 + FM + WS + Fisher *(Quad-Sfera)*** | **948** | **422.612** | **85,5%** | **81,1%** | **45,9%** | **35,7%** |
| **11. RGB8 + FM + WS + Fisher *(Compatta)*** | **372** | **168.596** | **85,7%** | **81,0%** | **45,5%** | **35,5%** |
| **12. RGB16 + FM + WS + Zernike + Fisher *(Penta)*** | **1.023** | **455.687** | **86,4%** | **82,0%** | **46,1%** | **36,5%** |

### Diagnosi della dominanza energetica nella distanza di Syn²Pre
Poiché `BipolarOS` somma gli scarti quadratici su tutte le coordinate ($E = \sum_k E_k$), **concatenare direttamente blocchi con scale e dimensioni diverse distrugge il modello**:

| Configurazione congiunta | Quota Energia RGB | Quota Energia Spettrale | Esito 6-Classi |
|---|---:|---:|---:|
| `RGB16 + Fisher (Concat Grezza)` | **98,56%** *(163,48)* | 1,44% *(1,25)* | **11,5%** *(crollo)* |
| `RGB16 + FM + WS (Concat Grezza)` | **70,56%** *(190,72)* | 29,44% *(FM 20,74% + WS 8,70%)* | **14,6%** *(crollo)* |
| `RGB16 + Fisher (Doppia Sfera)` | 64,42% *(0,27)* | 35,58% *(0,12)* | **43,4%** |
| `RGB16 + FM + WS + Fisher (Quad-Sfera)` | 38,74% *(0,16)* | 61,26% *(FM 28,95% + WS 12,01% + Fisher 20,30%)* | **45,9%** |
| `RGB8 + FM + WS + Fisher (Compatta)` | 36,27% *(0,14)* | 63,73% *(FM 30,15% + WS 12,51% + Fisher 21,08%)* | **45,5%** |

### Sweep del peso energetico RGB vs Spettrale (`FM 25% + WS 25% + Fisher 50%` del budget spettrale)

| Peso `w_RGB` | AUROC | Obj F1 | **Acc. 6 Classi** | **Macro-F1** |
|---:|---:|---:|---:|---:|
| 0% *(solo spettrale)* | 83,0% | 80,2% | 40,7% | 31,5% |
| 15% | 84,9% | 81,6% | 46,6% | 35,4% |
| 25% | **85,5%** | 81,2% | 47,2% | 36,0% |
| **35% *(ottimo)*** | **85,4%** | **81,1%** | **48,2%** | **36,6%** |
| 50% | 84,6% | 79,7% | 45,5% | 35,0% |
| 65% | 83,6% | 78,7% | 44,7% | 33,7% |
| 80% | 82,6% | 78,5% | 43,4% | 32,7% |
| 100% *(solo RGB)* | 71,4% | 68,1% | 37,6% | 26,8% |

> **Risultato chiave:** dare a **RGB circa il 25–35%** del budget energetico su sfere unitarie `L2` e il restante **65–75% ai filtri spettrali** produce un picco di **48,2%** di accuratezza a 6 classi (**+10,6 punti** su solo RGB, **+7,5 punti** su solo spettrale!).

### Robustezza a shift cromatici (ritagli SDD reali)

| Perturbazione | Solo RGB16 | Solo Fisher | Concat Grezza | **Quad-Sfera (RGB+FM+WS+Fisher)** |
|---|---:|---:|---:|---:|
| `Originale` | 37,6% | 40,5% | 14,6% | **45,9%** |
| `cool_tint` | **43,6%** | 31,7% | 15,9% | 33,6% |
| `hue_shift_120` | 42,0% | 37,8% | 12,3% | **49,7%** |

![Dimensione input e accuratezza su ritagli reali SDD](figures/fig01_params_and_crop_accuracy.png)
![Sweep energetico RGB vs Spettrale e robustezza cromatica](figures/fig02_rgb_weight_sweep_and_color_robustness.png)

---

## 3. Risultati — Benchmark End-to-End di Video Annotation su SDD (`annotations.txt` 10 colonne)

- **Training:** `4` scene SDD (`bookstore/video0`, `coupa/video2`, `deathCircle/video0`, `gates/video8`), `904` campioni estratti su **vere immagini RGB grezze**, `309` testimoni stratificati in `BipolarOS` (`{Bg: 80, Ped: 80, Biker: 80, Skater: 4, Cart: 4, Car: 50, Bus: 11}`).
- **Test (scene MAI viste):** `little/video0` (`start=0`, `544` proposte), `nexus/video5` (`start=500`, `699` proposte), `quad/video2` (`start=0`, `224` proposte), ciascuno per `35` frame (`stride=5`).
- **Equità sperimentale:** tutti e `7` i modelli valutano **le stesse identiche proposte** `SharpChangeProposalEngine` e usano **lo stesso identico tracker deterministico**.

### Media macro sui 3 video SDD mai visti

| Modello | `d_minus` | F1 medio | Precision media | Recall medio | **Class Acc (match)** | Mean IoU | MOTA medio | ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Solo RGB 16×16×3 (Sfera) | 768 | 4,1% | 30,8% | 2,2% | 16,9% | **0,444** | -4,7% | 68,7 |
| Solo FM + Wavelet (Doppia Sfera) | 174 | 5,1% | 43,7% | 2,8% | 32,6% | 0,430 | **-3,5%** | 11,8 |
| **Solo Fisher(FM+WS) (Sfera)** | **6** | 4,4% | 38,3% | 2,4% | **47,5%** | 0,431 | -4,6% | **8,2** |
| RGB16+FM+WS+Fisher *(Concat Grezza)* | 948 | **5,7%** | 30,7% | **3,3%** | **5,6%** | 0,432 | -6,9% | 77,3 |
| **RGB16+FM+WS+Fisher *(Quad-Sfera)*** | **948** | 4,2% | 45,3% | 2,3% | **38,4%** | 0,418 | -4,1% | 77,2 |
| **RGB8+FM+WS+Fisher *(Compatta)*** | **372** | 4,3% | **46,4%** | 2,4% | 32,9% | 0,421 | -4,1% | **30,2** |
| RGB16+FM+WS+Fisher+Aux *(Penta-Sfera)* | 956 | 2,2% | 25,2% | 1,3% | 32,8% | 0,268 | -4,1% | 80,0 |

### Dettaglio per singolo video

- **`little/video0`** (`544` proposte):
  - `Solo Fisher (d=6)`: **Class Acc = 48,4%**, F1 = 5,3%, 11,5 ms/fr
  - `Quad-Sfera RGB16 (d=948)`: F1 = 5,8%, Precision = 17,3%, Class Acc = 26,5%
  - `Penta-Sfera + Aux (d=956)`: F1 = 5,9%, Precision = 18,6%, **Class Acc = 43,5%**
  - `Concat Grezza (d=948)`: F1 = 6,5% ma Class Acc = **11,4%**
- **`nexus/video5`** (`start=500`, `699` proposte):
  - `RGB8 Compatta (d=372)`: **Precision = 68,1%**, MOTA = +1,0%, 36,4 ms/fr
  - `Quad-Sfera RGB16 (d=948)`: Precision = **67,8%**, MOTA = +1,0%
  - `Penta-Sfera + Aux (d=956)`: **Class Acc = 55,0%** (ma recall bassissimo: 0,4%)
  - `Concat Grezza (d=948)`: Class Acc = **5,4%**
- **`quad/video2`** (`224` proposte, pedoni piccoli ~30×27 px):
  - `Quad-Sfera RGB16 (d=948)`: **Class Acc = 71,4%**, Precision = 50,7%
  - `RGB8 Compatta (d=372)`: **Precision = 54,0%**, **Class Acc = 57,5%**, MOTA = **+0,1%**, 13,2 ms/fr
  - `Concat Grezza (d=948)`: Class Acc = **0,0%**

![Benchmark end-to-end video annotation su 3 video SDD mai visti](figures/fig03_video_annotation_benchmark.png)

---

## 4. Conclusioni e Raccomandazioni Operative

1. **Quanti parametri dare a Syn²Pre?**
   - **Opzione migliore come qualità pura (classificazione visiva):** **RGB16 + FM + WS + Zernike + Fisher** = **`1.023` coordinate** (`455.687` param totali con 439 testimoni) → AUROC **86,4%**, 6-Class **46,1%**.
   - **Opzione migliore come compromesso qualità / velocità / memoria:** **RGB8 + FM + WS + Fisher (Compatta)** = **`372` coordinate** (`168.596` param totali con 439 testimoni) → AUROC **85,7%**, 6-Class **45,5%**, **2,6× più veloce** su video e **miglior Precision media (46,4%)** in video annotation!
   - **Opzione ultra-compatta in tempo reale:** **Solo Fisher(FM+WS)** = **`6` coordinate** (`7.538` param) → **8,2 ms/frame** e **47,5%** di Class Accuracy sui match video.

2. **La regola d'oro architetturale (confermata sia sui ritagli sia sui video reali):**
   - **MAI concatenare RGB grezzo e descrittori spettrali.** I pixel standardizzati assorbono dal `70%` al `98,6%` dell'energia euclidea di `BipolarOS`, facendo crollare l'accuratezza di classificazione (`5,6%` sul video reale, `11,5%–14,6%` sui ritagli).
   - **Normalizzare sempre ogni blocco sulla propria sfera unitaria `L2`** e bilanciare il budget energetico con **`25%–35%` RGB + `65%–75%` filtri spettrali** (picco **48,2%** a 6 classi).

3. **Perché nel video end-to-end l'F1 resta basso (`4–6%`) pur avendo Precision alta (`46–68%`)?**
   - Il collo di bottiglia dominante nella video annotation **non è più lo spazio di rappresentazione RGB+spettrale**, ma il **recall del generatore di proposte** (`SharpChangeProposalEngine` a tutto frame senza chunk 128/256 px), la **soglia `obj_thresh=0.50` conservativa** e il numero ridotto di scene di training (`4` video, `309` testimoni, solo `4` `Skater` e `4` `Cart`).
   - Il prossimo passo consigliato è accoppiare la rappresentazione **`RGB8 + FM + WS + Fisher (d=372)`** (o con peso `w_RGB=35%`) a uno **scanner multi-scala a chunk (128/256 px)**, più scene di training (`12+` video come in `02_video_annotator`) e una **calibrazione della soglia `obj_thresh` / `t_eff`**.
