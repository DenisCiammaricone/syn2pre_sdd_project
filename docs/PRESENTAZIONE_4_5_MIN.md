---
marp: true
theme: default
paginate: true
header: "Syn²Pre sullo Stanford Drone Dataset — Panoramica & Discussione"
footer: "Progetto Unificato syn2pre_sdd_project | Pitch 4–5 min"
---

<!--
Guida ai tempi (totale ~4 minuti e 45 secondi, 8 slide):
- Slide 1: 0:25  Titolo & il filo conduttore ("Chiudere il cerchio")
- Slide 2: 0:35  Atto I — Ragionamento su traiettorie e occlusioni (01_trajectory_reasoning)
- Slide 3: 0:35  Il ponte End-to-End — Oracolo GT vs Annotatore Automatico
- Slide 4: 0:40  Atto II — Annotatore Video 100% Syn2Pre (02_video_annotator)
- Slide 5: 0:40  Atto III — Perché Syn2Pre fatica sui pixel (Exp 1–3)
- Slide 6: 0:40  Atto III — Geometria, errori reali e Pareto vs Lineare (Exp 4–6)
- Slide 7: 0:35  Cambiare spazio come col suono — Fourier–Mellin & Wavelet Scattering (Exp 7)
- Slide 8: 0:35  Sintesi finale — Proposta ibrida e punti di discussione con il docente
-->

# Syn²Pre sullo Stanford Drone Dataset
## Dove Brilla, Dove Fallisce e Perché: un Percorso Sperimentale Completo

**Dal ragionamento cinematico sotto occlusioni, all'annotazione video 100% Syn²Pre, alla diagnosi strutturale dei limiti visivi**

- **Atto I (`01_trajectory_reasoning`):** Ragionamento unificato su traiettorie, occlusioni e query inverse
- **Atto II (`02_video_annotator`):** Tentativo *end-to-end* da video grezzi `.mov` → `annotations.txt` (zero reti neurali)
- **Atto III (`03_vision_limits_diagnostics`):** 7 esperimenti controllati sui limiti di Syn²Pre sulle immagini naturali
- **Punto d'arrivo:** Confine di dominio di Syn²Pre e proposta di **architettura ibrida a 2 stadi**

<!--
[0:25] Introduzione rapidissima: presento l'idea complessiva del lavoro che poi vorrei discutere nel dettaglio. Abbiamo chiuso il cerchio su Syn²Pre sullo Stanford Drone Dataset in tre atti: prima sulle traiettorie (dove brilla), poi provando a sostituire anche il detector video sui pixel grezzi senza reti neurali (dove emerge un tetto basso), e infine dimostrando sperimentalmente il perché e quale architettura ibrida ne consegue.
-->

---

## 1. Atto I — Syn²Pre sulle Traiettorie: Invarianza *Zero-Shot* e Multimodalità

Una **singola `Instruction` unificata** (`16.019` testimoni Train, `116` feature cinematiche+box allineate rotazionalmente, `4,76 ms/query` su CPU, **83.825 chiamate live `Core.execute()`**, split TrajNet a 17 video con 2 scene *unseen*):

- **Invarianza *zero-shot* alle occlusioni OOD:** senza mai vedere maschere in training, Syn²Pre resta piatto su 11 geometrie di occlusione, mentre `MLP`/`BiGRU End-Mask` crollano OOD (**+8,2 pp** classe e **−25,6% ADE** su occlusioni reali vs BiGRU).
- **Forecasting multimodale nativo (`Top-20`):** estraendo i top testimoni dal posteriore ottiene **`9,50 / 15,49 px`** sui pedoni (**−41% vs CV**, **−50% sulle svolte**), senza reti generative.
- **Bidirezionalità e contraddizioni (`hard=True`):** nella stessa chiamata classifica, prevede e — in senso inverso — sintetizza prototipi canonici segnalando contraddizioni (`Bus ∧ u_turn`).

![w:920](../01_trajectory_reasoning/figures/fig2_task_a_occlusion_robustness.png)

<!--
[0:35] Nel primo modulo Syn²Pre lavora su traiettorie già estratte. Qui emerge il suo vero punto di forza: ignorando nativamente le coordinate mancanti (None), batte nettamente MLP e BiGRU addestrate con maschere appena l'occlusione cambia posizione o diventa reale (zona rossa nel grafico). In più dà gratis multimodalità (Top-20 dimezza l'errore sulle svolte) e rilevamento formale di contraddizioni.
-->

---

## 2. Il Ponte End-to-End: Cosa Succede Togliendo l'Oracolo Umano?

Abbiamo collegato in cascata il nostro annotatore video puro Syn²Pre (`02_video_annotator`) al modello cinematico (`01_trajectory_reasoning`) su 4 video di test TrajNet (valutando entrambi contro il vero Ground Truth):

| Input fornito al modello cinematico `esame` | Class Acc | Maneuver Acc | ADE@1 Mean (px) | Top-20 ADE (px) |
|---|---:|---:|---:|---:|
| Solo classificazione visiva `02_video_annotator` | **44,6%** | — | — | — |
| **`02_video_annotator` → `01_trajectory_reasoning` (Auto)** | **83,7%** | **64,1%** | **107,3** | **56,8** |
| Human GT → `01_trajectory_reasoning` *(Oracolo)* | 88,0% | 70,7% | 66,2 | 31,1 |

- **Scoperta positiva:** il solo moto osservato da Syn²Pre **corregge gli errori visivi** alzando l'accuratezza di classe dal **44,6% all'83,7%** (**+39,1 pp**, quasi pari all'Oracolo!).
- **Collo di bottiglia a monte:** i box dell'annotatore hanno un errore medio di **42,7 px** (`IoU = 0,20`) e perdono oltre metà delle tracce mobili → il forecasting peggiora (`+41 px`).

![w:860](../01_trajectory_reasoning/figures/fig_gt_vs_annotator_comparison.png)

<!--
[0:35] Questo grafico è il ponte tra la prima e la seconda parte. Quando togliamo l'oracolo umano, succedono due cose chiarissime: da un lato il modulo cinematico di Syn²Pre è talmente robusto da correggere la classe visiva dal 44,6% all'83,7%; dall'altro il rumore geometrico dei box prodotti dall'annotatore video degrada il forecasting. Da qui la domanda: perché l'annotatore visivo 100% Syn²Pre fatica così tanto?
-->

---

## 3. Atto II — Annotatore Video 100% Syn²Pre (`02_video_annotator`)

Pipeline completa **`video.mov` → `annotations.txt` (10 colonne SDD)** costruita **esclusivamente sul kernel `synpre` (zero reti neurali)**, testata con **7 iterazioni progressive**:

1. **Sintetico controllato:** `hybrid` raggiunge **78,9% F1**, **100% Cls Acc** e **66,7% Recall su oggetti fermi** → *la pipeline software funziona!*
2. **Passaggio a SDD reale *unseen* (`little`, `nexus`, `quad`):**
   - `single_frame` (senza moto) collassa a **0,5% F1** su `little` e **0,0%** su `quad`; **0,0% Recall sugli oggetti fermi** ovunque.
   - `sharp_diff` (3 frame) + gate binario + *shadow-tail trimming* (`strict_v2`): migliora fino a **34,1% F1** su `little`, oppure **98–100% Precision** su `nexus` ma con solo **11% Recall**.
   - **Chunk paralleli (`chunk_256`/`128`):** picco massimo **39,4% F1** su `little` e **16,4%** su `quad`, ma MOTA negativo e `>1 s/frame`.
   - **Invarianza cromatica (`canonical_struct`):** eccellente sui crop isolati (`76–77%` vs `26%` RGB sotto tinta fredda), ma `F1 ≤ 4,8%` nel video intero a chunk.
   - **Scaling 65× (45 video, 75% SDD = 286.141 campioni) e plasticità `LF3`:** i video **peggiorano** (`F1` media **26,3% → 11,8%**!).

> **Conclusione empirica:** sui video reali il tetto non è un bug né un problema di soglia o di pochi dati — serve una diagnosi controllata.

<!--
[0:40] Prima di arrenderci abbiamo provato davvero tutto sull'annotatore video 100% Syn²Pre: motion, single-frame, sharp 3-frame, taglio delle ombre, scansione a chunk paralleli, pre-processing invariante al colore, plasticità LF3 e persino 65 volte più dati (45 video a 1 FPS = 286 mila campioni). Sul sintetico fa 78,9% F1, ma sul reale resta bloccato sotto il 40% F1, con 0% sugli oggetti fermi — e aumentare i dati addirittura peggiora il video!
-->

---

## 4. Atto III — Perché Syn²Pre Fatica sui Pixel: Dimostrazione (Exp 1–3)

In `03_vision_limits_diagnostics` isoliamo le cause strutturali del confronto diretto coordinata-per-coordinata su scene SDD *unseen*:

- **Exp 1 — Appiattimento ad alta dimensione:** aumentare la risoluzione da `4×4` a `64×64` (**256× più pixel**) appiattisce le distanze e blocca l'accuratezza sulle 6 classi al **9–10%** (*peggio del caso puro `16,7%`*).
- **Exp 2 — Assenza di invarianza:** su oggetti puliti Syn²Pre fa **98–100%**, ma uno spostamento di soli **+6 px** lo fa crollare al **21,7%**; cambiare sfondo (erba/ombra) moltiplica la distanza di **2.300–3.300×** (`100% → 25%` anche coi 33 filtri manuali!).
- **Exp 3 — Il "Test degli Occhi Bendati" (*Shortcut Learning*):**
  - **ZERO pixel** (solo 4 numeri della taglia del box): **38,2%** sulle 6 classi;
  - **Aprendo gli occhi** (+33 filtri RGB): **scende al 24,0%** — i pixel RGB confondono Syn²Pre!

![w:860](../03_vision_limits_diagnostics/figures/fig03_ablation_and_shortcuts.png)

<!--
[0:40] Ecco le prime tre prove diagnostiche, con l'esperimento 3 come vera pistola fumante. Se bendi gli occhi a Syn²Pre dandogli solo larghezza e altezza del box fa 38,2%; appena aggiungi i 33 descrittori RGB dei pixel scende al 24%! E in Exp 2 basta spostare un oggetto di 6 pixel o spostarlo sull'erba/ombra perché l'accuratezza crolli al livello del caso puro.
-->

---

## 5. Atto III — Classi Sovrapposte, Errori Reali e Pareto vs Lineare (Exp 4–6)

- **Exp 4 — Non è una questione di soglia:** sui pixel grezzi il rapporto distanza *intra-classe / inter-classe* è **`0,995`** (due pedoni distano quanto un pedone e l'asfalto!), e resta `0,911` coi filtri; la confidenza è mal calibrata (`ECE = 23%`) e l'energia OOD è cieca (`AUROC 30–51%`).
- **Exp 5 — Anatomia TIDE sui video reali:** in `single_frame` il **94,8%** sono falsi positivi di sfondo; con il movimento il **50–54%** sono errori da **ombre**; sugli oggetti fermi il Recall è **0,0%**.
- **Exp 6 — Perché 65× più dati peggiorano & Frontiera di Pareto:** più scene riempiono lo spazio di witness "Sfondo", soffocando il Recall. Sugli **stessi identici ritagli e filtri**, una banalissima **regressione lineare (zero NN)** batte Syn²Pre di **+19,3 pts AUROC (`89,1%` vs `69,8%`)** ed è **>10.000× più veloce** (`0,0001 ms` vs `5,45 ms`).

![w:880](../03_vision_limits_diagnostics/figures/fig06_scaling_and_pareto.png)

<!--
[0:40] Gli esperimenti 4, 5 e 6 chiudono il quadro sulle cause: le nuvole delle classi nello spazio dei pixel sono fisicamente sovrapposte (rapporto 0,995), ecco perché nessuna soglia poteva salvare Precision e Recall e perché 65 volte più dati saturano lo spazio con sfondi. Inoltre un semplice classificatore lineare senza reti neurali domina Syn²Pre su tutte le metriche visive ed è diecimila volte più veloce.
-->

---

## 6. Cambiare Spazio come col Suono: Fourier–Mellin 2D e Scattering (Exp 7)

**Domanda chiave:** nell'audio si usa lo spettro di Fourier per essere invarianti allo spostamento. Cosa succede se portiamo le immagini in uno **spazio armonico 2D invariante** prima di darle a Syn²Pre (ancora con zero reti neurali)?

| Spazio dato a Syn²Pre (zero reti neurali) | Tenuta 9 Perturbazioni | SDD Unseen **SOLO Immagine** (AUROC) | SDD Unseen **SOLO Immagine** (6 Classi) |
|---|---:|---:|---:|
| Pixel Grezzi | 37,4% | 68,9% | **11,9%** |
| **Fourier–Mellin 2D** *(non supervisionato)* | **92,8%** *(+6px & Rot90: **100%**)* | 81,6% | **39,2%** |
| **Wavelet Scattering 2D + Fisher** | **90,7%** *(+6px & Rot90: **100%**)* | **86,2%** *(Scatt.)* / 81,6% | **44,0%** |
| *(Riferimento "occhi bendati": solo taglia box)* | — | *(73,1%)* | *(38,8%)* |

- **Risultato:** cambiando spazio Syn²Pre inizia finalmente a **vedere la forma** (**11,9% → 44,0%**, superando il test occhi bendati e salendo al **92,8%** sulle perturbazioni!).
- **Limite residuo definitivo:** separare *semanticamente* corpo, ombra e sfondo complesso nei video interi (`26,5%` F1 su `quad`, `3–12 s/frame`) non è una simmetria geometrica fissa → richiede gerarchie apprese.

![w:830](../03_vision_limits_diagnostics/figures/fig07_spectral_harmonic_spaces.png)

<!--
[0:35] L'esperimento 7 è la controprova elegante: portando le immagini in Fourier-Mellin 2D o Wavelet Scattering, la tenuta alle perturbazioni salta al 92,8% e la classificazione pura di immagine quasi quadruplica fino al 44%, battendo finalmente gli "occhi bendati". Ma nei video reali resta il limite semantico di separare un oggetto dalla sua ombra o dai rami: lì servono filtri appresi.
-->

---

## 7. Conclusione: Chiudere il Cerchio & Punti di Discussione col Docente

### Il confine scientifico dimostrato
- **NO** a Syn²Pre diretto su pixel grezzi (alta dimensione, non invarianza, classi sovrapposte).
- **SÌ** a Syn²Pre su spazi compatti e allineati (traiettorie/stati), dove offre proprietà rare nei modelli neurali.

### Proposta Architetturale: Pipeline Ibrida a 2 Stadi
1. **Stadio 1 (Front-end percettivo leggero):** estrae bounding box, embedding puliti e tracce (anche per oggetti fermi e sotto ombre).
2. **Stadio 2 (Back-end relazionale Syn²Pre):** gestisce *zero-shot* le occlusioni OOD, **corregge le classi visive con la cinematica (`44,6% → 83,7%`)**, fornisce forecasting multimodale interpretabile (`Top-20`) e verifica contraddizioni (`hard=True`).

### Cosa vorrei approfondire con Lei
1. Validazione della pipeline **ibrida** (detector/embedding leggero → `01_trajectory_reasoning` Syn²Pre).
2. Estensioni del modulo cinematico: **infilling ancorato ai bordi**, bilanciamento masse $m_i$ per classi rare, contesto sociale/mappa.
3. Scelta del taglio finale della tesi/relazione tra contributo metodologico (traiettorie OOD) e analisi critica (limiti visivi + spazi armonici).

<!--
[0:35] Chiudiamo il cerchio con una proposta concreta per il nostro approfondimento: invece di forzare Syn²Pre sui pixel grezzi, usarlo esattamente dove dimostra un vantaggio reale, in una pipeline ibrida a due stadi. Un front-end leggero estrae le tracce dai pixel, e Syn²Pre governa occlusioni OOD, correzione cinematica, multimodalità interpretabile e vincoli logici. Mi piacerebbe ora discutere con Lei questi tre punti nel dettaglio.
-->
