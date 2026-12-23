---
marp: true
theme: default
paginate: true
header: "Syn²Pre sullo Stanford Drone Dataset — Presentazione (10 minuti)"
footer: "Progetto Unificato syn2pre_sdd_project | Presentazione 10 min"
---

<!--
Guida ai tempi (totale ~10 minuti, 13 slide):
- Slide 1:  0:30  Titolo, domanda di ricerca e i tre atti
- Slide 2:  0:40  Come funziona Syn²Pre in 30 secondi + mappa dei dataset e dei 3 task
- Slide 3:  0:45  Atto I — Il modulo cinematico su traiettorie: protocollo e ablation
- Slide 4:  0:50  Atto I — Risultati su occlusioni OOD (Task A) e forecasting multimodale (Task B)
- Slide 5:  0:45  Il Ponte End-to-End: Oracolo GT vs "box rumorosi a monte"
- Slide 6:  0:45  Atto II — Annotatore video 100% Syn²Pre (zero reti neurali) e controllo sul sintetico
- Slide 7:  0:50  Atto II — Cosa succede sui video reali unseen (7 iterazioni, LF3 e scaling 65×)
- Slide 8:  0:35  Intuizione chiave: un'immagine in bianco e nero vs la stessa in nero e bianco
- Slide 9:  0:45  Atto III — Diagnosi (1/2): dimensionalità, invarianza e "test degli occhi bendati"
- Slide 10: 0:45  Atto III — Diagnosi (2/2): sovrapposizione 0,995, errori reali e Pareto vs lineare
- Slide 11: 0:50  La controprova costruttiva: spazi armonici 2D (Fourier–Mellin & Scattering + Fisher)
- Slide 12: 0:40  Sintesi comparativa: spazio cinematico vs spazio visivo
- Slide 13: 0:40  Proposta finale (architettura ibrida a 2 stadi) e punti di discussione
-->

# Syn²Pre sullo Stanford Drone Dataset
## Dal Ragionamento su Traiettorie all'Annotazione Video e ai Limiti Visivi

**Un percorso sperimentale completo in tre atti per definire il confine di dominio di Syn²Pre**

- **Atto I (`01_trajectory_reasoning`):** Ragionamento unificato su traiettorie, occlusioni e query inverse
- **Atto II (`02_video_annotator`):** Tentativo *end-to-end* da video grezzi `.mov` → `annotations.txt` (zero reti neurali)
- **Atto III (`03_vision_limits_diagnostics`):** 7 esperimenti controllati sul *perché* i pixel grezzi mettono in crisi Syn²Pre
- **Proposta finale:** **Architettura ibrida a 2 stadi** (front-end percettivo leggero → Syn²Pre sulle traiettorie)

<!--
[0:35] Buongiorno Professore. Per chiudere il cerchio sul progetto abbiamo testato Syn²Pre sullo Stanford Drone Dataset in tre atti: prima sulle traiettorie già estratte (dove brilla), poi provando a generare da zero anche i bounding box dai video grezzi senza reti neurali, e infine con 7 esperimenti controllati per spiegare scientificamente i limiti osservati sulle immagini naturali. Chiuderò con una proposta di architettura ibrida a 2 stadi.
-->

---

## 1. Come Funziona Syn²Pre, i 3 Task e le Porzioni di Dataset

- **Idea intuitiva:** Syn²Pre salva esempi completi (*witness*) e confronta ogni nuova query **coordinata per coordinata** con pesi di Boltzmann. I dati mancanti passano come `None` (*zero-shot*, nessuna imputazione). Con `hard=True` lavora anche al contrario e rileva contraddizioni.

| Modulo | Task esatto | Porzione di SDD usata (zero data leakage) |
|---|---|---|
| **`01_trajectory_reasoning`** | Traiettorie *(classe, manovra, forecast, infill)* | **100% SDD (60 video)** — Train 37 (`16.019`), Val 6, **Test 17 TrajNet** (`little`, `quad` *unseen*) |
| **`02_video_annotator`** | **Trovare i box + tracking + classe** nel video `.mov` | Scala fino al **75% SDD (45 video a 1 FPS = `286.141` campioni)** → Test su 3 scene *unseen* |
| **`03_vision_limits_diagnostics`** | **Classificare fototessere (crop)** già ritagliate *(escluso Exp 5: errori video)* | **7 scene reali** (`1.315` crop train → `863` crop *unseen*) + dataset sintetico controllato |

> **Nota chiave:** i tre moduli affrontano **task diversi** — separare *classificazione di ritagli*, *ricerca dei box* e *ragionamento sulle traiettorie* evita ogni ambiguità.

<!--
[0:45] Prima dei numeri, chiarisco tre cose fondamentali: (1) come lavora il kernel: confronto coordinata per coordinata con i witness in memoria, gestione nativa dei None; (2) i tre task sono distinti: traiettorie, detection dei box nel video intero, e classificazione di ritagli già estratti; (3) zero data leakage: sulle traiettorie usiamo il 100% di SDD con split TrajNet, sull'annotatore scaliamo fino al 75% (45 video), e testiamo sempre su scene mai viste.
-->

---

## 2. Atto I — Il Modulo Cinematico su Traiettorie (`01_trajectory_reasoning`)

Cos'è il **modulo cinematico**? È un modello **solo del movimento** (come un radar, zero pixel): riceve posizioni relative, velocità e dimensioni del box `(w, h)` lungo 20 passi a `2,5 Hz` (8 osservati + 12 futuri = `8 s`).

- **Una sola `Instruction` unificata:** `16.019` witness di training, **`116` feature allineate rotazionalmente** (`rot_bbox_bal`, peso box `0,35`), **zero maschere viste in training**.
- **Rigorosa verifica:** **83.825 chiamate live** a `Core.execute(mode='exact')`, latenza **`4,76 ms/query` su CPU** (`210 q/s`), round-trip in pixel nativi con errore `< 10⁻¹² px`.
- **Ablation su Validation (`N = 3.272`):** la rotazione riduce `center_50` del **−19,7%**; la temperatura adattiva `T_eff = T₀·|M|/d` riduce il forecasting di **−3,66 px**.

![w:860](../01_trajectory_reasoning/figures/fig4_ablations.png)

<!--
[0:50] Nel primo atto costruiamo il modulo cinematico: non guarda immagini, solo traiettorie — posizione, velocità e scala del box. Tutto sta in una sola Instruction da 16.019 testimoni, mai esposta a occlusioni durante l'educazione. In Validation abbiamo confermato che allineare rotazionalmente le traiettorie e scalare la temperatura sulle sole coordinate osservate migliora nettamente sia infilling sia forecasting, con 4,76 ms per query su CPU.
-->

---

## 3. Atto I — Occlusioni OOD, Forecasting Multimodale e Query Inverse

| Confronto sul Test Set TrajNet (`N = 3.969`) | Risultato chiave Syn²Pre (Zero-Shot) | vs Baseline |
|---|---|---|
| **Task A — Classe / Manovra OOD** *(Start, Center, Real)* | **`88,1%` / `85,7%`** *(piatto su 11 maschere)* | **`+8,2 pp`** / **`+7,9 pp`** vs `MLP End-Mask` (`p < 10⁻¹¹⁹`) |
| **Task B1 — Forecasting `8→12` (`Top-20` da `w_i`)** | **`9,50 / 15,49 px`** *(Pedoni)* | **`−41%`** vs CV smooth; **`−50%`** sulle svolte |
| **Task B2 — Infilling Occlusioni Reali (`N = 57`)** | **`33,19 px`** | **`−23,8% / −25,6%`** vs `MLP / BiGRU End-Mask` |
| **Task C — Query Inverse (`hard=True`)** | Prototipi canonici esatti | Rileva **`Bus ∧ u_turn`** → `contradiction` |

- **Onestà sui limiti:** su `K=1` rettilineo vince CV smooth (`25,7` vs `30,4 px`); su gap interni puliti vincono lineare/spline (`3,8–9,6 px`) — ma nessuna di queste fa tutto in una chiamata né gestisce occlusioni aperte.

![w:860](../01_trajectory_reasoning/figures/fig2_task_a_occlusion_robustness.png)

<!--
[0:55] Ecco il grafico che mostra la vera forza di Syn²Pre: mentre le reti neurali addestrate con maschere finali (zona verde) crollano appena l'occlusione si sposta all'inizio o diventa reale (zona rossa, es. Start 50%), Syn²Pre resta una linea piatta senza mai aver visto maschere. Inoltre dai pesi posteriori w_i estraiamo gratis forecasting multimodale Top-20 (9,50 px sui pedoni, errore dimezzato sulle svolte) e con hard=True rileviamo contraddizioni come Bus + inversione a U.
-->

---

## 4. Il Ponte End-to-End: Cosa Succede Togliendo l'Oracolo Umano?

Fin qui le traiettorie arrivavano da **annotazioni umane (GT)**. Abbiamo collegato in cascata il nostro annotatore video puro Syn²Pre (`02_video_annotator`) al modulo cinematico su **4 video di test TrajNet** (`92` finestre accoppiate su `203` mobili):

| Input fornito al modulo cinematico (`01`) | Class Acc | Maneuver Acc | ADE@1 Mean (px) | Top-20 ADE (px) |
|---|---:|---:|---:|---:|
| Solo classificazione visiva `02_video_annotator` | **44,6%** | — | — | — |
| **`02_video_annotator` → modulo cinematico (Auto)** | **83,7%** | **64,1%** | **107,3** | **56,8** |
| Human GT → modulo cinematico *(Oracolo)* | 88,0% | 70,7% | 66,2 | 31,1 |

- **Successo:** osservando il moto, Syn²Pre **salva la classificazione visiva** (**`44,6% → 83,7%`**, `+39,1 pp`!).
- **Collo di bottiglia:** i **box rumorosi a monte** (spesso allargati sull'ombra: errore centro **`42,7 px`**, `IoU = 0,20`) distorcono la partenza della previsione (`+41 px`) e perdono più di metà delle tracce mobili.

![w:830](../01_trajectory_reasoning/figures/fig_gt_vs_annotator_comparison.png)

<!--
[0:50] A questo punto ci siamo chiesti: cosa succede togliendo l'oracolo umano? Il risultato è sorprendente e doppiamente utile. Da una parte, anche con tracce imperfette, il modulo cinematico corregge la classe visiva dal 44,6% all'83,7% — quasi pari all'oracolo! Dall'altra, i "box rumorosi a monte" — rettangoli che ballano e inglobano ombre, con 42,7 pixel di errore medio — degradano il forecasting. Quindi tutto il problema è nello stadio visivo a monte.
-->

---

## 5. Atto II — Annotatore Video 100% Syn²Pre: Pipeline e Verifica Sintetica

In `02_video_annotator` abbiamo provato a generare `annotations.txt` direttamente dai `.mov` con **zero reti neurali** (verificato automaticamente: `verify_no_neural_libraries() == []`).

- **Architettura:** filtri Conv2D bipolari + Patch Bank su `BipolarOS` → proposte `motion` (differenza di sfondo), `single_frame` (salienza senza tempo, moto = `None`), `hybrid` e **scansione a chunk paralleli** → detector + gate binario + NMS via `Core.choose` → tracker cinematico + filtro anti-ombra.
- **Test sul sintetico controllato (`synth_test/video0`):** prova che il codice funziona prima di toccare SDD reale!

| Modalità (Video Sintetico) | Overall F1 | Cls Acc | MOTA | Moving Rec | **Stationary Rec** | Occlusion Rec |
|---|---:|---:|---:|---:|---:|---:|
| `motion` | 69,5% | 91,6% | +52,7% | 85,9% | **0,0%** | 73,7% |
| `single_frame` *(senza tempo)* | 42,7% | 91,7% | −61,3% | 54,1% | **64,9%** | 0,0% |
| **`hybrid`** | **78,9%** | **100,0%** | **+56,3%** | **88,0%** | **66,7%** | **100,0%** |

<!--
[0:50] Prima di arrivare a qualsiasi conclusione sui limiti di Syn²Pre sulle immagini, abbiamo verificato la correttezza del nostro codice su un video sintetico controllato con oggetti mobili, fermi e occlusioni. Lì la pipeline hybrid funziona alla grande: 78,9% F1, 100% di classificazione e 66,7% di recall sugli oggetti fermi. Quindi non c'è un bug nell'implementazione: la caduta avviene solo passando ai video reali.
-->

---

## 6. Atto II — Il Tetto sui Video Reali: 7 Iterazioni, LF3 e Scaling 65×

Sulle 3 scene reali *unseen* (`little/video0`, `nexus/video5`, `quad/video2`) abbiamo iterato sistematicamente:

1. **`single_frame` base (senza moto):** **`0,5% F1`** su `little`, **`0,0%`** su `quad`; **`0,0%` su oggetti fermi** ovunque.
2. **`sharp_diff` (3 frame) + gate + *shadow trimming* (`strict_v2`):** **`34,1% F1`** su `little` (MOTA `−22,7%`); oppure **`98–100%` Precision** su `nexus`, ma **`11%` Recall** (9 oggetti su 10 persi).
3. **Plasticità residua `LF3` (`exp5`):** pesa ogni singola coordinata dei witness, ma **non supera `compat`** (`20,3–21,8%` vs `24,6–27,9%` F1 su `little`; `9,3–19,3%` vs `12,2–22,8%` su `nexus`).
4. **Chunk paralleli (`chunk_256`/`128`):** picco massimo **`39,4% F1`** su `little` e **`16,4%`** su `quad` (`>1 s/frame`).
5. **Invarianza cromatica (`canonical_struct`):** ottima sui crop (`76–77%` vs `26%` RGB sotto tinta fredda), ma nel video intero `F1 ≤ 4,8%`.
6. **Scaling 65× — 75% di SDD (`45` video, `286.141` campioni):** i crop saturano (`65,6 → 73,8%` AUROC), ma **la F1 media sui 3 video addirittura CALA dal `26,3%` all'`11,8%`!**

![w:850](../02_video_annotator/results/chunk_benchmark_comparison.png)

<!--
[0:55] Sui video reali non ci siamo fermati al primo tentativo: abbiamo provato sharp_diff su 3 frame, taglio delle ombre, la plasticità LF3 (che adatta il peso di ogni coordinata), scansione a chunk paralleli, pre-processing invariante al colore e persino uno scaling di 65 volte fino al 75% dell'intero SDD (45 video, 286.141 campioni). Risultato: sugli oggetti fermi restiamo allo 0%, sul movimento sotto il 39% F1, e con più dati il video addirittura peggiora da 26,3% a 11,8%. A quel punto serviva una diagnosi scientifica.
-->

---

## 7. Intuizione Chiave: Bianco e Nero vs Nero e Bianco

Prima dei numeri della diagnosi, basta un **esempio di 10 secondi** su una griglia `8×8` (`64` pixel, `0` = nero, `1` = bianco):

- **A** = pedone **nero su bianco**; **B** = lo **stesso identico pedone** invertito (**bianco su nero**); **C** = riquadro **grigio piatto** (`0,5` ovunque — **nessun oggetto**!).
- **Cosa calcola Syn²Pre** (`E = Σ(x − y)²` pixel per pixel):
  - `A ↔ B` (stesso pedone): **`E = 64`** (`d = 8`) — **distanza massima possibile!**
  - `A ↔ C` (pedone vs **nulla**): **`E = 16`** (`d = 4`) — **4× più vicino in energia!**
- **Lo stesso accade con una traslazione o un cambio d'ombra:** ogni pixel salta da `0` a `1` (o cambia di segno) trasformando lo stesso oggetto in un estraneo totale.

![w:940](fig_bw_vs_wb_intuition.png)

<!--
[0:35] Professore, per capire in 10 secondi cosa succede sui pixel basta questo esempio: immagini un pedone nero su sfondo bianco (A) e lo stesso identico pedone bianco su sfondo nero (B). Per il nostro occhio sono uguali, stessa sagoma. Per Syn²Pre, che confronta pixel per pixel con (x-y)², sono agli antipodi (E = 64). La cosa paradossale è che un quadrato grigio completamente vuoto (C, tutti 0,5) è 4 volte più vicino in energia a entrambi (E = 16) rispetto a quanto A e B lo siano tra loro! Ecco perché nei video reali basta cambiare luce, ombra o spostare di pochi pixel perché la distanza esploda.
-->

---

## 8. Atto III — Perché i Pixel Mettono in Crisi Syn²Pre (Exp 1–3)

In `03_vision_limits_diagnostics` testiamo **la classificazione di ritagli già estratti** (`1.315` train → `863` *unseen*):

- **Exp 1 — Più pixel non aiutano:** passando da `4×4` a `64×64` (**256× più pixel**), le distanze si appiattiscono (`(p90−p10)/p50: 1,13 → 0,92`) e l'accuratezza sulle 6 classi resta inchiodata al **`9–10%`** (sotto il caso puro `16,7%`).
- **Exp 2 — Fragilità totale a micro-perturbazioni:** su oggetti puliti Syn²Pre fa **`98,3–100%`**, ma spostarli di soli **`+6 px`** fa crollare i pixel grezzi al **`21,7%`**; cambiare sfondo (erba/ombra) moltiplica l'energia di **`2.300–3.300×`** (`100% → 25%` anche con 33 filtri manuali!).
- **Exp 3 — Il "Test degli Occhi Bendati" (*Shortcut Learning*):**
  - **Solo taglia del box** (`4` numeri, **ZERO pixel!**): **`38,2%`** sulle 6 classi;
  - **Aspetto RGB + taglia del box** (`37` numeri): **scende al `24,0%`!** *(I pixel RGB lo confondono!)*

![w:850](../03_vision_limits_diagnostics/figures/fig03_ablation_and_shortcuts.png)

<!--
[0:50] Qui inizia la spiegazione del perché — e l'Esperimento 3 è la vera pistola fumante. Intanto in Exp 1 aumentare la risoluzione di 256 volte lascia Syn²Pre al 9–10%, peggio del caso. In Exp 2 bastano 6 pixel di spostamento o un'ombra per far crollare il riconoscimento da quasi 100% a ~22–25%. E in Exp 3, se bendiamo gli occhi a Syn²Pre dandogli solo la taglia del box (zero pixel) fa 38,2%; appena gli diamo anche i 33 descrittori RGB scende al 24%!
-->

---

## 9. Atto III — Classi Sovrapposte, Errori Reali e Pareto vs Lineare (Exp 4–6)

- **Exp 4 — Non è questione di soglia:** il rapporto distanza *intra-classe / inter-classe* sui pixel grezzi è **`0,995`** (due pedoni distano quanto un pedone e l'asfalto!); anche coi filtri resta `0,911`. Confidenza mal calibrata (**`ECE = 23%`**) ed energia OOD cieca (`AUROC 30–51%`).
- **Exp 5 — Anatomia TIDE sui video reali:** in `single_frame` il **`94,8%`** sono falsi positivi sullo sfondo; col movimento il **`50–54%`** sono errori da **ombre**; **`0,0%` recall** sugli oggetti fermi.
- **Exp 6 — Perché 65× più dati peggiorano & Pareto:** 45 scene riempiono lo spazio di witness *Sfondo* (soffocando il recall). Sugli **stessi identici ritagli e filtri**, una banalissima **regressione lineare (zero reti neurali!)** fa **`89,1%` AUROC / `41,3%` 6-cls** in `0,0001 ms` vs Syn²Pre **`69,8%` / `24,0%`** in `5,45 ms` (**`>10.000×` più veloce**).

![w:860](../03_vision_limits_diagnostics/figures/fig06_scaling_and_pareto.png)

<!--
[0:50] Gli esperimenti 4, 5 e 6 chiudono tutte le altre obiezioni possibili. In Exp 4 dimostriamo che nessuna soglia può separare classi la cui distanza intra/inter è 0,995 — in pratica sono sovrapposte. Ecco perché in Exp 6 aggiungere 45 video peggiora il video: gli sfondi occupano tutto lo spazio. E il confronto di Pareto è impietoso: un semplice classificatore lineare senza reti neurali domina Syn²Pre sia in accuratezza (+19 punti AUROC) sia in velocità (oltre diecimila volte).
-->

---

## 10. La Controprova Costruttiva: Cambiare Spazio come col Suono (Exp 7)

**Domanda chiave:** nell'audio si usa Fourier per essere invarianti allo spostamento. Cosa succede se togliamo la scorciatoia della taglia del box e portiamo le **fototessere `64×64`** in spazi armonici 2D (**zero reti neurali**)?

| Spazio dato a Syn²Pre *(solo immagine, ZERO taglia box)* | Media 9 Perturb. | SDD Unseen AUROC | SDD Unseen 6-Cls |
|---|---:|---:|---:|
| Pixel Grezzi `16×16` | 37,4% | 68,9% | **11,9%** |
| **Fourier–Mellin 2D** *(100% non supervisionato)* | **92,8%** *(+6px/90°: **100%**)* | 81,6% | **39,2%** |
| **Wavelet Scattering 2D + Sfera** *(non supervisionato)* | 50,4% | **86,2%** | 29,0% |
| **Wavelet Scattering 2D + Fisher** *(proiezione lineare)* | **90,7%** *(+6px/90°: **100%**)* | 81,6% | **44,0%** |
| *(Riferimento "occhi bendati": solo taglia box)* | — | *(73,1%)* | *(38,8%)* |

- **Vittoria parziale:** cambiando spazio, Syn²Pre torna davvero a **vedere la forma** (**`11,9% → 44,0%`**, battendo gli occhi bendati!). **Fisher** è solo algebra lineare chiusa (zero NN) che separa meglio le classi.
- **Limite residuo nel video intero (`spectral_benchmark`):** ombre e sfondo dentro al riquadro sporcano lo spettro → **`26,5% F1`** su `quad/video2`, **`3–12 s/frame`**.

![w:840](../03_vision_limits_diagnostics/figures/fig07_spectral_harmonic_spaces.png)

<!--
[0:55] Questa è la slide più costruttiva: non stiamo dicendo che Syn²Pre non sa gestire nessuna immagine, ma che i pixel grezzi sono lo spazio sbagliato. Nell'Esperimento 7 — classificando solo i ritagli 64×64 senza alcun dato sulla taglia del box — trasformarli con Fourier–Mellin 2D o Wavelet Scattering fa salire la tenuta alle perturbazioni al 92,8% e quasi quadruplica l'accuratezza sulle 6 classi (11,9% → 44,0%, AUROC 86,2%). Quando però rimettiamo queste trasformate nel video intero per trovare i box, ombre e rami sporcano lo spettro e ci fermiamo a 26,5% F1: la separazione semantica figura-sfondo non è una simmetria fissa.
-->

---

## 11. Sintesi: Spazio Cinematico vs Spazio Visivo

| Dimensione | **Atto I: Spazio Cinematico (`01`)** | **Atto II & III: Spazio Visivo (`02` + `03`)** |
|---|---|---|
| **Coordinate** | Compatte (`d = 116`), fisicamente allineate | Fino a `12.288` pixel, non allineati, pieni di sfondo/luce |
| **Struttura witness** | Vicinanza euclidea ≈ somiglianza fisica | Classi mescolate (`intra/inter = 0,995`) |
| **Invarianza** | Garantita da centratura + rotazione zero-leakage | Assente (`+6 px`: `98→21,7%`); recuperabile solo in parte con armoniche 2D |
| **SDD reale** | **Ottimo:** OOD `+8,2 pp`, `minADE₂₀ = 9,50 px`, `44,6→83,7%`, `hard=True` | **Debole:** `15–39% F1`, **`0%` fermi**, `94,8%` FP sfondo, cala con 65× dati |
| **Latenza** | **`4,76 ms/query`** su CPU (`210 q/s`) | **`1–12 s/frame`** su chunk (`>10.000×` più lento di un lineare) |

> **Messaggio scientifico:** Syn²Pre **non** va forzato a sostituire una CNN sui pixel grezzi — va impiegato esattamente dove la sua geometria relazionale offre proprietà rare nei modelli neurali.

<!--
[0:45] Messa in una sola tabella, la storia diventa cristallina: da una parte uno spazio compatto e allineato dove Syn²Pre lavora in 4,76 ms e batte le reti neurali sulle occlusioni OOD; dall'altra uno spazio ad alta dimensione non invariante dove anche con 65 volte più dati non si supera un modello lineare. È una conclusione scientificamente pulita e pienamente riproducibile.
-->

---

## 12. Proposta Finale: Architettura Ibrida a 2 Stadi e Prossimi Passi

### La proposta da approfondire
1. **Stadio 1 — Front-end percettivo leggero (pixel → tracce pulite):** un detector/tracker visivo leggero risolve separazione figura/sfondo, ombre e oggetti fermi, eliminando il collo di bottiglia a monte.
2. **Stadio 2 — Back-end relazionale/cinematico su Syn²Pre (tracce → ragionamento robusto):** una singola `Instruction` porta:
   - invarianza ***zero-shot*** a occlusioni impreviste o drop del tracker;
   - **correzione cinematica** di etichette visive rumorose (già vista: **`44,6% → 83,7%`**);
   - **forecasting multimodale interpretabile** (`Top-20` testimoni tracciabili);
   - **verifica formale di contraddizioni** (`hard=True`).

### Tre spunti di discussione con il docente
1. **Test della pipeline ibrida** (front-end leggero / embedding → `01_trajectory_reasoning`).
2. **Miglioramenti cinematici:** *boundary-anchored infilling*, bilanciamento masse `m_i` per classi rare, contesto sociale/mappa.
3. **Taglio della tesi/relazione:** valorizzare sia il contributo positivo (occlusioni OOD) sia l'analisi critica riproducibile (limiti visivi + spazi armonici).

<!--
[0:40] Chiudo con la proposta concreta che vorrei discutere con Lei: un'architettura ibrida a due stadi. Un front-end percettivo leggero risolve il problema che i pixel grezzi pongono a Syn²Pre — trovare box puliti, fermi o in ombra — mentre Syn²Pre governa esattamente ciò in cui eccelle: occlusioni zero-shot, correzione cinematica delle classi, multimodalità interpretabile e contraddizioni logiche. Grazie, sono pronto per le Sue domande e per approfondire uno qualsiasi di questi punti.
-->
