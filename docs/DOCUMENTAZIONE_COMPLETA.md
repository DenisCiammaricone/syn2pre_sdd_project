# Syn²Pre sullo Stanford Drone Dataset: dal Ragionamento su Traiettorie all'Annotazione Video e ai Limiti Visivi

**Documentazione Tecnica e Scientifica Unificata**  
**Progetto Unificato:** `progetti/syn2pre_sdd_project/`  
**Kernel Eseguito:** `Syn2Pre` (`Syn2Pre_School_04` / `Core 3 LF3`, CoreISA 0.1)  
**Dataset di Riferimento:** Stanford Drone Dataset (SDD — 60 video aerei, 8 scene campus, 10,6 milioni di annotazioni)  
**Data:** Dicembre 2026

---

## Indice

1. [Sintesi Esecutiva: il Filo Conduttore del Progetto ("Chiudere il Cerchio")](#1-sintesi-esecutiva-il-filo-conduttore-del-progetto-chiudere-il-cerchio)
2. [Come Funziona Syn²Pre in Parole Semplici (Senza Eccessivo Formalismo)](#2-come-funziona-syn2pre-in-parole-semplici-senza-eccessivo-formalismo)
3. [Parte I — `01_trajectory_reasoning` (ex `esame_video_annotator`): Ragionamento su Traiettorie, Occlusioni e Ponte End-to-End](#3-parte-i--01_trajectory_reasoning-ex-esame_video_annotator-ragionamento-su-traiettorie-occlusioni-e-ponte-end-to-end)
   - [3.1 Il Problema e l'Analisi Esplorativa Reale di SDD](#31-il-problema-e-lanalisi-esplorativa-reale-di-sdd)
   - [3.2 Preprocessing Rigoroso, Zero Data Leakage e Rappresentazione](#32-preprocessing-rigoroso-zero-data-leakage-e-rappresentazione)
   - [3.3 Scelte Architetturali Validate (Ablation Study)](#33-scelte-architetturali-validate-ablation-study)
   - [3.4 Risultati sui Tre Compiti (83.825 Chiamate Live al Kernel)](#34-risultati-sui-tre-compiti-83825-chiamate-live-al-kernel)
   - [3.5 Confronto Critico con la Letteratura e Limiti del Solo Ragionamento Cinematico](#35-confronto-critico-con-la-letteratura-e-limiti-del-solo-ragionamento-cinematico)
   - [3.6 Il Ponte End-to-End: Oracolo Umano (GT) vs Annotatore Automatico (`sdd_video_annotator`)](#36-il-ponte-end-to-end-oracolo-umano-gt-vs-annotatore-automatico-sdd_video_annotator)
4. [Parte II — `02_video_annotator` (ex `sdd_video_annotator`): Annotazione Video 100% Pure Syn²Pre (Zero Reti Neurali)](#4-parte-ii--02_video_annotator-ex-sdd_video_annotator-annotazione-video-100-pure-syn2pre-zero-reti-neurali)
   - [4.1 Obiettivo e Vincolo Sperimentale](#41-obiettivo-e-vincolo-sperimentale)
   - [4.2 Architettura della Pipeline di Annotazione](#42-architettura-della-pipeline-di-annotazione)
   - [4.3 Cronistoria Completa degli Esperimenti e dei Risultati](#43-cronistoria-completa-degli-esperimenti-e-dei-risultati)
   - [4.4 Bilancio Prestazionale: il Tetto Invalicabile sui Video Reali](#44-bilancio-prestazionale-il-tetto-invalicabile-sui-video-reali)
5. [Parte III — `03_vision_limits_diagnostics` (ex `syn2pre_vision_limits`): Perché Syn²Pre Fatica sulle Immagini Naturali](#5-parte-iii--03_vision_limits_diagnostics-ex-syn2pre_vision_limits-perché-syn2pre-fatica-sulle-immagini-naturali)
   - [5.1 Causa 1 — Più pixel non aiutano: appiattimento delle distanze (Exp 1)](#51-causa-1--più-pixel-non-aiutano-appiattimento-delle-distanze-exp-1)
   - [5.2 Causa 2 — Fragilità a spostamenti minimi, rotazioni, sfondi e luci (Exp 2)](#52-causa-2--fragilità-a-spostamenti-minimi-rotazioni-sfondi-e-luci-exp-2)
   - [5.3 Causa 3 — Il "test degli occhi bendati": scorciatoie invece di visione (Exp 3)](#53-causa-3--il-test-degli-occhi-bendati-scorciatoie-invece-di-visione-exp-3)
   - [5.4 Causa 4 — Sovrapposizione delle classi e confidenza fuorviante (Exp 4)](#54-causa-4--sovrapposizione-delle-classi-e-confidenza-fuorviante-exp-4)
   - [5.5 Causa 5 — Anatomia degli errori sui video reali: sfondo, ombre e cecità sul fermo (Exp 5)](#55-causa-5--anatomia-degli-errori-sui-video-reali-sfondo-ombre-e-cecità-sul-fermo-exp-5)
   - [5.6 Causa 6 — Saturazione con 65× più dati e svantaggio rispetto a un modello lineare (Exp 6)](#56-causa-6--saturazione-con-65-più-dati-e-svantaggio-rispetto-a-un-modello-lineare-exp-6)
   - [5.7 Causa 7 (e Parziale Via d'Uscita) — Cambiare Spazio: Fourier–Mellin 2D e Wavelet Scattering (Exp 7)](#57-causa-7-e-parziale-via-duscita--cambiare-spazio-fouriermellin-2d-e-wavelet-scattering-exp-7)
6. [Sintesi Finale: Dove Syn²Pre Eccelle, Dove Fallisce e Proposta Architetturale](#6-sintesi-finale-dove-syn2pre-eccelle-dove-fallisce-e-proposta-architetturale)
7. [Struttura del Progetto Unificato e Guida alla Riproduzione](#7-struttura-del-progetto-unificato-e-guida-alla-riproduzione)

---

## 1. Sintesi Esecutiva: il Filo Conduttore del Progetto ("Chiudere il Cerchio")

Questo documento raccoglie e unifica l'intero percorso sperimentale condotto sul kernel relazionale **Syn²Pre** applicato allo **Stanford Drone Dataset (SDD)**, riorganizzando in un unico progetto coerente (`progetti/syn2pre_sdd_project/`) tre filoni strettamente collegati che rispondono a una domanda scientifica precisa: **qual è il confine esatto tra ciò che Syn²Pre sa fare in modo eccellente e ciò in cui invece fallisce strutturalmente nella comprensione di video reali?**

Il percorso si articola in **tre atti consecutivi**, ciascuno nato dalle evidenze del precedente:

1. **Atto I — Ragionamento su Traiettorie e Occlusioni (`01_trajectory_reasoning`, ex `esame_video_annotator`):**  
   Partendo dalle traiettorie già estratte dallo Stanford Drone Dataset, abbiamo costruito **una singola architettura relazionale unificata su Syn²Pre** per risolvere congiuntamente riconoscimento di classe e manovra, forecasting del futuro, riempimento (*infilling*) di occlusioni e query inverse. I risultati sono **molto solidi**: senza mai vedere una sola occlusione in fase di addestramento (*zero-shot*), Syn²Pre supera nettamente reti neurali (MLP e BiGRU) quando la forma dell'occlusione cambia rispetto al training, offre **forecasting multimodale nativo** (`minADE₂₀ = 9,50 px` sui pedoni), esegue **inferenza bidirezionale** e rileva **contraddizioni logiche** in meno di 5 ms per query su CPU.
2. **Atto II — Tentativo di Chiudere la Pipeline sui Video Grezzi (`02_video_annotator`, ex `sdd_video_annotator`):**  
   Il limite più evidente dell'Atto I era la dipendenza dalle annotazioni umane (`annotations.txt`) a monte. Ci siamo quindi chiesti: *possiamo eliminare l'oracolo umano e generare `annotations.txt` direttamente dai file `.mov` usando **esclusivamente Syn²Pre** (zero reti neurali)?* Abbiamo progettato una pipeline completa e testato sistematicamente **sette famiglie di miglioramenti** (sottrazione di sfondo + saliency `single_frame`, differenziazione netta su 3 frame `sharp_diff`, filtri fisici anti-ombra e gate binario, scansione a tasselli/chunk paralleli, pre-processing invariante al colore, scaling a 45 video / 286.141 campioni, plasticità LF3 e descrittori spettrali). Sebbene su video sintetici controllati la pipeline funzioni bene (**78,9% F1**), sui **video reali SDD mai visti** le prestazioni incontrano un tetto basso e ostinato (**F1 tipicamente tra 15% e 39%** sugli oggetti in movimento, **0% sugli oggetti fermi**, **MOTA negativo** quasi ovunque). Eppure, collegando questo annotatore rumoroso al modulo cinematico dell'Atto I (*ponte End-to-End*), emerge una scoperta notevole: il solo ragionamento cinematico di Syn²Pre **corregge drasticamente gli errori di classificazione visiva**, portando l'accuratezza di classe dal **44,6% all'83,7%**!
3. **Atto III — Diagnosi Scientifica dei Limiti Visivi (`03_vision_limits_diagnostics`, ex `syn2pre_vision_limits`):**  
   Per non fermarci a un risultato empirico negativo senza spiegazione, abbiamo progettato **7 esperimenti diagnostici controllati** che dimostrano *perché* Syn²Pre fatica sui pixel naturali. Le basse performance di `02_video_annotator` **non dipendono da soglie calibrate male o da carenza di dati**, ma da quattro limiti strutturali del confronto diretto su immagini ad alta variabilità (concentrazione delle distanze, assenza di invarianza spaziale/fotometrica, dipendenza da scorciatoie geometriche e sovrapposizione delle classi nello spazio dei pixel). L'ultimo esperimento (Exp 7) dimostra inoltre che trasformare prima l'immagine in uno spazio armonico invariante (*Fourier–Mellin 2D* o *Wavelet Scattering 2D*, analogo 2D dello spettrogramma audio) produce un enorme salto di qualità sui ritagli isolati (accuratezza pura da **11,9% a 44,0%**), chiarendo esattamente **fin dove può arrivare una trasformazione matematica fissa** e dove invece serve un front-end percettivo appreso.

> **Conclusione di fondo del cerchio chiuso:**  
> Syn²Pre è **strutturalmente inadatto** a sostituire un detector visivo su pixel grezzi, ma è **straordinariamente efficace** come motore relazionale e cinematico su rappresentazioni compatte e semanticamente allineate. Il risultato del progetto non è "Syn²Pre non funziona", bensì la dimostrazione sperimentale precisa del **perché va usato in un'architettura ibrida**: un front-end percettivo leggero estrae le tracce dai pixel, mentre Syn²Pre governa il ragionamento robusto alle occlusioni, la correzione cinematica, la previsione multimodale e la verifica di coerenza.

---

## 2. Come Funziona Syn²Pre in Parole Semplici (Senza Eccessivo Formalismo)

Per leggere tutto il resto del documento non occorre addentrarsi nei dettagli matematici del kernel `CoreISA 0.1`. Basta avere chiari **cinque meccanismi intuitivi** che spiegano sia i successi dell'Atto I sia i fallimenti dell'Atto II:

1. **Memoria di esempi (*Witness*):**  
   Invece di addestrare per ore milioni di pesi tramite discesa del gradiente come una rete neurale, Syn²Pre memorizza una tabella (chiamata `Instruction`) composta da $N$ esempi reali completi, detti **witness** (testimoni). Ogni esempio ha due lati collegati tra loro: un lato *osservativo* $R^-$ (es. la traiettoria o le caratteristiche visive) e un lato *semantico* $R^+$ (es. la classe dell'oggetto e la sua manovra).
2. **Confronto diretto per somiglianza e peso di Boltzmann:**  
   Quando arriva una nuova richiesta (query), il kernel (`Core.execute`) misura quanto questa è vicina a ciascuno degli $N$ esempi in memoria sommando gli scarti quadratici coordinata per coordinata. Gli esempi più vicini ricevono un peso alto, quelli lontani un peso trascurabile. La risposta finale è una media pesata (oppure l'esempio più probabile, o l'intera distribuzione dei pesi per generare più ipotesi plausibili).
3. **Gestione nativa dei dati mancanti (`None`):**  
   È la forza più potente di Syn²Pre. Se alcune coordinate della query mancano (perché l'oggetto è dietro un albero, oppure perché vogliamo prevedere il futuro), vengono semplicemente passate come `None` e **ignorate nel calcolo della distanza**. Non bisogna "inventare" zeri o valori fittizi di imputazione, e non serve addestrare il modello sulle possibili forme di buco: qualsiasi combinazione di dati mancanti funziona *zero-shot*.
4. **Temperatura $T$ (quanto "largo" è il confronto):**  
   Un singolo parametro scalare $T$ regola quanto la decisione sia concentrata sui pochissimi esempi vicinissimi ($T$ piccola) oppure mediata su un quartiere più ampio ($T$ grande). Se mancano molte coordinate, conviene scalare $T$ in proporzione alle coordinate effettivamente osservate (*temperatura adattiva*), così da non "annacquare" troppo la somiglianza.
5. **Bidirezionalità e vincoli esatti (`hard=True`):**  
   Poiché $R^-$ e $R^+$ vivono nella stessa memoria relazionale, il sistema può essere interrogato in entrambe le direzioni: dati i movimenti $\to$ inferisci classe, manovra e futuro; oppure data una richiesta semantica (es. *"mostrami un ciclista che svolta a sinistra"*) con `hard=True` $\to$ filtra gli esempi compatibili e sintetizza il prototipo cinematico medio. Se nessun esempio soddisfa i vincoli (es. *"un autobus che fa inversione a U"*), Syn²Pre non allucina una risposta: restituisce formalmente `status = 'contradiction'`.

Questa stessa semplicità — **confronto diretto coordinata per coordinata tra un vettore nuovo e gli esempi memorizzati** — è il motivo per cui Syn²Pre **brilla** quando le coordinate rappresentano grandezze fisiche allineate (posizioni, velocità, dimensioni del box) e **va in crisi** quando le coordinate sono migliaia di pixel fotografici soggetti a spostamenti, cambi di sfondo e ombre.

---

## 3. Parte I — `01_trajectory_reasoning` (ex `esame_video_annotator`): Ragionamento su Traiettorie, Occlusioni e Ponte End-to-End

### 3.1 Il Problema e l'Analisi Esplorativa Reale di SDD

Nei sistemi di monitoraggio da drone e guida autonoma, gli agenti presenti nella scena (pedoni, ciclisti, skateboarder, golf cart, auto, autobus) scompaiono spesso parzialmente o completamente dietro alberi, tetti o altri veicoli. I modelli neurali classici soffrono due problemi pratici in questo scenario:
- vengono addestrati su un singolo compito fisso (ad esempio solo forecasting degli ultimi 12 passi), per cui non sanno fare contemporaneamente classificazione precoce, riempimento di occlusioni centrali e query inverse;
- se vengono addestrati su un tipo specifico di maschera (es. occultamento della fine della traiettoria), **degradano bruscamente** quando a test compare un'occlusione con geometria diversa (es. all'inizio, al centro o un'occlusione naturale reale).

Abbiamo testato Syn²Pre sull'intero **Stanford Drone Dataset (SDD)**, ispezionando tutti i **60 file `annotations.txt`** distribuiti su **8 scene campus** (`01_eda_sdd.py`):
- **Volume reale:** **10.616.256 righe** a 30 fps (risoluzione nativa ~1400×1900 px) corrispondenti a **10.300 tracce distinte**.
- **6 Classi molto sbilanciate:** `Pedestrian` (**50,8%**, 5.232 tracce) e `Biker` (**40,9%**, 4.210 tracce) coprono oltre il 91% delle tracce, mentre `Car` (3,1%), `Skater` (2,8%), `Cart` (1,7%) e `Bus` (0,7%) sono molto minoritarie.
- **Flag critici dei dati grezzi:**
  - `lost=1` nel **37,36%** delle righe (l'oggetto è fuori dall'inquadratura: va filtrato rigidamente per non inserire coordinate fittizie immobili);
  - `generated=1` nel **98,39%** delle righe (le annotazioni SDD sono in larga parte interpolate tra keyframe manuali);
  - `occluded=1` (con `lost=0`) nel **3,23%** delle righe, ma distribuito sul **20,53% delle tracce** (**2.115 tracce**, **3.013 blocchi contigui** di occlusione reale, con durata mediana di **2,33 secondi** e media di **3,79 secondi**). Le occlusioni non sono quindi un caso raro, ma un fenomeno strutturale che colpisce 1 agente su 5.

![Analisi esplorativa dello Stanford Drone Dataset](../01_trajectory_reasoning/figures/fig1_eda_sdd.png)

### 3.2 Preprocessing Rigoroso, Zero Data Leakage e Rappresentazione

L'intera pipeline (`02_preprocess_sdd.py` e `sdd_features.py`) è stata progettata con rigore metodologico assoluto per escludere qualunque forma di *data leakage*:

- **Protocollo standard SDD a 2,5 Hz:** dopo aver scartato tutte le righe con `lost=1`, ogni segmento visibile contiguo viene campionato ogni 12 frame ($\Delta t = 0{,}4\text{ s}$) e suddiviso in finestre **non sovrapposte** di **20 timestep (8,0 s)**: i primi **8 step (3,2 s)** sono la storia osservata standard, i successivi **12 step (4,8 s)** l'orizzonte futuro. Eliminare la sovrapposizione evita l'autocorrelazione artificiale tra campioni contigui.
- **Split video-disgiunto standard TrajNet/PECNet:** nessuna traccia e nessun video sono condivisi tra Train, Validation e Test; inoltre due intere scene campus (`little` e `quad`) non vengono mai viste in training.

| Split | Video | Tracce | Finestre Totali | Finestre Pulite | Con Occlusioni Reali | Occl. Reali Interne | Ruolo |
|---|---:|---:|---:|---:|---:|---:|---|
| **Train** | 37 | 5.003 | **16.019** | 14.498 | 1.137 | 357 | Unica memoria di witness & fit dello scaler |
| **Val** | 6 | 1.460 | **3.272** | 2.970 | 188 | 39 | 1 video rappresentativo per scena (scelta iperparametri) |
| **Test** | 17 | 1.395 | **3.969** | 3.680 | **217** | **57** | Split standard TrajNet (`little` e `quad` 100% unseen) |

- **5 Manovre Cinematiche Deterministiche:** oltre alle 6 classi originali SDD, ogni finestra di 8 secondi viene etichettata in modo trasparente e deterministico in base a distanza percorsa, rettilineità e angolo di svolta tra prima e seconda metà della traiettoria:
  1. `static` (agente fermo o quasi: percorso $< 25\text{ px}$);
  2. `u_turn` (inversione $\ge 120^\circ$ oppure ritorno marcato indietro);
  3. `turn_left` (svolta a sinistra $\le -25^\circ$);
  4. `turn_right` (svolta a destra $\ge +25^\circ$);
  5. `straight` (moto rettilineo o curvatura lieve).
- **Rappresentazione Geometrica Invertibile (`rot_bbox_bal`, 116 dimensioni in $R^-$ e 11 in $R^+$):**
  - Ogni traiettoria viene centrata sul punto iniziale $p_0$ e **ruotata** secondo la direzione iniziale del moto (così che due agenti che svoltano a sinistra partendo da orientamenti diversi appaiano simili nello spazio euclideo di Syn²Pre).
  - *Protezione zero-leakage:* l'angolo di rotazione iniziale è stimato **solo dai frame effettivamente osservati**; e quando il primo frame $t=0$ è occluso (maschere `start_25`/`start_50`), l'origine $p_0$ non è nota, quindi tutte le 38 coordinate di posizione vengono messe a `None` e Syn²Pre inferisce solo dalle velocità osservate e dalle dimensioni del box.
  - Il vettore finale contiene **38 coordinate di posizione relativa**, **38 di velocità** e **40 di dimensioni del box `(w, h)`** attenuate con peso `0,35` (per aiutare a distinguere un'auto da un pedone senza schiacciare la cinematica). Sul lato $R^+$ sono codificate le 6 classi + le 5 manovre (11 dimensioni).
  - La decodifica inversa riporta le predizioni in **pixel nativi dell'immagine** con errore numerico verificato di appena **$2{,}27 \times 10^{-13}\text{ px}$**.

![Architettura e pipeline sperimentale di 01_trajectory_reasoning](../01_trajectory_reasoning/figures/fig0_pipeline.png)

### 3.3 Scelte Architetturali Validate (Ablation Study)

Tutte le scelte di progetto sono state fissate **esclusivamente sul Validation Set ($N_{\text{val}} = 3.272$)** prima di toccare il Test Set (`03_ablations_val.py`), verificando inoltre che il valutatore vettorizzato coincida con il kernel live `Core.execute()` fino alla precisione di macchina ($4{,}44 \times 10^{-16}$):

1. **Rappresentazione:** allineare rotazionalmente le traiettorie (`rot_no_bbox` vs `trans_no_bbox`) abbatte l'errore di riempimento `center_50` del **−19,7%** (`30,45 → 24,45 px`). Aggiungere le 40 coordinate di bounding box con peso pieno (`1,00`) danneggia gravemente la cinematica (`57,50 px` nel forecasting), perché 40 copie quasi costanti della taglia del box dominano la distanza euclidea; attenuarle con peso **`0,35` (`rot_bbox_bal`)** recupera la precisione cinematica guadagnando al contempo sul riconoscimento di classe (`86,09%`).
2. **Temperatura Adattiva ($T_0^* = 1{,}0$):** scalare la temperatura in proporzione alla frazione di coordinate osservate ($T_{\text{eff}} = T_0 \cdot |M|/d$) riduce l'errore di forecasting da `56,61` a **`52,95 px`** (`−3,66 px`) e l'errore di infilling `center_50` da `26,90` a **`24,77 px`** (`−2,13 px`), evitando che la distribuzione dei pesi si appiattisca troppo quando metà traiettoria è mancante.
3. **Memoria vs Latenza reale:** al crescere dei witness in memoria da `500` a **`16.019`**, l'errore migliora in modo regolare (`minADE₂₀`: `32,93 → 25,82 px`; `center_50`: `33,11 → 24,77 px`) mentre la latenza reale di `Core.execute()` cresce linearmente da **`0,22 ms`** a **`4,76 ms/query`** su CPU (circa **210 inferenze al secondo** su singolo core).

![Ablation studies su rappresentazione, temperatura adattiva e dimensione memoria](../01_trajectory_reasoning/figures/fig4_ablations.png)

### 3.4 Risultati sui Tre Compiti (83.825 Chiamate Live al Kernel)

Sul Test Set TrajNet ($N_{\text{test}} = 3.969$) tutte le predizioni di Syn²Pre sono state prodotte eseguendo **83.825 chiamate live reali a `Core.execute(mode='exact')`** (`04_eval_syn2pre_test.py`), confrontandole a parità di split, feature e 11 maschere con **9 baseline locali** (`05_eval_baselines.py`):
- **Fisiche / Geometriche:** Constant Velocity (`CV last-step` e `CV smooth 3-step`), `Linear Interpolation`, `Cubic Spline`;
- **Non parametriche su sottospazio osservato:** `1-NN (obs)` e `5-NN (obs)`;
- **Reti Neurali multi-task in PyTorch (due regimi):** `MLP Clean` e `BiGRU Clean` (addestrate su traiettorie complete, con imputazione a zero sulle occlusioni) vs `MLP End-Mask` e `BiGRU End-Mask` (addestrate esplicitamente con input `[x, mask]` su maschere di forecasting/fine, per testare il passaggio *In-Distribution* → *Out-of-Distribution*).

#### Task A — Riconoscimento di Classe (6) e Manovra (5) sotto 11 Geometrie di Occlusione

| Modello | Full Cls / Man (%) | **ID Avg** *(End/Early)* Cls / Man (%) | **OOD Avg** *(Start/Ctr/Real)* Cls / Man (%) | `Start 50%` Cls / Man (%) | `Real Occ` (`N=217`) Cls / Man (%) |
|---|---:|---:|---:|---:|---:|
| **Syn²Pre (Adap $T$, Zero-Shot)** | 87,6 / 88,6 | 87,0 / 83,1 | **88,1 / 85,7** | **86,8 / 83,9** | 91,7 / 79,3 |
| **Syn²Pre (Fixed $T$, Zero-Shot)** | 87,6 / 88,6 | 88,3 / 83,0 | **89,3 / 84,8** | **88,7 / 83,4** | **92,6** / 78,3 |
| 5-NN (obs) | 86,7 / 92,2 | 85,0 / 84,4 | 87,4 / **89,3** | 85,5 / 85,3 | 91,2 / 86,2 |
| MLP Clean *(imp)* | 87,7 / 96,2 | 88,1 / **68,1** | 90,1 / **76,3** | 88,8 / 71,3 | 93,6 / 82,0 |
| MLP End-Mask *(ID/OOD)* | 87,0 / 95,9 | 86,2 / 86,9 | **79,5 / 81,2** | **69,5 / 63,2** | **81,6** / 88,9 |
| BiGRU Clean *(imp)* | **88,2 / 97,2** | **89,0** / **69,4** | **90,6** / **76,8** | 89,5 / 71,2 | 93,1 / 83,9 |
| BiGRU End-Mask *(ID/OOD)* | 87,5 / 95,1 | 86,8 / **87,6** | **84,3** / 87,4 | **81,0** / 84,1 | 87,1 / **89,9** |

**Cosa emerge con chiarezza:**
- **Crollo dei modelli neurali *Clean* sulle manovre:** `MLP Clean` e `BiGRU Clean` superano il 96–97% su traiettorie intere, ma appena manca un blocco temporale l'imputazione a zero distrugge la forma della traiettoria e li fa precipitare al **68–69%** (−28 punti percentuali). Syn²Pre *zero-shot* li supera di **+12,0 / +12,2 pp** sulle maschere OOD ($p < 10^{-200}$).
- **Overfitting alle maschere dei modelli *End-Mask*:** `MLP End-Mask` e `BiGRU End-Mask` vincono sulle maschere finali viste in training (`ID Avg` manovra 86,9–87,6%), ma **crollano quando l'occlusione cambia posizione** (`Start 50%`: `MLP End-Mask` scende a **69,5% classe / 63,2% manovra**; `Real Occ`: scende a **81,6% classe**). Syn²Pre mantiene una curva quasi piatta su tutte le 11 geometrie (**+8,23 pp** classe e **+7,85 pp** manovra su `MLP End-Mask` OOD, $p < 10^{-119}$; **+3,56 pp** classe su `BiGRU End-Mask` OOD, $p = 1{,}2 \times 10^{-56}$).

![Robustezza al riconoscimento sotto 11 geometrie di occlusione](../01_trajectory_reasoning/figures/fig2_task_a_occlusion_robustness.png)

#### Task B1 — Forecasting Standard SDD ($8 \to 12$ step, 4,8 s futuri, pixel nativi)

| Modello | Modalità | All ADE / FDE (px) | **Ped** ADE / FDE (px) | Biker ADE (px) | Svolte (`TL` / `TR`) ADE (px) |
|---|---|---:|---:|---:|---:|
| **Syn²Pre `mean` (ancorato $t_7$)** | Det. ($K=1$) | 30,38 / 63,12 | 19,22 / 37,35 | 66,61 | 75,15 / 83,17 |
| **Syn²Pre `Top-20` (da pesi $w_i$)** | **Multimod. ($K=20$)** | **14,25 / 25,02** | **9,50 / 15,49** | 29,45 | **35,90 / 40,14** |
| **Syn²Pre `Div-20` (diversi da $w_i$)** | **Multimod. ($K=20$)** | 14,72 / **24,49** | 10,36 / 16,42 | **28,70** | — |
| **CV (smooth 3-step)** | Det. ($K=1$) | **25,69 / 54,79** | **16,13 / 32,35** | 57,17 | 70,64 / 88,55 |
| BiGRU End-Mask *(ID)* | Det. ($K=1$) | 25,70 / 55,40 | 16,36 / 33,13 | **56,46** | 62,57 / 75,10 |
| MLP Clean / BiGRU Clean *(imp)* | Det. ($K=1$) | 83,94 / 119,13 | 49,67 / 73,67 | 202 / 277 | — |

- **Onestà sul deterministico ($K=1$):** quando si chiede una sola traiettoria futura media, `CV smooth` e `BiGRU End-Mask` vincono sui tratti dritti (che sono il 69% del test set), confermando un risultato ben noto in letteratura (Schöller et al., 2020); Syn²Pre `mean` batte comunque di **3–4×** le reti *Clean* (`30,38` vs `83,94 / 119,13 px`).
- **Forza della multimodalità nativa ($K=20$):** davanti a un bivio, qualunque predittore a singola uscita è costretto a mediare strade incompatibili (`CV`: `70,6–88,6 px` sulle svolte). Estraendo direttamente i 20 testimoni più probabili restituiti gratis dal kernel (`Top-20`), Syn²Pre **dimezza l'errore sulle svolte** (`35,9–40,1 px`, **−49% / −55%** rispetto a CV) e porta l'errore sui pedoni a **`9,50 / 15,49 px`** (**−41,1% / −52,1%** vs CV, $p < 10^{-253}$).

#### Task B2 — Trajectory Infilling (Occlusioni Centrali e Naturali `occluded=1`)

| Modello | Center-25% ADE (px) | Center-50% ADE (px) | **Occlusioni Reali Interne (`N=57`)** ADE (px) |
|---|---:|---:|---:|
| **Linear / Cubic Spline Interp.** | **3,96 / 3,83** | **7,89 / 6,99** | **9,60 / 11,99** |
| 5-NN (obs) | 11,57 | 14,33 | 28,64 |
| **Syn²Pre (Adap $T$, Zero-Shot) `mean`** | **13,94** | **16,79** | **33,19** |
| MLP End-Mask *(OOD)* | 13,80 | 19,99 | 43,58 |
| BiGRU End-Mask *(OOD)* | 11,83 | 21,43 | 44,60 |
| MLP Clean / BiGRU Clean *(imp)* | 46,83 / 69,12 | 80,37 / 86,33 | 105,49 / 143,64 |

- **Tra modelli predittivi:** Syn²Pre *zero-shot* batte tutte le reti neurali su `center_50` (**−16,0% / −21,7%** rispetto a `MLP/BiGRU End-Mask`, $p \le 2{,}1 \times 10^{-43}$; oltre **4× meglio** dei modelli *Clean*) e sulle **occlusioni reali naturali** (**33,19 px** vs `43,58 / 44,60 px`, **−23,8% / −25,6%**, $p = 0{,}041$ vs BiGRU).
- **Confronto onesto con la geometria pura:** se entrambi i bordi dell'occlusione sono visibili e puliti, l'interpolazione lineare/spline resta imbattibile (`3,83–9,60 px`) perché si aggancia esattamente ai due estremi della lacuna, ma ovviamente non può fare forecasting, né gestire occlusioni aperte, né riconoscere classi o manovre.

![Benchmark di Forecasting e Infilling su SDD](../01_trajectory_reasoning/figures/fig3_task_b_forecast_infill.png)

![Esempi qualitativi di traiettorie ricostruite su SDD](../01_trajectory_reasoning/figures/fig5_qualitative_trajectories.png)

#### Task C — Inferenza Bidirezionale e Query Inverse Esatte (`hard=True`)

Nella **stessa singola chiamata `Core.execute()`**, Syn²Pre produce classe, manovra, traiettoria media, testimone MAP e ventaglio multimodale. Interrogato in direzione inversa (`minus=None, plus=vincolo, hard=True`), estrae esattamente i prototipi cinematici canonici dal dataset e segnala formalmente le combinazioni impossibili:
- **Gerarchia fisica delle velocità per classe:** `Car` (3,0 px/s — molte auto ferme parcheggiate in `nexus`) → `Bus` (11,5) → `Pedestrian` (19,8) → `Cart` (32,4) → `Skater` (55,5) → `Biker` (**71,4 px/s**).
- **Geometria simmetrica delle 5 manovre:** `static` (`+0,8°`, arco 2,9 px), `straight` (`+1,4°`, arco 319 px), `turn_left` (**`−50,0°`**), `turn_right` (**`+44,5°`**), `u_turn` (**`−175,5°`**).
- **Rilevamento formale di contraddizioni:** `Bus ∧ u_turn` (`0` testimoni) e `Pedestrian ∧ Biker` (`0` testimoni) restituiscono immediatamente `status = 'contradiction'`.

![Prototipi cinematici canonici estratti tramite query inverse hard=True](../01_trajectory_reasoning/figures/fig6_task_c_inverse_queries.png)

### 3.5 Confronto Critico con la Letteratura e Limiti del Solo Ragionamento Cinematico

In termini di ordine di grandezza su SDD ($8 \to 12$ step, pixel nativi), il `minADE₂₀ / minFDE₂₀` sui pedoni di Syn²Pre (`9,50 / 15,49 px`) si colloca vicino a modelli generativi deep learning dedicati senza mappe RGB come **PECNet** (`9,96 / 15,88 px`) e **MID** (`9,73 / 15,32 px`), mentre i modelli scene-aware con mappe semantiche RGB e interazioni sociali (**Y-Net** `7,85 / 11,85 px`, **LED** `8,48 / 11,66 px`, **Trajectron++** `8,98 / 11,43 px`) restano superiori.

Nel report originale abbiamo evidenziato con rigore cinque differenze di protocollo (finestre strettamente non sovrapposte che includono il 17,6% di pedoni statici, valutazione All-Class oltre che Pedestrian-Only, singolo agente senza mappa RGB né interazioni sociali) e i limiti oggettivi emersi in questo primo stadio: assenza di contesto scenico/sociale, latenza lineare $O(N \cdot d)$, sensibilità allo sbilanciamento delle classi sulla Macro-F1 e assenza di *clamping* ai bordi nell'infilling puro.

Soprattutto, però, `01_trajectory_reasoning` partiva da un presupposto comodo: **le traiettorie in ingresso (`annotations.txt`) erano già annotate a mano da esseri umani (Oracolo GT)**.

### 3.6 Il Ponte End-to-End: Oracolo Umano (GT) vs Annotatore Automatico (`sdd_video_annotator`)

Per verificare cosa succede **togliendo l'oracolo umano**, in `01_trajectory_reasoning` (ex `esame_video_annotator`) abbiamo costruito sia un benchmark accoppiato rigoroso (`src/compare_gt_vs_annotator.py`) sia una **GUI web live** (`syn2pre_video_gui.py`) che permette di confrontare in tempo reale sui video `.mov` di SDD:
- **Modalità Oracolo (`GT → esame`):** le annotazioni umane alimentano il modello cinematico Syn²Pre;
- **Modalità End-to-End 100% Syn²Pre (`sdd_video_annotator → esame`):** i video grezzi passano attraverso il nostro annotatore puro Syn²Pre (descritto nella Parte II), che genera `annotations.txt`, e quelle tracce automatiche alimentano lo **stesso identico modello cinematico** (`N=16.019` testimoni, 564 tick live `Core.execute`).

Su 4 video di test TrajNet (`coupa/video0`, `gates/video2`, `little/video0`, `nexus/video5`), su **203 finestre GT mobili** nello span analizzato, l'annotatore automatico riesce ad agganciarne **92** nei primi 8 step osservati (con un errore medio di localizzazione del centro di **`42,72 px`** e un IoU medio osservato di **`0,20`**). Valutando **entrambi gli input contro il vero Ground Truth futuro e le vere etichette umane**:

| Configurazione (su 92 finestre accoppiate) | Class Acc | Class Macro-F1 | Maneuver Acc | ADE@1 Mean (px) | FDE@1 Mean (px) | Top-20 ADE (px) | Div-20 ADE (px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Solo classificazione visiva `sdd_video_annotator` | **44,57%** | 22,11% | — | — | — | — | — |
| **`sdd_video_annotator` → `esame` (End-to-End Auto)** | **83,70%** | **41,87%** | **64,13%** | **107,32** | **186,79** | **56,76** | **51,00** |
| Human GT → `esame` *(Oracolo)* | 88,04% | 58,51% | 70,65% | 66,15 | 143,12 | 31,07 | 29,65 |
| **Delta (`Auto − Oracolo`)** | **−4,34 pp** | −16,64 pp | −6,52 pp | **+41,17 px** | +43,67 px | +25,69 px | +21,35 px |

**Due lezioni fondamentali emergono da questo ponte:**
1. **Il ragionamento cinematico di Syn²Pre agisce da potente correttore di errori visivi:** la classe visiva predetta dall'annotatore sui pixel è corretta solo nel **44,57%** dei casi (`19,1%` su `coupa/video0`, `50,0%` su `gates/video2`); appena il modulo cinematico `esame` osserva il movimento di quelle stesse tracce imperfette, **l'accuratezza di classe schizza all'83,70% (+39,13 pp!)** — arrivando a soli `4,34 pp` dall'Oracolo GT (con `85,7%` su `coupa/video0` e `100,0%` su `gates/video2` e `nexus/video5`). Anche oscurando il 50% della storia (`Occ50`), il sistema end-to-end mantiene il `73,3%` di accuratezza di classe e il `72,0%` di manovra.
2. **Ma il collo di bottiglia è tutto a monte (nei pixel):** l'errore spaziale medio di `42,72 px` nei box prodotti dall'annotatore si amplifica sul forecasting (`ADE@1`: `+41,2 px`, `Top-20 ADE`: `+25,7 px`) e, soprattutto, oltre metà delle tracce mobili (e il 100% di quelle ferme) non viene nemmeno catturata dall'annotatore visivo.

![Confronto End-to-End: Oracolo GT vs Annotatore Automatico Syn2Pre](../01_trajectory_reasoning/figures/fig_gt_vs_annotator_comparison.png)

Questo ci porta dritti alla seconda parte della storia: **come abbiamo costruito `02_video_annotator`, tutto ciò che abbiamo provato per farlo funzionare bene e perché le sue prestazioni sono rimaste basse.**

---

## 4. Parte II — `02_video_annotator` (ex `sdd_video_annotator`): Annotazione Video 100% Pure Syn²Pre (Zero Reti Neurali)

### 4.1 Obiettivo e Vincolo Sperimentale

L'obiettivo di `02_video_annotator` era ambizioso e scientificamente pulito: costruire una pipeline completa **`video.mov` grezzo → `annotations.txt` (formato esatto SDD a 10 colonne) → video annotato** capace di rilevare e tracciare sia **oggetti in movimento** sia **oggetti fermi** (auto parcheggiate, pedoni fermi), imponendo un vincolo ferreo: **zero reti neurali** (nessun import di `PyTorch`, `TensorFlow`, `YOLO`, `scikit-learn`, verificato automaticamente a fine run con `verify_no_neural_libraries() == []`). Ogni decisione di riconoscimento, gating, raffinamento del box, soppressione dei duplicati (`Core.choose`) e tracking cinematico passa dal kernel nativo `synpre` (`BipolarOS`, `Core`, `Instruction`, e in un esperimento dedicato anche la plasticità residua `LF3`).

### 4.2 Architettura della Pipeline di Annotazione

La pipeline modulare in `02_video_annotator/src/` è composta da cinque stadi principali:

1. **Pre-processing ed estrazione di descrittori visivi non neurali (`visual_features.py`, `sharp_change.py`, `color_preprocess.py`):**
   - Un banco di filtri convoluzionali 2D bipolari e un *Patch Bank* costruito live su `BipolarOS` estraggono un vettore compatto di caratteristiche (contrasto, energia dei bordi, profili di colore, statistiche locali + 4 feature geometriche del box).
   - Per separare il movimento reale dal tremolio del drone e dalle scie lunghe, è stato introdotto un **tensore di cambiamento netto su 3 frame (`sharp_change.py`)** con allineamento sub-pixel del frame precedente e successivo (`[S_rgb, S_edge, S_coh]`).
   - Per contrastare i cambi di illuminazione e colore tra scene diverse, sono stati implementati cinque pre-processori cromatici, tra cui **`canonical_struct`** (struttura di bordo e contrasto invariante a tinta e luminosità).
2. **Generatori di proposte candidate (`proposals.py`, `chunk_scanner.py`):**
   - **`motion`:** stima dello sfondo mediano (con stabilizzazione traslazionale) e blob di movimento. Veloce, ma cieco agli oggetti fermi.
   - **`single_frame`:** zero informazione temporale; usa mappe di salienza multi-scala *center-vs-surround* (immagini integrali $O(HW)$) per proporre candidati anche fermi, lasciando le coordinate di movimento a `None` (marginalizzate nativamente da Syn²Pre).
   - **`hybrid`:** combina proposte `motion` a ogni frame con scansioni `single_frame` periodiche sulle zone scoperte.
   - **Scansione a Chunk parallela (`chunk_scanner.py`):** divide il frame ad alta risoluzione in tasselli locali (`32×32`, `64×64`, `128×128`, `256×256`) con *smart stitching* ai bordi e parallelismo multi-processo, per trovare anche oggetti molto piccoli (es. in `quad/video2`).
3. **Detector, Gate Binario e NMS su Syn²Pre (`syn2pre_models.py`):**
   - Una prima `Instruction` (`visual_detector`) valuta ogni candidato su `Background + 6 classi SDD` e propone un piccolo raffinamento del bounding box;
   - Un **gate binario dedicato (`objectness_gate`)** filtra i falsi positivi confrontando energia di sorpresa (OOD energy) e probabilità oggetto-vs-sfondo;
   - La Non-Maximum Suppression (NMS) elimina i riquadri sovrapposti scegliendo il migliore tramite **`Core.choose`**.
4. **Tracker Cinematico e Filtri Fisici (`tracker.py`, `abruptness.py`):**
   - Un piccolo modello cinematico Syn²Pre predice la posizione al frame successivo per associare le tracce e superare brevi occlusioni.
   - Per ripulire le tracce sui video reali sono stati aggiunti: filtri anti-ghosting, **taglio direzionale della coda d'ombra (*directional shadow-tail trimming*)** e un **indice di bruscheria $\mathcal{B} \in [0, 1]$** controllabile via slider $\alpha$ nelle interfacce grafiche (`annotator_gui.py`, `web_gui.py`, `chunk_web_viewer.py`).
5. **Varianti Avanzate Testate (`parallel_educate.py`, `spectral_syn2pre.py`):**
   - Educazione parallela su 10 worker fino a **45 video SDD a 1 FPS** (`286.141` campioni, `9,16` milioni di tick del kernel);
   - Adattamento della pipeline ai descrittori spettrali/armonici 2D (`Fourier–Mellin`, `Wavelet Scattering`, `Harmonic Fisher`).

### 4.3 Cronistoria Completa degli Esperimenti e dei Risultati

La forza metodologica del nostro lavoro è che **non ci siamo fermati al primo tentativo fallito**: abbiamo iterato sistematicamente per capire se le basse performance sui video reali potessero essere risolte con una migliore ingegneria della pipeline.

#### Fase 1 — Verifica sul Benchmark Sintetico Controllato (`synthetic_benchmark`)
Su un dataset sintetico costruito ad hoc con oggetti in movimento, oggetti fermi e occlusione da albero (scene pulite e controllate, test unseen `synth_test/video0`), la pipeline **funziona benissimo**:

| Modalità (Sintetico) | Overall F1 | Precision | Recall | Cls Acc | MOTA | Moving Rec | **Stationary Rec** | Occlusion Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `motion` | 69,5% | 98,5% | 53,7% | 91,6% | +52,7% | 85,9% | **0,0%** | 73,7% |
| `single_frame` | 42,7% | 33,7% | 58,2% | 91,7% | −61,3% | 54,1% | **64,9%** | 0,0% |
| **`hybrid`** | **78,9%** | **77,8%** | **80,0%** | **100,0%** | **+56,3%** | **88,0%** | **66,7%** | **100,0%** |

> **Verifica cruciale:** la pipeline software è corretta, coerente e capace di rilevare oggetti sia fermi sia in movimento quando il dominio visivo è regolare. Il crollo avviene esclusivamente al passaggio sulle **immagini naturali reali di SDD**.

#### Fase 2 — Impatto con i Video Reali SDD Mai Visti (`little/video0`, `nexus/video5`, `quad/video2`)
Appena testiamo lo stesso sistema su 3 scene SDD reali completamente unseen (addestrato su `bookstore/video0..3`):
- **`single_frame` (senza movimento) collassa:** su `little/video0` ottiene **`0,5% F1`** (`0,5%` Prec / `0,6%` Rec); su `quad/video2` **`0,0% F1`**; su `nexus/video5` `16,2% F1` (solo su oggetti comunque in movimento: **`Stationary Recall = 0,0%` ovunque**).
- **`motion` e `hybrid` base soffrono valanghe di falsi positivi:** F1 del `12,7–13,7%` su `little/video0` (`MOTA = −268% / −302%`), `15,1–16,2%` su `nexus/video5`, `2,6–3,2%` su `quad/video2` (`MOTA = −371% / −489%`).
- **Passaggio a `sharp_diff` (differenza netta su 3 frame):** migliora sensibilmente velocità e precisione (`little/video0`: `F1 13,7% → 22,8%`; `nexus/video5`: `F1 16,2% → 23,7%`, Precision `16,3% → 46,9%`), ma lascia `quad/video2` al `2,2%` e gli oggetti fermi pressoché a zero (`0,0–2,6%`).

#### Fase 3 — Ablation Anti-Falsi Positivi, Shadow Trimming, Pareto Sweep e Plasticità LF3
Abbiamo quindi introdotto in sequenza: anti-ghosting, filtri fisici, gate binario di objectness (`ablation_strict`), sweep di soglie (`exp2_pareto`), variazione del passo temporale $\Delta \in \{6, 12, 20\}$ (`exp3_lag_delta`), taglio direzionale delle ombre (`strict_v2`) e confronto tra kernel `compat` e plasticità residua `LF3` (`exp5_compat_vs_lf3`):
- Su **`little/video0`**: il *shadow-tail trimming* + lag 6 (`S3_strict_v2_d06`) porta l'F1 fino al **`34,1%`** (`37,0%` Prec / `31,6%` Rec), ma `MOTA` resta negativo (`−22,7%`) e quasi metà dei falsi positivi residui sono *near-miss* sfalsati dalle ombre (`48,3%` delle predizioni in `fp_anatomy`!).
- Su **`nexus/video5`**: stringere il gate porta la **Precision al 98,5–100,0%** (praticamente zero falsi positivi, `MOTA = +11,3%`), ma al prezzo di un **Recall dell'11,1–11,3%** (si perde quasi il 90% degli oggetti reali!).
- Su **`quad/video2`**: i pedoni sono piccolissimi rispetto al frame `1983×1088` e in gran parte fermi; i filtri stretti azzerano tutto (**`0,0–2,2% F1`**).
- **`compat` vs `LF3`:** la plasticità residua `LF3` non risolve il problema (`20,3–21,8%` F1 vs `24,6–27,9%` su `little/video0`; `9,3–19,3%` vs `12,2–22,8%` su `nexus/video5`), dimostrando che il limite non è il meccanismo di aggiornamento della memoria.

#### Fase 4 — Scansione a Chunk Parallela (`chunk_benchmark`)
Dividere l'immagine in tasselli locali (`32×32`..`256×256`) con ricucitura intelligente ai bordi (*smart stitching*) e 8 processi paralleli (speedup `2,46×`) produce il miglior risultato complessivo su video interi:
- Su **`little/video0`**: `chunk_256_stitched` sale al **`39,4% F1`** (`34,5%` Prec / `45,8%` Rec, `1.276 ms/frame`).
- Su **`quad/video2`**: `chunk_128_stitched` sblocca la scena passando dallo **`0,0%` al `16,4% F1`** (`46,4%` Prec / `10,0%` Rec / `74,5%` Cls Acc).
- Tuttavia, chunk troppo piccoli (`32×32` o `64×64`) esplodono in falsi positivi (`MOTA` fino a `−1126%`) e in chiamate al kernel (oltre `470.000–567.000` tick per 25 frame!).

![Confronto della scansione a chunk su SDD reale](../02_video_annotator/results/chunk_benchmark_comparison.png)

#### Fase 5 — Invarianza al Colore (`color_invariance_benchmark`)
Abbiamo verificato se il crollo dipendesse dai cambi di colore e luce tra le scene:
- Sui **ritagli isolati** di `little/video0`, `canonical_struct` funziona in modo eccellente: sotto una dominante bluastra (`Cool Tint`) `raw_rgb` crolla dal `69,0%` al **`26,0% F1`**, mentre `canonical_struct` resta inchiodato al **`76,2–77,1% F1`** su tutte le alterazioni (Hue +120°, Swap GBR, Cool Tint, Gamma Dark).
- Ma nel **video completo a chunk (`128×128`) senza gate di movimento stretto**, la Precision resta comunque all'**`1,1–2,6%`** (`F1 ≤ 4,8%`): eliminare il colore non basta quando le forme di sfondo (rami, tetti, panchine, ombre) producono strutture locali indistinguibili dai piccoli oggetti aerei.

#### Fase 6 — Moltiplicare i Dati di 65×: 75% di SDD a 1 FPS (`data_scaling_1fps`)
L'obiezione più ovvia era: *"forse 4–5 video di training sono troppo pochi"*. Abbiamo quindi estratto **45 video SDD a 1 FPS** (**13.726 frame**, **286.141 campioni** estratti in parallelo con 9,16 milioni di tick live!) aumentando i witness visivi da `800` fino a `3.600`:

| Modello | Video Train | Campioni Estratti | Witness Vis / Gate | AUROC Crop (Unseen) | 6-Cls Acc Crop | `little` F1 | `nexus` F1 | `quad` F1 | **Media F1 Video** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_baseline_5vid` | 5 | 4.417 | 806 / 700 | 65,6% | 33,1% | **31,3%** | **28,3%** | 19,2% | **26,3%** |
| `M2_1fps_20vid_W800` | 20 | 137.994 | 798 / 700 | 70,8% | 39,3% | 29,2% | 8,3% | **22,6%** | 20,0% |
| `M4_1fps_45vid_W2000` | 45 | 286.141 | 1998 / 1200 | **73,8%** | 38,8% | 30,9% | 6,8% | 9,7% | 15,8% |
| `M5_1fps_45vid_W3600` | 45 | 286.141 | 3600 / 1600 | 73,3% | **41,4%** | 22,9% | 6,6% | 5,8% | **11,8%** |

**Risultato decisivo:** aumentare i dati di **65 volte** produce solo un modesto plateau sui crop isolati (`65,6% → 73,8%` AUROC) e **peggiora drasticamente la qualità sui video reali** (F1 media dimezzata dal **`26,3%` all'`11,8%`**!). Come spiegherà la Parte III, con 45 scene diverse i witness di sfondo riempiono ogni angolo dello spazio di confronto e schiacciano il Recall.

#### Fase 7 — Spazi Spettrali e Armonici nei Video (`spectral_benchmark`)
Infine, applicando le trasformate armoniche scoperte nell'Esperimento 7 della Parte III direttamente all'annotatore video (`Fourier–Mellin 2D`, `Wavelet Scattering 2D`, `Harmonic Fisher`):
- Su **`quad/video2`** (chunk 128) l'F1 sale dal `16,4%` al **`26,1–26,5%`** (IoU medio `0,48–0,52`, Recall raddoppiato dal `10%` al `20–23%`).
- Su **`little/video0`** e **`nexus/video5`**, invece, il Recall rimane molto basso (`2,1–17,0%`, F1 `4,1–19,0%`), la classificazione nei box estratti dal moto soffre la mescolanza con lo sfondo/ombra nel riquadro e il costo sale a **`3,6–12,1 secondi/frame`**.

![Confronto annotazioni video in spazi spettrali vs pixel](../02_video_annotator/results/spectral_annotations_comparison.png)

### 4.4 Bilancio Prestazionale: il Tetto Invalicabile sui Video Reali

Riassumendo tutte e sette le fasi di `02_video_annotator`:

| Obiettivo nel Video Reale SDD | Miglior Risultato Ottenuto (100% Syn²Pre) | Problema Residuo Irreversibile |
|---|---|---|
| Detection su scena dinamica (`little/video0`) | **39,4% F1** (`chunk_256_stitched`), **34,1% F1** (`strict_v2`) | ~50% errori da ombre/localizzazione; MOTA negativo (`−23%` / `−41%`) |
| Alta precisione (`nexus/video5`) | **98,5–100% Precision** (`strict_v2` / `P1`) | Recall crolla all'**11%** (persi ~9 oggetti su 10) |
| Oggetti piccoli in scena ampia (`quad/video2`) | **26,5% F1** (`wavelet_scattering` chunk 128) | Whole-frame a `0%`; classificazione instabile; `>9 s/frame` |
| **Oggetti Fermi (`Stationary Recall`)** | **0,0%** su tutti i benchmark reali pratici | Completamente cieco senza l'aiuto del movimento |
| **Single-Frame (senza movimento)** | **0,5% F1** su `little/video0`, **0,0%** su `quad/video2` | **94,8%** delle predizioni sono falsi positivi sullo sfondo |
| Scaling a 75% SDD (286.141 campioni) | F1 media scende da **26,3% → 11,8%** | Saturazione sui crop e collasso del Recall nei video |

Questo quadro dimostra in modo schiacciante che **non siamo di fronte a un problema di tuning**, ma a un **fenomeno strutturale**. La Parte III ne fornisce la dimostrazione sperimentale diretta.

---

## 5. Parte III — `03_vision_limits_diagnostics` (ex `syn2pre_vision_limits`): Perché Syn²Pre Fatica sulle Immagini Naturali

Per motivare scientificamente le basse performance di `02_video_annotator`, abbiamo isolato il problema in **7 esperimenti controllati** (`03_vision_limits_diagnostics/diagnostics/exp01..exp07`), addestrando sempre su 4 scene SDD (`bookstore`, `coupa`, `deathCircle`, `gates`) e testando su **3 scene mai viste** (`little/video0`, `nexus/video5`, `quad/video2`), sempre con 100% puro kernel `synpre` e zero reti neurali.

Ogni esperimento spiega direttamente uno dei fallimenti osservati nella Parte II.

### 5.1 Causa 1 — Più pixel non aiutano: appiattimento delle distanze (Exp 1)

**Domanda:** aumentare la risoluzione del ritaglio da `4×4` fino a `64×64` pixel (256× più dettaglio) aiuta Syn²Pre a distinguere meglio gli oggetti?

**Evidenza sperimentale:** no. Al crescere del numero di pixel (da 48 a 12.288 numeri), le distanze euclidee tra una nuova immagine e tutti i witness in memoria tendono ad **appiattirsi** (*concentrazione delle distanze*: l'escursione relativa `(p90−p10)/p50` scende da `1,127` a `0,920`). Tutto sembra quasi ugualmente lontano da tutto il resto.

| Risoluzione Ritaglio | Numero Coordinate | Escursione Distanze `(p90−p10)/p50` | Oggetto vs Sfondo (AUROC) | Accuratezza 6 Classi |
|---|---:|---:|---:|---:|
| `4×4` | 48 | 1,127 | 70,9% | **9,0%** |
| `16×16` | 768 | 0,966 | 72,0% | **9,4%** |
| `64×64` | 12.288 | **0,920** *(più piatto)* | 71,8% | **9,4%** |

Passare da una macchia `4×4` a un'immagine `64×64` lascia l'accuratezza sulle 6 classi inchiodata al **9–10%** (peggio del caso puro `16,7%`!). Anche moltiplicando i witness su pixel `16×16` fino a ~700, l'accuratezza resta al `13,3%`. **Conseguenza su `02_video_annotator`:** fornire più pixel o patch più grandi non aggiunge informazione semantica utilizzabile dal confronto euclideo piatto, ma solo rumore ad alta dimensione.

![Concentrazione delle distanze e prestazioni su pixel grezzi](../03_vision_limits_diagnostics/figures/fig01_curse_of_dimensionality.png)

### 5.2 Causa 2 — Fragilità a spostamenti minimi, rotazioni, sfondi e luci (Exp 2)

**Domanda:** come si comporta Syn²Pre in un laboratorio pulito (4 classi su asfalto grigio, dove raggiunge il **98,3–100%** sugli oggetti centrati) quando applichiamo piccole trasformazioni che per l'occhio umano **non cambiano l'oggetto**?

| Trasformazione Applicata | Syn²Pre su Pixel Grezzi | Syn²Pre + 33 Filtri Manuali | Aumento Distanza "Sorpresa" (Pixel) |
|---|---:|---:|---:|
| **Originale centrato** | **98,3%** | **100,0%** | `1,0×` |
| Spostamento di soli **+4 pixel** | **53,3%** | 75,0% | `12,4×` |
| Spostamento di **+6 pixel** | **21,7%** *(sotto il caso!)* | 58,3% | `50,9×` |
| Rotazione **90°** | **48,3%** | 91,7% | `100,0×` |
| Rimpicciolimento **0,75×** | **33,3%** | **48,3%** | `1,04×` |
| **Cambio sfondo → Erba verde** | **25,0%** *(caso puro)* | **38,3%** | **`2.289×`** |
| **Cambio sfondo → Ombra scura** | **16,7%** *(peggio del caso)* | **25,0%** *(caso puro)* | **`3.289×`** |
| **Luce fredda (tinta bluastra)** | **28,3%** | 83,3% | **`1.137×`** |

**Spiegazione diretta del contrasto Sintetico vs SDD Reale:** questo esperimento spiega esattamente perché `02_video_annotator` raggiungeva **78,9% F1** sul benchmark sintetico e crollava sui video SDD reali. Basta che un riquadro sia centrato male di **6 pixel** perché la precisione sui pixel precipiti dal `98,3%` al `21,7%`; basta che lo stesso identico pedone passi dall'asfalto a una zona d'ombra o d'erba perché la sua distanza energetica esploda di **oltre 3.000 volte**, mandando in crisi persino i 33 filtri manuali (`100% → 25%`). Syn²Pre non ha alcun meccanismo interno (come le convoluzioni condivise con pooling di una CNN) che separi *cos'è l'oggetto* da *dove cade nel riquadro* o *su quale sfondo si trova*.

![Fragilità a traslazioni, rotazioni, sfondi e colori](../03_vision_limits_diagnostics/figures/fig02_invariance_stress_test.png)

### 5.3 Causa 3 — Il "test degli occhi bendati": scorciatoie invece di visione (Exp 3)

Questa è la **prova più rivelatrice** dell'intera indagine. Sui ritagli reali delle 3 scene unseen (`863` ritagli di test), abbiamo confrontato cosa riesce a fare Syn²Pre con cinque livelli di informazione:

| Informazione Fornita a Syn²Pre | Oggetto vs Sfondo (AUROC) | Accuratezza 6 Classi | Macro-F1 6 Classi |
|---|---:|---:|---:|
| 1. **Solo Pixel Grezzi** (`16×16 RGB`, 768 numeri) | 68,5% | **11,1%** | 10,2% |
| 2. **Solo Aspetto Visivo** (33 filtri manuali, *senza* taglia box) | 72,6% | **19,2%** | 19,5% |
| 3. **SOLO Taglia del Rettangolo** *(4 numeri, **ZERO PIXEL!**)* | **72,8%** | **38,2%** | **26,2%** |
| 4. **Aspetto RGB + Taglia del Rettangolo** (37 numeri) | 69,8% | **24,0%** *(peggiora!)* | 22,9% |
| 5. **`canonical_struct` + Taglia del Rettangolo** (37 numeri) | 84,8% | **39,9%** | 31,2% |

**La "pistola fumante" (*shortcut learning*):**
- Se **bendiamo gli occhi** a Syn²Pre dandogli solo larghezza, altezza, area e rapporto d'aspetto del riquadro (**zero pixel**), indovina la classe nel **38,2%** dei casi (perché un'auto dall'alto occupa più pixel di un pedone).
- Appena **gli apriamo gli occhi** aggiungendo i 33 descrittori visivi RGB, la sua accuratezza **crolla dal 38,2% al 24,0%**: i pixel RGB non aiutano, **confondono il confronto euclideo**!
- Anche con il miglior pre-processing (`canonical_struct`), guardare l'immagine aggiunge appena **+1,7 punti** (`39,9%` vs `38,2%`) rispetto a non guardarla affatto.
- **Conseguenza su `02_video_annotator` e `01_trajectory_reasoning`:** ciò che l'annotatore riusciva a fare nei video reali dipendeva quasi interamente dal rilevatore di movimento e dalla taglia del box — ed è anche per questo che il modulo cinematico di `01_trajectory_reasoning` (guardando velocità e dinamica reale) riusciva a correggere la classe visiva dal **44,6% all'83,7%**!

![Ablation e test degli occhi bendati](../03_vision_limits_diagnostics/figures/fig03_ablation_and_shortcuts.png)

### 5.4 Causa 4 — Sovrapposizione delle classi e confidenza fuorviante (Exp 4)

**Domanda:** e se il problema in `02_video_annotator` fosse solo aver scelto male la soglia di confidenza o l'energia OOD?

**Evidenza sperimentale:** no. Guardando l'intera geometria dello spazio dei witness (indipendentemente da qualsiasi soglia):
- **Le classi sono fisicamente mescolate:** sui pixel grezzi, il rapporto tra la distanza media **dentro la stessa classe** (`41,33`) e la distanza **tra classi diverse** (`41,54`) è **`0,995`** — praticamente **`1,00`**! Due pedoni distano tra loro quanto un pedone e un pezzo d'asfalto. Anche con i 33 filtri + geometria, il rapporto resta **`0,911`**, e la proiezione 2D mostra Sfondo, Pedoni e Ciclisti in un'unica nuvola sovrapposta.
- **Confidenza mal calibrata (`ECE = 23,0%`):** quando Syn²Pre dichiara il **75% di confidenza** che un ritaglio sia un oggetto, ha ragione solo nel **38%** dei casi.
- **Energia OOD cieca sulle scene nuove:** l'energia minima verso i witness non distingue un oggetto da uno sfondo mai visto (`AUROC = 30,2%` su RGB statico, `~51%` su `sharp_diff`).

**Conseguenza su `02_video_annotator`:** spiega perché nello sweep Pareto (`exp2_pareto`) e in `strict_v2` nessuna soglia poteva conciliare Precision e Recall: se due nuvole di punti si sovrappongono nello stesso volume dello spazio, alzare la soglia taglia insieme sia i falsi positivi sia quasi tutti gli oggetti veri (come accaduto su `nexus/video5`: `100%` Precision ma `11%` Recall).

![Curve Precision-Recall, calibrazione ECE e sovrapposizione nello spazio dei witness](../03_vision_limits_diagnostics/figures/fig04_pr_curves_and_geometry.png)

### 5.5 Causa 5 — Anatomia degli errori sui video reali: sfondo, ombre e cecità sul fermo (Exp 5)

Scomponendo in stile TIDE ogni singola predizione dei file `annotations.txt` prodotti da `02_video_annotator` sui video reali unseen:

| Video e Modalità | Corretto (Box+Cls) | Errore Classe | Errore Posiz./Ombra | Falso Positivo Sfondo | Recall Movimento | **Recall Oggetti Fermi** |
|---|---:|---:|---:|---:|---:|---:|
| `little/video0` (**Single-Frame**, no moto) | **0,1%** | 0,4% | 4,7% | **94,8%** | **0,6%** | **0,0%** |
| `little/video0` (Whole Strict, 3-frame) | 22,6% | 16,8% | **54,1%** | 6,5% | 35,4% | **0,0%** |
| `little/video0` (Chunk 256, 3-frame) | 15,4% | 19,2% | 24,9% | **40,6%** | 45,8% | **0,0%** |
| `nexus/video5` (Strict v2, 3-frame) | 93,5% | 6,5% | 0,0% | 0,0% | **17,8%** | **0,0%** |
| `quad/video2` (Chunk 128, 3-frame) | 34,5% | 11,8% | 20,5% | **33,2%** | 20,5% | **0,0%** |
| `little/video0` (75% SDD 1-FPS M4) | 22,8% | 13,7% | **49,8%** | 13,7% | 26,8% | **0,0%** |

Tre diagnosi immediate:
1. **Senza movimento (`single_frame`), il 94,8% delle predizioni è puro sfondo** (alberi, tetti, ombre, marciapiedi).
2. **Cecità totale sugli oggetti fermi (`0,0%` ovunque):** su `quad/video2` c'erano `1.052` occorrenze di oggetti fermi e su `nexus/video5` `201`: **zero trovate**.
3. **Problema delle ombre (`50–54%` degli errori su `little/video0`):** un'ombra scura che si muove col pedone genera un forte segnale di movimento; senza una comprensione visiva del corpo umano, il box abbraccia persona + ombra, perdendo l'IoU (`0,20` medio nel ponte End-to-End!) e spostando il centroide di oltre `40 px`.

![Anatomia degli errori e cecità sugli oggetti fermi](../03_vision_limits_diagnostics/figures/fig05_error_anatomy_tide.png)

### 5.6 Causa 6 — Saturazione con 65× più dati e svantaggio rispetto a un modello lineare (Exp 6)

Due verifiche chiudono ogni dubbio su "pochi dati" o "costo computazionale":

1. **Perché 65× più dati (45 video, 286.141 campioni) peggiorano i video (`26,3% → 11,8%` F1):**  
   In uno spazio visivo dove le classi sono sovrapposte (Exp 4), aggiungere esempi provenienti da 45 campus diversi fa sì che la classe "Sfondo" (che è enormemente più varia di qualunque singolo oggetto: tetti, panchine, prati, strisce, alberi, ombre, auto parcheggiate) **riempia ogni regione dello spazio**. Risultato: qualsiasi oggetto su una scena nuova trova sempre un witness di sfondo abbastanza vicino da spegnere il rilevamento (`Recall` su `nexus/video5` precipita dal `16,6%` al `3,4%`).
2. **Confronto diretto (Frontiera di Pareto) con una banalissima formula lineare (zero reti neurali!):**  
   Sugli stessi identici ritagli reali SDD (4 scene train → 3 scene unseen), abbiamo confrontato Syn²Pre con una semplice regressione lineare regolarizzata (una sola moltiplicazione di matrice):

| Modello (tutti senza reti neurali) | Oggetto vs Sfondo (AUROC) | Accuratezza 6 Classi | Tempo per Ritaglio |
|---|---:|---:|---:|
| **Syn²Pre su Pixel Grezzi `16×16`** | 68,9% | **11,9%** | `5,578 ms` |
| **Syn²Pre su Filtri + Taglia Box** | 69,8% | **24,0%** | `5,454 ms` |
| **Modello Lineare su Pixel Grezzi `16×16`** | 67,9% | **34,9%** *(3× meglio!)* | **`0,002 ms`** *(~2.800× più veloce)* |
| **Modello Lineare su HOG + Taglia Box** | **81,0%** | **31,3%** | **`0,180 ms`** *(30× più veloce)* |
| **Modello Lineare sugli STESSI Filtri + Box** | **89,1%** *(+19,3 pts!)* | **41,3%** *(+17,3 pts!)* | **`0,0001 ms`** *(>10.000× più veloce)* |

Infine, il costo di Syn²Pre cresce linearmente con $W \cdot D$: con `10.000` witness su immagini appena `16×16`, valutare un singolo ritaglio richiede **`166 ms`** — ovvero **oltre 33 secondi per singolo frame** se si scansionano 200 chunk! Un modello discriminativo apprende iper-piani selettivi che ignorano le dimensioni irrilevanti; il confronto isotropo di Syn²Pre invece somma alla pari segnale utile e rumore di sfondo.

![Costo lineare, frontiera di Pareto e plateau su 75% SDD](../03_vision_limits_diagnostics/figures/fig06_scaling_and_pareto.png)

### 5.7 Causa 7 (e Parziale Via d'Uscita) — Cambiare Spazio: Fourier–Mellin 2D e Wavelet Scattering (Exp 7)

Un'ultima domanda creativa e profonda ci ha guidato a chiudere davvero il cerchio: **nel suono non si confronta mai la forma d'onda grezza istante per istante, ma la si trasforma nello spazio delle frequenze (Fourier / spettrogramma Mel), dove uno spostamento nel tempo non altera lo spettro. Se facciamo la stessa cosa per le immagini — senza reti neurali — Syn²Pre inizia a vedere?**

Abbiamo testato in `exp07_spectral_spaces.py` gli equivalenti 2D dell'analisi armonica (abbinati a `canonical_struct` e normalizzati sulla sfera unitaria così da rendere la distanza angolare immune al contrasto):
- **`Fourier–Mellin 2D`:** il modulo della Trasformata di Fourier 2D elimina per costruzione la posizione/traslazione; campionandolo su anelli radiali e armonici circolari si elimina anche la rotazione a 360°, preservando la geometria (tondo vs allungato/squadrato).
- **`Wavelet Scattering 2D` (Mallat, 2012) + Proiezione di Fisher (1936):** usa onde localizzate multi-scala (wavelet di Morlet) fino al 2° ordine (capaci di distinguere spigoli da curve morbide) e compatta lo spettro tramite algebra lineare classica nelle direzioni più pulite per Syn²Pre.

| Spazio di Rappresentazione (tutti dentro Syn²Pre!) | Media Tenuta 9 Perturbazioni (Exp 2) | SDD Unseen **SOLO Immagine** (AUROC) | SDD Unseen **SOLO Immagine** (6 Classi / Macro-F1) |
|---|---:|---:|---:|
| **Pixel Grezzi** (spazio originale) | 37,4% *(+6px: 21,7%)* | 68,9% | **11,9%** / 10,9% |
| **DCT-2D** (tipo JPEG) | 70,4% | 81,7% | 1,9% / 3,7% |
| **Momenti Ortogonali di Zernike** | 70,7% | 77,0% | 29,8% / 22,7% |
| **Fourier–Mellin 2D** *(100% non supervisionato)* | **92,8%** *(+6px: **100%**, Rot90: **100%**)* | 81,6% | **39,2%** / **30,3%** |
| **Wavelet Scattering 2D + Sfera** *(non sup.)* | 50,4% *(Rot90: **100%**)* | **86,2%** *(+17,3 pts!)* | 29,0% / 29,5% |
| **Wavelet Scattering 2D + Fisher + Sfera** | **90,7%** *(+6px: **100%**, Rot90: **100%**)* | 81,6% | **44,0%** / **35,4%** |
| *(Riferimento "occhi bendati": SOLO Taglia Box, ZERO pixel)* | — | *(73,1%)* | *(38,8% / 26,0%)* |

**Il grande insegnamento dell'Esperimento 7:**
1. **La teoria è confermata al 100%:** il problema non è "Syn²Pre non capisce nulla", ma lo **spazio in cui vivono i dati**. Portando i ritagli in `Fourier–Mellin 2D`, la tenuta alle perturbazioni balza dal **`37,4%` al `92,8%`** (`100%` esatto su +6/+8 px e rotazione 90°). Su SDD reale **senza alcun indizio di taglia del box**, l'accuratezza sulle 6 classi quasi **quadruplica** (`11,9% → 44,0%`) e l'AUROC sale a **`86,2%`**, battendo finalmente la scorciatoia "occhi bendati" (`38,8%`).
2. **Eppure emerge anche il limite definitivo di ogni trasformata fissa:** come abbiamo verificato riportando questi descrittori nel video reale completo (Fase 7 della Parte II), un'ombra proiettata sull'asfalto, un ramo che taglia a metà un pedone o uno sfondo eterogeneo mescolano le proprie frequenze con quelle dell'oggetto. **Separare semanticamente figura e sfondo (o corpo e ombra) non è una simmetria geometrica fissa** come una traslazione o una rotazione: richiede filtri gerarchici appresi sui dati (come in una backbone visiva moderna).

![Spazi spettrali e armonici 2D per Syn2Pre](../03_vision_limits_diagnostics/figures/fig07_spectral_harmonic_spaces.png)

---

## 6. Sintesi Finale: Dove Syn²Pre Eccelle, Dove Fallisce e Proposta Architetturale

Mettendo fianco a fianco i tre atti del progetto, il quadro complessivo è di rara chiarezza scientifica:

| Dimensione di Confronto | **Atto I: Spazio Cinematico (`01_trajectory_reasoning`)** | **Atto II & III: Spazio Visivo Grezzo (`02` + `03`)** |
|---|---|---|
| **Natura delle coordinate** | Compatte ($d_- = 116$), fisicamente allineate (posizioni ruotate, velocità, scala box) | Alta dimensione (fino a 12.288 pixel), non allineate, dominate da sfondo/luce/ombre |
| **Geometria nello spazio dei witness** | Classi e manovre ben strutturate; vicinanza euclidea = somiglianza fisica | Classi sovrapposte (`intra/inter = 0,995` su pixel, `0,911` su filtri) |
| **Invarianza** | Garantita dal frame di riferimento cinematico (centrato e ruotato zero-leakage) | Assente nativamente (`98% → 21,7%` con +6 px; `100% → 25%` cambio sfondo); solo parzialmente recuperabile con Fourier–Mellin / Scattering |
| **Risultato su dati reali SDD** | **Eccellente:** batte MLP/BiGRU su occlusioni OOD (+8,2 pp / −25,6% ADE), `minADE₂₀ = 9,50 px` (Ped), query inverse & contraddizioni esatte, correzione classe `44,6% → 83,7%` | **Debole:** `F1` reale `15–39%` (solo moto), `0,0%` su oggetti fermi, `94,8%` FP sfondo in `single_frame`, peggiora scalando al 75% SDD (`26,3% → 11,8%`) |
| **Velocità & Scaling** | **4,76 ms/query** ($N=16.019$, 210 q/s su CPU) | **1–12 s/frame** su chunk; `166 ms/crop` con 10k witness; `>10.000×` più lento di un modello lineare |

### La Proposta Architetturale ("Il Punto di Arrivo" da Discutere con il Docente)

I risultati convergono su una tesi ingegneristica e scientifica molto chiara: **non ha senso forzare Syn²Pre a fare il lavoro di una rete convoluzionale sui pixel grezzi, né ha senso rinunciare alle sue proprietà uniche nel ragionamento relazionale.**

La strada più promettente è un'**architettura ibrida neuro-relazionale a due stadi**:
1. **Stadio 1 — Front-end percettivo (pixel → stato strutturato):** un detector/tracker visivo leggero (o un estrattore di embedding invarianti pre-addestrato) risolve il problema della percezione locale — separazione figura/sfondo, invarianza a traslazione/ombra/scala, rilevamento degli oggetti fermi — producendo bounding box e tracce pulite.
2. **Stadio 2 — Back-end relazionale/cinematico su Syn²Pre (stato → ragionamento robusto):** sulle tracce estratte, una singola `Instruction` Syn²Pre porta esattamente i punti di forza che le reti discriminative pure faticano a garantire:
   - **invarianza *zero-shot* a occlusioni impreviste** (alberi, tetti, drop del tracker) senza ri-addestramento sulle maschere;
   - **correzione cinematica delle etichette visive rumorose** (già dimostrata dal salto **`44,6% → 83,7%`** nel nostro test End-to-End);
   - **forecasting multimodale interpretabile** basato su testimoni reali tracciabili;
   - **inferenza bidirezionale e rilevamento formale di contraddizioni** (`hard=True`).

### Spunti Chiave da Approfondire nel Colloquio con il Docente
1. **Validazione del confine di dominio di Syn²Pre:** il confronto tra spazio cinematico (`01`) e spazio visivo (`02`/`03`) mostra che la metrica euclidea isotropa di Syn²Pre richiede *feature già semanticamente e geometricamente allineate*.
2. **Integrazione ibrida (Backbone visivo / Embedding → Syn²Pre):** testare se sostituire i pixel grezzi con embedding compatti (o con un detector leggero a monte) permetta di ottenere sia alta qualità di detection su oggetti fermi/mobili sia tutti i vantaggi *zero-shot* di `01_trajectory_reasoning`.
3. **Estensione di Syn²Pre sul lato cinematico:** introdurre *boundary-anchored infilling* (per colmare il divario con le spline sui gap interni), calibrare le masse $m_i$ per migliorare la Macro-F1 sulle classi rare (`Bus`, `Cart`, `Skater`) e valutare contesti multi-agente/mappa.
4. **Ruolo delle trasformate armoniche (`Exp 7`):** `Fourier–Mellin 2D` e `Wavelet Scattering 2D` mostrano che una parte significativa del divario visivo è dovuta alle simmetrie di gruppo (traslazione/rotazione), ma il residuo è puramente semantico (figura vs sfondo/ombra).

---

## 7. Struttura del Progetto Unificato e Guida alla Riproduzione

I tre progetti originali (`esame_video_annotator`, `sdd_video_annotator` e `syn2pre_vision_limits`) sono ora consolidati in una singola directory modulare con percorsi interni già aggiornati e verificati:

```text
progetti/syn2pre_sdd_project/
├── README.md                              # Guida rapida e mappa dei comandi
├── docs/
│   ├── DOCUMENTAZIONE_COMPLETA.md         # Questo documento unificato completo
│   ├── PRESENTAZIONE_4_5_MIN.md           # Slide di presentazione (4-5 minuti) + note del relatore
│   ├── PRESENTAZIONE_4_5_MIN.html         # Presentazione HTML 16:9 pronta da aprire nel browser
│   └── build_presentation_html.py         # Script generatore della presentazione HTML
├── 01_trajectory_reasoning/               # Ex progetti/esame_video_annotator
│   ├── run_pipeline.py                    # Orchestratore end-to-end (EDA -> Test -> Stats -> Plots)
│   ├── syn2pre_video_gui.py               # GUI Web live: Auto (sdd_video_annotator) vs Oracolo GT
│   ├── Report_SDD_Syn2Pre.md              # Report esteso originale solo traiettorie
│   ├── Slides_SDD_Syn2Pre.{md,html}       # Slide dettagliate originali (20 min) solo traiettorie
│   ├── src/                               # 01_eda..08_plot, sdd_features.py, compare_gt_vs_annotator.py
│   ├── auto_annotations/                  # Output annotations.txt usati nel confronto End-to-End
│   ├── results/                           # Dataset .npz, JSON risultati, CSV tabelle, test statistici
│   └── figures/                           # fig0..fig7 + fig_gt_vs_annotator_comparison.png
├── 02_video_annotator/                    # Ex progetti/sdd_video_annotator
│   ├── educate.py / annotate_video.py / annotate_chunked.py / evaluate.py
│   ├── run_experiments.py / run_strict_ablation.py / validate_strict_v2.py
│   ├── run_followup_experiments.py / run_chunk_experiments.py
│   ├── run_color_invariance_experiments.py / run_data_scaling_1fps.py / run_spectral_experiments.py
│   ├── annotator_gui.py / web_gui.py / chunk_web_viewer.py / visualize_results.py
│   ├── src/                               # Bridge synpre, sharp_change, proposals, tracker, spectral, ecc.
│   ├── tests/                             # Suite unittest (formato SDD, chunk, colore, spettrale, zero NN)
│   ├── checkpoints/                       # Modelli educati (.json) compat, strict, LF3, spectral
│   └── results/                           # Tutti i benchmark video reali e sintetici + grafici
└── 03_vision_limits_diagnostics/          # Ex progetti/syn2pre_vision_limits
    ├── run_all_experiments.py             # Esegue in sequenza i 7 esperimenti diagnostici
    ├── RESOCONTO_LIMITI_SYN2PRE_IMMAGINI.md
    ├── diagnostics/                       # data_loader.py + exp01..exp07
    ├── results/                           # JSON risultati + cache crop SDD reali (64x64)
    └── figures/                           # fig01..fig07 ad alta risoluzione
```

### Comandi Rapidi di Verifica e Riproduzione (dalla root del workspace)

```powershell
# 1. Verificare integrità di tutti i 27 artefatti di 01_trajectory_reasoning
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\01_trajectory_reasoning\run_pipeline.py --verify-only

# 2. Avviare la GUI Web live End-to-End (Auto Annotator vs Oracolo GT)
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\01_trajectory_reasoning\syn2pre_video_gui.py --port 8765

# 3. Eseguire la suite di test di 02_video_annotator (verifica anche zero librerie neurali)
C:\Users\dciam\anaconda3\python.exe -m unittest discover -s progetti\syn2pre_sdd_project\02_video_annotator\tests -v

# 4. Avviare il visualizzatore Web interattivo di 02_video_annotator (chunk + spettrale)
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\02_video_annotator\chunk_web_viewer.py --port 8795

# 5. Rieseguire i 7 esperimenti diagnostici di 03_vision_limits_diagnostics
C:\Users\dciam\anaconda3\python.exe -u progetti\syn2pre_sdd_project\03_vision_limits_diagnostics\run_all_experiments.py
```
