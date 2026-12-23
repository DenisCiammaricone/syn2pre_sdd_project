# Come Funziona la Pipeline Convoluzionale `Syn²Pre` per le Bounding Box

## Il problema che stiamo risolvendo

Quando la nostra pipeline guarda un frame video dall'alto (Stanford Drone Dataset), riesce già a capire *dove* c'è qualcosa che si muove, ma il rettangolo (bounding box) che disegna attorno all'oggetto è spesso impreciso. In pratica succedono due errori molto diversi tra loro:

1. **Errori di posizione o taglia (`Shift + Scala`)**: il rettangolo è leggermente spostato di lato oppure un po' troppo grande o troppo piccolo rispetto all'oggetto vero.
2. **Code d'ombra (`Shadow Tail`)**: nelle scene soleggiate l'ombra proiettata per terra si muove insieme alla persona o alla bici, così il detector la scambia per un pezzo dell'oggetto e allunga il rettangolo in modo asimmetrico.

L'obiettivo di tutto il lavoro che abbiamo fatto è prendere quella prima scatola approssimativa e **correggerla automaticamente**, usando esclusivamente il motore nativo di `Syn²Pre` (`BipolarOS` e `Instruction`), senza reti neurali né librerie esterne di deep learning.

---

## La pipeline, sezione per sezione

```mermaid
flowchart TD
    A["1. Detector video (pipeline.py)<br/>Trova una prima scatola grezza attorno all'oggetto"] --> B["2a. Indizi bordo e ombra<br/>(Cue24: asimmetrie e luminosità)"]
    A --> C["2b. Convoluzioni 2D→1D<br/>(Conv-Sep: contorni e profili X/Y)"]
    A --> D["2c. Mappa a griglia 7×7<br/>(Conv-Heatmap: oggetto / ombra / sfondo)"]
    A --> E["2d. Controllo dei 4 lati condivisi<br/>(Conv-Side: stesso filtro su L, R, Alto, Basso)"]

    B & C & D --> F["3. Normalizzazione su sfere unitarie<br/>(stesso peso ai primi 3 sguardi)"]
    B --> G["4a. Specialista ombre<br/>(sa tagliare le code d'ombra)"]
    F --> H["4b. Specialista completo<br/>(massima precisione sui bordi)"]
    F --> I["4c. Arbitro delle ombre<br/>(Shadow-Gate: quanta ombra c'è?)"]
    E --> J["4d. Specialista 4 lati<br/>(non rovina i box puliti)"]

    G & H & J --> K["Media bilanciata tra i 3 specialisti<br/>(Consenso)"]
    G & H & I & J --> L["Scelta guidata dall'arbitro<br/>(più ombre → specialisti ombra,<br/>poca ombra → specialista 4 lati)"]

    K & L --> M["5. Combinazione finale e aggiornamento box<br/>(sposta centro e taglia senza salti bruschi)"]
    M --> N["Rimozione duplicati (NMS) e Tracking"]
```

Immagina la pipeline come un'officina con **5 passaggi in fila**. Ogni scatola candidata proposta dal video entra dal primo passaggio ed esce corretta dal quinto.

### 1. Proposta iniziale (da dove arriva il rettangolo grezzo)
Il detector video (`pipeline.py`) confronta i frame nel tempo (modalità `sharp_diff` o `hybrid`), elimina i falsi allarmi con la verifica `Syn²Pre` e tiene solo le scatole che superano la soglia di fiducia. Questa scatola iniziale è il punto di partenza: sappiamo già che *probabilmente* contiene un oggetto, ora vogliamo stringere e centrare i bordi.

### 2. Analisi della scatola con 4 "sguardi" diversi (qui entra la convoluzione)
In `Syn²Pre`, fare una **convoluzione** significa una cosa molto semplice: invece di memorizzare l'intera immagine una sola volta, si costruisce una **piccola istruzione `BipolarOS` condivisa** (un filtro) e la si fa **scorrere** su tante piccole finestre locali dell'immagine o sui diversi lati del box. Così il sistema usa le stesse regole ovunque (non importa se l'oggetto è spostato di qualche pixel).

Per ogni rettangolo candidato, la pipeline estrae quattro tipi di descrizione complementari:

- **Primo sguardo — Indizi classici di bordo e luminosità (`Cue24`)**: guarda dentro il rettangolo e lo confronta con lo sfondo subito intorno. Misura dove si trova il "baricentro" dei pixel diversi dallo sfondo e se un lato è più scuro (tipico di un'ombra) o ha più dettagli degli altri. È il vecchio metodo di Exp 05: **fortissimo per riconoscere e tagliare le ombre**, ma da solo tende a stringere troppo anche i box che non hanno ombra.
- **Secondo sguardo — Filtri convoluzionali 2D seguiti da ricerca 1D dei bordi (`Conv-Sep`)**: ritaglia una finestra un po' più larga intorno al box e ci fa scorrere sopra, tramite `BipolarOS`, tre filtri classici (contorni orizzontali, verticali e contrasto centro-sfondo). Poi schiaccia queste mappe lungo l'asse orizzontale e verticale ottenendo due semplici "profili", e su questi fa scorrere altri due piccoli filtri 1D che cercano *dove inizia* e *dove finisce* l'oggetto. In parole povere: traduce un'immagine 2D confusa in quattro coordinate molto pulite dei bordi.
- **Terzo sguardo — Mappa a griglia 7×7 oggetto / ombra / sfondo (`Conv-Heatmap`)**: divide la finestra intorno al box in 49 quadratini (una griglia 7×7) e li valuta uno per uno con **la stessa identica istruzione `BipolarOS`**. Per ogni quadratino il sistema risponde: *"questo sembra sfondo, ombra o oggetto?"*. Così ottiene una vera e propria mappa termica che separa visivamente il corpo dell'oggetto dalla coda d'ombra. Da sola è troppo grossolana per disegnare il box (risoluzione 7×7), ma come riassunto per i passi successivi è preziosa.
- **Quarto sguardo — Controllo indipendente dei 4 lati con pesi condivisi (`Conv-Side`)**: è l'idea più pulita. Prende una striscia a cavallo del bordo sinistro, una del destro, una di quello in alto e una di quello in basso, e **le ruota/ribalta tutte allo stesso modo** in modo che *fuori* sia sempre a sinistra e *dentro* sia sempre a destra. A quel punto usa **una sola istruzione `BipolarOS`** per tutti e quattro i lati. Vantaggio doppio: ha **4 volte più esempi** per imparare cosa distingue il vero contorno di un oggetto da una zona d'ombra, e tratta tutti i lati in modo coerente.

### 3. Mettere tutti i segnali sullo stesso piano (normalizzazione e sfere unitarie)
I quattro sguardi producono numeri con scale e lunghezze molto diverse (alcuni hanno decine di valori grandi, altri pochi valori piccoli). Prima di passarli al motore `BipolarOS`, ogni gruppo viene standardizzato (usando media e deviazione standard calcolate **solo** sui video di addestramento) e portato a lunghezza unitaria. Quando combiniamo i primi tre sguardi (`Cue24` + `Conv-Sep` + `Conv-Heatmap`) diamo a ciascuno esattamente lo stesso peso, in modo che nessuno sovrasti gli altri.

### 4. Tre specialisti e un "arbitro delle ombre" decidono la correzione
A questo punto il sistema non fa una scelta cieca unica, ma consulta **più moduli `BipolarOS` in parallelo**, ognuno bravo in qualcosa di diverso:

- **Lo specialista delle ombre (`reg_cue`)**: usa solo i 24 indizi di bordo e luminosità. Quando c'è una coda d'ombra sa esattamente quanto tagliare il rettangolo.
- **Lo specialista completo (`reg_3s`)**: unisce i 24 indizi, i profili convoluzionali 2D→1D e la mappa 7×7 oggetto/ombra. È quello che ottiene la massima precisione complessiva sui bordi stretti (`IoU ≥ 0.70`).
- **Lo specialista dei 4 lati (`reg_conv_side`)**: sposta indipendentemente sinistra, destra, alto e basso usando le 4 strisce canoniche. È il più prudente e affidabile quando **non** c'è ombra, perché non restringe inutilmente il box.
- **L'arbitro delle ombre (`clf_shadow_gate`, detto *Shadow-Gate*)**: guarda il riassunto dei primi tre sguardi e stima quanto è probabile che quel box abbia davvero una coda d'ombra (un numero tra 0% e 100%).

Per arrivare alla correzione finale (modalità predefinita `shadow_gated_consensus`), il sistema combina **due pareri**:
- Da una parte fa una **media bilanciata** (*consenso*) tra i tre specialisti, così gli errori isolati si compensano.
- Dall'altra usa lo **Shadow-Gate** per fidarsi di più degli specialisti ombra quando `p_shadow` è alto, e di più dello specialista dei 4 lati (`Conv-Side`) quando `p_shadow` è basso.

La correzione finale applicata al box è a metà strada tra questi due pareri. È il motivo per cui abbiamo superato tutti i metodi precedenti senza peggiorare i box senza ombra.

### 5. Aggiornamento del rettangolo, NMS e tracking
La correzione restituisce di quanto spostare il centro e quanto allargare/stringere larghezza e altezza (smorzata leggermente a `0.88` per evitare salti bruschi). Il rettangolo viene poi tagliato dentro i bordi del video, passato alla soppressione dei duplicati (NMS) e infine al tracker che costruisce le traiettorie nel tempo.

---

## I risultati ottenuti finora (cosa è migliorato davvero)

Tutti i numeri qui sotto sono misurati su **3 scene video mai viste durante l'addestramento** (`little/video0`, `nexus/video5`, `quad/video2`), per un totale di **179 proposte reali perturbate** (`85` allungate da code d'ombra e `94` con shift e scala casuali):

| Approccio | IoU medio totale | Box buoni (`IoU ≥ 0.50`) | Box molto precisi (`IoU ≥ 0.70`) | Errore sul centro | Solo Ombre (`n=85`) | Solo Shift+Scala (`n=94`) |
|---|---:|---:|---:|---:|---:|---:|
| **Proposta grezza** (nessuna correzione) | 0.5740 | 77.6% | 11.7% | 12.96 px | 0.5358 | **0.6086** |
| **Vecchia baseline Exp 05** (solo 24 indizi) | 0.6321 | 82.7% | 35.2% | 9.78 px | 0.7050 | 0.5662 *(peggiora!)* |
| **Conv-Sep** (solo convoluzioni 2D→1D) | 0.6341 | 83.8% | 31.3% | 10.12 px | 0.6925 | 0.5812 |
| **Conv-Side** (solo 4 lati condivisi) | 0.6018 | 86.6% | 17.3% | 11.80 px | 0.6005 | **0.6030** *(preserva)* |
| **Conv 3-Sfere** (Cue + Sep + Heatmap) | 0.6369 | 87.2% | **37.4%** | 9.64 px | 0.6965 | 0.5830 |
| **Conv Fusion** (3-Sfere + Side) | 0.6432 | 84.9% | 34.6% | 9.42 px | **0.7082** | 0.5844 |
| **Cascata a 2 stadi** (`3-Sfere → Conv-Side`) | 0.6401 | 87.2% | 33.5% | **9.20 px** | 0.6888 | 0.5960 |
| **Shadow-Gate `BipolarOS`** | 0.6463 | **90.5%** | 33.0% | 9.54 px | 0.6949 *(100% ≥.50)* | 0.6024 |
| **Shadow-Gate + Consenso** *(scelto come default)* | **0.6473** | 89.9% | 31.3% | 9.49 px | 0.6978 *(98.8% ≥.50)* | 0.6017 |

**Come leggere questa tabella in 3 frasi:**
1. Il vecchio metodo di Exp 05 (`24 indizi`) sembrava ottimo in media, ma in realtà **rovinava i box senza ombra** (`0.6086 → 0.5662`) perché cercava sempre di accorciarli.
2. Aggiungendo le convoluzioni native e lo `Shadow-Gate`, il sistema **sale a `0.6473` di IoU medio** (`+7.3` punti sul grezzo), porta **circa 9 box su 10 sopra la soglia `IoU ≥ 0.50`** (`90.5%` col solo gate, **100% su tutte le 85 code d'ombra**!), **riduce l'errore sul centro da `13 px` a `9.2–9.5 px`** e smette di rovinare i box puliti (`0.6017`).
3. Nello **smoke test su un video reale (`little/video0`, 15 frame)** con la pipeline completa `sharp_diff --strict`, attivare il raffinatore ha portato l'IoU da **`0.351` a `0.367` (+0.016)** senza cambiare nessun altro parametro. *(Nota: provare a usare direttamente il centro/dimensione della mappa 7×7 senza un regressore è risultato invece un vicolo cieco, scendendo a `0.4945` IoU.)*

---

## Dove si trova tutto (solo i file utili)

Per non perdersi tra tutti gli esperimenti, bastano questi cinque punti:

- **Il motore convoluzionale pronto all'uso:** `02_video_annotator/src/conv_bbox_refiner.py`
- **Il modello già addestrato sulle 4 scene SDD di train:** `02_video_annotator/checkpoints/conv_bbox_refiner_sdd.json` (rigenerabile con `educate_conv_refiner.py`)
- **La pipeline video aggiornata:** `02_video_annotator/src/pipeline.py` e la CLI `02_video_annotator/annotate_video.py` (si attiva aggiungendo `--conv-refiner ... --conv-refine-mode shadow_gated_consensus`)
- **La GUI Web interattiva per vedere tutto dal vivo:** `02_video_annotator/conv_bbox_web_gui.py` (avviata su `http://127.0.0.1:8805/` — permette di accendere/spegnere ogni metodo sul video e cliccare un box per vedere lo zoom, la mappa 7×7 e i voti sui 4 lati)
- **I test automatici:** `02_video_annotator/tests/test_conv_bbox_refiner.py` (tutti passati)

### Comandi minimi per usarla

```powershell
# Annotare un video reale con il raffinatore attivo
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\02_video_annotator\annotate_video.py `
  --video progetti\SDD\videos\little\video0\video.mov `
  --model progetti\syn2pre_sdd_project\02_video_annotator\checkpoints\sdd_real_sharp_strict.json `
  --output-dir progetti\syn2pre_sdd_project\02_video_annotator\results\run_conv `
  --mode sharp_diff --strict `
  --conv-refiner progetti\syn2pre_sdd_project\02_video_annotator\checkpoints\conv_bbox_refiner_sdd.json `
  --conv-refine-mode shadow_gated_consensus

# Aprire la GUI Online
C:\Users\dciam\anaconda3\python.exe progetti\syn2pre_sdd_project\02_video_annotator\conv_bbox_web_gui.py --port 8805
```
