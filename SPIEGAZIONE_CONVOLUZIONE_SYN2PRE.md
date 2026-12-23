# Come Funziona la Convoluzione Introdotta in `Syn²Pre` (Spiegazione Semplice e Dettagliata)

Questo documento spiega in modo **chiaro, concreto e senza dare nulla per scontato** come abbiamo portato l'idea di **convoluzione** dentro `Syn²Pre` (usando solo `BipolarOS` e `Instruction`, senza reti neurali) per migliorare la qualità delle bounding box e delle traiettorie sullo Stanford Drone Dataset (SDD).

---

## 1. Partiamo dall'intuizione: cos'è una convoluzione e perché serviva?

Immagina di dover riconoscere un pedone in una foto aerea. Se provi a confrontare **l'intera immagine così com'è** con altre foto memorizzate:
- basta che il pedone si sposti di **3 pixel a destra** e il confronto pixel-per-pixel crolla;
- se cambia il colore dell'asfalto o della maglietta, la memoria si confonde.

La **convoluzione** nasce per risolvere esattamente questo problema. L'idea è molto semplice:

> **Invece di guardare tutta la scena in un colpo solo, si costruisce una piccola "lente di ingrandimento" (un filtro) capace di riconoscere un dettaglio locale — per esempio un bordo verticale, una zona scura o la differenza tra oggetto e sfondo — e si fa scorrere esattamente quella stessa lente su tutta l'immagine.**

Questo meccanismo ha due proprietà potentissime:
1. **Condivisione dei pesi**: la regola è *una sola*, non serve impararne una diversa per ogni punto della foto.
2. **Equivarianza alla traslazione**: se il pedone si sposta di 3 pixel a destra, anche la risposta del filtro si sposta esattamente di 3 pixel a destra. Non sparisce e non cambia forma.

---

## 2. Come si costruisce una convoluzione dentro `Syn²Pre` (senza reti neurali)

Questa è la parte più ingegnosa. Una rete neurale classica calcola la convoluzione facendo somme pesate (`prodotto scalare`) in PyTorch/TensorFlow. Noi **non** vogliamo usare reti neurali né calcolare la convoluzione "a mano" fuori dal motore: vogliamo che il calcolo avvenga **davvero dentro `BipolarOS.execute`**.

### Il trucco della "bilancia a due piatti"
Per qualsiasi filtro (un piccolo blocco di numeri, ad esempio 3×3) e qualsiasi eventuale soglia (*bias* `b`), creiamo in `BipolarOS` **una sola `Instruction` con appena due testimoni opposti**:

- **Piatto positivo (`+f`)**: contiene `α · K` (il filtro moltiplicato per un numerino piccolo `α = 0.0001`).
- **Piatto negativo (`-f`)**: contiene `-α · K` (l'esatto opposto).
- Se c'è un bias `b`, aggiungiamo un piccolo costo fisso sul piatto giusto (`c+` oppure `c-`).

Quando `BipolarOS` riceve una piccola finestra `P` di pixel sulla frontiera sinistra (`minus`), confronta quanto `P` è distante dal piatto positivo (`E+`) e quanto è distante dal piatto negativo (`E-`). Grazie alla geometria del quadrato delle distanze, i termini che non ci interessano si cancellano da soli e resta esattamente:

$$E_- - E_+ = 4\alpha \cdot (\langle P, K \rangle + b)$$

In parole semplici: **la differenza di energia tra i due piatti è proporzionale al risultato esatto della convoluzione**.

Impostando la frontiera destra (`plus`) su `[+1/α, -1/α]` con temperatura `T = 1.0`, il motore `BipolarOS` restituisce direttamente la somma pesata della convoluzione lineare (`<P, K> + b`), con un errore numerico trascurabile (nell'ordine di `10⁻⁷`, come verificato anche in `progetti/cnn_syn2pre`).

### Un esempio concreto che puoi fare a mente
Prendi un filtro orizzontale semplicissimo per trovare un **gradino chiaro→scuro**: `K = [-1, +1]`.
- Se passi sopra una zona uniforme (es. asfalto `[100, 100]`): `(-1 × 100) + (+1 × 100) = 0`. Risposta **nulla** (nessun bordo!).
- Se passi sopra un bordo dove il pixel passa da `100` a `180`: `(-1 × 100) + (+1 × 180) = +80`. Risposta **forte e positiva**!
- Se passi sul lato opposto (`180` → `100`): `(-1 × 180) + (+1 × 100) = -80`. Risposta **forte e negativa**!

Noi non facciamo altro che installare quel filtro **una volta** in `BipolarOS`, e poi chiamare `os.execute(nome_filtro, minus=finestra)` facendolo scorrere su tutte le posizioni.

---

## 3. Le 3 convoluzioni che abbiamo introdotto per migliorare le bounding box

Un rettangolo grezzo intorno a un oggetto può avere due difetti: **essere spostato/scalato** oppure **essere allungato da una coda d'ombra**. Per capirlo bene, in [conv_bbox_refiner.py](file:///h:/MachineLearning/Syn2Pre_Core3_LF3/progetti/syn2pre_sdd_project/02_video_annotator/src/conv_bbox_refiner.py) non abbiamo messo una sola convoluzione, ma **tre convoluzioni diverse**, ognuna con un compito preciso.

*(A queste tre si affianca il descrittore classico `Cue24`, cioè i 24 numeri di luminosità/baricentro ereditati da Exp 05, che non è convoluzionale ma resta ottimo per misurare le ombre.)*

---

### Convoluzione 1 — `Conv-Sep` (2D → 1D separabile: "cerca dove inizia e dove finisce l'oggetto")

**Idea:** invece di guardare una patch 2D piena di colori che distraggono, trasformiamola prima in mappe di contorni e poi schiacciamola in due semplici grafici: uno da **sinistra a destra** e uno dall'**alto in basso**.

**Come funziona passo per passo:**
1. **Ritaglio con margine:** prendiamo una finestra attorno al box **larga il 55% in più** (`context_scale = 1.55`), così vediamo anche un po' di sfondo intorno all'oggetto. La ridimensioniamo a **`18×18` pixel** e la convertiamo in scala di grigi (luminanza).
2. **Tre convoluzioni 2D via `BipolarOS`:** facciamo scorrere sulla griglia `18×18` tre piccoli filtri `3×3`:
   - **`conv2d.sobel_x`** (`[[-1,0,1],[-2,0,2],[-1,0,1]] / 8`): si accende sui **bordi verticali** (fianco sinistro e destro dell'oggetto).
   - **`conv2d.sobel_y`** (`[[-1,-2,-1],[0,0,0],[1,2,1]] / 8`): si accende sui **bordi orizzontali** (bordo sopra e sotto).
   - **`conv2d.dog`** (`[[-1,-1,-1],[-1,8,-1],[-1,-1,-1]] / 8`): si accende sui **dettagli puntuali / contrasti locali** rispetto ai vicini.
   
   Da una griglia `18×18`, un filtro `3×3` senza bordi artificiali (*valid*) produce mappe pulite **`16×16`**. In parallelo calcoliamo anche quanto ogni pixel interno si discosta dal colore medio dello sfondo e quanto è più scuro dello sfondo (tipico delle ombre).
3. **Proiezione separabile 2D → 1D:** ignoriamo la cornice più esterna (2 pixel per lato, dove spesso c'è solo asfalto o rumore) e facciamo la media verticale (per ottenere un profilo **X** lungo 16 punti) e orizzontale (per ottenere un profilo **Y** lungo 16 punti).
4. **Due convoluzioni 1D via `BipolarOS` per trovare i bordi:** sul profilo `diff_bg` (quanto si stacca dallo sfondo) facciamo scorrere due filtri lunghi 4 punti:
   - **`conv1d.rise`** (`[-1, -1, +1, +1] / 4`): si accende forte dove si passa da *sfondo* a *oggetto* → indica la posizione probabile di **`x1` (bordo sinistro)** e **`y1` (bordo alto)**.
   - **`conv1d.fall`** (`[+1, +1, -1, -1] / 4`): si accende forte dove si torna da *oggetto* a *sfondo* → indica **`x2` (bordo destro)** e **`y2` (bordo basso)**.
5. **Riassunto finale:** calcoliamo baricentro e ampiezza di questi picchi (24 indicatori geometrici) più i profili riassunti in 8 blocchetti ciascuno.

**In parole povere:** `Conv-Sep` trasforma una foto confusa in una radiografia orizzontale e verticale che dice *«qui comincia l'oggetto, qui finisce, e qui c'è una parte scura sospetta»*.

---

### Convoluzione 2 — `Conv-Heatmap` (finestra scorrevole `7×7`: "ogni quadratino è oggetto, ombra o sfondo?")

**Idea:** una mappa dei contorni non sempre distingue il bordo di un'ombra dal bordo di una persona. Qui invece facciamo scorrere un **vero mini-classificatore `Syn²Pre`** su una griglia sopra il rettangolo.

**Come funziona passo per passo:**
1. **Ritaglio più ampio (`1.65×`):** prendiamo una finestra ancora più larga intorno al box e la portiamo a **`21×21` pixel**.
2. **Divisione in `7×7` celle:** dividiamo la finestra in **49 quadratini** da `3×3` pixel ciascuno.
3. **Descrittore locale (12 numeri) per ogni cella:** per ciascun quadratino misuriamo caratteristiche *indipendenti dal colore della scena*:
   - differenza media e massima rispetto allo sfondo locale;
   - gradiente medio e massimo (se dentro il quadratino c'è trama/bordo o è piatto);
   - luminosità relativa (media, minima, massima — **le ombre sono sempre più scure dello sfondo!**);
   - deviazione standard locale;
   - differenza **cromatica** (tinta) rispetto allo sfondo (**un'ombra scurisce lo sfondo ma non ne cambia il colore**, mentre una maglietta blu o una bici rossa sì!).
4. **Convoluzione semantica con `conv_obj_shadow`:** in fase di addestramento etichettiamo automaticamente ogni quadratino dei video di *train* guardando dove cade rispetto alla verità:
   - *dentro la GT* → **oggetto**;
   - *dentro la proposta ma fuori dalla GT* → **ombra / falso positivo**;
   - *fuori da entrambi* → **sfondo**.
   
   Installiamo in `BipolarOS` **una sola istruzione condivisa** (`conv_obj_shadow`, fino a 120 testimoni per ciascuna delle 3 classi) e la facciamo scorrere su tutte le **49 celle**. Otteniamo così una mappa `7×7` dove ogni quadratino ha 3 probabilità: `(p_sfondo, p_ombra, p_oggetto)`.
5. **Cosa ne ricaviamo:** da questa mappa calcoliamo il centro stimato dell'oggetto sottraendo l'ombra, la distanza tra centro dell'oggetto e centro dell'ombra, le asimmetrie destra-sinistra e alto-basso e le medie per riga/colonna.

**Una lezione importante:** provare a usare *direttamente* il rettangolo calcolato dalla mappa `7×7` (senza un regressore sopra) è andato male (**`0.4945` IoU**, peggio della proposta grezza!), perché `7×7` quadratini sono troppo grossi per fissare i bordi al pixel. Usare invece quella mappa come **descrizione compatta** per il regressore `BipolarOS` funziona molto bene.

*(Nella GUI online su `http://127.0.0.1:8805/` puoi vederla dal vivo cliccando su qualsiasi oggetto: verde = oggetto, viola = ombra!)*

---

### Convoluzione 3 — `Conv-Side` (4 lati con pesi condivisi: "un solo giudice per tutti e quattro i bordi")

**Idea:** è probabilmente la trovata più intelligente di tutto il lavoro. Chiediti: *che differenza fisica c'è tra il bordo sinistro di un pedone e il suo bordo in alto?* Quasi nessuna! In entrambi i casi, andando **da fuori verso dentro**, passi dallo sfondo al corpo dell'oggetto.

Se tratti i 4 lati come 4 problemi separati, devi impararli quattro volte con pochi esempi. Se invece li **raddrizzi tutti nello stesso verso**, puoi usare **una sola regola condivisa** e moltiplicare i dati per **4×**.

**Come funziona passo per passo:**
1. **Estrazione di 4 strisce perpendicolari ai bordi:** attorno al lato **Sinistro (`L`)**, **Destro (`R`)**, **Alto (`T`)** e **Basso (`B`)** campioniamo una striscia:
   - lungo la normale al bordo: da `-0.42` (fuori dal box) a `+0.42` (dentro il box), in **16 passi**;
   - lungo il bordo: **solo nel tratto centrale dal 15% all'85%** (`12` righe), evitando gli spigoli dove si mescolano due lati e il fondo!
2. **Allineamento canonico `esterno → interno`:** ruotiamo/ribalziamo ogni striscia così che **la metà sinistra sia sempre FUORI dal box e la metà destra sia sempre DENTRO**.
3. **Convoluzione 1D `conv1d.rise`:** su ogni striscia calcoliamo il profilo di distacco dallo sfondo, il gradiente e la luminosità relativa, e ci facciamo scorrere **`conv1d.rise`** (tramite `BipolarOS`) per localizzare esattamente il salto `esterno → interno`. Costruiamo così **34 numeri** per ciascun lato.
4. **Addestramento `4×` con un'unica istruzione:** installiamo in `BipolarOS` **una sola istruzione `reg_conv_side`** che impara: *"data questa striscia orientata esterno→interno, di quanto devo spostare questo bordo per metterlo esattamente sul contorno vero?"*
   - Sui `278` box di addestramento otteniamo subito **`4 × 278 = 1,112` testimoni**!
   - A inferenza la chiamiamo **4 volte** (una per lato) ottenendo 4 spostamenti indipendenti `(δL, δR, δT, δB)`.

**Perché è così efficace sui box puliti (`Shift + Scala`)?** Perché guarda ogni lato da vicino con regole locali e **non ha la paranoia di accorciare sempre il box** quando non vede un'ombra.

---

## 4. Come lavorano insieme dentro `shadow_gated` (lo schema completo)

Ora che conosci i 3 mattoni convoluzionali, ecco come la modalità **`shadow_gated`** li mette insieme in [conv_bbox_refiner.py](file:///h:/MachineLearning/Syn2Pre_Core3_LF3/progetti/syn2pre_sdd_project/02_video_annotator/src/conv_bbox_refiner.py#L670-L715):

```mermaid
flowchart TD
    B["Box candidato (x1, y1, x2, y2) + Frame RGB"] --> C1["Conv-Sep<br/>(filtri 2D Sobel/DoG + 1D rise/fall)"]
    B --> C2["Conv-Heatmap 7×7<br/>(conv_obj_shadow su 49 celle)"]
    B --> C0["Cue24<br/>(24 indizi bordo/ombra classici)"]
    B --> C3["Conv-Side<br/>(4 strisce ruotate + conv1d.rise)"]

    C0 --> S0["Sfera Cue24 (L2)"]
    C1 --> S1["Sfera Conv-Sep (L2)"]
    C2 --> S2["Sfera Conv-Heatmap (L2)"]
    S0 & S1 & S2 --> S3["Vettore 3-Sfere<br/>(stesso peso 1/√3 a ciascuno)"]

    S0 --> R_CUE["reg_cue → d_cue<br/>(forte sulle ombre)"]
    S3 --> R_3S["reg_3s → d_3s<br/>(forte su bordi + contesto)"]
    S3 --> GATE["clf_shadow_gate<br/>stima p_shadow ∈ [0, 1]"]
    C3 --> R_SIDE["reg_conv_side (chiamata 4×)<br/>→ d_side (non rovina box puliti)"]

    R_CUE & R_3S --> SH["Specialista ombra:<br/>0.55 · d_3s + 0.45 · d_cue"]
    SH & R_SIDE & GATE --> MIX["Miscela adattiva:<br/>p_shadow · (ombra) + (1 − p_shadow) · d_side"]
    MIX --> OUT["apply_box_delta(strength = 0.85)<br/>Box Finale Raffinato"]
```

In pratica succede qualcosa di molto intuitivo:
- Se **`p_shadow` è alto** (es. `0.85`, il box sembra avere una coda d'ombra), l'arbitro si fida all'85% dello **specialista ombra** (che combina `reg_3s` e `reg_cue`) e taglia la coda d'ombra.
- Se **`p_shadow` è basso** (es. `0.15`, il box sembra solo spostato o un po' largo senza ombra), l'arbitro si fida all'85% di **`Conv-Side`**, che riallinea con calma i 4 lati senza rovinare la scatola.

*(Nella variante **`shadow_gated_consensus`**, questo risultato viene semplicemente mediato al 50% con la media fissa `0.35·d_cue + 0.35·d_side + 0.30·d_3s`.)*

---

## 5. Confronto rapido: CNN classica vs Convoluzione `Syn²Pre`

| Concetto | Rete neurale CNN classica | La nostra convoluzione in `Syn²Pre` |
|---|---|---|
| **Cos'è un filtro?** | Matrice di pesi aggiornata via backpropagation | Piccola `Instruction` in `BipolarOS` (`+αK`, `-αK` oppure prototipi `bg/shadow/obj`) |
| **Come scorre sulla foto?** | Operatore `conv2d` in PyTorch / TensorFlow | Stessa `Instruction` chiamata via `BipolarOS.execute` su ogni finestra o lato |
| **Condivisione dei pesi** | Sì, stessi pesi su ogni pixel | **Sì**, stesso oggetto `Instruction` riusato ovunque |
| **Equivarianza alla traslazione** | Sì (e ai lati solo se fai data augmentation) | **Sì** su griglia 2D/1D **e sui 4 lati** grazie al frame canonico di `Conv-Side` |
| **Come impara?** | Discesa del gradiente su GPU | Memorizzazione bilanciata dei testimoni in `BipolarOS` + normalizzazione su sfera unitaria |
| **Librerie neurali usate** | PyTorch / TensorFlow | **Nessuna** (`verify_no_neural_libraries() == []`) |

---

## 6. Perché ne è valsa la pena (numeri verificati)

### A. Qualità delle bounding box (`TEST UNSEEN`, 179 box reali perturbati)
- **Proposta grezza:** `Mean IoU = 0.5740`, `IoU ≥ 0.50 = 77.6%`, errore centro `12.96 px`.
- **Vecchio metodo Exp 05 (solo `Cue24`):** `0.6321`, `82.7%`, `9.78 px` — *ma peggiorava i box senza ombra da `0.6086` a `0.5662`*.
- **`shadow_gated` (con tutte e 3 le convoluzioni):** **`0.6463` Mean IoU**, **`90.5%` `IoU ≥ 0.50`** (**`100%`, 85/85 sulle code d'ombra!**), `9.54 px`, e preserva i box senza ombra (`0.6024`).
- **`shadow_gated_consensus`:** **`0.6473` Mean IoU**, `89.9%` `IoU ≥ 0.50`, `9.49 px`.

### B. Effetto reale sul *Trajectory Reasoning* (`01_trajectory_reasoning`)
- **Test controllato (`n=92` finestre GT, stesse tracce):** `shadow_gated` porta **`Maneuver Acc`** da **`64.13%` a `70.65%`** (*pari all'oracolo Human GT!*), taglia **`ADE@1`** da **`107.32` a `97.44 px`** e **`FDE@1`** da **`186.79` a `166.94 px`**. Con occlusione 50%, la **`Class Acc`** sale da **`73.33%` a `78.67%`**.
- **Test end-to-end reale (`coupa/video0` + `nexus/video5`, `n=27` finestre, raffinamento *prima* di NMS e tracking):** **`ADE@1`** scende da **`81.03` a `62.66 px` (`−22.7%`)**, **`FDE@1`** da **`136.23` a `102.48 px` (`−24.8%`)**, **`Maneuver Acc`** sale da **`62.96%` a `66.67%`**, e su `coupa/video0` i veri positivi (`TP`) quasi raddoppiano (`601 → 1,167`).

---

## Dove leggere il codice reale
- Implementazione completa delle 3 convoluzioni e di `shadow_gated`: [conv_bbox_refiner.py](file:///h:/MachineLearning/Syn2Pre_Core3_LF3/progetti/syn2pre_sdd_project/02_video_annotator/src/conv_bbox_refiner.py)
- Checkpoint SDD già educato: [conv_bbox_refiner_sdd.json](file:///h:/MachineLearning/Syn2Pre_Core3_LF3/progetti/syn2pre_sdd_project/02_video_annotator/checkpoints/conv_bbox_refiner_sdd.json)
- Confronto rapido della pipeline intera: [PIPELINE_CONV_BBOX_RESOCONTO.md](file:///h:/MachineLearning/Syn2Pre_Core3_LF3/progetti/syn2pre_sdd_project/PIPELINE_CONV_BBOX_RESOCONTO.md)
- Esperimento originario di convoluzione CNN generica in `Syn²Pre`: [progetti/cnn_syn2pre/README.md](file:///h:/MachineLearning/Syn2Pre_Core3_LF3/progetti/cnn_syn2pre/README.md)
