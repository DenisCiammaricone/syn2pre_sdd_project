# Perché Syn²Pre Non Funziona Bene con le Immagini Naturali
### Indagine sperimentale sistematica sullo Stanford Drone Dataset (SDD)

> **Idea di fondo in una frase**  
> Syn²Pre ragiona confrontando un nuovo input con gli esempi che ha memorizzato (*witness*) misurando quanto "distano" coordinata per coordinata. Nelle immagini naturali, però, due fotografie dello **stesso identico oggetto** possono risultare lontanissime pixel per pixel (basta spostarlo di pochi millimetri, ruotarlo o cambiare la luce), mentre due cose **completamente diverse** (un pedone scuro e un'ombra sul marciapiede) possono risultare vicinissime. Nessun aumento di dati o di soglie riesce a superare questo limite strutturale.

---

## Indice
1. [Come "guarda" un'immagine Syn²Pre (e qual è il problema di base)](#1-come-guarda-unimmagine-syn2pre-e-qual-è-il-problema-di-base)
2. [Esperimento 1 — Più pixel non aiutano: tutto diventa ugualmente lontano](#2-esperimento-1--più-pixel-non-aiutano-tutto-diventa-ugualmente-lontano)
3. [Esperimento 2 — Fragilità a spostamenti minimi, rotazioni, sfondi e colori](#3-esperimento-2--fragilità-a-spostamenti-minimi-rotazioni-sfondi-e-colori)
4. [Esperimento 3 — Il "test degli occhi bendati": Syn²Pre usa scorciatoie invece di guardare i pixel](#4-esperimento-3--il-test-degli-occhi-bendati-syn2pre-usa-scorciatoie-invece-di-guardare-i-pixel)
5. [Esperimento 4 — Non è questione di soglia: le classi sono sovrapposte e la confidenza inganna](#5-esperimento-4--non-è-questione-di-soglia-le-classi-sono-sovrapposte-e-la-confidenza-inganna)
6. [Esperimento 5 — Dove sbaglia davvero nei video: sfondi scambiati per oggetti e cecità sul fermo](#6-esperimento-5--dove-sbaglia-davvero-nei-video-sfondi-scambiati-per-oggetti-e-cecità-sul-fermo)
7. [Esperimento 6 — Più dati non bastano (test sul 75% di SDD) e confronto con un modello elementare](#7-esperimento-6--più-dati-non-bastano-test-sul-75-di-sdd-e-confronto-con-un-modello-elementare)
8. [Sintesi finale: cosa abbiamo dimostrato e cosa significa](#8-sintesi-finale-cosa-abbiamo-dimostrato-e-cosa-significa)

---

## 1. Come "guarda" un'immagine Syn²Pre (e qual è il problema di base)

Per capire i risultati che seguono non servono formule complicate. Basta immaginare come funziona Syn²Pre quando gli si mostra un'immagine:

1. Durante l'educazione, Syn²Pre salva in memoria un album di **esempi di riferimento** (chiamati *witness*).
2. Quando arriva una nuova immagine, la confronta **punto per punto** con ogni esempio dell'album e decide in base a quelli che le assomigliano di più.

Questo approccio è molto elegante quando i numeri in ingresso hanno già un significato chiaro e stabile (per esempio: velocità, posizione, temperatura, regole logiche). Ma un'immagine naturale è fatta di migliaia di pixel il cui valore cambia drasticamente per motivi che **non cambiano ciò che stiamo guardando**:
- se un pedone fa un passo di 5 pixel, i pixel in cui si trovava prima ora mostrano l'asfalto;
- se passa da una zona al sole a una zona d'ombra, tutti i colori cambiano di colpo;
- se cambia il pavimento dietro di lui (da cemento grigio a prato verde), metà dei pixel del riquadro cambiano completamente.

A differenza della visione umana (o delle reti neurali convoluzionali), che prima riconoscono piccoli pezzi significativi (bordi → forme → ruote/teste → oggetto) **ovunque si trovino** nell'immagine, Syn²Pre confronta tutto in un solo colpo sullo stesso piano. Nei sei esperimenti qui sotto verifichiamo passo dopo passo cosa comporta questo meccanismo su immagini reali dello **Stanford Drone Dataset (SDD)**, addestrando sempre su 4 scene (`bookstore`, `coupa`, `deathCircle`, `gates`) e testando su **3 scene mai viste prima** (`little/video0`, `nexus/video5`, `quad/video2`).

---

## 2. Esperimento 1 — Più pixel non aiutano: tutto diventa ugualmente lontano

**Intuizione testata:** se diamo a Syn²Pre immagini con più dettaglio (da `4×4` fino a `64×64` pixel) oppure gli facciamo memorizzare più esempi di pixel grezzi, impara a riconoscere meglio gli oggetti?

**Cosa è successo:** no. Quando aumentano i pixel, le distanze tra un'immagine e tutti gli esempi in memoria tendono ad appiattirsi (un fenomeno noto in statistica come *concentrazione delle distanze*): in uno spazio con migliaia di pixel, quasi tutto sembra ugualmente "lontano" da tutto il resto.

![Concentrazione delle distanze e prestazioni su pixel grezzi](figures/fig01_curse_of_dimensionality.png)

| Risoluzione ritaglio | Numeri (pixel×3) | Escursione distanze `(p90-p10)/p50` | Oggetto vs Sfondo (AUROC) | Accuratezza 6 Classi |
|---|---:|---:|---:|---:|
| `4×4` | 48 | 1,127 | 70,9% | **9,0%** |
| `8×8` | 192 | 1,023 | 71,9% | **10,2%** |
| `16×16` | 768 | 0,966 | 72,0% | **9,4%** |
| `32×32` | 3.072 | 0,937 | 71,9% | **10,2%** |
| `64×64` | 12.288 | **0,920** *(più piatto)* | 71,8% | **9,4%** |

**Cosa impariamo:**
- Passare da una macchia `4×4` a un'immagine nitida `64×64` (**256 volte più dettagli**) non migliora minimamente la capacità di Syn²Pre di distinguere un pedone da un ciclista o da un'auto: l'accuratezza sulle 6 classi resta inchiodata attorno al **9–10%** (peggio che tirare un dado a 6 facce, che farebbe `16,7%`!).
- Anche aumentando gli esempi memorizzati sui pixel `16×16` da 55 a quasi 700 (pannello C), l'accuratezza non cresce in modo utile (`13,3%`). Il dettaglio visivo extra diventa **rumore** invece che informazione.

---

## 3. Esperimento 2 — Fragilità a spostamenti minimi, rotazioni, sfondi e colori

**Intuizione testata:** costruiamo un laboratorio pulito e controllato con 4 classi ben disegnate (Pedone, Ciclista, Carrello, Auto) su asfalto grigio, dove Syn²Pre raggiunge quasi il **100% di accuratezza** sulle immagini centrate. Poi applichiamo cambiamenti minimi che **per un occhio umano non cambiano nulla**: spostare l'oggetto di pochi pixel, ruotarlo, rimpicciolirlo leggermente, cambiare lo sfondo da asfalto a erba/ombra, o cambiare colore.

![Fragilità a traslazioni, rotazioni, sfondi e colori](figures/fig02_invariance_stress_test.png)

| Trasformazione applicata | Syn²Pre su Pixel Grezzi | Syn²Pre + Filtri Manuali | Aumento distanza "sorpresa" (Pixel) |
|---|---:|---:|---:|
| **Immagine originale (centrata)** | **98,3%** | **100,0%** | `1,0×` |
| Spostamento di soli **+4 pixel** | **53,3%** | 75,0% | `12,4×` |
| Spostamento di **+6 pixel** | **21,7%** *(sotto il caso!)* | 58,3% | `50,9×` |
| Spostamento di **+8 pixel** | 35,0% | **41,7%** | `62,6×` |
| Rotazione **90°** | **48,3%** | 91,7% | `100,0×` |
| Rimpicciolimento **0,75×** | **33,3%** | **48,3%** | `1,04×` |
| **Cambio sfondo → Erba verde** | **25,0%** *(caso puro)* | **38,3%** | **`2.289×`** |
| **Cambio sfondo → Ombra scura** | **16,7%** *(peggio del caso)* | **25,0%** *(caso puro)* | **`3.289×`** |
| **Tinta fredda (luce bluastra)** | **28,3%** | 83,3% | **`1.137×`** |

**Cosa impariamo:**
- **Basta spostare lo stesso oggetto di 6 pixel** (meno del 10% del riquadro) perché Syn²Pre sui pixel grezzi crolli dal **98,3% al 21,7%** (peggio che indovinare a caso tra 4 classi = `25%`).
- **Basta cambiare lo sfondo** dietro lo stesso identico oggetto (da asfalto grigio a prato o ombra) perché **crolli anche la versione con 33 filtri manuali** (`100% → 25%` in ombra!).
- Questo accade perché Syn²Pre non ha alcun meccanismo interno che separi "l'oggetto" da "dove si trova" o da "cosa c'è dietro di lui": ogni spostamento o cambio di sfondo trasforma lo stesso oggetto in un estraneo totale (la distanza energetica esplode di migliaia di volte).

---

## 4. Esperimento 3 — Il "test degli occhi bendati": Syn²Pre usa scorciatoie invece di guardare i pixel

Questo è probabilmente **l'esperimento più rivelatore dell'intera indagine**.  
Su ritagli reali delle 3 scene SDD mai viste (`863` ritagli di test), abbiamo confrontato cosa riesce a fare Syn²Pre quando gli mostriamo ingredienti diversi:
1. **Solo i pixel dell'immagine** (`16×16 RGB`);
2. **Solo l'aspetto visivo estratto con filtri manuali** (colori, contrasto, bordi), *senza* dirgli quanto è grande il rettangolo;
3. **SOLO 4 numeri della geometria del rettangolo** (larghezza, altezza, area, proporzioni) — **bendando completamente gli occhi a Syn²Pre (ZERO pixel dell'immagine!)**;
4. **Aspetto RGB + i 4 numeri della taglia**;
5. **Pre-elaborazione invariante ai colori (`canonical_struct`) + i 4 numeri della taglia**.

![Ablation e test delle scorciatoie](figures/fig03_ablation_and_shortcuts.png)

| Informazione fornita a Syn²Pre | Oggetto vs Sfondo (AUROC) | Accuratezza 6 Classi | Macro-F1 6 Classi |
|---|---:|---:|---:|
| 1. **Solo Pixel Grezzi** (`16×16 RGB`, 768 numeri) | 68,5% | **11,1%** | 10,2% |
| 2. **Solo Aspetto Visivo** (33 filtri, *senza* taglia box) | 72,6% | **19,2%** | 19,5% |
| 3. **SOLO Taglia del Rettangolo** *(4 numeri, **ZERO PIXEL!**)* | **72,8%** | **38,2%** | **26,2%** |
| 4. **Aspetto RGB + Taglia del Rettangolo** (37 numeri) | 69,8% | **24,0%** *(peggiora!)* | 22,9% |
| 5. **Canonical Struct + Taglia del Rettangolo** (37 numeri) | 84,8% | **39,9%** | 31,2% |

**Cosa impariamo (la "pistola fumante"):**
- Se **bendi gli occhi** a Syn²Pre e gli dici soltanto quanto è grande il rettangolo (`4` numeri, senza mostrargli nemmeno un pixel dell'immagine), indovina la classe nel **38,2%** dei casi (perché in una vista dall'alto un'auto tende a essere più grande di un pedone).
- Nel momento in cui **gli apri gli occhi** e aggiungi i 33 descrittori visivi RGB dell'immagine, la sua accuratezza **scende dal 38,2% al 24,0%**! I pixel RGB, invece di aiutarlo, **lo confondono**.
- Solo applicando una pre-elaborazione matematica ad hoc (`canonical_struct`) riusciamo a non peggiorare la scorciatoia geometrica (`39,9%` vs `38,2%` — appena +1,7 punti rispetto a non guardare affatto l'immagine!).
- In termini scientifici si parla di **apprendimento per scorciatoie** (*shortcut learning*): quel poco che il sistema riesce a classificare nei video reali dipende in gran parte dalle **dimensioni del rettangolo** e dal **rilevatore di movimento** a monte, non dalla comprensione visiva dell'immagine da parte di Syn²Pre.

---

## 5. Esperimento 4 — Non è questione di soglia: le classi sono sovrapposte e la confidenza inganna

**Intuizione testata:** qualcuno potrebbe obiettare: *"forse Syn²Pre funziona bene, bastava solo scegliere una soglia di confidenza più furba"*. Per rispondere in modo definitivo si guarda l'**intera curva Precision–Recall** su tutte le soglie possibili, la **calibrazione della confidenza** e la **geometria dello spazio degli esempi**.

![Curve Precision-Recall, calibrazione e sovrapposizione nello spazio dei witness](figures/fig04_pr_curves_and_geometry.png)

- **Distanze dentro la stessa classe vs tra classi diverse**:
  - Sui pixel grezzi, il rapporto tra distanza media dentro la stessa classe e distanza tra classi diverse è **`0,995`** (praticamente **`1,00`**!): due pedoni distano in media **`41,33`**, mentre un pedone e un'auto o lo sfondo distano **`41,54`**. Lo spazio dei pixel non separa le classi.
  - Anche con tutti i filtri manuali + geometria, il rapporto resta **`0,911`** — e guardando la proiezione 2D (pannello C) si vede a occhio nudo che **Sfondo (grigio)**, **Pedoni (verde)** e **Ciclisti (blu)** formano un'unica nuvola mescolata.
- **Confidenza mal calibrata (`ECE = 23,0%`)**: nel pannello B, quando Syn²Pre dichiara di essere sicuro al **75%** che un riquadro sia un oggetto reale, in realtà ha ragione solo nel **38%** dei casi! E la sua energia di "sorpresa" (`OOD Energy`) su scene nuove non riesce a distinguere veri oggetti da sfondi sconosciuti (`AUROC = 30,2%` su RGB statico e `~51%` su `sharp_diff`).

**Cosa impariamo:** nessuna soglia magica può separare in modo pulito due nuvole di punti che sono fisicamente sovrapposte nello spazio di confronto di Syn²Pre.

---

## 6. Esperimento 5 — Dove sbaglia davvero nei video: sfondi scambiati per oggetti e cecità sul fermo

**Intuizione testata:** guardando i file `annotations.txt` prodotti davvero sui video SDD mai visti, **che tipo di errori** commette Syn²Pre nella pratica?

![Anatomia degli errori e cecità sugli oggetti fermi](figures/fig05_error_anatomy_tide.png)

| Video e modalità | Corretto (Box+Classe) | Errore Classe | Errore Posiz./Ombra | Falso Positivo Sfondo | Oggetti in Movimento trovati | **Oggetti Fermi trovati** |
|---|---:|---:|---:|---:|---:|---:|
| `little/video0` (**Single-Frame**, no moto) | **0,1%** | 0,4% | 4,7% | **94,8%** | **0,6%** | **0,0%** |
| `little/video0` (Whole Strict, 3-frame moto) | 22,6% | 16,8% | **54,1%** | 6,5% | 35,4% | **0,0%** |
| `little/video0` (Chunk `256×256`, 3-frame moto) | 15,4% | 19,2% | 24,9% | **40,6%** | 45,8% | **0,0%** |
| `nexus/video5` (Strict v2, 3-frame moto) | 93,5% | 6,5% | 0,0% | 0,0% | **17,8%** | **0,0%** |
| `quad/video2` (Chunk `128×128`, 3-frame moto) | 34,5% | 11,8% | 20,5% | **33,2%** | 20,5% | **0,0%** |
| `little/video0` (**75% SDD 1-FPS M4**) | 22,8% | 13,7% | **49,8%** | 13,7% | 26,8% | **0,0%** |

**Cosa impariamo:**
1. **Senza l'aiuto del movimento (`Single-Frame`), il sistema naufraga**: il **94,8%** delle predizioni sono falsi positivi sullo sfondo (alberi, tetti, ombre, marciapiedi), e trova solo lo **0,6%** degli oggetti reali (`0,1%` esatti).
2. **Sugli oggetti fermi (`Stationary Recall`), è completamente cieco (`0,0%`)** in tutte le configurazioni pratiche sui video reali (su `quad/video2` c'erano `1.052` occorrenze di oggetti fermi e su `nexus/video5` `201`: **zero trovati**).
3. **Quando si stringono i filtri per eliminare i falsi positivi** (come su `nexus/video5`), le poche predizioni rimaste sono pulite (`93,5%` esatte), ma il sistema **perde l'82,2% degli oggetti in movimento** (Recall `17,8%`).
4. **Localizzazione e ombre**: sulle scene soleggiate (`little/video0`), circa metà delle predizioni (`50–54%`) sono sfalsate per colpa delle ombre proiettate a terra, perché Syn²Pre non ha un concetto visivo di "corpo umano" distinto dalla sua ombra.

---

## 7. Esperimento 6 — Più dati non bastano (test sul 75% di SDD) e confronto con un modello elementare

**Intuizione testata:** resta l'ultima domanda decisiva: *"E se il problema fosse solo che avevamo dato pochi esempi a Syn²Pre? E come si comporta rispetto a un modello matematico semplicissimo (nemmeno una rete neurale!)?"*

Abbiamo risposto con due prove dirette:

### A. Moltiplicare i dati di 65× (intero 75% di SDD = 45 video a 1 FPS = 286.141 campioni)
- Abbiamo estratto **286.141 campioni** da **13.726 frame** su 45 video e aumentato gli esempi memorizzati fino a **3.600 witness** (4,5× di più).
- **Risultato**: sui crop isolati l'AUROC sale appena da `65,6%` a **`73,8%`** (un guadagno modesto che **satura subito**), mentre nei **video reali completi la F1 media addirittura cala dal `26,3%` all'`11,8%`**!
- **Perché?** Perché con 45 scene diverse, gli esempi di "Sfondo" finiscono per riempire ogni angolo dello spazio di confronto: qualsiasi nuovo oggetto somiglia sempre un po' a qualche sfondo già visto, schiacciando la sensibilità (Recall crolla dal `16,6%` al `3,4%` su `nexus/video5`).

### B. Confronto diretto (Frontiera di Pareto) con una semplicissima formula lineare (zero reti neurali!)
Sugli **stessi identici ritagli reali SDD** (4 scene di training → 3 scene unseen), abbiamo confrontato Syn²Pre con il classificatore matematico più semplice possibile (una semplice regressione lineare con regolarizzazione — una singola moltiplicazione di matrice, zero layer nascosti, zero reti neurali):

![Costo lineare O(W·D), frontiera di Pareto e plateau su 75% SDD](figures/fig06_scaling_and_pareto.png)

| Modello (tutti senza reti neurali) | Oggetto vs Sfondo (AUROC) | Accuratezza 6 Classi | Tempo per ritaglio |
|---|---:|---:|---:|
| **Syn²Pre su Pixel Grezzi `16×16`** | 68,9% | **11,9%** | `5,578 ms` |
| **Syn²Pre su Filtri + Taglia Box** | 69,8% | **24,0%** | `5,454 ms` |
| **Modello Lineare su Pixel Grezzi `16×16`** | 67,9% | **34,9%** *(3× meglio!)* | **`0,002 ms`** *(~2.800× più veloce!)* |
| **Modello Lineare su HOG + Taglia Box** | **81,0%** | **31,3%** | **`0,180 ms`** *(30× più veloce!)* |
| **Modello Lineare sugli STESSI Filtri + Box di Syn²Pre** | **89,1%** *(+19,3 pts!)* | **41,3%** *(+17,3 pts!)* | **`0,0001 ms`** *(>10.000× più veloce!)* |

Inoltre, il pannello A mostra un limite di costo strutturale: poiché Syn²Pre deve confrontare ogni nuovo ritaglio con **tutti** gli esempi salvati in memoria, portare la memoria a `10.000` esempi su immagini appena `16×16` fa esplodere il tempo a **`166 millisecondi` per un singolo ritaglio** (scansionare un solo frame con 200 chunk richiederebbe **oltre 33 secondi a frame**!).

---

## 8. Sintesi finale: cosa abbiamo dimostrato e cosa significa

Messi insieme, i 6 esperimenti convergono su una conclusione netta e scientificamente solida: **Syn²Pre non è inadatto alle immagini per mancanza di dati, né per colpa di una soglia scelta male, ma per 4 ragioni strutturali legate al suo modo di funzionare**:

1. **Confronto piatto invece di visione a gerarchie**: confrontare direttamente vettori di pixel (o filtri fissi) fa sì che al crescere della risoluzione le distanze si appiattiscano e che le nuvole delle diverse classi restino mescolate (rapporto intra/inter = `0,995` sui pixel grezzi).
2. **Assenza di invarianza nativa**: non possedendo filtri condivisi nello spazio né astrazioni progressive, uno spostamento di 6 pixel o un cambio di sfondo (da asfalto a erba o ombra) distrugge il riconoscimento (`98,3% → 16,7–25%`).
3. **Dipendenza da scorciatoie e aiuti esterni**: sulle immagini reali senza movimento (`Single-Frame`) genera il `94,8%` di falsi positivi sullo sfondo; sui ritagli classificati, i soli 4 numeri della dimensione del rettangolo (senza guardare un solo pixel!) ottengono il `38,2%`, mentre aggiungere i pixel RGB fa scendere il risultato al `24,0%`.
4. **Saturazione con tanti dati e svantaggio di Pareto**: aumentare i dati di **65×** (intero 75% di SDD a 1 FPS = `286.141` campioni) produce solo un modesto plateau sui crop e peggiora i video completi; sugli stessi identici dati, un banalissimo modello lineare è sia **molto più accurato** (`+19,3` punti AUROC, `+17,3` punti sulle 6 classi) sia **migliaia di volte più veloce**.

### Quando ha invece senso usare Syn²Pre?
Questo risultato non significa che Syn²Pre sia "sbagliato" in assoluto — significa che **le immagini naturali ad alta variabilità nello spazio dei pixel sono il dominio sbagliato per un confronto diretto basato su witness euclidei**. Syn²Pre rimane invece naturale ed efficace quando i dati in ingresso vivono già in **spazi compatti, semanticamente allineati e a bassa dimensione** (es. traiettorie cinematiche già estratte, stato simbolico/tabellare, segnali con coordinate mancanti da marginalizzare, o decisioni regolative tramite `Core.choose`), oppure quando una trasformazione matematica adatta traduce prima i pixel in invarianti stabili — come verifichiamo nella sezione seguente.

---

## 9. Esperimento 7 — Cambiare Spazio come si fa col Suono (Fourier–Mellin 2D e Wavelet Scattering)

**Domanda naturale:** nel suono non confrontiamo mai l'onda grezza istante per istante, ma la portiamo nello **spazio delle frequenze** (Trasformata di Fourier / spettrogramma Mel / MFCC), dove spostare un suono nel tempo non cambia le sue frequenze. **Esiste un equivalente per portare le immagini in uno spazio "amico" di Syn²Pre, senza usare reti neurali?**

Sì! Abbiamo costruito e testato in `diagnostics/exp07_spectral_spaces.py` i tre grandi equivalenti matematici 2D dell'analisi armonica del suono (tutti abbinati alla nostra onda visiva invariante al colore `canonical_struct` e normalizzati sulla **sfera unitaria** $\|z\|_2 = 1$, così che la distanza di Syn²Pre diventi un confronto angolare immune ai cambi di contrasto):

1. **`DCT-2D` (tipo compressione JPEG)**: tiene solo le basse frequenze, ma **conserva la posizione spaziale** (quindi soffre ancora gli spostamenti).
2. **`Fourier–Mellin 2D` (Spettro di Fourier Radiale-Armonico)**: è il vero gemello 2D degli spettri audio. Prende l'ampiezza logaritmica di Fourier 2D (che **cancella la posizione/traslazione**!), divide le frequenze in anelli d'ottava (come le bande Mel) e misura gli armonici circolari lungo l'angolo (che **cancellano la rotazione a 360°** preservando però se la forma è tonda come un pedone o allungata/squadrata come un'auto!).
3. **`Wavelet Scattering 2D` (Trasformata di Stéphane Mallat, 2012) + Proiezione di Fisher**: invece di onde globali su tutto il riquadro, usa onde localizzate a più scale e orientamenti (wavelet di Morlet) e calcola anche il **2° ordine** ("lo spettro dell'inviluppo", capace di distinguere angoli retti da forme morbide). Con una proiezione algebrica classica di Fisher (1936, zero reti neurali) compatta poi lo spettro nelle 6 direzioni più pulite per Syn²Pre.

![Spazi spettrali e armonici 2D per Syn²Pre](figures/fig07_spectral_harmonic_spaces.png)

### Risultati: il salto di qualità per Syn²Pre
| Spazio in cui portiamo l'immagine (tutti dentro Syn²Pre!) | Media su 9 Perturbazioni (Trasl., Rot., Sfondo, Colore) | SDD Reale Unseen **SOLO Immagine** (AUROC Oggetto/Sfondo) | SDD Reale Unseen **SOLO Immagine** (6 Classi / Macro-F1) |
|---|---:|---:|---:|
| **Pixel Grezzi** (spazio originale) | 37,4% *(+6px: 21,7%)* | 68,9% | **11,9%** / 10,9% |
| **DCT-2D (tipo JPEG)** | 70,4% | 81,7% | 1,9% / 3,7% |
| **Momenti Ortogonali di Zernike** | 70,7% | 77,0% | 29,8% / 22,7% |
| **Fourier–Mellin 2D** *(100% non supervisionato)* | **92,8%** *(+6px: **100%**, Rot90: **100%**)* | 81,6% | **39,2%** / **30,3%** |
| **Wavelet Scattering 2D + Sfera** *(non supervisionato)* | 50,4% *(Rot90: **100%**)* | **86,2%** *(+17,3 pts!)* | 29,0% / 29,5% |
| **Wavelet Scattering 2D + Fisher + Sfera** | **90,7%** *(+6px: **100%**, Rot90: **100%**)* | 81,6% | **44,0%** / **35,4%** |
| *(Riferimento "occhi bendati": SOLO Taglia Box, ZERO pixel)* | — | *(73,1%)* | *(38,8% / 26,0%)* |

**Cosa ci insegna questo risultato:**
1. **L'intuizione "tipo Fourier per il suono" funziona eccome**: portando l'immagine in **`Fourier–Mellin 2D`**, la tenuta media di Syn²Pre sotto traslazioni, rotazioni, sfondi ed illuminazione balza dal **`37,4%` al `92,8%`** (`100%` esatto anche spostando l'oggetto di 6–8 pixel o ruotandolo di 90°!).
2. **Syn²Pre inizia finalmente a "vedere" davvero la forma senza barare**: su scene reali SDD mai viste, **guardando SOLO l'immagine (senza conoscere la dimensione del box!)**, l'accuratezza sulle 6 classi quasi **quadruplica** (dall'`11,9%` dei pixel grezzi al **`39,2%`** con `Fourier–Mellin 2D` puro e al **`44,0%`** con `Wavelet Scattering + Fisher`), mentre il rilevamento Oggetto-vs-Sfondo sale dal `68,9%` all'**`86,2%` AUROC** — **battendo finalmente la scorciatoia "occhi bendati" della taglia del box (`38,8%`)**!
3. **Cosa resta comunque oltre la portata di qualsiasi trasformata matematica fissa**: anche nel miglior spazio armonico (`44,0%` sulle 6 classi aeree a bassa risoluzione), quando un'ombra netta sull'asfalto, un ramo d'albero o un'occlusione parziale entrano nel riquadro, le loro frequenze si mescolano a quelle dell'oggetto. Separare *semanticamente* un pedone dalla propria ombra o da uno sfondo complesso non è una semplice simmetria geometrica (come traslazione o rotazione), ed è lì che le gerarchie apprese delle reti visive moderne mantengono un vantaggio strutturale.

