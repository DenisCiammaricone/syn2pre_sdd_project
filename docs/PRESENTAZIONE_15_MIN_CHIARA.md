---
marp: true
theme: default
paginate: true
header: "Syn²Pre sullo Stanford Drone Dataset — Presentazione Chiara e Dettagliata (15 minuti)"
footer: "Progetto Unificato syn2pre_sdd_project | Presentazione 15 min (senza sigle)"
---

<!--
Guida ai tempi (totale ~15 minuti e 30 secondi, 17 slide):
- Slide 1:  0:35  Titolo, domanda centrale e struttura in tre atti
- Slide 2:  0:55  Come funziona Syn²Pre in parole semplici (esempi, distanza, valori mancanti, inversione)
- Slide 3:  0:55  Quale porzione dello Stanford Drone Dataset abbiamo usato e i tre compiti distinti
- Slide 4:  1:00  Atto I — Che cos'è il modulo cinematico, cosa sono i 2,5 campioni al secondo e le 116 variabili
- Slide 5:  0:55  Atto I — Scelte validate prima del test finale (rotazione, temperatura adattiva, memoria)
- Slide 6:  1:00  Atto I — Risultati su occlusioni mai viste, previsioni multiple e richieste inverse
- Slide 7:  1:00  Il ponte tra i due moduli: cosa succede togliendo le annotazioni umane di riferimento
- Slide 8:  0:55  Atto II — Annotatore video senza reti neurali (modalità movimento, singolo fotogramma, mista)
- Slide 9:  0:55  Atto II — Verifica sul video sintetico e muro incontrato sui video reali mai visti
- Slide 10: 0:55  Atto II — Tutti i tentativi fatti: tagli d'ombra, modalità adattiva, blocchi paralleli e 45 video
- Slide 11: 0:50  L'intuizione visiva: pedone nero su bianco contro pedone bianco su nero
- Slide 12: 1:00  Atto III — Diagnosi (1/2): più pixel non aiutano, micro-spostamenti e "test degli occhi bendati"
- Slide 13: 1:00  Atto III — Diagnosi (2/2): nuvole sovrapposte, errori reali e confronto con un modello lineare
- Slide 14: 0:55  Come funzionano gli spazi alternativi: Fourier–Mellin, onde localizzate, sfera e Fisher
- Slide 15: 0:55  Risultati dell'Esperimento 7 (solo ritagli) e limite residuo nei video interi
- Slide 16: 0:40  Sintesi finale: spazio del movimento contro spazio dei pixel grezzi
- Slide 17: 0:40  Proposta finale (architettura mista a due stadi)
-->

# Syn²Pre sullo Stanford Drone Dataset
## Dove Funziona Benissimo, Dove Fatica e Perché

**Un percorso sperimentale completo in tre atti per capire i confini reali di Syn²Pre**

- **Atto primo — Ragionamento sulle traiettorie:** partiamo da percorsi già tracciati e gestiamo occlusioni, previsioni e richieste inverse.
- **Atto secondo — Annotazione automatica dei video grezzi:** proviamo a fare tutto da zero, senza reti neurali, partendo dai filmati originali.
- **Atto terzo — Indagine controllata sui limiti visivi:** sette esperimenti mirati per spiegare *perché* i pixel grezzi mettono in difficoltà il confronto diretto.
- **Punto di arrivo:** proposta di una **soluzione mista a due stadi** (uno stadio percettivo leggero trova i riquadri, poi Syn²Pre ragiona sul movimento).

<!--
[0:35] Buongiorno Professore. In questa presentazione di circa quindici minuti chiudo il cerchio del lavoro fatto con Syn²Pre sullo Stanford Drone Dataset. Ho evitato sigle e gergo compatto così che ogni passaggio sia immediatamente leggibile. Il percorso è diviso in tre atti: prima mostro dove il modello brilla, poi cosa è successo quando abbiamo tolto le annotazioni umane per partire dai video grezzi, infine i sette esperimenti controllati che spiegano la causa geometrica del limite sui pixel naturali e la proposta finale.
-->

---

## 1. Come Funziona Syn²Pre in Parole Semplici

Non servono formule complesse per capire tutti i risultati che seguiranno. Bastano **cinque meccanismi intuitivi**:

1. **Memoria di esempi completi (*testimoni*):** invece di addestrare milioni di pesi per ore, Syn²Pre salva in una tabella esempi reali già osservati. Ogni riga collega due metà: *ciò che osserviamo* (per esempio la traiettoria o l'aspetto del ritaglio) e *ciò che vogliamo sapere* (classe dell'oggetto e manovra).
2. **Confronto diretto coordinata per coordinata:** quando arriva un caso nuovo, il motore calcola quanto dista da ogni esempio memorizzato sommando gli scarti al quadrato su ogni singola coordinata. Gli esempi più vicini pesano di più; quelli lontani quasi nulla.
3. **Gestione nativa dei dati mancanti:** se una persona scompare dietro un albero o vogliamo prevedere il futuro, le coordinate mancanti vengono semplicemente lasciate vuote e **ignorate nel calcolo della distanza**. Non bisogna inventare valori fittizi e non serve addestrare il sistema sulle diverse forme di buco.
4. **Temperatura di confronto:** un unico numero decide se ascoltare solo i pochissimi esempi vicinissimi oppure fare una media più larga. Quando mancano molte coordinate, la scaliamo in proporzione a ciò che è rimasto osservabile (*temperatura adattiva*).
5. **Interrogazione nei due sensi e contraddizioni:** possiamo dare il movimento e chiedere classe e futuro, oppure dare un vincolo esatto (per esempio *"mostrami un autobus che fa inversione a U"*) e lasciare che il motore verifichi se esistono esempi compatibili. Se non ne esistono, dichiara apertamente una **contraddizione**.

<!--
[0:55] Ecco tutto ciò che serve sapere sul funzionamento interno del motore. Questa architettura basata su esempi è elegantissima per un motivo preciso: gestisce qualsiasi dato mancante in modo naturale, senza addestramento sulle maschere, e lavora nei due sensi rilevando le contraddizioni. Allo stesso tempo, proprio il fatto di confrontare coordinata per coordinata spiega perché andrà benissimo su grandezze fisiche allineate e faticerà molto sulle fotografie naturali.
-->

---

## 2. Quali Dati Abbiamo Usato e Quali Tre Compiti Distinti

Per evitare qualsiasi equivoco, teniamo sempre separati i **tre compiti diversi** e le **porzioni esatte dello Stanford Drone Dataset** (che contiene **60 video** aerei distribuiti su **8 scene universitarie**, per oltre **10 milioni e mezzo** di righe annotate a mano):

| Modulo del progetto | Qual è esattamente il compito? | Porzione dei 60 video usata (mai mescolando addestramento e prova) |
|---|---|---|
| **Modulo 1 — Ragionamento sulle traiettorie** | Dati i punti di percorso già noti, riconoscere classe e manovra, prevedere il futuro e riempire buchi | **Tutti i 60 video (100%):** 37 per la memoria (16.019 finestre), 6 per le scelte di taratura, **17 per la prova finale** (secondo la suddivisione standard internazionale *TrajNet*, con le intere scene *little* e *quad* mai viste) |
| **Modulo 2 — Annotatore video automatico** | Partire dal **video grezzo** e **trovare i riquadri** attorno agli oggetti, seguirli nel tempo e classificarli | Fino a **45 video (75% del dataset)** campionati a 1 fotogramma al secondo (286.141 campioni); prova sempre su **3 scene mai viste** (*little/video0*, *nexus/video5*, *quad/video2*) |
| **Modulo 3 — Indagine sui limiti visivi** | **Classificare una singola fototessera già ritagliata** (escluso un esperimento che esamina i video interi) | **4 scene di addestramento** (1.315 ritagli reali) e **3 scene di prova mai viste** (863 ritagli reali), più immagini sintetiche controllate |

- **Zero contaminazione tra memoria e prova:** in ogni esperimento le scene e le tracce di prova sono completamente separate da quelle usate per educare il motore.
- **Scelta trasparente dello split:** i 17 video di prova sulle traiettorie non sono scelti a piacere, ma coincidono con la suddivisione standard usata nei principali articoli scientifici su questo dataset.

<!--
[0:55] Questa tabella mette ordine prima dei risultati. Primo: abbiamo lavorato sul 100% dei 60 video per le traiettorie e fino al 75% (45 video) per l'annotatore dai filmati grezzi, sempre tenendo separate le scene di prova. Secondo: distinguiamo sempre bene tre compiti diversi — prevedere e completare traiettorie, trovare i riquadri nel video intero, e classificare una singola fototessera già ritagliata. Confondere questi tre compiti porterebbe a conclusioni sbagliate.
-->

---

## 3. Atto I — Che Cos'è il Modulo Cinematico, i 2,5 Campioni/Secondo e le 116 Variabili

Nel primo modulo Syn²Pre lavora come un **radar**: non guarda immagini, colori né sfondi. Osserva soltanto il **movimento** degli oggetti (*cinematica*).

- **Perché 2,5 campioni al secondo?** Il video originale registra **30 fotogrammi al secondo**: tra un fotogramma e il successivo una persona si sposta di circa un solo pixel. Seguendo lo standard internazionale su questo dataset, prendiamo **un fotogramma ogni 12**, ottenendo **un punto ogni 0,4 secondi** (cioè **2,5 punti al secondo**).
- **Una finestra da 8 secondi = 20 istanti:** i primi **8 istanti (3,2 secondi)** sono il passato osservato; i successivi **12 istanti (4,8 secondi)** sono il futuro da prevedere.
- **Come si arriva a 116 variabili numeriche?** Non diamo informazioni magiche, ma solo **tre coppie di numeri ripetute lungo i 20 istanti**:

| Grandezza osservata | Istanti inclusi | Numeri per istante | Totale coordinate |
|---|---|---:|---:|
| **Posizione relativa** (spostamento lungo i due assi rispetto al punto di partenza) | 19 istanti (da 1 a 19) | 2 | **38** |
| **Velocità** (spostamento tra un istante e il successivo) | 19 istanti (da 1 a 19) | 2 | **38** |
| **Grandezza del riquadro** (larghezza e altezza, attenuate con peso 0,35) | 20 istanti (da 0 a 19) | 2 | **40** |
| **Totale lato osservazione** | — | — | **116** |

- **Lato semantico (11 numeri):** 6 posizioni per la classe (*pedone, ciclista, pattinatore, carrello, auto, autobus*) e 5 per la manovra (*fermo, dritto, svolta a sinistra, svolta a destra, inversione a U*).

<!--
[1:00] Voglio chiarire bene cosa vede davvero questo modulo. Lo chiamiamo cinematico perché vede solo il movimento, esattamente come un radar. Campioniamo a 2,5 punti al secondo — cioè uno ogni 0,4 secondi — così venti punti coprono otto secondi tondi. E le 116 variabili sono semplicissime: 38 coordinate di posizione relativa, 38 di velocità e 40 di larghezza e altezza del riquadro lungo la finestra. Il peso 0,35 sulle dimensioni evita che un numero quasi costante soffochi la curva della traiettoria.
-->

---

## 4. Atto I — Scelte Validate Prima della Prova Finale

Tutte le scelte progettuali sono state decise **solo sui 6 video di taratura** (3.272 finestre), senza mai toccare i 17 video di prova finale. Abbiamo anche verificato che il calcolo veloce corrisponda al motore reale fino alla precisione numerica del calcolatore.

1. **Allineamento rotazionale senza fughe d'informazione:** ruotiamo ogni percorso rispetto alla direzione iniziale del moto, stimata *solo dai punti effettivamente visibili*. Così due pedoni che svoltano a sinistra partendo da orientamenti diversi appaiono subito simili. Quando il primissimo istante è coperto, annulliamo tutte le posizioni relative e lasciamo solo velocità e dimensione del riquadro.
   - *Effetto misurato:* l'errore di riempimento su metà traiettoria nascosta scende del **19,7%** (da 30,45 a 24,45 pixel).
2. **Bilanciamento della taglia del riquadro (peso 0,35):** usare larghezza e altezza con peso pieno peggiorava la previsione di oltre 5 pixel perché 40 copie quasi costanti schiacciavano il confronto del movimento.
3. **Temperatura adattiva e velocità reale:** scalare la temperatura sui soli punti visibili riduce l'errore di previsione di **3,66 pixel**; con tutti i **16.019 testimoni** in memoria, una chiamata reale impiega **4,76 millisecondi** sul processore (circa **210 risposte al secondo**).

![w:860](../01_trajectory_reasoning/figures/fig4_ablations.png)

<!--
[0:55] Prima del test finale abbiamo verificato tre scelte su sei video dedicati. Primo: allineare la direzione iniziale fa scendere l'errore di riempimento di quasi il 20%, perché la somiglianza euclidea smette di dipendere dall'orientamento della telecamera. Secondo: attenuare larghezza e altezza con peso 0,35 evita che la forma statica schiacci la cinematica. Terzo: la temperatura adattiva migliora la previsione quando mancano molti punti, e la latenza resta di 4,76 millisecondi a richiesta su singolo processore.
-->

---

## 5. Atto I — Risultati su Occlusioni Mai Viste, Previsioni Multiple e Richieste Inverse

Tutte le prove sul test finale (3.969 finestre su 17 video) sono state eseguite chiamando davvero il motore **83.825 volte**, confrontandolo con modelli fisici, ricerche di vicini e **due famiglie di reti neurali** (una rete a strati densi e una rete ricorrente bidirezionale):

| Prova sul test finale (17 video, 2 scene mai viste) | Risultato di Syn²Pre (senza mai vedere occlusioni in memoria) | Confronto diretto |
|---|---|---|
| **Riconoscere classe e manovra sotto occlusioni di forma nuova** *(inizio, centro, occlusioni naturali)* | **88,1% classe / 85,7% manovra** (curva quasi piatta su 11 forme di buco) | Supera la rete neurale addestrata su maschere finali di **+8,2 punti percentuali** sulla classe e **+7,9** sulla manovra |
| **Previsione dei 4,8 secondi futuri** *(migliori 20 testimoni pesati dal motore)* | **9,50 pixel di errore medio** sui pedoni (**15,49** sull'ultimo punto) | Riduce del **41%** l'errore della velocità costante e **dimezza l'errore sulle svolte**, senza reti generative |
| **Riempimento di occlusioni naturali reali** *(57 casi reali)* | **33,19 pixel di errore medio** | **−23,8% / −25,6%** di errore rispetto alle reti neurali addestrate su maschere finali |
| **Richieste inverse esatte** *(vincolo forte)* | Ricostruisce le curve tipiche di ogni classe e manovra | Segnala **contraddizione** su richieste impossibili (come *autobus che fa inversione a U*) |

- **Limiti onesti già in questa fase:** se si chiede *una sola* previsione su tratti dritti vince la velocità costante (25,7 contro 30,4 pixel); se entrambi i bordi del buco sono visibili e puliti vincono le interpolazioni geometriche classiche (3,8–9,6 pixel). Nessuna di queste però unifica classificazione, previsione, buchi aperti e verifiche inverse.

![w:830](../01_trajectory_reasoning/figures/fig2_task_a_occlusion_robustness.png)

<!--
[1:00] Guardiamo il grafico: nella zona di sinistra ci sono le occlusioni simili a quelle su cui abbiamo addestrato le reti neurali di confronto, dove le reti vanno leggermente meglio. Appena l'occlusione cambia posizione o diventa naturale (zona di destra, per esempio la prima metà della storia coperta), le reti crollano mentre Syn²Pre resta quasi piatto senza aver mai visto una sola occlusione nella sua memoria. Inoltre i 20 testimoni più probabili catturano nativamente i bivi e dimezzano l'errore sulle svolte, mentre le richieste inverse scoprono automaticamente combinazioni impossibili.
-->

---

## 6. Il Ponte tra i Due Moduli: Togliere le Annotazioni Umane

Nel primo modulo esisteva un aiuto enorme: le traiettorie arrivavano da **annotazioni umane di riferimento**. Per chiudere il cerchio abbiamo collegato il nostro annotatore video automatico al modulo cinematico su **4 video di prova** (*coupa/video0*, *gates/video2*, *little/video0*, *nexus/video5*):

- Nell'interfaccia web, la modalità **"Automatico + annotazioni umane"** mostra le annotazioni vere sopra il risultato automatico **solo come metro di paragone visivo** — il modello non le vede mai durante l'esecuzione.
- Su **203 traiettorie umane in movimento**, l'annotatore automatico riesce ad agganciarne **92** nei primi 8 istanti.

| Dati passati al modulo cinematico (92 percorsi accoppiati) | Accuratezza classe | Accuratezza manovra | Errore previsione singola | Errore migliori 20 |
|---|---:|---:|---:|---:|
| Solo etichetta visiva dell'annotatore automatico | **44,6%** | — | — | — |
| **Annotatore automatico → modulo cinematico** | **83,7%** | **64,1%** | **107,3 pixel** | **56,8 pixel** |
| Annotazioni umane di riferimento → modulo cinematico | 88,0% | 70,7% | 66,2 pixel | 31,1 pixel |

- **La scoperta positiva:** osservando il solo movimento, il modulo cinematico **corregge quasi tutti gli errori di etichetta visiva** (**dal 44,6% all'83,7%**, quasi pari all'uso delle annotazioni umane!).
- **Cosa intendiamo per "riquadri rumorosi a monte"?** Lo stadio visivo che sta *prima* produce rettangoli imprecisi e ballerini che spesso inglobano anche l'ombra: il centro è spostato in media di **42,7 pixel** (sovrapposizione media di appena **0,20**). La previsione parte quindi già storta e l'errore cresce di **+41 pixel**.

![w:810](../01_trajectory_reasoning/figures/fig_gt_vs_annotator_comparison.png)

<!--
[1:00] Questo è il ponte che unisce i due progetti. Togliendo l'aiuto umano succedono due fatti speculari. Da un lato il modulo cinematico dimostra una robustezza straordinaria: anche partendo da tracce difettose, salva la classe passando dal 44,6% all'83,7%. Dall'altro i "riquadri rumorosi a monte" — cioè i rettangoli poco precisi disegnati dallo stadio visivo sui pixel, spostati in media di 42,7 pixel per colpa delle ombre — rovinano la partenza della previsione. Quindi il collo di bottiglia è interamente nello stadio visivo.
-->

---

## 7. Atto II — Annotatore Video 100% Syn²Pre (Senza Reti Neurali)

L'obiettivo del secondo modulo era costruire una catena completa dal **video grezzo** al file di **annotazioni a 10 colonne**, usando **solo** il motore Syn²Pre (con controllo automatico che vieta l'importazione di qualsiasi libreria di reti neurali).

- **Come è costruito:** estrae caratteristiche semplici (contrasto, bordi e campioni visivi) → propone possibili oggetti → verifica e raffina il riquadro con Syn²Pre → elimina i riquadri doppi sovrapposti → segue gli oggetti nel tempo con un filtro anti-movimenti bruschi e un taglio direzionale della coda d'ombra.
- **Tre modalità di ricerca dei riquadri:**
  1. **Solo movimento:** confronta il fotogramma con lo sfondo mediano; più pulita, ma **ignora qualsiasi oggetto fermo**.
  2. **Singolo fotogramma:** guarda un'immagine alla volta *senza usare il tempo*, cercando zone che spiccano rispetto a ciò che le circonda, per provare a trovare anche **auto parcheggiate o persone ferme**.
  3. **Modalità mista:** esegue la ricerca per movimento a ogni passo e lancia periodicamente quella su singolo fotogramma nelle aree rimaste vuote *(attenzione: qui è ancora tutto Syn²Pre, nessuna rete neurale)*.

<!--
[0:55] Nel secondo modulo abbiamo costruito da zero un annotatore video completo rispettando il vincolo di zero reti neurali. È importante chiarire la modalità mista: qui significa combinare ricerca per movimento (che non vede gli oggetti fermi) e scansione su singolo fotogramma (che li cerca senza usare il tempo). Più avanti userò la parola "architettura mista" in un senso diverso, per indicare la proposta finale che unisce un rilevatore percettivo leggero e il ragionamento di Syn²Pre.
-->

---

## 8. Atto II — Verifica sul Video Sintetico vs Impatto sui Video Reali

Prima di concludere qualsiasi cosa sui limiti del motore, abbiamo verificato la correttezza del nostro codice su un **video sintetico controllato** (con oggetti in movimento, oggetti fermi e un'occlusione dietro un albero, su una scena di prova non vista in memoria):

| Modalità sul video sintetico di controllo | Equilibrio precisione/copertura | Accuratezza classe | Oggetti in movimento trovati | **Oggetti fermi trovati** |
|---|---:|---:|---:|---:|
| Solo movimento | 69,5% | 91,6% | 85,9% | **0,0%** |
| Singolo fotogramma (senza tempo) | 42,7% | 91,7% | 54,1% | **64,9%** |
| **Modalità mista** | **78,9%** | **100,0%** | **88,0%** | **66,7%** |

- **Il codice è sano:** quando lo sfondo è pulito e i colori sono regolari, la catena funziona benissimo e trova anche due terzi degli oggetti fermi.
- **Impatto sui video reali mai visti (*little/video0*, *nexus/video5*, *quad/video2*):**
  - **Singolo fotogramma** crolla allo **0,5%** su *little/video0* e allo **0,0%** su *quad/video2*.
  - **Oggetti fermi trovati:** **0,0%** su tutti i video reali pratici.
  - **Solo movimento e modalità mista di base:** equilibrio tra precisione e copertura bloccato tra **2,6% e 16,2%**, con moltissimi falsi allarmi sullo sfondo.

<!--
[0:55] Questa slide risponde subito a una possibile obiezione: "forse c'è un errore nel codice dell'annotatore". No: sullo scenario sintetico la stessa identica pipeline raggiunge il 78,9% complessivo, il 100% nella classe e quasi il 67% sugli oggetti fermi. Il crollo drammatico avviene esclusivamente al passaggio sui filmati reali presi dal drone, dove senza aiuto del movimento si precipita vicino allo zero.
-->

---

## 9. Atto II — Tutti i Sette Tentativi Fatti per Migliorare i Video Reali

Non ci siamo arresi al primo risultato negativo: abbiamo provato **sette interventi successivi** sui filmati reali:

1. **Differenza netta su tre fotogrammi consecutivi:** riduce scie e vibrazioni del drone; fa salire *little/video0* al **22,8%** e *nexus/video5* al **23,7%**, ma lascia *quad/video2* al **2,2%**.
2. **Taglio direzionale della coda d'ombra e filtri severi:** su *little/video0* arriva al **34,1%** (ma quasi metà dei falsi allarmi resta sfalsata dalle ombre); su *nexus/video5* la precisione tocca il **98,5–100%**, ma si perde quasi il **90%** degli oggetti reali.
3. **Modalità adattiva sperimentale del motore (ramo di plasticità avanzato):** invece di dare lo stesso peso a tutte le coordinate, aggiorna un coefficiente di importanza per ciascuna coordinata durante l'apprendimento. **Risultato:** non migliora i risultati rispetto alla modalità standard (**20,3–21,8%** contro **24,6–27,9%** su *little/video0*; **9,3–19,3%** contro **12,2–22,8%** su *nexus/video5*).
4. **Scansione a tasselli paralleli con ricucitura ai bordi:** miglior risultato video assoluto — **39,4%** su *little/video0* (tasselli da 256 pixel) e **16,4%** su *quad/video2* (tasselli da 128 pixel), ma oltre 1 secondo per fotogramma.
5. **Pre-elaborazione invariante ai colori:** eccezionale sui ritagli isolati (stabile al **76–77%** anche con luce fredda, mentre il colore grezzo scende al **26%**), ma sul video intero a tasselli senza filtro di movimento stretto non supera il **4,8%**.
6. **Moltiplicare i dati per 65 volte — 45 video (75% dell'intero dataset) a 1 fotogramma al secondo (286.141 campioni):** sui ritagli isolati si satura subito (da **65,6%** a **73,8%** di separazione oggetto/sfondo), mentre **nei video reali la media complessiva scende dal 26,3% all'11,8%!**

![w:830](../02_video_annotator/results/chunk_benchmark_comparison.png)

<!--
[0:55] Ecco la cronistoria completa di tutto ciò che abbiamo tentato: differenza netta su tre fotogrammi, taglio delle ombre, la variante sperimentale del motore che adatta il peso di ogni coordinata, scansione a tasselli paralleli, rimozione del colore e perfino lo scaling fino al 75% dell'intero dataset (45 video, oltre 286.000 campioni). Il fatto più eloquente è l'ultimo: moltiplicare i dati di 65 volte ha dimezzato la qualità sui video reali. A quel punto era chiaro che serviva capire la causa profonda.
-->

---

## 10. L'Intuizione in 10 Secondi: Nero su Bianco contro Bianco su Nero

Prima di guardare i sette esperimenti diagnostici, basta un esempio su **una griglia 8×8 (64 pixel, dove 0 = nero e 1 = bianco)**:

- **Immagine A:** sagoma di un pedone **nero su fondo bianco**.
- **Immagine B:** la **stessa identica sagoma**, invertita (**bianco su fondo nero**).
- **Immagine C:** un quadrato **grigio piatto** (valore 0,5 ovunque — **nessun oggetto presente**).

**Che distanza misura Syn²Pre** sommando gli scarti al quadrato pixel per pixel?
- **Tra A e B** *(stesso pedone, solo colori invertiti)*: **energia = 64** (distanza 8) — la **massima distanza possibile**!
- **Tra A e C** *(pedone contro **il nulla**)*: **energia = 16** (distanza 4) — **4 volte più vicino in energia!**
- Nei video reali succede la stessa cosa quando un pedone fa un passo laterale o entra in un'ombra: i pixel cambiano segno o luminosità e trasformano lo stesso oggetto in uno sconosciuto.

![w:930](fig_bw_vs_wb_intuition.png)

<!--
[0:50] Professore, per visualizzare in un attimo perché il confronto diretto sui pixel soffre, guardi questa figura: A e B sono lo stesso identico pedone, solo invertito tra bianco e nero. Per il nostro occhio coincidono completamente. Per un confronto pixel per pixel stanno alla massima distanza possibile (64). Paradossalmente, un quadrato grigio completamente vuoto (C) risulta quattro volte più vicino in energia a entrambi (16). Lo stesso identico fenomeno colpisce ombre, cambi di luce e piccoli spostamenti.
-->

---

## 11. Atto III — Diagnosi (Parte 1): Risoluzione, Micro-Perturbazioni e "Test degli Occhi Bendati"

Nel terzo modulo studiamo il compito più pulito possibile: **classificare singole fototessere già ritagliate** (1.315 ritagli da 4 scene per la memoria, 863 ritagli da 3 scene *mai viste* per la prova).

1. **Esperimento 1 — Più pixel non aiutano:** passando da ritagli **4×4** a **64×64** (**256 volte più dettaglio**), tutte le distanze si appiattiscono (*concentrazione delle distanze*) e l'accuratezza sulle 6 classi resta inchiodata al **9–10%** — peggio che tirare a caso tra 6 classi (**16,7%**).
2. **Esperimento 2 — Fragilità a cambiamenti minimi:** in un laboratorio sintetico pulito Syn²Pre tocca il **98,3–100%**. Basta spostare la stessa sagoma di **soli 6 pixel** per crollare al **21,7%**; cambiare lo sfondo da asfalto a **erba o ombra** fa esplodere la distanza di **2.300–3.300 volte** e porta anche la versione con 33 filtri manuali al **25%**.
3. **Esperimento 3 — Il "test degli occhi bendati":**
   - **Dando solo 4 numeri della taglia del riquadro** (*larghezza, altezza, area, proporzioni* — **zero pixel!**): **38,2%** sulle 6 classi.
   - **Aggiungendo i 33 descrittori visivi a colori:** l'accuratezza **scende al 24,0%**! *(Guardare i pixel a colori peggiora di oltre 14 punti perché confonde il confronto.)*

![w:830](../03_vision_limits_diagnostics/figures/fig03_ablation_and_shortcuts.png)

<!--
[1:00] Queste tre prove spiegano in modo inattaccabile cosa abbiamo visto nei video. Prima: aumentare i pixel di 256 volte aggiunge solo rumore e non solleva l'accuratezza dal 9–10%. Seconda: spostare un oggetto di soli 6 pixel o metterlo sull'ombra distrugge il riconoscimento anche con 33 filtri manuali. Terza, la vera pistola fumante: se bendiamo gli occhi al modello dandogli solo la taglia del rettangolo fa 38,2%; appena gli diamo anche i pixel a colori scende al 24%. In pratica si stava appoggiando alla scorciatoia della grandezza del riquadro.
-->

---

## 12. Atto III — Diagnosi (Parte 2): Nuvole Sovrapposte, Errori Reali e Confronto con un Modello Lineare

4. **Esperimento 4 — Non è colpa della soglia:** sui pixel grezzi il rapporto tra la distanza media *dentro la stessa classe* e la distanza *tra classi diverse* è **0,995** (praticamente 1,00: due pedoni distano tra loro quanto un pedone e un pezzo d'asfalto). Anche con tutti i filtri resta **0,911**. La confidenza stimata è inoltre mal calibrata (quando dichiara **75%** di sicurezza ha ragione solo nel **38%** dei casi).
5. **Esperimento 5 — Dove sbaglia davvero nei filmati interi:** senza il movimento il **94,8%** delle segnalazioni cade sullo sfondo; con il movimento il **50–54%** degli errori su *little/video0* dipende dalle **ombre**; sugli oggetti fermi trova **zero casi**.
6. **Esperimento 6 — Perché 45 video peggiorano e confronto con un modello lineare:** con 45 scene diverse, gli esempi di *sfondo* (tetti, alberi, panchine, strisce, ombre) riempiono ogni angolo dello spazio soffocando il riconoscimento. Sugli **stessi identici ritagli e filtri**, una **semplicissima regressione lineare (zero reti neurali!)** supera nettamente Syn²Pre:
   - **Separazione oggetto/sfondo (indipendente dalla soglia):** lineare **89,1%** contro Syn²Pre **69,8%**.
   - **Accuratezza sulle 6 classi:** lineare **41,3%** contro Syn²Pre **24,0%**.
   - **Tempo per ritaglio:** lineare **0,0001 millisecondi** contro Syn²Pre **5,45 millisecondi** (**oltre 10.000 volte più veloce**).

![w:840](../03_vision_limits_diagnostics/figures/fig06_scaling_and_pareto.png)

<!--
[1:00] Qui chiudiamo le ultime tre obiezioni possibili. Primo: il rapporto 0,995 dimostra che non basta cambiare soglia, perché le nuvole delle classi occupano lo stesso spazio. Secondo: questo spiega perché 45 scene di sfondo riempiono tutto e peggiorano il video. Terzo: non serve neppure confrontarlo con il deep learning — una banalissima moltiplicazione di matrice lineare impara quali coordinate contano e quali ignorare, dominando Syn²Pre sia in accuratezza sia in velocità di oltre diecimila volte.
-->

---

## 13. Come Funzionano gli Spazi Matematici Alternativi (Come nel Suono)

Nell'audio non si confronta mai l'onda grezza istante per istante, ma si passa allo **spazio delle frequenze**, insensibile agli spostamenti nel tempo. Nell'Esperimento 7 abbiamo costruito **quattro trasformazioni matematiche senza reti neurali**, abbinate alla **sfera unitaria** e alla **proiezione di Fisher**:

1. **Trasformata coseno bidimensionale (tipo compressione delle fotografie):** tiene solo le basse frequenze globali dell'immagine, ma **conserva ancora la posizione** — quindi continua a soffrire se l'oggetto si sposta.
2. **Trasformata radiale-angolare di Fourier–Mellin:** prende il modulo della trasformata di Fourier (che **cancella la posizione e la traslazione**) e lo misura su anelli concentrici e armonici circolari lungo l'angolo (che **cancellano anche la rotazione completa di 360 gradi**), preservando se la forma è rotonda come un pedone o allungata come un'auto.
3. **Momenti ortogonali di Zernike:** descrivono la sagoma dentro un cerchio centrato tramite funzioni circolari ordinate, offrendo una descrizione compatta della forma e della simmetria.
4. **Trasformata a onde localizzate (Wavelet Scattering di Stéphane Mallat):** usa piccole onde localizzate a più scale e orientamenti, calcolando anche il **secondo ordine** (capace di distinguere angoli netti da curve morbide).
5. **Perché proiettiamo sulla "sfera unitaria"?** Ogni vettore di numeri viene scalato in modo da avere **lunghezza esattamente uguale a 1**. Così la distanza di Syn²Pre diventa di fatto una **distanza angolare (orientamento)** e non si altera più quando cambia il contrasto o l'intensità della luce.
6. **Cos'è la proiezione lineare di Fisher?** Pura **algebra lineare classica del 1936** (zero reti neurali). Usando gli esempi di addestramento, comprime il vettore nelle poche direzioni in cui **oggetti della stessa classe stanno vicinissimi** e **classi diverse stanno più lontane**.

<!--
[0:55] Questa slide spiega in modo trasparente ciascun metodo provato nell'Esperimento 7 prima di mostrare i numeri. L'idea è presa in prestito dall'audio: trasformare il segnale in uno spazio dove spostare o ruotare l'oggetto non cambia il risultato. Vediamo anche i due passaggi geometrici che preparano i dati per Syn²Pre: la normalizzazione sulla sfera unitaria (così la distanza diventa angolare e ignora il contrasto) e la proiezione lineare classica di Fisher (che trova le direzioni più pulite per separare le classi, senza reti neurali).
-->

---

## 14. I Risultati dell'Esperimento 7 (Solo Fototessere, Nessuna Taglia del Riquadro)

Per verificare se Syn²Pre inizia davvero a **riconoscere la forma** senza barare, abbiamo tolto i 4 numeri sulla grandezza originale del riquadro e passato **solo la fototessera 64×64** trasformata in ciascuno spazio:

| Spazio dato a Syn²Pre *(solo immagine, nessuna taglia del riquadro)* | Media su 9 perturbazioni | Separazione oggetto/sfondo (senza soglia) | Accuratezza 6 classi su scene mai viste |
|---|---:|---:|---:|
| Pixel grezzi 16×16 *(spazio di partenza)* | 37,4% | 68,9% | **11,9%** |
| Trasformata coseno (simile a compressione fotografica) | 70,4% | 81,7% | 1,9% |
| Momenti ortogonali di Zernike | 70,7% | 77,0% | 29,8% |
| **Fourier–Mellin** *(100% non supervisionata)* | **92,8%** *(+6 pixel e 90°: **100%**)* | 81,6% | **39,2%** |
| **Onde localizzate + sfera unitaria** *(non supervisionata)* | 50,4% *(90°: **100%**)* | **86,2%** | 29,0% |
| **Onde localizzate + Fisher + sfera unitaria** | **90,7%** *(+6 pixel e 90°: **100%**)* | 81,6% | **44,0%** |
| *(Riferimento "occhi bendati": solo taglia del riquadro, zero pixel)* | — | *(73,1%)* | *(38,8%)* |

- **Cosa impariamo di positivo:** cambiando spazio, Syn²Pre passa **dall'11,9% al 39,2%** senza etichette di proiezione e al **44,0%** con Fisher — **battendo finalmente gli "occhi bendati" (38,8%)**. Il motore non è sbagliato: erano i pixel grezzi lo spazio sbagliato.
- **Cosa resta comunque oltre una trasformata fissa:** riportando questi metodi nell'annotatore per **trovare i riquadri nei video interi**, ombre e rami entrano nel ritaglio e sporcano lo spettro → ci fermiamo al **26,5%** su *quad/video2*, a **3–12 secondi per fotogramma**.

![w:810](../03_vision_limits_diagnostics/figures/fig07_spectral_harmonic_spaces.png)

<!--
[0:55] Ecco tutti i numeri completi dell'Esperimento 7. Notiamo subito la differenza: la trasformata coseno conserva la posizione e non basta; i momenti di Zernike migliorano già molto; Fourier–Mellin senza alcuna supervisione porta la tenuta alle perturbazioni al 92,8% (esattamente 100% su spostamenti di 6 pixel e rotazioni di 90 gradi) e porta la classificazione pura al 39,2%; le onde localizzate sulla sfera toccano l'86,2% nel separare oggetti da sfondo; aggiungendo Fisher si arriva al 44,0%, superando per la prima volta la scorciatoia della taglia del riquadro. Nel video intero però il problema semantico di ombre e rami rimane aperto.
-->

---

## 15. Sintesi Finale: Spazio del Movimento contro Spazio dei Pixel Grezzi

| Aspetto di confronto | **Spazio del movimento (Modulo 1)** | **Spazio dei pixel grezzi (Moduli 2 e 3)** |
|---|---|---|
| **Tipo di variabili** | Compatte (116 numeri), tutte con significato fisico preciso e allineato | Fino a 12.288 pixel, non allineati, mescolati con luce, ombre e sfondo |
| **Forma dello spazio degli esempi** | Vicinanza numerica corrisponde a somiglianza fisica di percorso | Classi mescolate (rapporto distanza interna/esterna = **0,995**) |
| **Tenuta a trasformazioni** | Garantita dall'allineamento rotazionale senza fughe d'informazione | Crolla con +6 pixel (**98% → 21,7%**) o inversione bianco/nero (**energia 4× peggio del vuoto**) |
| **Esito su scene reali mai viste** | **Molto solido:** batte le reti su occlusioni nuove, dimezza l'errore sulle svolte, corregge le classi dal **44,6% all'83,7%**, rileva contraddizioni | **Debole:** fermo al **15–39%** solo sul movimento, **0%** sugli oggetti fermi, **94,8%** falsi allarmi senza moto, peggiora con 65× più dati |
| **Velocità di calcolo** | **4,76 millisecondi** a richiesta (210 al secondo su singolo processore) | **1–12 secondi** per fotogramma; oltre **10.000×** più lento di un modello lineare |

> **Conclusione scientifica:** la forza di Syn²Pre non sta nel sostituire un rilevatore visivo sui pixel naturali, ma nel governare il ragionamento su rappresentazioni compatte e già strutturate.

<!--
[0:45] Mettendo fianco a fianco i due mondi la conclusione emerge senza forzature. Quando i numeri rappresentano un movimento già allineato, Syn²Pre è veloce, interpretabile e superiore alle reti neurali sulle occlusioni impreviste. Quando invece riceve migliaia di pixel fotografici, la stessa geometria euclidea diretta diventa un limite strutturale non risolvibile aggiungendo dati o soglie.
-->

---

## 16. Proposta Finale: Architettura Mista a Due Stadi

### Come unire i punti di forza senza forzare il motore nel dominio sbagliato
1. **Primo stadio — Percettivo leggero (dal video ai percorsi puliti):** un rilevatore visivo leggero si occupa di ciò che i pixel naturali richiedono davvero — separare oggetto da sfondo, gestire ombre e individuare anche le persone e le auto ferme — fornendo riquadri puliti e stabili.
2. **Secondo stadio — Relazionale su Syn²Pre (dai percorsi al ragionamento):** sulle tracce estratte, una singola tabella di testimoni Syn²Pre garantisce quattro capacità difficili da ottenere tutte insieme con le reti tradizionali:
   - tenuta senza ri-addestramento davanti a occlusioni impreviste o interruzioni del tracciamento;
   - **correzione automatica delle etichette visive rumorose** usando la dinamica del moto (già dimostrata dal salto **44,6% → 83,7%**);
   - **previsioni multiple e leggibili** basate su percorsi reali tracciabili in memoria;
   - **verifica esplicita delle contraddizioni** con vincoli forti.

<!--
[0:45] Chiudo con questa proposta concreta. Non si tratta di scegliere tra reti neurali o Syn²Pre come tifoserie opposte, ma di far fare a ciascuno il mestiere per cui la sua struttura matematica è nata: un primo stadio percettivo leggero per leggere i pixel, e Syn²Pre subito dopo per ragionare sul movimento in modo robusto alle occlusioni, interpretabile e capace di correggere gli errori a monte. Grazie dell'attenzione.
-->
