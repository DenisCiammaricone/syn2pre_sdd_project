# Flusso della Pipeline `Syn²Pre` (End-to-End)

Schema sintetico del flusso completo che trasforma un frame video reale (es. `1024×1900`) in bounding box raffinate, tracce e predizioni di traiettoria — **100% puro `Syn²Pre` (`BipolarOS` + `Instruction`), zero reti neurali**.

```mermaid
flowchart TD
    A["1. Immagine originale (es. 1024×1900)"] --> B["2. Ridimensionamento leggero<br/>(~720–800 px sul lato lungo)"]
    B --> C["3. Trovo le proposte<br/>(sharp_diff tra frame vicini)"]
    C --> D["4. Ritaglio ogni box candidato<br/>e lo porto a 16×16 (solo la finestrella)"]
    D --> E["5. Verifica e classificazione<br/>(Syn²Pre + objectness_gate)"]
    A -. "pixel ad alta risoluzione" .-> F["6. Raffinamento convoluzionale box<br/>(ConvBBoxRefiner: Conv-Sep, Conv-Heatmap,<br/>Conv-Side + Shadow-Gate)"]
    E --> F
    F --> G["7. NMS (rimozione duplicati)<br/>→ Tracking nel tempo<br/>→ Trajectory Reasoning"]
```

## I 7 passaggi

1. **Immagine originale (`1024×1900`)** — frame video reale dello Stanford Drone Dataset (SDD).
2. **Ridimensionamento leggero (`~720–800 px` sul lato lungo)** — serve solo ad accelerare la fase di proposta; pedoni, bici e auto restano ben visibili.
3. **Trovo le proposte (`sharp_diff`)** — confronta i frame nel tempo per individuare le zone in cui si sta muovendo qualcosa.
4. **Ritaglio ogni box candidato a `16×16`** — *non* si comprime l'intera scena, ma solo la piccola finestrella attorno al singolo oggetto (tipicamente `30×45` → `16×16`, cioè ~`2×–3×`).
5. **Verifica e classificazione (`Syn²Pre` + `objectness_gate`)** — decide se il box è davvero un oggetto (e non sfondo/rumore) e gli assegna una classe (`Pedestrian`, `Biker`, `Skater`, `Cart`, `Car`, `Bus`).
6. **Raffinamento convoluzionale sui pixel originali (`ConvBBoxRefiner`)** — ritorna sull'immagine ad alta risoluzione e applica le convoluzioni native `BipolarOS` (`Conv-Sep`, `Conv-Heatmap 7×7`, `Conv-Side 4-Lati` + `Shadow-Gate`) per centrare e stringere i bordi, eliminando le code d'ombra senza rovinare i box puliti.
7. **NMS → Tracking → Trajectory Reasoning** — elimina i rettangoli duplicati, collega i box dello stesso oggetto nel tempo e usa le traiettorie pulite per prevedere classe, manovra e percorso futuro.

## Perché `16×16` solo nel passo 4?
- È **17×–27× più veloce** di `64×64` pixel grezzi (`~5 ms/query` vs `~88–138 ms/query`).
- In `BipolarOS` troppi pixel grezzi introducono rumore di luce/asfalto (*curse of dimensionality*: l'`AUROC` oggetto/sfondo scende da `88.3%` a `69.1%`).
- Per la geometria fine dei bordi (passo 6), il sistema rilegge comunque direttamente il **frame originale ad alta risoluzione**.
