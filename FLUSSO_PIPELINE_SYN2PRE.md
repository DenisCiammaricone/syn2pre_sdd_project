# Flusso della Pipeline `Syn²Pre` End-to-End (`FLUSSO_PIPELINE_SYN2PRE`)

Schema completo e intuitivo di come la pipeline **100% pura `Syn²Pre` (`BipolarOS` + `Instruction`, zero reti neurali)** trasforma un video reale dello Stanford Drone Dataset (SDD) in bounding box raffinate, tracce nel tempo e predizioni di traiettoria.

---

## 1. Schema del flusso in 7 passaggi

```mermaid
flowchart TD
    A["1. Frame originale ad alta risoluzione<br/>(es. 1024×1900 / 1400×1900 RGB)"] --> B["2. Ridimensionamento leggero<br/>(~720–800 px sul lato lungo)"]
    B --> C["3. Proposta candidati<br/>(sharp_diff tra 3 frame vicini)"]
    C --> D["4. Ritaglio locale 16×16<br/>(solo la finestrella del box, NON tutta la scena)"]
    D --> E["5. Verifica & Classificazione<br/>(Syn²Pre + objectness_gate)"]
    A -. "pixel originali ad alta ris." .-> F["6. Raffinamento convoluzionale box<br/>(ConvBBoxRefiner: Conv-Sep, Conv-Heatmap 7×7,<br/>Conv-Side 4-Lati + Shadow-Gate)"]
    E --> F
    F --> G["7. NMS → Tracking → Trajectory Reasoning<br/>(01_trajectory_reasoning)"]
```

### Cosa succede in ogni passaggio (Input → Azione → Output)

| # | Passaggio | Cosa fa in parole semplici | Perché è fatto così |
|---|---|---|---|
| **1** | **Frame originale** | Legge il fotogramma nativo del video SDD (es. `1024×1900` px). | Viene tenuto da parte per rileggere i dettagli fini dei bordi al passo 6. |
| **2** | **Ridimensionamento leggero** | Riduce temporaneamente il lato lungo a `~720–800` px. | Velocizza la ricerca di zone in movimento mantenendo visibili pedoni, bici e auto. |
| **3** | **Proposta (`sharp_diff`)** | Confronta 3 frame vicini nel tempo per individuare *dove qualcosa si sta muovendo*. | Genera i rettangoli candidati (proposte grezze) evitando il tremolio del drone e le scie lunghe. |
| **4** | **Ritaglio `16×16` locale** | Ritaglia **solo** la finestrella attorno a ciascun candidato e la porta a `16×16` px (tipicamente ~`2×–3×`). | **17×–27× più veloce** di `64×64` (`~5 ms` vs `~88–138 ms/query`) ed evita l'appiattimento delle distanze in `BipolarOS` (`AUROC 88,3%` vs `69,1%` con pixel grezzi grandi). |
| **5** | **Verifica & classificazione** | `Syn²Pre` + `objectness_gate` decidono se il candidato è un **vero oggetto** (non sfondo/rumore) e gli assegnano una delle 6 classi SDD (`Pedestrian`, `Biker`, `Skater`, `Cart`, `Car`, `Bus`). | Elimina falsi allarmi prima del raffinamento geometrico costoso. |
| **6** | **Raffinamento convoluzionale box (`ConvBBoxRefiner`)** | Torna sul **frame originale ad alta risoluzione** e applica in puro `BipolarOS`: `Conv-Sep` (bordi 2D→1D), `Conv-Heatmap 7×7` (oggetto/ombra/sfondo), `Conv-Side` (regola unica sui 4 lati) + **`Shadow-Gate`**. | Corregge sia errori di posizione/taglia sia le **code d'ombra**, senza rovinare i box puliti (`IoU 0,574 → 0,647`). |
| **7** | **NMS → Tracking → Trajectory Reasoning** | Elimina i duplicati (`NMS`), collega i box dello stesso oggetto nel tempo (`Tracking`) e passa le tracce pulite a `01_trajectory_reasoning`. | Permette di classificare/correggere la classe con la cinematica, gestire occlusioni *zero-shot* (`None`), prevedere `Top-20` traiettorie e rilevare contraddizioni (`hard=True`). |

---

## 2. Quando viene usata questa pipeline (e quando NO)

### ✅ Dove viene usata nel progetto
- **Annotazione video 100% pura `Syn²Pre` (zero reti neurali):**
  - Modulo **`02_video_annotator`** (`annotate_video.py` / `src/pipeline.py` con `--mode sharp_diff --strict`).
  - Modulo **`06_conv_bbox_refinement`** quando si attiva il raffinatore sui video reali (`--conv-refiner ... --conv-refine-mode shadow_gated_consensus`), visualizzabile dal vivo sulla GUI `:8805`.
  - **Ponte End-to-End** in **`01_trajectory_reasoning`** (`syn2pre_video_gui.py`, `:8765`), dove questa pipeline genera `annotations.txt` automatici al posto dell'oracolo umano.
  - **`Opzione 2` (`opt2_sharp_only` e base di `opt2_pure_syn2pre`)** nel confronto **`09_option1_vs_option2_pipeline`**.

### ❌ Quando NON viene usata (alternative nel progetto)
- **Negli esperimenti *solo traiettorie* di `01_trajectory_reasoning`:** lì si parte già da `annotations.txt` umani (esegue direttamente il passo 7).
- **Nell'`Opzione 1` di `09_option1_vs_option2_pipeline` (architettura ibrida consigliata):** i passi **2–6** sono sostituiti da **`YOLO11n` fine-tuned + `ByteKalmanTracker`**, molto più veloce (`30,6` vs `0,3 FPS`) e preciso sugli oggetti fermi/mobili; di questa pipeline si mantiene solo lo stadio finale (`01_trajectory_reasoning`, passo 7).
- **Negli esperimenti senza pre-detection o senza movimento:**
  - **`08_full_frame_object_discovery`:** elimina esplicitamente `sharp_diff` (passo 3) e lavora su singolo frame statico.
  - **`11_raw_frame_backprop_detection` e `12_classic_cnn_baseline`:** eliminano tutti i passi intermedi (2–6) e applicano una FCN/CNN direttamente sui pixel grezzi del frame intero (eventualmente con il 4° canale `TempDiff` e rimozione ombre Retinex).
- **Nei test controllati su crop isolati (`03`, `04`, `05`, `07`, `10`):** i ritagli arrivano già dalle annotazioni SDD o da proposte salvate, quindi non serve eseguire l'intera pipeline video dall'inizio.

---

## 3. Regola pratica per decidere se usarla
- Usa **`FLUSSO_PIPELINE_SYN2PRE`** quando vuoi un sistema **100% senza reti neurali / senza GPU** (puro `BipolarOS`) su scene con **oggetti in movimento**.
- Passa all'**Opzione 1 ibrida (`YOLO11n` → `01_trajectory_reasoning`)** oppure ai kernel appresi di **`Exp 12g`** quando servono **alta velocità, massima accuratezza di detection e migliore tenuta su alberi, ombre e oggetti fermi**.
