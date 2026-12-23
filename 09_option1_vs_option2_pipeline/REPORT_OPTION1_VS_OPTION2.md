# Esperimento 09 — Confronto Diretto: Opzione 1 (Ibrida) vs Opzione 2 (100% Syn²Pre Puro)

**Cartella:** `progetti/syn2pre_sdd_project/09_option1_vs_option2_pipeline`  
**Split rigoroso *zero-leakage* (identico ai Passi 06, 07, 08):**
- **Training (4 video SDD):** `bookstore/video0`, `coupa/video2`, `deathCircle/video0`, `gates/video8`
- **Test *unseen* (3 clip da 480 frame @ step=3 → 160 frame/video = 480 frame totali, allineamento esatto 2.5 Hz):** `little/video0 [0:480]`, `nexus/video5 [500:980]`, `quad/video2 [0:480]`
- **Tracker condiviso identico per tutti i modelli:** `ByteKalmanTracker` (Kalman a velocità costante + associazione ungherese a 2 stadi stile ByteTrack)
- **Motore di ragionamento traiettorie identico per tutti i modelli:** `01_trajectory_reasoning` (`N=16.019` testimoni Train, `d-=116, d+=11`, `mode='exact'`, zero-leakage `T0=1.0`)

---

## 1. Architetture confrontate

1. **`opt1_yolo_zeroshot`** — *Opzione 1 (baseline off-the-shelf):* `yolo11n.pt` pre-addestrato su COCO (nessun training su SDD) → `ByteKalmanTracker` → `01_trajectory_reasoning`.
2. **`opt1_yolo_finetuned`** — *Opzione 1 (consigliata):* `yolo11n.pt` fine-tunato su RTX 2060 esclusivamente sui 4 video SDD di training (`160` img train / `40` img val, `imgsz=960`, epoca migliore `17`, `mAP50=0.402` val) → `ByteKalmanTracker` → `01_trajectory_reasoning`.
3. **`opt2_sharp_only`** — *Opzione 2 (ablation movimento):* `SharpChangeProposalEngine` (3 frame + flicker mask) + `ConvBBoxRefiner` (`shadow_gated_consensus`) + classificatore `RGB8+FM+WS+Fisher (d=372)` → `ByteKalmanTracker` → `01_trajectory_reasoning`.
4. **`opt2_b6_no_hn`** — *Opzione 2 (ablation B6 grezzo):* come sopra + `B6` sliding-window con solo sfondo casuale (senza *hard negatives* né filtro di persistenza temporale).
5. **`opt2_pure_syn2pre`** — *Opzione 2 (completa, 100% Syn²Pre puro):* `SharpChange` + `ConvBBoxRefiner (Shadow-Gate)` + `B6` sliding-window (`d=372`) con **Hard Negative Mining** (`85` patch ad alto contrasto di sfondo + `45` casuali) e **filtro di persistenza temporale 2-su-3** → `ByteKalmanTracker` → `01_trajectory_reasoning`.  
   - **Verifica purezza runtime:** `forbidden_neural_modules == []` (zero librerie neurali importate).

---

## 2. Risultati Detection & Multi-Object Tracking (`IoU ≥ 0.30` / `0.50`)

| Pipeline | F1 (0.30) | Prec | Rec | Mov Rec | Stat Rec | **Class Acc** | MOTA | IDSW | F1 (0.50) | Latenza | Velocità |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Opt1: YOLO11n Zero-Shot** | `2,2%` | `43,5%` | `1,2%` | `1,4%` | `0,0%` | `100,0%` *(solo auto)* | `-0,3%` | `0` | `0,8%` | `34,4 ms` | `29,1 FPS` |
| **Opt1: YOLO11n Fine-Tuned** | **`25,8%`** | **`44,8%`** | `18,1%` | `21,0%` | `1,9%` | **`90,2%`** | **`-4,3%`** | — | **`9,4%`** | **`32,6 ms`** | **`30,6 FPS`** |
| Opt2-Abl: SharpChange+ShadowGate | `23,4%` | `29,1%` | `19,6%` | `22,9%` | `1,2%` | `53,6%` | `-29,2%` | — | `4,9%` | `2.906 ms` | `0,3 FPS` |
| Opt2-Abl: +B6 Plain (no HN/temp) | `18,2%` | `13,9%` | `26,4%` | `30,9%` | `1,2%` | `53,1%` | `-139,5%` | — | `3,6%` | `3.052 ms` | `0,3 FPS` |
| Opt2: Full Pure Syn²Pre (HN+Temp) | `21,2%` | `16,1%` | **`31,1%`** | **`36,0%`** | **`4,2%`** | `53,6%` | `-132,9%` | — | `4,8%` | `3.116 ms` | `0,3 FPS` |

### Breakdown per video unseen (`IoU ≥ 0.30`)

| Pipeline | `little/video0` (F1 / FP / TP) | `nexus/video5` (F1 / FP / TP) | `quad/video2` (F1 / FP / TP) |
|---|---|---|---|
| **Opt1: YOLO11n Zero-Shot** | `0,0%` / `0` / `0` | `4,1%` / `135` / `104` | `0,0%` / `0` / `0` |
| **Opt1: YOLO11n Fine-Tuned** | `7,6%` / `651` / `106` | **`34,4%`** / **`588`** / `1.133` | **`23,9%`** / `773` / **`393`** |
| Opt2-Abl: SharpChange+ShadowGate | **`29,8%`** / `2.117` / `724` | `20,9%` / `1.973` / `799` | `18,8%` / **`200`** / `241` |
| Opt2-Abl: +B6 Plain (no HN/temp) | `20,3%` / `5.132` / `807` | `20,0%` / `6.991` / `1.313` | `10,2%` / `2.600` / `253` |
| Opt2: Full Pure Syn²Pre (HN+Temp) | `14,7%` / `8.622` / **`842`** | `30,7%` / `4.632` / **`1.721`** | `13,0%` / `1.326` / `240` |

> **Nota diagnostica sui *Hard Negatives* su `little/video0`:** rispetto a `b6_plain`, l’aggiunta di *hard negatives* + persistenza temporale 2-su-3 **migliora nettamente** `nexus/video5` (`F1: 20,0% → 30,7%`, `FP: 6.991 → 4.632`) e dimezza i falsi positivi su `quad/video2` (`FP: 2.600 → 1.326`, −49%), portando inoltre la recall sugli oggetti fermi da `1,2% → 4,2%` (**3,5×**). Su `little/video0`, invece, la soppressione parziale del fogliame spezza la grande macchia unificata (prima scartata da `max_box_frac=0.14`) in tanti frammenti più piccoli (`FP: 5.132 → 8.622`).

---

## 3. Risultati End-to-End Trajectory Reasoning (`01_trajectory_reasoning`, `254` finestre GT)

| Pipeline | Finestre agganciate | Err. centro input | Vis. Cls Acc | Kin. Cls Acc (Syn²Pre) | ADE@1 (px) | Top-20 minADE (px) | Occ50 Top-20 (px) | Contraddizioni `hard=True` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Opt1: YOLO11n Zero-Shot | `4 / 254` (`1,6%`) | `48,0 px` | `100,0%` | `0,0%` | `99,4` | `50,0` | — | — |
| **Opt1: YOLO11n Fine-Tuned** | `110 / 254` (`43,3%`) | **`23,2 px`** | **`94,5%`** | `61,8%` *(Oracolo: `69,1%`)* | **`81,7`** | **`47,3`** *(Oracolo: `27,7`)* | **`47,3`** | **`29 / 60`** |
| Opt2-Abl: SharpChange+ShadowGate | `96 / 254` (`37,8%`) | `32,9 px` | `67,7%` | `49,0%` *(Oracolo: `59,4%`)* | `140,8` | `76,6` *(Oracolo: `47,9`)* | `64,6` | `35 / 60` |
| Opt2-Abl: +B6 Plain | `126 / 254` (`49,6%`) | `37,1 px` | `61,9%` | `46,0%` *(Oracolo: `59,5%`)* | `146,8` | `85,5` *(Oracolo: `49,0`)* | `78,7` | `42 / 60` |
| Opt2: Full Pure Syn²Pre | **`186 / 254` (`73,2%`)** | `39,2 px` | `53,2%` | **`61,3%`** *(+8,1 pp!)* | `125,4` | `88,0` *(Oracolo: `50,9`)* | `86,5` | `34 / 60` |

---

## 4. Figure

- ![Detection e Tracking](figures/fig01_detection_tracking_comparison.png)
- ![Trajectory Reasoning End-to-End](figures/fig02_trajectory_end2end_comparison.png)
- ![Confronto Qualitativo Frame](figures/fig03_qualitative_frames.png)

---

## 5. Verdetto Finale

**Vince nettamente l’Opzione 1 (`YOLO11n Fine-Tuned` + `ByteKalmanTracker` + `Syn²Pre 01_trajectory_reasoning`)**, con tre lezioni fondamentali emerse dai dati:

1. **Un detector off-the-shelf COCO non basta (`Zero-Shot` F1 = `2,2%`)**: serve il *fine-tuning* sul dominio drone dall’alto (anche soli `160` frame su 4 video portano subito a `F1 = 25,8%`, `Class Acc = 90,2%`, `30,6 FPS`).
2. **Opzione 1 supera Opzione 2 su quasi tutte le metriche di qualità e velocità**: `IoU≥0.50 F1` quasi **2×** (`9,4%` vs `4,8%`), `Precision` **2,8×** (`44,8%` vs `16,1%`), `Class Acc` **`+36,6 pp`** (`90,2%` vs `53,6%`), `MOTA` (`-4,3%` vs `-132,9%`), errore traiettoria input (`23,2 px` vs `39,2 px`), `Top-20 minADE` (`47,3 px` vs `88,0 px`), e velocità **~96×** (`30,6 FPS` vs `0,3 FPS`).
3. **Quando usare Syn²Pre nel software reale (lezione cruciale):**
   - **Non sovrascrivere** la classe di YOLO quando YOLO è già molto accurato (`94,5%` → `61,8%`!); viceversa, quando il front-end visivo è debole (`Opt2 Full`), la cinematica di Syn²Pre **lo salva** (`53,2% → 61,3%`, `Macro-F1: 34,1% → 55,4%`).
   - Usare `01_trajectory_reasoning` soprattutto per **occlusion infilling `None` (`Occ50`: `Top-20` invariato `47,33 → 47,30 px`!)**, **forecasting multimodale Top-20 interpretabile**, e **audit di contraddizioni `hard=True`**.
   - **Opzione 2** rimane interessante solo in scenari senza GPU/senza reti neurali (dove il movimento `SharpChange` offre già `29,8%` F1 su `little/video0` e `B6` recupera recall statica fino a `4,2%`), purché si risolva la latenza Python di `ConvBBoxRefiner` e la frammentazione del fogliame.
