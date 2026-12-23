# Syn²Pre SDD Video Annotator (100% Pure `synpre`, Zero Neural Networks)

Pipeline completa **Video grezzo → `annotations.txt` (formato esatto SDD a 10 colonne) → Video Annotato** progettata per sperimentare sia su **oggetti in movimento** sia su **oggetti fermi** (auto parcheggiate, pedoni fermi, cart immobili), utilizzando **esclusivamente** il kernel nativo `synpre` (`BipolarOS`, `Core`, `Instruction`, `Core.execute`, `Core.choose`, `synpre.primitives.adapt`, e opzionalmente plasticità LF3 `Core.acquire_observation`).

**Nessuna rete neurale** (`PyTorch`, `TensorFlow`, `YOLO`, `scikit-learn`, ecc.) viene importata o usata: ogni run verifica automaticamente l'assenza di librerie neurali e registra `Core.ticks` e `Core.audit`.

---

## Architettura

```text
progetti/sdd_video_annotator/
├── README.md
├── requirements.txt
├── educate.py                 # Educa visual_bank + visual_detector + kinematic_tracker da SDD
├── annotate_video.py          # Video grezzo -> annotations.txt (SDD) + video annotato
├── evaluate.py                # Valuta annotations.txt vs GT (All / Moving / Stationary / Occluded / Per-Class)
├── run_experiments.py         # Confronto riproducibile motion vs single_frame vs hybrid
├── visualize_results.py       # Viewer interattivo (OpenCV desktop + Web UI) video + box + category
├── annotator_gui.py           # GUI desktop Tkinter con riproduzione video + slider α anti-movimenti bruschi
├── src/
│   ├── sharp_change.py        # Tensore di cambiamento sharp su 3 frame [S_rgb, S_edge, S_coh] + allineamento sub-pixel
│   ├── abruptness.py          # Indice di bruscheria B in [0,1] (Accel+Spike+Turn+Scale) e filtro α
│   ├── syn2pre_bridge.py      # Bridge al kernel nativo synpre (Core 3 LF3) + audit
│   ├── sdd_format.py          # Parser/writer esatto SDD 10 colonne + discovery + motion classifier
│   ├── video_io.py            # Reader/Writer multi-backend (.mov/.mp4/.gif/.npz/frames) + renderer PIL
│   ├── visual_features.py     # Banco filtri Conv2D bipolare + Patch Bank appreso (100% live BipolarOS)
│   ├── syn2pre_models.py      # visual_detector (cls+bg+bbox refiner) + kinematic_tracker + NMS via Core.choose
│   ├── proposals.py           # 3 motori sensoriali non-neurali: motion, single_frame, hybrid
│   ├── tracker.py             # Tracker multi-oggetto guidato da Syn²Pre (occlusioni, exit, static re-verify)
│   ├── pipeline.py            # Orchestrazione educate_from_sdd() e annotate_video()
│   ├── evaluation.py          # Metriche Detection & Tracking separate per Moving vs Stationary
│   └── synthetic_sdd.py       # Generatore sintetico SDD (moving + stationary + occlusioni) per test offline
└── tests/
    └── test_pipeline.py       # Suite test unitari e di integrazione
```

### Le 3 Modalità Sperimentali (Oggetti Fermi vs In Movimento)
1. **`--mode motion`**: stima dello sfondo mediano (+ stabilizzazione traslazionale FFT del jitter del drone) + blob di foreground → verifica/classificazione/raffinamento box via `Syn2Pre`. Veloce e preciso sugli oggetti in movimento, ma ignora gli oggetti completamente fermi.
2. **`--mode single_frame`**: **zero informazione temporale** per la detection. Saliency multi-scala *center-vs-surround* su singolo frame (immagini integrali $O(HW)$) → verifica, classificazione e raffinamento box via `Syn2Pre` (con coordinate di moto passate come `None` e marginalizzate analiticamente dal kernel!) → NMS via `Core.choose`. Rileva sia **oggetti fermi** sia **oggetti in movimento**.
3. **`--mode hybrid`** *(consigliata)*: combina proposte `motion` a ogni frame con scansioni `single_frame` periodiche sulle regioni non coperte + re-verifica mirata via `Syn2Pre` delle tracce stazionarie attive. Rileva e traccia **entrambi** (fermi e in movimento) mantenendo tempi rapidi.

---

## Utilizzo

### 1. Test immediato (prima che finisca il download di SDD)
```powershell
# Eseguire la suite di test (verifica formato SDD, compat & LF3, moving vs stationary, zero neural libs)
python -m unittest discover -s progetti\sdd_video_annotator\tests -v

# Esperimento completo sintetico (genera dataset con oggetti fermi + in movimento + occlusione albero)
python progetti\sdd_video_annotator\run_experiments.py --synthetic
```

### 2. Su Stanford Drone Dataset reale (appena termina il download)
> **Nota per file `.mov` / `.mp4` su Windows:** se `cv2` e `ffmpeg` non sono ancora installati nel tuo ambiente Python, installa una sola dipendenza di I/O video (non neurale):
> ```powershell
> pip install opencv-python
> ```
> *(oppure `pip install imageio-ffmpeg`)*.

```powershell
# A. Educare il modello 100% Syn²Pre su alcuni video di training SDD (escludendo i 17 video test TrajNet)
python progetti\sdd_video_annotator\educate.py `
    --sdd-root "PERCORSO\stanford-drone-dataset" `
    --exclude-trajnet-test `
    --max-videos 6 `
    --output progetti\sdd_video_annotator\checkpoints\sdd_real.json

# B. Annotare un singolo video SDD (genera annotations.txt + video annotato .mp4)
python progetti\sdd_video_annotator\annotate_video.py `
    --video "PERCORSO\stanford-drone-dataset\videos\little\video0\video.mov" `
    --model progetti\sdd_video_annotator\checkpoints\sdd_real.json `
    --output-dir progetti\sdd_video_annotator\results\little_video0_hybrid `
    --mode hybrid `
    --frame-stride 3 `
    --gt-annotations "PERCORSO\stanford-drone-dataset\annotations\little\video0\annotations.txt"

# C. Esperimento comparativo completo: motion vs single_frame vs hybrid su video reale SDD
python progetti\sdd_video_annotator\run_experiments.py `
    --sdd-root "PERCORSO\stanford-drone-dataset" `
    --test-video little/video0 `
    --frame-stride 3 `
    --max-frames 100
```
