# Pure-Syn²Pre Chunk-Based Object Recognition Benchmark — `quad/video2`

- **Model:** `H:\MachineLearning\Syn2Pre_Core3_LF3\progetti\sdd_video_annotator\checkpoints\sdd_real_sharp_strict.json` (`input_domain=sharp_diff`, `preprocess=raw_rgb`)
- **Frames:** `start=0`, `stride=5`, `max_frames=30`
- **Best Chunk Config:** `chunk_128_stitched`

## 1. Chunk Size & Smart Stitching Comparison (`IoU >= 0.30`)

| Config | Chunks/Frame | Active/Fr | Stitched | Precision | Recall | CtrHit | F1 | IoU | Cls Acc | MOTA | Tracks | ms/frame | Syn2Pre Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `whole_frame_strict` | 1 | 1.0 | 0 | **0.0%** | 0.0% | 0.0% | **0.0%** | 0.000 | 0.0% | +0.0% | 0 | 761.5 | 8,872 |
| `chunk_32_nostitch` | 3,735 | 240.0 | 0 | **8.6%** | 2.2% | 6.8% | **3.6%** | 0.336 | 78.3% | -21.9% | 18 | 1262.8 | 377,313 |
| `chunk_32_stitched` | 3,735 | 240.0 | 45 | **20.6%** | 4.3% | 6.3% | **7.2%** | 0.409 | 95.5% | -12.5% | 12 | 1294.7 | 378,812 |
| `chunk_64_nostitch` | 943 | 240.0 | 0 | **40.3%** | 9.9% | 12.3% | **15.9%** | 0.435 | 73.4% | -5.2% | 14 | 1230.2 | 371,049 |
| `chunk_64_stitched` | 943 | 240.0 | 41 | **40.2%** | 7.9% | 9.3% | **13.2%** | 0.468 | 73.5% | -4.0% | 8 | 1261.6 | 372,390 |
| `chunk_96_stitched` | 420 | 235.7 | 60 | **45.1%** | 8.5% | 9.6% | **14.4%** | 0.498 | 86.3% | -1.9% | 8 | 1196.8 | 302,560 |
| `chunk_128_stitched` | 231 | 146.4 | 23 | **46.4%** | 10.0% | 10.2% | **16.4%** | 0.481 | 74.5% | -1.7% | 10 | 1019.3 | 217,354 |
| `chunk_256_stitched` | 60 | 50.3 | 31 | **51.2%** | 8.5% | 8.9% | **14.6%** | 0.498 | 70.9% | +0.4% | 7 | 1237.5 | 109,228 |
| `chunk_64_128_multi` | 1,174 | 240.0 | 80 | **42.9%** | 7.1% | 7.7% | **12.2%** | 0.525 | 83.5% | -2.3% | 8 | 1518.8 | 470,943 |

## 2. Parallel vs Sequential Chunk Scanning (`64x64` chunks)

| Backend | Workers | Pool Startup (s) | Scan ms/frame | Speedup vs Seq | F1 | Precision | Recall | Syn2Pre Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sequential` | 1 | 0.00 | **3292.6** | **1.00x** | 16.6% | 50.2% | 9.9% | 252,142 |
| `thread` | 8 | 0.00 | **4457.7** | **0.74x** | 16.6% | 50.2% | 9.9% | 252,142 |
| `process` | 8 | 0.00 | **1338.3** | **2.46x** | 16.6% | 50.2% | 9.9% | 252,142 |
