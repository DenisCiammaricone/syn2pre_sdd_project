# Pure-Syn²Pre Chunk-Based Object Recognition Benchmark — `little/video0`

- **Model:** `H:\MachineLearning\Syn2Pre_Core3_LF3\progetti\sdd_video_annotator\checkpoints\sdd_real_sharp_strict.json` (`input_domain=sharp_diff`, `preprocess=raw_rgb`)
- **Frames:** `start=0`, `stride=5`, `max_frames=25`
- **Best Chunk Config:** `chunk_256_stitched`

## 1. Chunk Size & Smart Stitching Comparison (`IoU >= 0.30`)

| Config | Chunks/Frame | Active/Fr | Stitched | Precision | Recall | CtrHit | F1 | IoU | Cls Acc | MOTA | Tracks | ms/frame | Syn2Pre Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `whole_frame_strict` | 1 | 1.0 | 0 | **39.4%** | 35.4% | 52.6% | **37.3%** | 0.364 | 57.3% | -19.5% | 16 | 1251.6 | 15,023 |
| `chunk_32_nostitch` | 4,956 | 240.0 | 0 | **0.4%** | 4.3% | 83.9% | **0.7%** | 0.347 | 100.0% | -1126.0% | 388 | 6673.8 | 303,017 |
| `chunk_32_stitched` | 4,956 | 240.0 | 864 | **6.3%** | 40.3% | 83.6% | **10.9%** | 0.396 | 54.9% | -559.3% | 186 | 2171.5 | 322,237 |
| `chunk_64_nostitch` | 1,260 | 240.0 | 0 | **7.8%** | 60.9% | 86.5% | **13.8%** | 0.449 | 66.6% | -667.3% | 233 | 2759.2 | 461,200 |
| `chunk_64_stitched` | 1,260 | 240.0 | 469 | **11.9%** | 47.4% | 56.4% | **19.1%** | 0.415 | 48.6% | -305.4% | 120 | 1989.7 | 472,225 |
| `chunk_96_stitched` | 560 | 240.0 | 379 | **15.7%** | 43.6% | 48.3% | **23.1%** | 0.402 | 15.5% | -191.5% | 101 | 1695.2 | 555,322 |
| `chunk_128_stitched` | 315 | 240.0 | 332 | **23.6%** | 43.1% | 46.0% | **30.5%** | 0.376 | 26.0% | -96.2% | 69 | 1781.6 | 567,660 |
| `chunk_256_stitched` | 88 | 87.9 | 251 | **34.5%** | 45.8% | 48.4% | **39.4%** | 0.387 | 44.5% | -41.3% | 54 | 1276.2 | 215,317 |
| `chunk_64_128_multi` | 1,575 | 240.0 | 411 | **15.8%** | 39.4% | 41.4% | **22.6%** | 0.372 | 56.2% | -170.3% | 107 | 1800.6 | 476,748 |
