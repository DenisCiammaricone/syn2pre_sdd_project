# Pure-Syn²Pre Color-Invariant Preprocessing Benchmark

## A. Controlled Synthetic Unseen-Color & Isoluminant Stress Test

| Preprocessor | Seen Obj-F1 | Seen Cls | Unseen Vivid F1 | Unseen Vivid Cls | OOD E Ratio | Isoluminant F1 | Isoluminant Cls |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw_rgb` | 100.0% | 100.0% | **97.0%** | 50.0% | 475.83x | **62.9%** | 77.1% |
| `luma_clahe` | 100.0% | 100.0% | **90.9%** | 72.9% | 126.33x | **0.0%** | 60.4% |
| `retinex_gray_world` | 100.0% | 100.0% | **100.0%** | 52.1% | 296.87x | **87.1%** | 91.7% |
| `opponent_invariant` | 100.0% | 100.0% | **99.0%** | 20.8% | 233.01x | **100.0%** | 22.9% |
| `canonical_struct` | 100.0% | 100.0% | **100.0%** | 100.0% | 179.49x | **100.0%** | 97.9% |
| `lab_chroma_invariant` | 100.0% | 100.0% | **99.0%** | 27.1% | 206.36x | **99.0%** | 31.2% |

## B. Real SDD Crop-Level Recognition Under Unseen Colors (`little/video0`)

| Preprocessor | Orig F1 | Hue+120° F1 (E_rat) | Swap GBR F1 (E_rat) | Cool Tint F1 (E_rat) | Gamma Dark F1 (E_rat) |
|---|---:|---:|---:|---:|---:|
| `raw_rgb` | 69.0% | **67.0%** (1.00x) | **67.6%** (0.97x) | **26.0%** (4.27x) | **61.3%** (1.38x) |
| `luma_clahe` | 69.1% | **69.4%** (0.99x) | **69.1%** (1.00x) | **70.3%** (0.97x) | **62.5%** (1.11x) |
| `retinex_gray_world` | 65.4% | **64.1%** (0.99x) | **63.8%** (0.96x) | **62.3%** (1.14x) | **63.9%** (2.22x) |
| `opponent_invariant` | 74.8% | **75.0%** (1.00x) | **74.8%** (1.00x) | **70.8%** (1.51x) | **71.9%** (1.21x) |
| `canonical_struct` | 77.1% | **76.3%** (1.00x) | **77.1%** (1.00x) | **76.2%** (0.97x) | **75.6%** (1.05x) |

## C. Real SDD Full Parallel Chunked Video Annotation (`128x128` chunks -> `annotations.txt`)

| Preprocessor | Perturbation | Precision | Recall | CtrHit | F1 | IoU | Cls Acc | Tracks | ms/frame |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_rgb` | `none` | 2.5% | 42.3% | 57.9% | **4.7%** | 0.385 | 55.1% | 485 | 7100.4 |
| `raw_rgb` | `hue_shift_120` | 2.1% | 40.7% | 59.4% | **4.1%** | 0.373 | 44.3% | 525 | 8536.8 |
| `raw_rgb` | `cool_tint` | 1.8% | 30.1% | 67.2% | **3.4%** | 0.432 | 52.1% | 486 | 6750.8 |
| `luma_clahe` | `none` | 1.4% | 33.4% | 55.0% | **2.7%** | 0.397 | 23.9% | 547 | 17063.6 |
| `luma_clahe` | `hue_shift_120` | 1.5% | 36.9% | 59.5% | **3.0%** | 0.401 | 33.9% | 575 | 17600.4 |
| `luma_clahe` | `cool_tint` | 1.1% | 26.3% | 53.6% | **2.1%** | 0.404 | 48.3% | 542 | 20188.1 |
| `retinex_gray_world` | `none` | 2.1% | 39.8% | 49.1% | **4.1%** | 0.389 | 25.3% | 471 | 12590.0 |
| `retinex_gray_world` | `hue_shift_120` | 1.6% | 30.9% | 43.3% | **3.0%** | 0.385 | 20.0% | 511 | 13994.3 |
| `retinex_gray_world` | `cool_tint` | 2.1% | 36.0% | 45.8% | **3.9%** | 0.381 | 26.7% | 488 | 11855.1 |
| `opponent_invariant` | `none` | 1.8% | 36.3% | 60.3% | **3.5%** | 0.358 | 25.0% | 519 | 13554.2 |
| `opponent_invariant` | `hue_shift_120` | 2.0% | 38.8% | 61.3% | **3.8%** | 0.368 | 42.6% | 519 | 13080.5 |
| `opponent_invariant` | `cool_tint` | 1.6% | 33.5% | 52.4% | **3.0%** | 0.364 | 50.4% | 550 | 12868.6 |
| `canonical_struct` | `none` | 2.3% | 32.6% | 59.8% | **4.3%** | 0.343 | 18.7% | 462 | 6752.2 |
| `canonical_struct` | `hue_shift_120` | 2.5% | 34.0% | 56.7% | **4.6%** | 0.351 | 19.5% | 446 | 7028.4 |
| `canonical_struct` | `cool_tint` | 2.6% | 36.9% | 56.4% | **4.8%** | 0.351 | 17.4% | 422 | 6890.1 |
