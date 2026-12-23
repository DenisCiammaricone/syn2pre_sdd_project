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
