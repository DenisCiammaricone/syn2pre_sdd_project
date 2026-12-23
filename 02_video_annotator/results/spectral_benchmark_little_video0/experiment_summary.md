# Pure-Syn²Pre Spectral & Harmonic Space Annotation Benchmark — `little/video0`

- **Best Configuration by F1:** `pixel_chunk256_raw_cool_tint`
- **Constraint Audit:** `100% native synpre BipolarOS` (`verify_no_neural_libraries() == []`)

| Mode | Space / Domain | Precision | Recall | CtrHit | F1 | Mean IoU | Class Acc | MOTA | Tracks | ms/frame | Syn²Pre Ticks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pixel_strict_baseline` | `sharp_diff` | **32.4%** | 30.2% | 46.7% | **31.3%** | 0.355 | **50.5%** | -33.3% | 21 | 760.8 | 22,502 |
| `pixel_chunk256_baseline` | `raw_rgb` | **32.6%** | 43.5% | 46.0% | **37.3%** | 0.384 | **46.6%** | -46.5% | 66 | 1344.2 | 303,460 |
| `spectral_fourier_mellin` | `spectral:fourier_mellin` | **40.4%** | 2.1% | 4.3% | **4.0%** | 0.348 | **0.0%** | -1.0% | 4 | 1161.3 | 1,750 |
| `spectral_wavelet_scattering` | `spectral:wavelet_scattering` | **41.5%** | 2.5% | 4.5% | **4.7%** | 0.384 | **46.9%** | -1.0% | 3 | 1156.4 | 1,570 |
| `spectral_harmonic_fisher` | `spectral:harmonic_fisher` | **30.7%** | 3.0% | 5.6% | **5.5%** | 0.396 | **10.2%** | -3.8% | 7 | 1172.6 | 1,779 |
| `spectral_harmonic_fisher_chunk256` | `spectral:harmonic_fisher` | **21.3%** | 17.0% | 25.1% | **18.9%** | 0.442 | **2.4%** | -46.0% | 50 | 5433.3 | 22,391 |
| `pixel_chunk256_raw_normal` | `raw_rgb` | **32.7%** | 45.9% | 51.6% | **38.2%** | 0.392 | **34.2%** | -48.7% | 77 | 1316.5 | 308,823 |
| `pixel_chunk256_raw_cool_tint` | `raw_rgb` | **32.9%** | 45.9% | 47.5% | **38.4%** | 0.392 | **33.7%** | -47.9% | 76 | 1478.7 | 305,431 |
| `spectral_harmonic_fisher_cool_tint` | `spectral:harmonic_fisher` | **21.9%** | 2.6% | 4.3% | **4.7%** | 0.470 | **3.9%** | -6.8% | 7 | 1431.5 | 1,673 |
| `pixel_chunk256_raw_hue120` | `raw_rgb` | **30.0%** | 42.4% | 46.4% | **35.1%** | 0.396 | **34.1%** | -57.1% | 73 | 1722.6 | 308,727 |
| `spectral_harmonic_fisher_hue120` | `spectral:harmonic_fisher` | **29.5%** | 3.5% | 5.5% | **6.3%** | 0.417 | **77.1%** | -5.0% | 7 | 1749.6 | 1,766 |
