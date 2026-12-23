# Pure-Syn²Pre Spectral & Harmonic Space Annotation Benchmark — `nexus/video5`

- **Best Configuration by F1:** `pixel_strict_baseline`
- **Constraint Audit:** `100% native synpre BipolarOS` (`verify_no_neural_libraries() == []`)

| Mode | Space / Domain | Precision | Recall | CtrHit | F1 | Mean IoU | Class Acc | MOTA | Tracks | ms/frame | Syn²Pre Ticks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pixel_strict_baseline` | `sharp_diff` | **96.6%** | 16.6% | 17.1% | **28.3%** | 0.451 | **95.5%** | +15.9% | 7 | 661.0 | 28,330 |
| `spectral_fourier_mellin` | `spectral:fourier_mellin` | **83.5%** | 5.5% | 6.2% | **10.2%** | 0.412 | **0.0%** | +4.4% | 5 | 791.0 | 2,320 |
| `spectral_wavelet_scattering` | `spectral:wavelet_scattering` | **92.7%** | 9.2% | 9.8% | **16.8%** | 0.417 | **13.7%** | +8.5% | 5 | 1031.1 | 2,318 |
| `spectral_harmonic_fisher` | `spectral:harmonic_fisher` | **79.6%** | 8.6% | 10.8% | **15.5%** | 0.383 | **31.6%** | +6.4% | 5 | 1067.8 | 2,961 |
| `spectral_harmonic_fisher_chunk256` | `spectral:harmonic_fisher` | **30.9%** | 13.7% | 18.7% | **19.0%** | 0.434 | **31.4%** | -16.9% | 51 | 3787.3 | 17,483 |
