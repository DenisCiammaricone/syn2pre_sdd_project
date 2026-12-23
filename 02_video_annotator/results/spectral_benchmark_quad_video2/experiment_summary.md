# Pure-Syn²Pre Spectral & Harmonic Space Annotation Benchmark — `quad/video2`

- **Best Configuration by F1:** `spectral_wavelet_scattering_chunk128`
- **Constraint Audit:** `100% native synpre BipolarOS` (`verify_no_neural_libraries() == []`)

| Mode | Space / Domain | Precision | Recall | CtrHit | F1 | Mean IoU | Class Acc | MOTA | Tracks | ms/frame | Syn²Pre Ticks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pixel_whole_frame_baseline` | `sharp_diff` | **0.0%** | 0.0% | 0.0% | **0.0%** | 0.000 | **0.0%** | +0.0% | 0 | 498.5 | 8,872 |
| `pixel_chunk128_baseline` | `raw_rgb` | **46.4%** | 10.0% | 10.2% | **16.4%** | 0.481 | **74.5%** | -1.7% | 10 | 991.8 | 217,354 |
| `spectral_fourier_mellin_chunk128` | `spectral:fourier_mellin` | **30.4%** | 22.8% | 26.9% | **26.1%** | 0.515 | **0.2%** | -29.9% | 32 | 3647.8 | 37,333 |
| `spectral_wavelet_scattering_chunk128` | `spectral:wavelet_scattering` | **39.2%** | 20.0% | 19.8% | **26.5%** | 0.481 | **0.0%** | -11.3% | 22 | 9456.5 | 35,593 |
| `spectral_harmonic_fisher_chunk128` | `spectral:harmonic_fisher` | **5.6%** | 30.7% | 39.1% | **9.5%** | 0.504 | **7.0%** | -486.8% | 186 | 12163.8 | 49,327 |
