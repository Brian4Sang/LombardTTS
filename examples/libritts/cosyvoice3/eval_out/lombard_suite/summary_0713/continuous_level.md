# Continuous level control (9 levels, 40..80 step 5, set B, 20 texts x 4 spks)

Trained on {40,60,80} only. rho = per-utterance Spearman vs level; Mono = fully monotonic fraction; Viol = adjacent-step violation rate; Smooth = |2nd diff| / range (lower better); Betw = intermediate levels inside their anchor interval.

## cont9_k4 / seen noise

| feature | rho | Mono | Viol | Smooth | Betw |
|---|---:|---:|---:|---:|---:|
| rms_db | +0.20 | 0.00 | 0.47 | 0.53 | 0.32 |
| f0_mean | +0.04 | 0.00 | 0.48 | 0.64 | 0.35 |
| f0_std | -0.00 | 0.00 | 0.49 | 0.66 | 0.34 |
| centroid | +0.22 | 0.00 | 0.48 | 0.58 | 0.30 |
| hf_ratio | +0.23 | 0.00 | 0.49 | 0.62 | 0.32 |
| dur | +0.10 | 0.00 | 0.45 | 0.61 | 0.37 |

## cont9_k4 / unseen noise

| feature | rho | Mono | Viol | Smooth | Betw |
|---|---:|---:|---:|---:|---:|
| rms_db | +0.16 | 0.00 | 0.49 | 0.66 | 0.34 |
| f0_mean | +0.09 | 0.00 | 0.48 | 0.66 | 0.39 |
| f0_std | +0.04 | 0.00 | 0.49 | 0.64 | 0.36 |
| centroid | +0.11 | 0.00 | 0.48 | 0.65 | 0.35 |
| hf_ratio | +0.10 | 0.00 | 0.48 | 0.66 | 0.36 |
| dur | -0.01 | 0.00 | 0.49 | 0.64 | 0.41 |

## cont9_lmflow / seen noise

| feature | rho | Mono | Viol | Smooth | Betw |
|---|---:|---:|---:|---:|---:|
| rms_db | +0.25 | 0.00 | 0.47 | 0.52 | 0.34 |
| f0_mean | +0.08 | 0.00 | 0.49 | 0.64 | 0.32 |
| f0_std | -0.02 | 0.00 | 0.50 | 0.65 | 0.33 |
| centroid | +0.22 | 0.00 | 0.49 | 0.60 | 0.32 |
| hf_ratio | +0.22 | 0.00 | 0.49 | 0.63 | 0.33 |
| dur | +0.10 | 0.00 | 0.45 | 0.61 | 0.37 |

## cont9_lmflow / unseen noise

| feature | rho | Mono | Viol | Smooth | Betw |
|---|---:|---:|---:|---:|---:|
| rms_db | +0.22 | 0.00 | 0.50 | 0.67 | 0.35 |
| f0_mean | +0.10 | 0.00 | 0.47 | 0.66 | 0.35 |
| f0_std | -0.03 | 0.00 | 0.50 | 0.65 | 0.33 |
| centroid | +0.12 | 0.00 | 0.47 | 0.63 | 0.38 |
| hf_ratio | +0.13 | 0.00 | 0.47 | 0.66 | 0.36 |
| dur | -0.01 | 0.00 | 0.49 | 0.64 | 0.41 |

