# Lombard suite report: lmflow_ep99


## Set A  (2000 complete triplets, spks=['1021', '1166', 'b1', 'b10'])

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.72 | 0.35 |
| hf_ratio | 0.73 | 0.32 |
| centroid | 0.68 | 0.28 |
| f0_mean | 0.60 | 0.24 |
| f0_std | 0.52 | 0.17 |
| voiced_ratio | 0.58 | 0.21 |
| dur | 0.55 | 0.22 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | +2.287 | +4.242 | 0.56 |
| f0_mean | +2.628 | +6.168 | 0.50 |
| f0_std | -0.1403 | +0.8356 | 2.85 |
| centroid | +78.85 | +119.2 | 0.39 |
| hf_ratio | +0.04724 | +0.06171 | 1.00 |
| voiced_ratio | +0.01431 | +0.0272 | 0.67 |
| dur | +0.08264 | +0.1418 | 0.93 |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0513 | 0.0075 | -0.0438 |
| bad>10% | 0.128 | 0.012 | |
| bad>20% | 0.107 | 0.001 | |

SIM base=0.7048 lombard=0.7777 gap=+0.0729
SIM per spk: 1021=0.774  1166=0.792  b1=0.767  b10=0.759
CER per spk: 1021=0.013  1166=0.009  b1=0.009  b10=0.010

## Set B  (2000 complete triplets, spks=['1021', '1166', 'b1', 'b10'])

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.78 | 0.39 |
| hf_ratio | 0.71 | 0.33 |
| centroid | 0.72 | 0.31 |
| f0_mean | 0.59 | 0.21 |
| f0_std | 0.49 | 0.16 |
| voiced_ratio | 0.61 | 0.23 |
| dur | 0.49 | 0.16 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | +2.7 | +3.209 | 0.84 |
| f0_mean | +2.351 | +3.662 | 0.91 |
| f0_std | -0.729 | +0.04648 | -0.79 |
| centroid | +87.2 | +99.64 | 0.99 |
| hf_ratio | +0.05608 | +0.0537 | 1.18 |
| voiced_ratio | +0.02046 | +0.02409 | 1.91 |
| dur | +0.04728 | +0.0351 | -0.33 |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0861 | 0.0335 | -0.0525 |
| bad>10% | 0.260 | 0.130 | |
| bad>20% | 0.147 | 0.029 | |

SIM base=0.7127 lombard=0.7791 gap=+0.0664
SIM per spk: 1021=0.773  1166=0.798  b1=0.767  b10=0.762
CER per spk: 1021=0.044  1166=0.034  b1=0.035  b10=0.035