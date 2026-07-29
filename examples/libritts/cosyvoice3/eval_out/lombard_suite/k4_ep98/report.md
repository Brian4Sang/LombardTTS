# Lombard suite report: k4_ep98


## Set A  (2000 complete triplets, spks=['1021', '1166', 'b1', 'b10'])

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.67 | 0.29 |
| hf_ratio | 0.74 | 0.32 |
| centroid | 0.67 | 0.30 |
| f0_mean | 0.59 | 0.23 |
| f0_std | 0.51 | 0.18 |
| voiced_ratio | 0.59 | 0.21 |
| dur | 0.55 | 0.22 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | +1.452 | +4.242 | 0.36 |
| f0_mean | +2.531 | +6.168 | 0.46 |
| f0_std | +0.5744 | +0.8356 | 1.63 |
| centroid | +75.72 | +119.2 | 0.32 |
| hf_ratio | +0.04121 | +0.06171 | 0.89 |
| voiced_ratio | +0.01693 | +0.0272 | 0.76 |
| dur | +0.08264 | +0.1418 | 0.93 |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0513 | 0.0102 | -0.0411 |
| bad>10% | 0.128 | 0.019 | |
| bad>20% | 0.107 | 0.008 | |

SIM base=0.7048 lombard=0.7828 gap=+0.0780
SIM per spk: 1021=0.797  1166=0.794  b1=0.762  b10=0.759
CER per spk: 1021=0.023  1166=0.008  b1=0.009  b10=0.010

## Set B  (2000 complete triplets, spks=['1021', '1166', 'b1', 'b10'])

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.71 | 0.33 |
| hf_ratio | 0.73 | 0.33 |
| centroid | 0.74 | 0.35 |
| f0_mean | 0.58 | 0.18 |
| f0_std | 0.52 | 0.19 |
| voiced_ratio | 0.62 | 0.25 |
| dur | 0.49 | 0.16 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | +1.723 | +3.209 | 0.54 |
| f0_mean | +1.812 | +3.662 | 0.75 |
| f0_std | +0.1731 | +0.04648 | 1.34 |
| centroid | +80.51 | +99.64 | 0.90 |
| hf_ratio | +0.04793 | +0.0537 | 0.97 |
| voiced_ratio | +0.02239 | +0.02409 | 2.09 |
| dur | +0.04728 | +0.0351 | -0.33 |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0861 | 0.0425 | -0.0436 |
| bad>10% | 0.260 | 0.158 | |
| bad>20% | 0.147 | 0.051 | |

SIM base=0.7127 lombard=0.7832 gap=+0.0705
SIM per spk: 1021=0.795  1166=0.799  b1=0.760  b10=0.761
CER per spk: 1021=0.073  1166=0.037  b1=0.035  b10=0.036