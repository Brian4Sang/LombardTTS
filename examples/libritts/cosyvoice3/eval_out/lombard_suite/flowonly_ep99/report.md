# Lombard suite report: flowonly_ep99


## Set A  (2000 complete triplets, spks=['1021', '1166', 'b1', 'b10'])

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.78 | 0.74 |
| hf_ratio | 0.69 | 0.47 |
| centroid | 0.64 | 0.47 |
| f0_mean | 0.45 | 0.17 |
| f0_std | 0.50 | 0.17 |
| voiced_ratio | 0.47 | 0.20 |
| dur | 0.00 | 1.00 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | +0.8546 | +4.242 | 0.21 |
| f0_mean | -0.3652 | +6.168 | -0.05 |
| f0_std | -0.2068 | +0.8356 | 0.02 |
| centroid | +5.291 | +119.2 | 0.07 |
| hf_ratio | +0.003418 | +0.06171 | 0.10 |
| voiced_ratio | -0.0009834 | +0.0272 | -0.03 |
| dur | +0 | +0.1418 | 0.00 |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0513 | 0.0286 | -0.0227 |
| bad>10% | 0.128 | 0.063 | |
| bad>20% | 0.107 | 0.050 | |

SIM base=0.7048 lombard=0.7047 gap=-0.0001
SIM per spk: 1021=0.704  1166=0.762  b1=0.679  b10=0.674
CER per spk: 1021=0.059  1166=0.007  b1=0.028  b10=0.025

## Set B  (2000 complete triplets, spks=['1021', '1166', 'b1', 'b10'])

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.79 | 0.74 |
| hf_ratio | 0.72 | 0.51 |
| centroid | 0.66 | 0.49 |
| f0_mean | 0.45 | 0.16 |
| f0_std | 0.51 | 0.18 |
| voiced_ratio | 0.46 | 0.17 |
| dur | 0.00 | 1.00 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | +0.8344 | +3.209 | 0.25 |
| f0_mean | -0.3925 | +3.662 | -0.13 |
| f0_std | -0.4341 | +0.04648 | 0.40 |
| centroid | +8.401 | +99.64 | 0.12 |
| hf_ratio | +0.00573 | +0.0537 | 0.15 |
| voiced_ratio | -0.002056 | +0.02409 | -0.18 |
| dur | +0 | +0.0351 | 0.00 |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0861 | 0.0712 | -0.0149 |
| bad>10% | 0.260 | 0.237 | |
| bad>20% | 0.147 | 0.108 | |

SIM base=0.7127 lombard=0.7170 gap=+0.0043
SIM per spk: 1021=0.718  1166=0.778  b1=0.686  b10=0.685
CER per spk: 1021=0.124  1166=0.045  b1=0.065  b10=0.055