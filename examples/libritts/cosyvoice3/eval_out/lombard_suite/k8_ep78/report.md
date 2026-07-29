# Lombard suite report: k8_ep78


## Set A  (2000 complete triplets, spks=['1021', '1166', 'b1', 'b10'])

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.48 | 0.20 |
| hf_ratio | 0.61 | 0.23 |
| centroid | 0.57 | 0.22 |
| f0_mean | 0.50 | 0.17 |
| f0_std | 0.50 | 0.15 |
| voiced_ratio | 0.58 | 0.21 |
| dur | 0.46 | 0.18 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | -0.02713 | +4.242 | -0.01 |
| f0_mean | -0.3804 | +6.168 | -0.10 |
| f0_std | -0.3416 | +0.8356 | -0.02 |
| centroid | +28.64 | +119.2 | 0.07 |
| hf_ratio | +0.017 | +0.06171 | 0.39 |
| voiced_ratio | +0.01534 | +0.0272 | 0.70 |
| dur | +0.0416 | +0.1418 | -1.28 |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0513 | 0.0107 | -0.0406 |
| bad>10% | 0.128 | 0.018 | |
| bad>20% | 0.107 | 0.011 | |

SIM base=0.7048 lombard=0.7721 gap=+0.0673
SIM per spk: 1021=0.785  1166=0.794  b1=0.745  b10=0.747
CER per spk: 1021=0.026  1166=0.008  b1=0.009  b10=0.010

## Set B  (2000 complete triplets, spks=['1021', '1166', 'b1', 'b10'])

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.57 | 0.22 |
| hf_ratio | 0.61 | 0.22 |
| centroid | 0.61 | 0.22 |
| f0_mean | 0.52 | 0.17 |
| f0_std | 0.50 | 0.17 |
| voiced_ratio | 0.60 | 0.23 |
| dur | 0.44 | 0.16 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | +0.6186 | +3.209 | 0.21 |
| f0_mean | +0.6472 | +3.662 | 0.24 |
| f0_std | -0.1325 | +0.04648 | 1.01 |
| centroid | +32.54 | +99.64 | 0.29 |
| hf_ratio | +0.01979 | +0.0537 | 0.43 |
| voiced_ratio | +0.01742 | +0.02409 | 1.56 |
| dur | +0.08168 | +0.0351 | -1.45 |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0861 | 0.0399 | -0.0462 |
| bad>10% | 0.260 | 0.150 | |
| bad>20% | 0.147 | 0.048 | |

SIM base=0.7127 lombard=0.7799 gap=+0.0672
SIM per spk: 1021=0.789  1166=0.799  b1=0.755  b10=0.760
CER per spk: 1021=0.071  1166=0.033  b1=0.033  b10=0.034