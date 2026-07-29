# Lombard suite report: adapter_ep99


## Set A  (2000 complete triplets, spks=['1021', '1166', 'b1', 'b10'])

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.65 | 0.25 |
| hf_ratio | 0.71 | 0.26 |
| centroid | 0.62 | 0.24 |
| f0_mean | 0.58 | 0.21 |
| f0_std | 0.49 | 0.16 |
| voiced_ratio | 0.60 | 0.23 |
| dur | 0.51 | 0.20 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | +1.382 | +4.242 | 0.37 |
| f0_mean | +2.482 | +6.168 | 0.49 |
| f0_std | +0.7874 | +0.8356 | -0.61 |
| centroid | +68.99 | +119.2 | 0.24 |
| hf_ratio | +0.03683 | +0.06171 | 0.93 |
| voiced_ratio | +0.01943 | +0.0272 | 0.92 |
| dur | +0.02448 | +0.1418 | -0.23 |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0513 | 0.0113 | -0.0400 |
| bad>10% | 0.128 | 0.019 | |
| bad>20% | 0.107 | 0.010 | |

SIM base=0.7048 lombard=0.7770 gap=+0.0721
SIM per spk: 1021=0.790  1166=0.790  b1=0.755  b10=0.755
CER per spk: 1021=0.024  1166=0.009  b1=0.010  b10=0.011

## Set B  (2000 complete triplets, spks=['1021', '1166', 'b1', 'b10'])

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.67 | 0.27 |
| hf_ratio | 0.67 | 0.27 |
| centroid | 0.69 | 0.27 |
| f0_mean | 0.58 | 0.21 |
| f0_std | 0.51 | 0.17 |
| voiced_ratio | 0.60 | 0.24 |
| dur | 0.45 | 0.14 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | +1.45 | +3.209 | 0.47 |
| f0_mean | +2.189 | +3.662 | 0.84 |
| f0_std | +0.333 | +0.04648 | 1.20 |
| centroid | +61.11 | +99.64 | 0.59 |
| hf_ratio | +0.0376 | +0.0537 | 0.72 |
| voiced_ratio | +0.02083 | +0.02409 | 1.76 |
| dur | +0.0692 | +0.0351 | -1.10 |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0861 | 0.0428 | -0.0433 |
| bad>10% | 0.260 | 0.160 | |
| bad>20% | 0.147 | 0.048 | |

SIM base=0.7127 lombard=0.7839 gap=+0.0712
SIM per spk: 1021=0.793  1166=0.798  b1=0.762  b10=0.763
CER per spk: 1021=0.073  1166=0.038  b1=0.034  b10=0.037