# Lombard suite report: spkood_lmflow_ep99


## Set B  (1000 complete triplets, spks=['tianqing', 'zhihao'])

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.77 | 0.42 |
| hf_ratio | 0.64 | 0.28 |
| centroid | 0.63 | 0.26 |
| f0_mean | 0.53 | 0.20 |
| f0_std | 0.52 | 0.17 |
| voiced_ratio | 0.59 | 0.23 |
| dur | 0.49 | 0.16 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | +2.239 | +3.209 | 0.70 |
| f0_mean | +1.163 | +3.662 | 0.62 |
| f0_std | -0.2461 | +0.04648 | 2.36 |
| centroid | +45.4 | +99.64 | 0.56 |
| hf_ratio | +0.02746 | +0.0537 | 0.66 |
| voiced_ratio | +0.01892 | +0.02409 | 1.78 |
| dur | +0.04728 | +0.0351 | -0.33 |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0369 | 0.0320 | -0.0049 |
| bad>10% | 0.130 | 0.126 | |
| bad>20% | 0.020 | 0.023 | |

SIM base=0.7005 lombard=0.6336 gap=-0.0669
SIM per spk: tianqing=0.629  zhihao=0.647
CER per spk: tianqing=0.031  zhihao=0.033