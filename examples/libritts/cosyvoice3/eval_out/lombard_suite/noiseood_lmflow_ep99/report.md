# Lombard suite report: noiseood_lmflow_ep99


## Set B  (7200 complete triplets, spks=['1021', '1166', 'tianqing', 'zhihao'])

Types without real reference: ['DKITCHEN_9', 'DLIVING_9', 'DWASHING_9', 'NFIELD_3', 'NPARK_5', 'NRIVER_3', 'OHALLWAY_2', 'OMEETING_5', 'OOFFICE_9', 'PCAFETER_5', 'PRESTO_5', 'PSTATION_5', 'SCAFE_9', 'SPSQUARE_9', 'STRAFFIC_5', 'TBUS_9', 'TCAR_5', 'TMETRO_9'] — Direction/Mono judged by set-mean prior sign; they are EXCLUDED from Delta_ratio (no matched reference).

| feature | Direction (matches real sign) | Monotonic (in real direction) |
|---|---:|---:|
| rms_db | 0.63 | 0.26 |
| hf_ratio | 0.58 | 0.22 |
| centroid | 0.58 | 0.21 |
| f0_mean | 0.51 | 0.17 |
| f0_std | 0.49 | 0.16 |
| voiced_ratio | 0.52 | 0.19 |
| dur | 0.52 | 0.21 |

| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |
|---|---:|---:|---:|
| rms_db | +1.134 | +3.209 | nan |
| f0_mean | +0.3044 | +3.662 | nan |
| f0_std | -0.2256 | +0.04648 | nan |
| centroid | +23.74 | +99.64 | nan |
| hf_ratio | +0.01364 | +0.0537 | nan |
| voiced_ratio | +0.006069 | +0.02409 | nan |
| dur | +0.06358 | +0.0351 | nan |

| metric | base(none) | lombard | gap |
|---|---:|---:|---:|
| CER | 0.0666 | 0.0335 | -0.0332 |
| bad>10% | 0.207 | 0.134 | |
| bad>20% | 0.098 | 0.028 | |

SIM base=0.7263 lombard=0.7196 gap=-0.0067
SIM per spk: 1021=0.778  1166=0.807  tianqing=0.646  zhihao=0.648
CER per spk: 1021=0.039  1166=0.033  tianqing=0.032  zhihao=0.032