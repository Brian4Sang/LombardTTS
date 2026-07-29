# Noisy ASR intelligibility (set B, db=80 conds, spk 1021)

CER under mixed noise (same type as conditioning). norm = speech RMS-normalized to 0.05 before mixing.

## orig

| model | 0 dB | -5 dB | -10 dB | -15 dB |
|---|---:|---:|---:|---:|
| base | 0.1864 | 0.4769 | 0.7084 | 0.8419 |
| lm_only | 0.1106 | 0.3004 | 0.6096 | 0.7906 |
| flow_only | 0.2154 | 0.5284 | 0.7107 | 0.8088 |
| lm_flow | 0.1251 | 0.3256 | 0.6187 | 0.8166 |
| real | 0.2091 | 0.4645 | 0.7894 | 0.9340 |

## norm

| model | 0 dB | -5 dB | -10 dB | -15 dB |
|---|---:|---:|---:|---:|
| base | 0.1812 | 0.4735 | 0.7095 | 0.8425 |
| lm_only | 0.0997 | 0.2953 | 0.6057 | 0.7910 |
| flow_only | 0.2070 | 0.5328 | 0.7115 | 0.8090 |
| lm_flow | 0.1183 | 0.3242 | 0.6197 | 0.8175 |
| real | 0.1863 | 0.6326 | 0.9355 | 0.9504 |

