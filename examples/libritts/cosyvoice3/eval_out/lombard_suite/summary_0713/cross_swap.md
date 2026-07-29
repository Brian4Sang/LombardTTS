# LLM-Flow cross-swap (2x2, set B, 20 texts x 5 types x 2 spks)

LM eff = (LM80-LM40) mean over flow settings; Flow eff = (fl80-fl40) mean over LM settings; both = 80/80-40/40; inter = interaction term. share = |eff| / (|LM eff|+|Flow eff|).

| feature | LM eff | Flow eff | both | inter | LM share | Flow share |
|---|---:|---:|---:|---:|---:|---:|
| rms_db | +2.073 | +0.7887 | +2.861 | +0.001322 | 0.72 | 0.28 |
| f0_mean | +1.694 | -0.02176 | +1.673 | +1.064 | 0.99 | 0.01 |
| f0_std | +0.254 | -0.5098 | -0.2559 | +0.1391 | 0.33 | 0.67 |
| centroid | +89.86 | +3.535 | +93.4 | -0.8383 | 0.96 | 0.04 |
| hf_ratio | +0.05446 | +0.001615 | +0.05607 | +0.0001091 | 0.97 | 0.03 |
| dur | +0.1336 | +0 | +0.1336 | +0 | 1.00 | 0.00 |
