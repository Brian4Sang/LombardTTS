# CER breakdown: original vs adapter variants (clean synthesis, whisper large-v3)

"Original CosyVoice3" = none condition (frozen backbone, no prefix, zero-init flow adapter; token-level equivalence verified 06-18). Conditioned CER is measured on CLEAN synthesized audio — it tests whether conditioning damages content, not noisy playback (that is noisy_asr/report.md).

## Set A: overall

| model | none (=original) | conditioned (all) | gap | bad>20% none | bad>20% cond |
|---|---:|---:|---:|---:|---:|
| LM-only K=1 | 0.0513 | 0.0113 | -0.0400 | 0.107 | 0.010 |
| LM-only K=4 | 0.0513 | 0.0102 | -0.0411 | 0.107 | 0.008 |
| LM-only K=8 | 0.0513 | 0.0107 | -0.0406 | 0.107 | 0.011 |
| Flow-only | 0.0513 | 0.0286 | -0.0227 | 0.107 | 0.050 |
| LM K=4 + Flow | 0.0513 | 0.0075 | -0.0438 | 0.107 | 0.001 |

## Set B: overall

| model | none (=original) | conditioned (all) | gap | bad>20% none | bad>20% cond |
|---|---:|---:|---:|---:|---:|
| LM-only K=1 | 0.0861 | 0.0428 | -0.0433 | 0.147 | 0.048 |
| LM-only K=4 | 0.0861 | 0.0425 | -0.0436 | 0.147 | 0.051 |
| LM-only K=8 | 0.0861 | 0.0399 | -0.0462 | 0.147 | 0.048 |
| Flow-only | 0.0861 | 0.0712 | -0.0149 | 0.147 | 0.108 |
| LM K=4 + Flow | 0.0861 | 0.0335 | -0.0525 | 0.147 | 0.029 |

## Set B: per condition (rows = type x dB)

| condition | LM-only K=1 | LM-only K=4 | LM-only K=8 | Flow-only | LM K=4 + Flow | original (pooled none) |
|---|---:|---:|---:|---:|---:|---:|
| white_40 | 0.0413 | 0.0356 | 0.0340 | 0.0690 | 0.0292 | 0.0861 |
| white_60 | 0.0447 | 0.0521 | 0.0374 | 0.0688 | 0.0396 | 0.0861 |
| white_80 | 0.0389 | 0.0362 | 0.0308 | 0.0693 | 0.0334 | 0.0861 |
| babble_40 | 0.0472 | 0.0448 | 0.0400 | 0.0671 | 0.0357 | 0.0861 |
| babble_60 | 0.0436 | 0.0404 | 0.0405 | 0.0683 | 0.0317 | 0.0861 |
| babble_80 | 0.0470 | 0.0481 | 0.0353 | 0.0692 | 0.0369 | 0.0861 |
| factory1_40 | 0.0445 | 0.0394 | 0.0506 | 0.0724 | 0.0319 | 0.0861 |
| factory1_60 | 0.0377 | 0.0443 | 0.0520 | 0.0746 | 0.0307 | 0.0861 |
| factory1_80 | 0.0512 | 0.0537 | 0.0499 | 0.0792 | 0.0350 | 0.0861 |
| factory2_40 | 0.0378 | 0.0411 | 0.0413 | 0.0744 | 0.0317 | 0.0861 |
| factory2_60 | 0.0453 | 0.0444 | 0.0439 | 0.0766 | 0.0391 | 0.0861 |
| factory2_80 | 0.0476 | 0.0486 | 0.0424 | 0.0781 | 0.0314 | 0.0861 |
| volvo_40 | 0.0399 | 0.0380 | 0.0372 | 0.0682 | 0.0341 | 0.0861 |
| volvo_60 | 0.0346 | 0.0342 | 0.0301 | 0.0661 | 0.0288 | 0.0861 |
| volvo_80 | 0.0402 | 0.0364 | 0.0330 | 0.0662 | 0.0338 | 0.0861 |

(original pooled none over 2000 utts: mean 0.0861 — sampling varies per tag, per-tag none is in table 1)

## Per dB marginal (conditioned only)

| set | model | 40 dB | 60 dB | 80 dB |
|---|---|---:|---:|---:|
| A | LM-only K=1 | 0.0105 | 0.0116 | 0.0118 |
| A | LM-only K=4 | 0.0092 | 0.0095 | 0.0118 |
| A | LM-only K=8 | 0.0095 | 0.0112 | 0.0114 |
| A | Flow-only | 0.0261 | 0.0294 | 0.0303 |
| A | LM K=4 + Flow | 0.0073 | 0.0076 | 0.0077 |
| B | LM-only K=1 | 0.0421 | 0.0412 | 0.0450 |
| B | LM-only K=4 | 0.0398 | 0.0431 | 0.0446 |
| B | LM-only K=8 | 0.0406 | 0.0408 | 0.0382 |
| B | Flow-only | 0.0702 | 0.0709 | 0.0724 |
| B | LM K=4 + Flow | 0.0325 | 0.0339 | 0.0341 |

