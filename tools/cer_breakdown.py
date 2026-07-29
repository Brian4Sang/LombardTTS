#!/usr/bin/env python3
"""CER breakdown: original model vs adapter variants, clean overall and per
(noise type x dB) condition. Pure re-aggregation of existing suite outputs
(manifest*.csv + asr*.csv) — no synthesis, no GPU.

"Original" = the none condition (frozen backbone + no prefix + zero-init flow
adapter ≡ stock CosyVoice3; token-level equivalence verified 06-18).

Usage:
  python tools/cer_breakdown.py \
      --out examples/libritts/cosyvoice3/eval_out/lombard_suite/summary_0713/cer_breakdown.md
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lombard_suite import SUITE_DIR, TYPES, DBS  # noqa: E402

MODELS = [
    ('adapter_ep99', 'LM-only K=1'),
    ('k4_ep98', 'LM-only K=4'),
    ('k8_ep78', 'LM-only K=8'),
    ('flowonly_ep99', 'Flow-only'),
    ('lmflow_ep99', 'LM K=4 + Flow'),
]


def load(tag):
    d = os.path.join(SUITE_DIR, tag)
    meta = {}
    for f in sorted(glob.glob(os.path.join(d, 'manifest*.csv'))):
        for r in csv.DictReader(open(f, encoding='utf-8')):
            meta[r['utt']] = (r['set'], r['type'], int(r['db']))
    cer = {}
    for f in glob.glob(os.path.join(d, 'asr*.csv')):
        for r in csv.DictReader(open(f, encoding='utf-8')):
            if r['utt'] in meta:
                cer[r['utt']] = float(r['cer'])
    return meta, cer


def agg(vals):
    if not vals:
        return '—'
    return f'{np.mean(vals):.4f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    data = {label: load(tag) for tag, label in MODELS}

    md = ['# CER breakdown: original vs adapter variants (clean synthesis, whisper large-v3)',
          '', '"Original CosyVoice3" = none condition (frozen backbone, no prefix, '
          'zero-init flow adapter; token-level equivalence verified 06-18). '
          'Conditioned CER is measured on CLEAN synthesized audio — it tests '
          'whether conditioning damages content, not noisy playback '
          '(that is noisy_asr/report.md).', '']

    # ---- table 1: overall per set
    for s in ('A', 'B'):
        md += [f'## Set {s}: overall', '',
               '| model | none (=original) | conditioned (all) | gap | bad>20% none | bad>20% cond |',
               '|---|---:|---:|---:|---:|---:|']
        for _, label in MODELS:
            meta, cer = data[label]
            none = [c for u, c in cer.items() if meta[u][0] == s and meta[u][1] == 'none']
            cond = [c for u, c in cer.items() if meta[u][0] == s and meta[u][1] != 'none']
            if not none and not cond:
                continue
            gap = (f'{np.mean(cond)-np.mean(none):+.4f}' if none and cond else '—')
            b_n = f'{np.mean([c > .2 for c in none]):.3f}' if none else '—'
            b_c = f'{np.mean([c > .2 for c in cond]):.3f}' if cond else '—'
            md.append(f'| {label} | {agg(none)} | {agg(cond)} | {gap} | {b_n} | {b_c} |')
        md.append('')

    # ---- table 2: per (type x db) for the main model + original, set B
    md += ['## Set B: per condition (rows = type x dB)', '',
           '| condition | ' + ' | '.join(l for _, l in MODELS) + ' | original (pooled none) |',
           '|---|' + '---:|' * (len(MODELS) + 1)]
    pooled_none = [c for _, label in MODELS for u, c in data[label][1].items()
                   if data[label][0][u][0] == 'B' and data[label][0][u][1] == 'none']
    for t in TYPES:
        for db in DBS:
            cells = []
            for _, label in MODELS:
                meta, cer = data[label]
                v = [c for u, c in cer.items() if meta[u] == ('B', t, db)]
                cells.append(agg(v))
            md.append(f'| {t}_{db} | ' + ' | '.join(cells) + f' | {agg(pooled_none)} |')
    md += ['', f'(original pooled none over {len(pooled_none)} utts: '
           f'mean {np.mean(pooled_none):.4f} — sampling varies per tag, '
           'per-tag none is in table 1)', '']

    # ---- table 3: per dB (marginal over types), both sets
    md += ['## Per dB marginal (conditioned only)', '',
           '| set | model | 40 dB | 60 dB | 80 dB |', '|---|---|---:|---:|---:|']
    for s in ('A', 'B'):
        for _, label in MODELS:
            meta, cer = data[label]
            row = [s, label]
            for db in DBS:
                v = [c for u, c in cer.items()
                     if meta[u][0] == s and meta[u][1] != 'none' and meta[u][2] == db]
                row.append(agg(v))
            if row[2] != '—' or row[3] != '—':
                md.append('| ' + ' | '.join(row) + ' |')
    md.append('')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('->', args.out)


if __name__ == '__main__':
    main()
