#!/usr/bin/env python3
"""Noise level x type variance decomposition (next-priorities doc §6).

For each acoustic feature, decompose the variance of the synthesized response
across conditions into level / type / interaction / residual components, per
(text, speaker) cell — the full factorial grid already exists in the suite
outputs, so this needs no new synthesis.

For each (id, spk): y[type, db] (5x3 seen or 18x3 DEMAND). Two-way ANOVA-style
decomposition on the cell means:
  SS_level = T * sum_d (m_d - m)^2
  SS_type  = D * sum_t (m_t - m)^2
  SS_inter = sum_td (y_td - m_t - m_d + m)^2
Shares are averaged over (id, spk) cells.

Also reports per-type level-response slope for the failure analysis (e.g.
TBUS): mean Δ(80-40) rms per type vs that type's spectral stats.

Usage:
  python tools/analyze_variance_decomp.py \
      --tags lmflow_ep99 noiseood_lmflow_ep99 \
      --out  examples/libritts/cosyvoice3/eval_out/lombard_suite/summary_0713/variance_decomp.md
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lombard_suite import SUITE_DIR  # noqa: E402

FEATS = ['rms_db', 'f0_mean', 'f0_std', 'centroid', 'hf_ratio', 'dur']
DBS = [40, 60, 80]


def load(tag):
    d = os.path.join(SUITE_DIR, tag)
    meta = {}
    for f in sorted(glob.glob(os.path.join(d, 'manifest*.csv'))):
        for r in csv.DictReader(open(f, encoding='utf-8')):
            if r['type'] != 'none' and r.get('set', 'B') == 'B':
                meta[r['utt']] = (r['id'], r['type'], int(r['db']), r['spk'])
    feats = {}
    for r in csv.DictReader(open(os.path.join(d, 'synth_features.csv'), encoding='utf-8')):
        if r['utt'] in meta:
            feats[r['utt']] = {k: float(r[k]) for k in FEATS}
    cells = defaultdict(dict)
    for u, (uid, t, db, spk) in meta.items():
        if u in feats:
            cells[(uid, spk)][(t, db)] = feats[u]
    return cells


def decomp(cells, feat):
    shares = []
    for grid in cells.values():
        types = sorted({t for t, _ in grid})
        if any((t, d) not in grid for t in types for d in DBS) or len(types) < 2:
            continue
        y = np.array([[grid[(t, d)][feat] for d in DBS] for t in types])  # (T, D)
        m = y.mean()
        mt = y.mean(axis=1)
        md = y.mean(axis=0)
        ss_l = len(types) * np.sum((md - m) ** 2)
        ss_t = len(DBS) * np.sum((mt - m) ** 2)
        ss_i = np.sum((y - mt[:, None] - md[None, :] + m) ** 2)
        tot = ss_l + ss_t + ss_i + 1e-12
        shares.append((ss_l / tot, ss_t / tot, ss_i / tot))
    return np.mean(shares, axis=0) if shares else (np.nan,) * 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', default=['lmflow_ep99', 'noiseood_lmflow_ep99'])
    ap.add_argument('--out', default=os.path.join(SUITE_DIR, 'summary_0713/variance_decomp.md'))
    args = ap.parse_args()

    md = ['# Level x type variance decomposition (set B, per (text, spk) grid)', '',
          'Share of condition-response variance explained by noise LEVEL vs '
          'noise TYPE vs their interaction (two-way decomposition on cell '
          'values; residual folded into interaction).', '']
    for tag in args.tags:
        cells = load(tag)
        md += [f'## {tag} ({len(cells)} grids)', '',
               '| feature | level | type | interaction |', '|---|---:|---:|---:|']
        for f in FEATS:
            l, t, i = decomp(cells, f)
            md.append(f'| {f} | {l:.2f} | {t:.2f} | {i:.2f} |')
        md.append('')

        # per-type level slope (failure analysis, e.g. TBUS)
        slope = defaultdict(list)
        for grid in cells.values():
            for (t, d), v in grid.items():
                pass
            types = sorted({t for t, _ in grid})
            for t in types:
                if all((t, d) in grid for d in DBS):
                    slope[t].append(grid[(t, 80)]['rms_db'] - grid[(t, 40)]['rms_db'])
        md += ['| type | rms Δ(80-40) mean | std |', '|---|---:|---:|']
        for t in sorted(slope, key=lambda x: np.mean(slope[x])):
            md.append(f'| {t} | {np.mean(slope[t]):+.2f} | {np.std(slope[t]):.2f} |')
        md.append('')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('->', args.out)


if __name__ == '__main__':
    main()
