#!/usr/bin/env python3
"""OOD generalization report (weekly plan §2.2): slices suite outputs into the
2x2 (speaker x noise) table plus a noise-domain-distance breakdown.

Cells / data sources (all set B = text-OOD by construction):
  In-domain    : --indomain_tag  (seen spks, seen 5 noise types)
  Speaker-OOD  : --spkood_tag    (unseen spks, seen noise) [+ b1/b10 slice of
                 the in-domain tag, reported separately]
  Noise-OOD    : --noiseood_tag, seen spks, DEMAND types
  Joint-OOD    : --noiseood_tag, unseen spks, DEMAND types

Noise-domain distance groups over the DEMAND types:
  near-OOD  = unseen recordings of seen-like categories (multi-talker ~ babble,
              car interior ~ volvo)
  far-OOD   = categories with no training analogue

Direction/Mono for DEMAND types use the B-set mean real delta sign (prior);
Delta_ratio is only reported for seen noise types (matched real reference).

Usage:
  python tools/ood_report.py --out summary_0713/ood_report.md
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITE = os.path.join(REPO, 'examples/libritts/cosyvoice3/eval_out/lombard_suite')

FEATS = ['rms_db', 'f0_mean', 'f0_std', 'centroid', 'hf_ratio', 'dur']
DBS = [40, 60, 80]
SEEN_SPKS = ['1021', '1166']
B_UNSEEN_SPKS = ['b1', 'b10']
NEW_UNSEEN_SPKS = ['tianqing', 'zhihao']

NEAR_OOD = ['PCAFETER_5', 'PRESTO_5', 'SCAFE_9', 'OMEETING_5', 'TCAR_5']
FAR_OOD = ['DKITCHEN_9', 'DLIVING_9', 'DWASHING_9', 'NFIELD_3', 'NPARK_5',
           'NRIVER_3', 'OHALLWAY_2', 'OOFFICE_9', 'PSTATION_5', 'SPSQUARE_9',
           'STRAFFIC_5', 'TBUS_9', 'TMETRO_9']


def load_tag(tag):
    """-> utt2meta with feats/cer/sim merged in."""
    d = os.path.join(SUITE, tag)
    rows = []
    for f in sorted(glob.glob(os.path.join(d, 'manifest*.csv'))):
        rows += list(csv.DictReader(open(f, encoding='utf-8')))
    utt2 = {r['utt']: dict(id=r['id'], type=r['type'], db=int(r['db']),
                           spk=r['spk'], set=r['set']) for r in rows}
    for r in csv.DictReader(open(os.path.join(d, 'synth_features.csv'), encoding='utf-8')):
        if r['utt'] in utt2:
            for k in FEATS:
                utt2[r['utt']][k] = float(r[k])
    for f in glob.glob(os.path.join(d, 'asr*.csv')):
        for r in csv.DictReader(open(f, encoding='utf-8')):
            if r['utt'] in utt2:
                utt2[r['utt']]['cer'] = float(r['cer'])
    simf = os.path.join(d, 'sim.csv')
    if os.path.exists(simf):
        for r in csv.DictReader(open(simf)):
            if r['utt'] in utt2:
                utt2[r['utt']]['sim'] = float(r['sim'])
    return utt2


def cell_stats(utt2, spks, types, ref_sign, real_deltas=None):
    """Aggregate one (speaker-group x noise-group) cell."""
    sel = {u: m for u, m in utt2.items()
           if m['set'] == 'B' and m['spk'] in spks}
    cond = {u: m for u, m in sel.items() if m['type'] in types}
    none = {u: m for u, m in sel.items() if m['type'] == 'none'}
    tri = defaultdict(dict)
    for u, m in cond.items():
        if FEATS[0] in m:
            tri[(m['id'], m['type'], m['spk'])][m['db']] = m
    tri = {k: v for k, v in tri.items() if set(v) == set(DBS)}
    out = dict(n_triplets=len(tri))
    for f in FEATS:
        sign = ref_sign[f]
        ds = [v[80][f] - v[40][f] for v in tri.values()]
        if not ds:
            continue
        seq = np.array([[v[d][f] for d in DBS] for v in tri.values()])
        varying = seq[np.ptp(seq, axis=1) > 0]
        out[f'{f}_delta'] = float(np.mean(ds))
        out[f'{f}_dir'] = float(np.mean([sign * d > 0 for d in ds]))
        out[f'{f}_mono'] = (float(np.mean((sign * (varying[:, 1] - varying[:, 0]) >= 0)
                                          & (sign * (varying[:, 2] - varying[:, 1]) >= 0)))
                            if len(varying) else float('nan'))
        if real_deltas:  # matched reference -> ratio (per-type mean)
            ratios = []
            for t in types:
                if t not in real_deltas or abs(real_deltas[t][f]) < 1e-9:
                    continue
                tds = [v[80][f] - v[40][f] for (uid, tt, s), v in tri.items() if tt == t]
                if tds:
                    ratios.append(np.mean(tds) / real_deltas[t][f])
            if ratios:
                out[f'{f}_ratio'] = float(np.mean(ratios))
    for name, grp in (('cond', cond), ('none', none)):
        cers = [m['cer'] for m in grp.values() if 'cer' in m]
        sims = [m['sim'] for m in grp.values() if 'sim' in m]
        if cers:
            out[f'cer_{name}'] = float(np.mean(cers))
            out[f'bad20_{name}'] = float(np.mean([c > .2 for c in cers]))
        if sims:
            out[f'sim_{name}'] = float(np.mean(sims))
    return out


def fmt(v, nd=2, plus=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '—'
    return f'{v:+.{nd}f}' if plus else f'{v:.{nd}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--indomain_tag', default='lmflow_ep99')
    ap.add_argument('--spkood_tag', default='spkood_lmflow_ep99')
    ap.add_argument('--noiseood_tag', default='noiseood_lmflow_ep99')
    ap.add_argument('--out', default=os.path.join(SUITE, 'summary_0713/ood_report.md'))
    args = ap.parse_args()

    real = json.load(open(os.path.join(SUITE, 'real_deltas.json')))['B']
    seen_types = sorted(real)
    # B-set prior sign per feature = sign of mean real delta over seen types
    ref_sign = {f: (1 if np.mean([real[t][f] for t in real]) > 0 else -1)
                for f in FEATS}

    indom = load_tag(args.indomain_tag)
    spkood = load_tag(args.spkood_tag)
    noiseood = load_tag(args.noiseood_tag)

    cells = [
        ('In-domain (seen spk, seen noise)',
         cell_stats(indom, SEEN_SPKS, seen_types, ref_sign, real)),
        ('Speaker-OOD (b1/b10, seen noise)',
         cell_stats(indom, B_UNSEEN_SPKS, seen_types, ref_sign, real)),
        ('Speaker-OOD (tianqing/zhihao, seen noise)',
         cell_stats(spkood, NEW_UNSEEN_SPKS, seen_types, ref_sign, real)),
        ('Noise-OOD near (seen spk)',
         cell_stats(noiseood, SEEN_SPKS, NEAR_OOD, ref_sign)),
        ('Noise-OOD far (seen spk)',
         cell_stats(noiseood, SEEN_SPKS, FAR_OOD, ref_sign)),
        ('Joint-OOD near (unseen spk)',
         cell_stats(noiseood, NEW_UNSEEN_SPKS, NEAR_OOD, ref_sign)),
        ('Joint-OOD far (unseen spk)',
         cell_stats(noiseood, NEW_UNSEEN_SPKS, FAR_OOD, ref_sign)),
    ]

    md = ['# OOD generalization (set B; text-OOD everywhere by construction)', '',
          'Direction/Mono vs B-set real sign (per-type real sign for seen noise, '
          'set-mean prior for DEMAND). Delta_ratio only where a matched real '
          'reference exists (seen noise). CER/SIM: cond = noise-conditioned, '
          'none = same slice unconditioned.', '']
    hdr = ['cell', 'n_tri', 'rms Δ', 'rms dir', 'rms ratio', 'f0 Δ', 'f0 dir',
           'f0 ratio', 'centroid Δ', 'centroid dir', 'hf Δ', 'hf dir',
           'CER cond', 'CER none', 'bad20 cond', 'SIM cond', 'SIM none']
    md.append('| ' + ' | '.join(hdr) + ' |')
    md.append('|---|' + '---:|' * (len(hdr) - 1))
    for name, c in cells:
        md.append('| ' + ' | '.join([
            name, str(c['n_triplets']),
            fmt(c.get('rms_db_delta'), 2, True), fmt(c.get('rms_db_dir')),
            fmt(c.get('rms_db_ratio')),
            fmt(c.get('f0_mean_delta'), 2, True), fmt(c.get('f0_mean_dir')),
            fmt(c.get('f0_mean_ratio')),
            fmt(c.get('centroid_delta'), 1, True), fmt(c.get('centroid_dir')),
            fmt(c.get('hf_ratio_delta'), 4, True), fmt(c.get('hf_ratio_dir')),
            fmt(c.get('cer_cond'), 4), fmt(c.get('cer_none'), 4),
            fmt(c.get('bad20_cond'), 3),
            fmt(c.get('sim_cond'), 3), fmt(c.get('sim_none'), 3),
        ]) + ' |')

    # per-DEMAND-type breakdown (seen spks): delta + prior-direction per type
    md += ['', '## Per DEMAND type (seen spks, set B)', '',
           '| type | group | n_tri | rms Δ | rms dir | f0 Δ | centroid Δ | hf Δ | CER |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for t in NEAR_OOD + FAR_OOD:
        c = cell_stats(noiseood, SEEN_SPKS, [t], ref_sign)
        grp = 'near' if t in NEAR_OOD else 'far'
        md.append(f"| {t} | {grp} | {c['n_triplets']} | "
                  f"{fmt(c.get('rms_db_delta'), 2, True)} | {fmt(c.get('rms_db_dir'))} | "
                  f"{fmt(c.get('f0_mean_delta'), 2, True)} | "
                  f"{fmt(c.get('centroid_delta'), 1, True)} | "
                  f"{fmt(c.get('hf_ratio_delta'), 4, True)} | "
                  f"{fmt(c.get('cer_cond'), 4)} |")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('->', args.out)


if __name__ == '__main__':
    main()
