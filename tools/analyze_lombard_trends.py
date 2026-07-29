#!/usr/bin/env python3
"""Continuous-control / monotonicity analysis over existing suite features
(weekly plan §2.4). Pure post-processing: reads synth_features.csv of already
evaluated tags plus real_A/B.csv — no synthesis, no GPU.

Outputs under --out_dir:
  trends_<set>.png/.pdf   dB (40/60/80) vs feature, small multiples,
                          Real + LM+Flow + LM-only + Flow-only
  monotonicity.csv/.md    per (model, set, feature): MonoAcc (real direction),
                          mean per-triplet Spearman rho, step deltas 40->60 and
                          60->80, real step deltas as reference
  per_type_stats.csv      per (model, set, type, feature, db): mean / std

Usage:
  python tools/analyze_lombard_trends.py \
      --suite_dir examples/libritts/cosyvoice3/eval_out/lombard_suite \
      --out_dir   examples/libritts/cosyvoice3/eval_out/lombard_suite/summary_0713
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np

FEATS = ['rms_db', 'f0_mean', 'f0_std', 'centroid', 'hf_ratio', 'dur']
FEAT_LABEL = {'rms_db': 'RMS (dB)', 'f0_mean': 'F0 mean (Hz)', 'f0_std': 'F0 std (Hz)',
              'centroid': 'Spectral centroid (Hz)', 'hf_ratio': 'HF ratio', 'dur': 'Duration (s)'}
DBS = [40, 60, 80]

MODELS = [  # tag dir, label; None tag = real reference
    ('k4_ep98', 'LM-only (K=4)'),
    ('flowonly_ep99', 'Flow-only'),
    ('lmflow_ep99', 'LM K=4 + Flow'),
]
CSV_MODELS = MODELS + [('adapter_ep99', 'LM-only (K=1)'), ('k8_ep78', 'LM-only (K=8)')]

# Okabe-Ito subset (CVD-safe); real reference is black + dashed
STYLE = {
    'Real': dict(color='#000000', ls='--', marker='D', mfc='white'),
    'LM K=4 + Flow': dict(color='#0072B2', ls='-', marker='o'),
    'LM-only (K=4)': dict(color='#D55E00', ls='-', marker='s'),
    'Flow-only': dict(color='#009E73', ls='-', marker='^'),
}


def load_feats(path, from_utt_set=None):
    """csv -> list of dicts with set/id/type/db/spk + feats. Synth utt stem:
    {set}_{id}_{type...}_{db}_{spk}; real csv rows carry no set (caller tags)."""
    rows = []
    for r in csv.DictReader(open(path, encoding='utf-8')):
        db = int(r['db'])
        if db not in DBS:
            continue  # skip none (-1)
        d = dict(id=r['id'], type=r['type'], db=db)
        d['set'] = from_utt_set or r['utt'].split('_', 1)[0]
        d['spk'] = r['utt'].rsplit('_', 1)[1] if from_utt_set is None else 'real'
        for k in FEATS:
            d[k] = float(r[k])
        rows.append(d)
    return rows


def triplets(rows):
    """-> {(set, id, type, spk): {db: {feat: v}}} keeping complete 3-dB sets."""
    tri = defaultdict(dict)
    for r in rows:
        tri[(r['set'], r['id'], r['type'], r['spk'])][r['db']] = r
    return {k: v for k, v in tri.items() if set(v) == set(DBS)}


def spearman3(y):
    """Spearman rho of y against [40,60,80] for exactly 3 points (average
    ranks for ties); None if y is constant (rho undefined)."""
    y = np.asarray(y, dtype=float)
    if np.ptp(y) == 0:
        return None
    ry = np.array([np.mean(np.flatnonzero(np.sort(y) == v)) for v in y])
    rx = np.array([0., 1., 2.])
    if np.ptp(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def per_set_stats(tri, real_sign):
    """-> {(set, feat): dict(mono, rho, d46, d68, mean_by_db)}"""
    out = {}
    by_set = defaultdict(list)
    for k, v in tri.items():
        by_set[k[0]].append(v)
    for s, vs in by_set.items():
        for f in FEATS:
            sign = real_sign.get((s, f), 1)
            seq = np.array([[v[d][f] for d in DBS] for v in vs])
            varying = seq[np.ptp(seq, axis=1) > 0]  # constant triplets (e.g.
            # flow-only dur: tokens reused across conds) carry no trend info
            if len(varying) == 0:
                out[(s, f)] = dict(mono=float('nan'), rho=float('nan'),
                                   d46=0.0, d68=0.0,
                                   mean_by_db={d: float(np.mean(seq[:, i]))
                                               for i, d in enumerate(DBS)})
                continue
            mono = np.mean((sign * (varying[:, 1] - varying[:, 0]) >= 0)
                           & (sign * (varying[:, 2] - varying[:, 1]) >= 0))
            rhos = [r for r in (spearman3(row) for row in varying) if r is not None]
            rho = np.mean(rhos) if rhos else float('nan')
            out[(s, f)] = dict(mono=float(mono), rho=float(rho),
                               d46=float(np.mean(seq[:, 1] - seq[:, 0])),
                               d68=float(np.mean(seq[:, 2] - seq[:, 1])),
                               mean_by_db={d: float(np.mean(seq[:, i])) for i, d in enumerate(DBS)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    real_rows = (load_feats(os.path.join(args.suite_dir, 'real_A.csv'), 'A')
                 + load_feats(os.path.join(args.suite_dir, 'real_B.csv'), 'B'))
    real_tri = triplets(real_rows)
    # real direction sign per (set, feat) from mean 80-40 delta
    real_sign = {}
    for s in ('A', 'B'):
        for f in FEATS:
            ds = [v[80][f] - v[40][f] for k, v in real_tri.items() if k[0] == s]
            real_sign[(s, f)] = 1 if np.mean(ds) > 0 else -1
    real_stats = per_set_stats(real_tri, real_sign)

    model_stats, model_tri = {}, {}
    for tag, label in CSV_MODELS:
        rows = load_feats(os.path.join(args.suite_dir, tag, 'synth_features.csv'))
        model_tri[label] = triplets(rows)
        model_stats[label] = per_set_stats(model_tri[label], real_sign)
        print(f'{label}: {len(model_tri[label])} triplets')

    # ---------------- monotonicity table
    mono_csv = os.path.join(args.out_dir, 'monotonicity.csv')
    with open(mono_csv, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['model', 'set', 'feature', 'mono_acc', 'spearman_rho',
                    'delta_40_60', 'delta_60_80', 'real_delta_40_60', 'real_delta_60_80'])
        for label, st in model_stats.items():
            for (s, f), d in sorted(st.items()):
                r = real_stats[(s, f)]
                w.writerow([label, s, f, f"{d['mono']:.3f}", f"{d['rho']:.3f}",
                            f"{d['d46']:.4g}", f"{d['d68']:.4g}",
                            f"{r['d46']:.4g}", f"{r['d68']:.4g}"])
    print('wrote', mono_csv)

    md = ['# Monotonicity / continuous control (plan §2.4)', '',
          'MonoAcc = fraction of triplets monotonic in the real direction; '
          'rho = mean per-triplet Spearman vs dB (real rho shown for scale); '
          'step deltas are means over triplets.', '']
    for s in ('A', 'B'):
        md += [f'## Set {s}', '',
               '| feature | ' + ' | '.join(l for _, l in CSV_MODELS) + ' | Real |',
               '|---|' + '---:|' * (len(CSV_MODELS) + 1)]
        def cell(d):
            if np.isnan(d['mono']):
                return '—'
            return f'{d["mono"]:.2f} / {d["rho"]:+.2f}'
        for f in FEATS:
            cells = [cell(model_stats[l][(s, f)]) for _, l in CSV_MODELS]
            cells.append(cell(real_stats[(s, f)]))
            md.append(f'| {f} (mono / rho) | ' + ' | '.join(cells) + ' |')
        md.append('')
    mono_md = os.path.join(args.out_dir, 'monotonicity.md')
    open(mono_md, 'w').write('\n'.join(md) + '\n')
    print('wrote', mono_md)

    # ---------------- per (type, db) mean/std
    pt_csv = os.path.join(args.out_dir, 'per_type_stats.csv')
    with open(pt_csv, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['model', 'set', 'type', 'db', 'feature', 'mean', 'std'])
        for label, tri in list(model_tri.items()) + [('Real', real_tri)]:
            agg = defaultdict(list)
            for (s, uid, t, spk), v in tri.items():
                for d in DBS:
                    for f in FEATS:
                        agg[(s, t, d, f)].append(v[d][f])
            for (s, t, d, f), vals in sorted(agg.items()):
                w.writerow([label, s, t, d, f,
                            f'{np.mean(vals):.6g}', f'{np.std(vals):.6g}'])
    print('wrote', pt_csv)

    # ---------------- trend figures (2 sets x 6 features)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#dddddd', 'grid.linewidth': 0.6})
    series = [('Real', real_stats)] + [(l, model_stats[l]) for _, l in MODELS]
    for s in ('A', 'B'):
        fig, axes = plt.subplots(2, 3, figsize=(9, 5.4), constrained_layout=True)
        for ax, f in zip(axes.flat, FEATS):
            for label, st in series:
                m = st[(s, f)]['mean_by_db']
                ax.plot(DBS, [m[d] for d in DBS], label=label, lw=1.6, ms=5,
                        **STYLE[label])
            ax.set_title(FEAT_LABEL[f], fontsize=9)
            ax.set_xticks(DBS)
            ax.set_xlabel('noise level (dB)')
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, 1.08))
        for ext in ('png', 'pdf'):
            p = os.path.join(args.out_dir, f'trends_{s}.{ext}')
            fig.savefig(p, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'wrote trends_{s}.png/.pdf')


if __name__ == '__main__':
    main()
