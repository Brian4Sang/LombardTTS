#!/usr/bin/env python3
"""Aggregate eval_lombard_suite report.md files into the paper tables.

Parses eval_out/lombard_suite/<model>/report.md for every model listed in
MODELS and produces, under --out_dir:
  - main_results.csv     long format: one row per (model, set, feature/metric)
  - main_table.md        6-model main results table (A / B sets)
  - ablation_k.md        K=1 / 4 / 8 prefix ablation
  - ablation_lm_flow.md  LM-only / Flow-only / LM+Flow ablation

Usage:
  python tools/summarize_lombard_results.py \
      --suite_dir examples/libritts/cosyvoice3/eval_out/lombard_suite \
      --out_dir   examples/libritts/cosyvoice3/eval_out/lombard_suite/summary_0713
"""
import argparse
import csv
import os
import re

# dir name -> paper label (order = table row order)
MODELS = [
    ('adapter_ep99', 'LM-only K=1'),
    ('k4_ep98', 'LM-only K=4'),
    ('k8_ep78', 'LM-only K=8'),
    ('flowonly_ep99', 'Flow-only'),
    ('lmflow_ep99', 'LM K=4 + Flow'),
]
BASE_FROM = 'lmflow_ep99'  # none-condition of the full system == frozen base

FEATS = ['rms_db', 'f0_mean', 'f0_std', 'centroid', 'hf_ratio', 'voiced_ratio', 'dur']
MAIN_FEATS = ['rms_db', 'f0_mean', 'centroid', 'hf_ratio', 'dur']

SET_RE = re.compile(r'^## Set ([AB])')
DIR_ROW_RE = re.compile(r'^\| (\w+) \| ([\d.+-]+) \| ([\d.+-]+) \|$')
DELTA_ROW_RE = re.compile(r'^\| (\w+) \| ([\d.eE+-]+) \| ([\d.eE+-]+) \| ([\d.+-]+) \|$')
METRIC_ROW_RE = re.compile(r'^\| (CER|bad>10%|bad>20%) \| ([\d.]+) \| ([\d.]+) \|')
SIM_RE = re.compile(r'^SIM base=([\d.]+) lombard=([\d.]+) gap=([+\-\d.]+)')


def parse_report(path):
    """-> {set: {'dir': {feat: v}, 'mono': {...}, 'dsyn': {...}, 'dreal': {...},
                 'dratio': {...}, 'cer_base':, 'cer':, 'bad20_base':, 'bad20':,
                 'sim_base':, 'sim':, 'sim_gap':}}"""
    out = {}
    cur = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            m = SET_RE.match(line)
            if m:
                cur = out.setdefault(m.group(1), {k: {} for k in ('dir', 'mono', 'dsyn', 'dreal', 'dratio')})
                continue
            if cur is None:
                continue
            m = DELTA_ROW_RE.match(line)
            if m and m.group(1) in FEATS:
                feat = m.group(1)
                cur['dsyn'][feat] = float(m.group(2))
                cur['dreal'][feat] = float(m.group(3))
                cur['dratio'][feat] = float(m.group(4))
                continue
            m = DIR_ROW_RE.match(line)
            if m and m.group(1) in FEATS:
                cur['dir'][m.group(1)] = float(m.group(2))
                cur['mono'][m.group(1)] = float(m.group(3))
                continue
            m = METRIC_ROW_RE.match(line)
            if m:
                key = {'CER': 'cer', 'bad>10%': 'bad10', 'bad>20%': 'bad20'}[m.group(1)]
                cur[key + '_base'] = float(m.group(2))
                cur[key] = float(m.group(3))
                continue
            m = SIM_RE.match(line)
            if m:
                cur['sim_base'] = float(m.group(1))
                cur['sim'] = float(m.group(2))
                cur['sim_gap'] = float(m.group(3))
    return out


def fmt(v, nd=2):
    return '—' if v is None else f'{v:.{nd}f}'


def model_row(label, rep):
    cells = [label]
    for s in ('A', 'B'):
        r = rep[s]
        cells += [fmt(r['dratio'].get(f)) for f in MAIN_FEATS]
        cells += [fmt(r['dir'].get('rms_db')), fmt(r.get('cer'), 4), fmt(r.get('bad20'), 3),
                  f"{r.get('sim_gap'):+.3f}" if r.get('sim_gap') is not None else '—']
    return '| ' + ' | '.join(cells) + ' |'


def base_row(rep):
    cells = ['Base TTS (none)']
    for s in ('A', 'B'):
        r = rep[s]
        cells += ['—'] * len(MAIN_FEATS)
        cells += ['—', fmt(r.get('cer_base'), 4), fmt(r.get('bad20_base'), 3), '—']
    return '| ' + ' | '.join(cells) + ' |'


def table_header():
    sub = [f'Δr {f}' for f in MAIN_FEATS] + ['Dir rms', 'CER', 'bad>20%', 'SIM gap']
    head = '| Model | ' + ' | '.join([f'A: {c}' for c in sub] + [f'B: {c}' for c in sub]) + ' |'
    align = '|---|' + '---:|' * (2 * len(sub))
    return head + '\n' + align


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    reports = {}
    for d, label in MODELS:
        path = os.path.join(args.suite_dir, d, 'report.md')
        reports[label] = parse_report(path)
        print(f'parsed {path}')

    # ---- long-format CSV
    csv_path = os.path.join(args.out_dir, 'main_results.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'set', 'feature', 'direction', 'monotonic',
                    'delta_syn', 'delta_real', 'delta_ratio'])
        for label, rep in reports.items():
            for s, r in sorted(rep.items()):
                for feat in FEATS:
                    w.writerow([label, s, feat, r['dir'].get(feat), r['mono'].get(feat),
                                r['dsyn'].get(feat), r['dreal'].get(feat), r['dratio'].get(feat)])
                for k in ('cer_base', 'cer', 'bad10_base', 'bad10', 'bad20_base', 'bad20',
                          'sim_base', 'sim', 'sim_gap'):
                    w.writerow([label, s, k, '', '', '', '', r.get(k)])
    print(f'wrote {csv_path}')

    base_label = dict(MODELS)[BASE_FROM]

    def write_table(fname, title, labels, note=''):
        lines = [f'# {title}', '']
        if note:
            lines += [note, '']
        lines.append(table_header())
        lines.append(base_row(reports[base_label]))
        for lb in labels:
            lines.append(model_row(lb, reports[lb]))
        path = os.path.join(args.out_dir, fname)
        with open(path, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        print(f'wrote {path}')

    all_labels = [lb for _, lb in MODELS]
    write_table('main_table.md', 'Main results (A = instruction, B = read)', all_labels,
                note=f'Base row = none condition of {BASE_FROM} (frozen base; '
                     'none is identity for both adapters). '
                     'Δr = Delta_ratio vs real Lombard (80−40 dB); Dir rms = direction accuracy.')
    write_table('ablation_k.md', 'K-prefix ablation (LM-only)',
                ['LM-only K=1', 'LM-only K=4', 'LM-only K=8'])
    write_table('ablation_lm_flow.md', 'LM / Flow ablation',
                ['LM-only K=4', 'Flow-only', 'LM K=4 + Flow'])


if __name__ == '__main__':
    main()
