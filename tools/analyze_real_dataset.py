#!/usr/bin/env python3
"""Quality/trend analysis of the SELF-RECORDED Lombard datasets
(stage1_instruction + stage1_read), independent of any TTS model.

For every id the corpus has a parallel 40/60/80 dB triplet (same text, same
speaker, one noise type). Per triplet we compute the acoustic features and
check whether they follow the expected Lombard trend; per (set x noise type)
we report the population trend, the fraction of conforming triplets, and
export the violating triplets (with wav paths) for listening.

Trend reference: the population direction = sign of the mean Δ(80-40) within
each (set, type) — reported in the tables so "the trend" is explicit. The
canonical Lombard prior (rms/f0/centroid/hf/voiced/dur all ↑) is shown next
to it for comparison.

Outputs under --out_dir:
  features_<set>.csv        per-utterance feature cache (resumable)
  triplet_deltas_<set>.csv  per-triplet Δ(60-40), Δ(80-60), Δ(80-40) all feats
  outliers_<set>.csv        rms-inverted triplets, most severe first, with the
                            3 wav paths + other feature deltas
  report.md                 per (set x type) trend + consistency tables,
                            gender breakdown, violation counts

Usage:
  python tools/analyze_real_dataset.py \
      --out_dir examples/libritts/cosyvoice3/eval_out/real_dataset_analysis
"""
import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_noise_features import FEAT_KEYS  # noqa: E402
from eval_lombard_suite import _feat_job  # noqa: E402

SETS = {
    'instruction': '/data2/niushihao/datasets/lombard/stage1_wav',
    'read': '/data2/niushihao/datasets/lombard/stage1_read_wav',
}
STEM_RE = re.compile(r'^(\d+)_([a-z0-9]+)_(\d+)db_([MF])_[\d.]+_[\d.]+$')
DBS = [40, 60, 80]
FEATS = ['rms_db', 'f0_mean', 'f0_std', 'centroid', 'hf_ratio', 'voiced_ratio', 'dur']
CANON = {f: +1 for f in FEATS}  # canonical Lombard prior: everything rises


def scan(wav_dir):
    """-> {(id, type, db): (stem, path, gender)} keeping complete triplets."""
    utts = {}
    by_id = defaultdict(set)
    for p in glob.glob(os.path.join(wav_dir, '*.wav')):
        stem = os.path.splitext(os.path.basename(p))[0]
        m = STEM_RE.match(stem)
        if not m:
            continue
        uid, ntype, db, gender = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        utts[(uid, ntype, db)] = (stem, p, gender)
        by_id[(uid, ntype)].add(db)
    keep = {k for k, dbs in by_id.items() if dbs >= set(DBS)}
    return {k: v for k, v in utts.items() if (k[0], k[1]) in keep}


def extract(utts, cache_csv, workers):
    cache = {}
    if os.path.exists(cache_csv):
        for r in csv.DictReader(open(cache_csv, encoding='utf-8')):
            cache[r['stem']] = {k: float(r[k]) for k in FEAT_KEYS}
    todo = [(stem, path) for (stem, path, g) in utts.values() if stem not in cache]
    if todo:
        print(f'extracting {len(todo)} wavs ...', flush=True)
        n = 0
        with ProcessPoolExecutor(workers) as ex, \
                open(cache_csv, 'a' if cache else 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            if not cache:
                w.writerow(['stem'] + FEAT_KEYS)
            for stem, f in ex.map(_feat_job, todo, chunksize=8):
                if f is not None:
                    cache[stem] = f
                    w.writerow([stem] + [f'{f[k]:.6g}' for k in FEAT_KEYS])
                n += 1
                if n % 2000 == 0:
                    fh.flush()
                    print(f'  {n}/{len(todo)}', flush=True)
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--flat_db', type=float, default=0.5,
                    help='|Δrms| below this counts as flat, not inverted')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    md = ['# 自录 Lombard 数据集趋势体检（instruction / read）', '',
          f'趋势判据 = 该 (集, 噪声类型) 内全体三元组 Δ(80-40) 均值的符号（表中列出）。'
          f'canonical Lombard 先验 = 全部特征随 dB 上升。'
          f'rms 反转 = Δ(80-40) 与趋势反向且 |Δ| ≥ {args.flat_db} dB。', '']

    for set_name, wav_dir in SETS.items():
        utts = scan(wav_dir)
        ids = {(k[0], k[1]) for k in utts}
        genders = {k[:2]: v[2] for k, v in utts.items()}
        print(f'[{set_name}] {len(utts)} utts, {len(ids)} complete triplets')
        cache = extract(utts, os.path.join(args.out_dir, f'features_{set_name}.csv'),
                        args.workers)

        # triplets
        tri = {}
        for (uid, ntype) in ids:
            try:
                tri[(uid, ntype)] = {d: cache[utts[(uid, ntype, d)][0]] for d in DBS}
            except KeyError:
                continue

        # per-triplet deltas -> csv
        dcsv = os.path.join(args.out_dir, f'triplet_deltas_{set_name}.csv')
        with open(dcsv, 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(['id', 'type', 'gender'] +
                       [f'{f}_{a}' for f in FEATS for a in ('d46', 'd68', 'd48')])
            for (uid, ntype), v in sorted(tri.items()):
                row = [uid, ntype, genders[(uid, ntype)]]
                for f in FEATS:
                    row += [f'{v[60][f]-v[40][f]:.5g}', f'{v[80][f]-v[60][f]:.5g}',
                            f'{v[80][f]-v[40][f]:.5g}']
                w.writerow(row)

        # trend sign per (type, feat) from population mean
        types = sorted({t for (_, t) in tri})
        trend = {}
        for t in types:
            for f in FEATS:
                ds = [v[80][f] - v[40][f] for (u, tt), v in tri.items() if tt == t]
                trend[(t, f)] = 1 if np.mean(ds) > 0 else -1

        md += [f'## {set_name}（{len(tri)} 个完整三元组）', '']
        # table 1: population delta + direction consistency per type
        md += ['### 各噪声类型：均值 Δ(40→80) 与逐三元组方向一致率', '',
               '| type | n | ' + ' | '.join(f'{f} Δ / 一致率' for f in FEATS) + ' |',
               '|---|---:|' + '---:|' * len(FEATS)]
        for t in types:
            sub = {k: v for k, v in tri.items() if k[1] == t}
            cells = [t, str(len(sub))]
            for f in FEATS:
                ds = np.array([v[80][f] - v[40][f] for v in sub.values()])
                s = trend[(t, f)]
                hit = np.mean(np.sign(ds) == s)
                arrow = '↑' if s > 0 else '↓'
                cells.append(f'{np.mean(ds):+.3g}{arrow} / {hit:.2f}')
            md.append('| ' + ' | '.join(cells) + ' |')
        md.append('')

        # table 2: overall + gender + monotonic (canonical core feats)
        core = ['rms_db', 'f0_mean', 'centroid', 'hf_ratio']
        md += ['### 总体一致性（按 canonical 先验：特征随 dB 上升）', '',
               '| slice | n | ' + ' | '.join(f'{f} dir/mono' for f in core) + ' |',
               '|---|---:|' + '---:|' * len(core)]
        slices = [('all', lambda k: True),
                  ('F', lambda k: genders[k] == 'F'),
                  ('M', lambda k: genders[k] == 'M')]
        for name, pred in slices:
            sub = {k: v for k, v in tri.items() if pred(k)}
            cells = [name, str(len(sub))]
            for f in core:
                d48 = np.array([v[80][f] - v[40][f] for v in sub.values()])
                d46 = np.array([v[60][f] - v[40][f] for v in sub.values()])
                d68 = np.array([v[80][f] - v[60][f] for v in sub.values()])
                cells.append(f'{np.mean(d48 > 0):.2f}/'
                             f'{np.mean((d46 >= 0) & (d68 >= 0)):.2f}')
            md.append('| ' + ' | '.join(cells) + ' |')
        md.append('')

        # outliers: rms inverted (against per-type trend, beyond flat threshold)
        rows = []
        for (uid, ntype), v in tri.items():
            d = v[80]['rms_db'] - v[40]['rms_db']
            s = trend[(ntype, 'rms_db')]
            if s * d < -args.flat_db:
                rows.append((abs(d), uid, ntype, d, v))
        rows.sort(reverse=True)
        ocsv = os.path.join(args.out_dir, f'outliers_{set_name}.csv')
        with open(ocsv, 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(['id', 'type', 'gender', 'rms_d48', 'hf_d48', 'f0_d48',
                        'dur_d48', 'wav40', 'wav60', 'wav80'])
            for _, uid, ntype, d, v in rows:
                w.writerow([uid, ntype, genders[(uid, ntype)], f'{d:.2f}',
                            f"{v[80]['hf_ratio']-v[40]['hf_ratio']:.4f}",
                            f"{v[80]['f0_mean']-v[40]['f0_mean']:.1f}",
                            f"{v[80]['dur']-v[40]['dur']:.2f}"] +
                           [SETS[set_name] + '/' +
                            utts[(uid, ntype, db)][0] + '.wav' for db in DBS])
        n_flat = sum(1 for v in tri.values()
                     if abs(v[80]['rms_db'] - v[40]['rms_db']) <= args.flat_db)
        md += [f'### rms 反转清单：{len(rows)} 个（{len(rows)/len(tri):.1%}），'
               f'另有 {n_flat} 个（{n_flat/len(tri):.1%}）rms 基本无变化'
               f'（|Δ|≤{args.flat_db}dB）', '',
               f'详单（按反转幅度降序，含 3 条 wav 路径）：`{os.path.basename(ocsv)}`；'
               f'全量逐三元组 Δ：`{os.path.basename(dcsv)}`', '']

    out = os.path.join(args.out_dir, 'report.md')
    open(out, 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('->', out)


if __name__ == '__main__':
    main()
