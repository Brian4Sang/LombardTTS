#!/usr/bin/env python3
"""Continuous noise-level control experiment (next-priorities doc §2).

Model was trained on 3 discrete levels (40/60/80 dB); here we condition on 9
levels (40..80 step 5, SPL-scaled BEATs vectors from noise_bank_cont9.pt) and
test whether the Lombard response interpolates: per-utterance monotonicity,
violation rate, second-order smoothness, and whether intermediate levels fall
between the trained anchor levels. Seen (white/babble/volvo) vs unseen
(NRIVER_3/STRAFFIC_5/NPARK_5) noise are compared; real 40/60/80 recordings
serve as anchors (no real GT exists at intermediate levels).

Subcommands:
  synth    fixed 20 B-set texts x (none + 6 types x 9 dB) x 4 spks for one
           model tag; --text_shard I N for multi-GPU.
  analyze  features + per-utterance continuity metrics + curves for one or
           two tags (e.g. LM-only vs LM+Flow).

Usage:
  python tools/eval_continuous_level.py synth --tag cont9_lmflow \
      --config ...k4.yaml --llm_ckpt ...ep98.pt \
      --flow_config ...flow.yaml --flow_ckpt ...ep99.pt --flow_noise
  python tools/eval_continuous_level.py analyze --tags cont9_k4 cont9_lmflow
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_noise_features import FEAT_KEYS  # noqa: E402
from eval_lombard_suite import SUITE_DIR, PM, _token2wav, _feat_job  # noqa: E402

BANK = '/data2/niushihao/datasets/lombard/noise_bank_cont9.pt'
DBS9 = [40, 45, 50, 55, 60, 65, 70, 75, 80]
ANCHORS = [40, 60, 80]
SEEN = ['white', 'babble', 'volvo']
UNSEEN = ['NRIVER_3', 'STRAFFIC_5', 'NPARK_5']
SPKS = ['1021', '1166', 'b1', 'b10']
N_TEXTS = 20
FEATS = ['rms_db', 'f0_mean', 'f0_std', 'centroid', 'hf_ratio', 'dur']


def cmd_synth(args):
    from hyperpyyaml import load_hyperpyyaml
    from synth_noise import gen_tokens
    from cosyvoice.dataset.processor_noise import noise_vector_from_bank

    device = torch.device(args.device)
    out_dir = os.path.join(SUITE_DIR, args.tag)
    wav_dir = os.path.join(out_dir, 'wav')
    os.makedirs(wav_dir, exist_ok=True)

    with open(args.config) as f:
        configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path})
    llm = configs['llm']
    llm.load_state_dict(torch.load(args.llm_ckpt, map_location='cpu'), strict=False)
    llm = llm.to(device).eval()
    tokenizer = configs['get_tokenizer']()

    with open(os.path.join(PM, 'cosyvoice3.yaml')) as f:
        cv3 = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path})
    hift = cv3['hift']
    if args.flow_config:
        with open(args.flow_config) as f:
            fcfg = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path,
                                                  'llm': None, 'hift': None, 'hifigan': None})
        flow = fcfg['flow']
        fsd = {k: v for k, v in torch.load(args.flow_ckpt, map_location='cpu').items()
               if k not in ('epoch', 'step')}
        flow.load_state_dict(fsd, strict=False)
    else:
        flow = cv3['flow']
        flow.load_state_dict(torch.load(os.path.join(PM, 'flow.pt'), map_location='cpu'), strict=True)
    hift.load_state_dict({k.replace('generator.', ''): v for k, v in
                          torch.load(os.path.join(PM, 'hift.pt'), map_location='cpu').items()}, strict=True)
    flow, hift = flow.to(device).eval(), hift.to(device).eval()
    spk_table = torch.load(os.path.join(SUITE_DIR, 'eval_spk2emb.pt'), map_location='cpu')
    spks = {s: torch.as_tensor(spk_table[s], dtype=torch.float32).reshape(1, -1) for s in SPKS}

    evalset = json.load(open(os.path.join(SUITE_DIR, 'evalset.json'), encoding='utf-8'))
    items = evalset['B'][:N_TEXTS]
    shard_i, shard_n = args.text_shard
    items = [it for j, it in enumerate(items) if j % shard_n == shard_i]

    conds = [('none', -1)] + [(t, d) for t in SEEN + UNSEEN for d in DBS9]
    rows, tok_cache = [], {}
    for item in items:
        for ntype, db in conds:
            vec = None if ntype == 'none' else noise_vector_from_bank(BANK, ntype, db)
            lm_vec = None if args.no_lm_noise else vec
            flow_vec = vec if args.flow_noise else None
            outs = {s: os.path.join(wav_dir, f"B_{item['id']}_{ntype}_{db}_{s}.wav") for s in spks}
            todo = {s: o for s, o in outs.items() if not os.path.exists(o)}
            if todo:
                with torch.inference_mode():
                    ck = (item['id'], None if args.no_lm_noise else (ntype, db))
                    if ck not in tok_cache:
                        tok_cache.clear()
                        tok_cache[ck] = gen_tokens(llm, tokenizer, item['text'], args.instruct,
                                                   device, lm_vec, None, args.seed)
                    for s, out in todo.items():
                        wav = _token2wav(flow, hift, tok_cache[ck], spks[s], device, flow_vec)
                        torchaudio.save(out, wav, 24000)
            for s, out in outs.items():
                rows.append(dict(utt=os.path.basename(out)[:-4], id=item['id'], type=ntype,
                                 db=db, spk=s, text=item['text'], wav=out))
        print(f"[{item['id']}] done", flush=True)
    mani = os.path.join(out_dir, f'manifest_shard{shard_i}.csv' if shard_n > 1 else 'manifest.csv')
    with open(mani, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('manifest ->', mani)


def _series(tag, workers):
    """-> {(id, type, spk): {db: {feat: v}}} for the 9-level conditions."""
    import glob
    from concurrent.futures import ProcessPoolExecutor
    out_dir = os.path.join(SUITE_DIR, tag)
    rows = []
    for f in sorted(glob.glob(os.path.join(out_dir, 'manifest*.csv'))):
        rows += list(csv.DictReader(open(f, encoding='utf-8')))
    rows = [r for r in rows if int(r['db']) > 0]
    feat_csv = os.path.join(out_dir, 'synth_features.csv')
    cache = {}
    if os.path.exists(feat_csv):
        for r in csv.DictReader(open(feat_csv, encoding='utf-8')):
            cache[r['utt']] = {k: float(r[k]) for k in FEAT_KEYS}
    todo = [r for r in rows if r['utt'] not in cache]
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            for utt, f in ex.map(_feat_job, [(r['utt'], r['wav']) for r in todo], chunksize=4):
                if f is not None:
                    cache[utt] = f
        with open(feat_csv, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['utt'] + FEAT_KEYS)
            for u, f in sorted(cache.items()):
                w.writerow([u] + [f'{f[k]:.6g}' for k in FEAT_KEYS])
    ser = defaultdict(dict)
    for r in rows:
        ser[(r['id'], r['type'], r['spk'])][int(r['db'])] = cache[r['utt']]
    return {k: v for k, v in ser.items() if set(v) == set(DBS9)}


def _spearman(y):
    y = np.asarray(y, float)
    if np.ptp(y) == 0:
        return None
    ry = np.array([np.mean(np.flatnonzero(np.sort(y) == v)) for v in y])
    rx = np.arange(len(y), dtype=float)
    if np.ptp(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _metrics(seq, sign):
    """seq: (9,) values ordered by DBS9; sign: expected direction."""
    y = sign * np.asarray(seq, float)
    d = np.diff(y)
    rho = _spearman(y)
    mono = bool(np.all(d >= 0))
    viol = float(np.mean(d < 0))
    rng = np.ptp(y) + 1e-9
    smooth = float(np.mean(np.abs(np.diff(y, 2))) / rng)  # lower = smoother
    # betweenness: each intermediate level within [min,max] of its anchors
    betw = []
    for lo, hi in ((40, 60), (60, 80)):
        ilo, ihi = DBS9.index(lo), DBS9.index(hi)
        a, b = sorted((y[ilo], y[ihi]))
        for i in range(ilo + 1, ihi):
            betw.append(a <= y[i] <= b)
    return rho, mono, viol, smooth, float(np.mean(betw))


def cmd_analyze(args):
    real = json.load(open(os.path.join(SUITE_DIR, 'real_deltas.json')))['B']
    sign = {f: (1 if np.mean([real[t][f] for t in real]) > 0 else -1) for f in FEATS}
    out_dir = os.path.join(SUITE_DIR, 'summary_0713')
    os.makedirs(out_dir, exist_ok=True)

    md = ['# Continuous level control (9 levels, 40..80 step 5, set B, 20 texts x 4 spks)',
          '', 'Trained on {40,60,80} only. rho = per-utterance Spearman vs level; '
          'Mono = fully monotonic fraction; Viol = adjacent-step violation rate; '
          'Smooth = |2nd diff| / range (lower better); Betw = intermediate levels '
          'inside their anchor interval.', '']
    curves = {}
    for tag in args.tags:
        ser = _series(tag, args.workers)
        print(f'{tag}: {len(ser)} complete 9-level series')
        for grp_name, grp_types in (('seen', SEEN), ('unseen', UNSEEN)):
            md += [f'## {tag} / {grp_name} noise', '',
                   '| feature | rho | Mono | Viol | Smooth | Betw |',
                   '|---|---:|---:|---:|---:|---:|']
            for f in FEATS:
                ms = [_metrics([v[d][f] for d in DBS9], sign[f])
                      for k, v in ser.items() if k[1] in grp_types]
                rhos = [m[0] for m in ms if m[0] is not None]
                if not ms:
                    continue
                md.append(f'| {f} | {np.mean(rhos):+.2f} | '
                          f'{np.mean([m[1] for m in ms]):.2f} | '
                          f'{np.mean([m[2] for m in ms]):.2f} | '
                          f'{np.mean([m[3] for m in ms]):.2f} | '
                          f'{np.mean([m[4] for m in ms]):.2f} |')
                curves[(tag, grp_name, f)] = [
                    float(np.mean([v[d][f] for k, v in ser.items() if k[1] in grp_types]))
                    for d in DBS9]
            md.append('')
    p = os.path.join(out_dir, 'continuous_level.md')
    open(p, 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#dddddd', 'grid.linewidth': 0.6})
    colors = {args.tags[0]: '#D55E00'}
    if len(args.tags) > 1:
        colors[args.tags[1]] = '#0072B2'
    for grp in ('seen', 'unseen'):
        fig, axes = plt.subplots(2, 3, figsize=(9, 5.4), constrained_layout=True)
        for ax, f in zip(axes.flat, FEATS):
            for tag in args.tags:
                c = curves.get((tag, grp, f))
                if c:
                    ax.plot(DBS9, c, marker='o', ms=3.5, lw=1.6, label=tag,
                            color=colors[tag])
                    anchor_idx = [DBS9.index(a) for a in ANCHORS]
                    ax.plot([DBS9[i] for i in anchor_idx], [c[i] for i in anchor_idx],
                            'o', ms=7, mfc='none', color=colors[tag])
            ax.set_title(f, fontsize=9)
            ax.set_xticks(ANCHORS)
            ax.set_xlabel('level (dB)')
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper center', ncol=len(args.tags), frameon=False,
                   bbox_to_anchor=(0.5, 1.07))
        for ext in ('png', 'pdf'):
            fig.savefig(os.path.join(out_dir, f'continuous_level_{grp}.{ext}'),
                        dpi=200, bbox_inches='tight')
        plt.close(fig)
    print('curves -> continuous_level_{seen,unseen}.png/.pdf ->', p)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('synth')
    s.add_argument('--tag', required=True)
    s.add_argument('--config', required=True)
    s.add_argument('--llm_ckpt', required=True)
    s.add_argument('--flow_config', default=None)
    s.add_argument('--flow_ckpt', default=None)
    s.add_argument('--flow_noise', action='store_true')
    s.add_argument('--no_lm_noise', action='store_true')
    s.add_argument('--qwen_pretrain_path', default=os.path.join(PM, 'CosyVoice-BlankEN'))
    s.add_argument('--instruct', default='You are a helpful assistant.<|endofprompt|>')
    s.add_argument('--text_shard', type=int, nargs=2, default=[0, 1], metavar=('I', 'N'))
    s.add_argument('--seed', type=int, default=1986)
    s.add_argument('--device', default='cuda')
    a = sp.add_parser('analyze')
    a.add_argument('--tags', nargs='+', required=True)
    a.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    {'synth': cmd_synth, 'analyze': cmd_analyze}[args.cmd](args)
