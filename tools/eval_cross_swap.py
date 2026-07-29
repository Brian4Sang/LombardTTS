#!/usr/bin/env python3
"""LLM-Flow condition cross-swap experiment (next-priorities doc §3).

For the dual-conditioned model, decouple the two pathways: condition the LM
prefix on dB A while the flow adapter gets dB B, over the 2x2 grid
{40,80} x {40,80}. Per acoustic feature we then read off which pathway
causally moves it:
    LM main effect   = mean over flow settings of (LM80 - LM40)
    Flow main effect = mean over LM settings of (fl80 - fl40)
    interaction      = (80/80 - 40/80) - (80/40 - 40/40)

Protocol: 20 B-set texts x 5 seen types x 4 combos x 2 spks (1021/1166),
one tag, single GPU (~200 token gens).

Usage:
  python tools/eval_cross_swap.py synth --tag cross_swap \
      --config ...k4.yaml --llm_ckpt ...ep98.pt \
      --flow_config ...flow.yaml --flow_ckpt ...ep99.pt
  python tools/eval_cross_swap.py analyze --tag cross_swap
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_noise_features import FEAT_KEYS  # noqa: E402
from eval_lombard_suite import SUITE_DIR, PM, TYPES, _token2wav, _feat_job  # noqa: E402

BANK = '/data2/niushihao/datasets/lombard/noise_bank.pt'
LM_DBS = [40, 80]
FL_DBS = [40, 80]
SPKS = ['1021', '1166']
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
    with open(args.flow_config) as f:
        fcfg = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path,
                                              'llm': None, 'hift': None, 'hifigan': None})
    flow = fcfg['flow']
    fsd = {k: v for k, v in torch.load(args.flow_ckpt, map_location='cpu').items()
           if k not in ('epoch', 'step')}
    flow.load_state_dict(fsd, strict=False)
    hift.load_state_dict({k.replace('generator.', ''): v for k, v in
                          torch.load(os.path.join(PM, 'hift.pt'), map_location='cpu').items()}, strict=True)
    flow, hift = flow.to(device).eval(), hift.to(device).eval()
    spk_table = torch.load(os.path.join(SUITE_DIR, 'eval_spk2emb.pt'), map_location='cpu')
    spks = {s: torch.as_tensor(spk_table[s], dtype=torch.float32).reshape(1, -1) for s in SPKS}

    evalset = json.load(open(os.path.join(SUITE_DIR, 'evalset.json'), encoding='utf-8'))
    items = evalset['B'][:N_TEXTS]

    rows = []
    for item in items:
        for t in TYPES:
            vecs = {d: noise_vector_from_bank(BANK, t, d) for d in set(LM_DBS + FL_DBS)}
            for lm_db in LM_DBS:
                with torch.inference_mode():
                    token = gen_tokens(llm, tokenizer, item['text'], args.instruct,
                                       device, vecs[lm_db], None, args.seed)
                    for fl_db in FL_DBS:
                        for s in spks:
                            out = os.path.join(
                                wav_dir, f"B_{item['id']}_{t}_lm{lm_db}_fl{fl_db}_{s}.wav")
                            if not os.path.exists(out):
                                wav = _token2wav(flow, hift, token, spks[s], device,
                                                 vecs[fl_db])
                                torchaudio.save(out, wav, 24000)
                            rows.append(dict(utt=os.path.basename(out)[:-4],
                                             id=item['id'], type=t, lm_db=lm_db,
                                             fl_db=fl_db, spk=s, wav=out))
        print(f"[{item['id']}] done", flush=True)
    with open(os.path.join(out_dir, 'manifest.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('manifest ->', os.path.join(out_dir, 'manifest.csv'))


def cmd_analyze(args):
    from concurrent.futures import ProcessPoolExecutor
    out_dir = os.path.join(SUITE_DIR, args.tag)
    rows = list(csv.DictReader(open(os.path.join(out_dir, 'manifest.csv'), encoding='utf-8')))
    feat_csv = os.path.join(out_dir, 'synth_features.csv')
    cache = {}
    if os.path.exists(feat_csv):
        for r in csv.DictReader(open(feat_csv, encoding='utf-8')):
            cache[r['utt']] = {k: float(r[k]) for k in FEAT_KEYS}
    todo = [r for r in rows if r['utt'] not in cache]
    if todo:
        with ProcessPoolExecutor(args.workers) as ex:
            for utt, f in ex.map(_feat_job, [(r['utt'], r['wav']) for r in todo], chunksize=4):
                if f is not None:
                    cache[utt] = f
        with open(feat_csv, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['utt'] + FEAT_KEYS)
            for u, f in sorted(cache.items()):
                w.writerow([u] + [f'{f[k]:.6g}' for k in FEAT_KEYS])

    # cell means per (id, type, spk) -> 2x2
    grid = defaultdict(dict)
    for r in rows:
        grid[(r['id'], r['type'], r['spk'])][(int(r['lm_db']), int(r['fl_db']))] = cache[r['utt']]
    grid = {k: v for k, v in grid.items() if len(v) == 4}
    print(f'{len(grid)} complete 2x2 grids')

    md = ['# LLM-Flow cross-swap (2x2, set B, 20 texts x 5 types x 2 spks)', '',
          'LM eff = (LM80-LM40) mean over flow settings; Flow eff = (fl80-fl40) '
          'mean over LM settings; both = 80/80-40/40; inter = interaction term. '
          'share = |eff| / (|LM eff|+|Flow eff|).', '',
          '| feature | LM eff | Flow eff | both | inter | LM share | Flow share |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for f in FEATS:
        lm_e, fl_e, both_e, inter_e = [], [], [], []
        for v in grid.values():
            y = {k: vv[f] for k, vv in v.items()}
            lm = np.mean([y[(80, 40)] - y[(40, 40)], y[(80, 80)] - y[(40, 80)]])
            fl = np.mean([y[(40, 80)] - y[(40, 40)], y[(80, 80)] - y[(80, 40)]])
            lm_e.append(lm)
            fl_e.append(fl)
            both_e.append(y[(80, 80)] - y[(40, 40)])
            inter_e.append((y[(80, 80)] - y[(40, 80)]) - (y[(80, 40)] - y[(40, 40)]))
        L, F = np.mean(lm_e), np.mean(fl_e)
        tot = abs(L) + abs(F) + 1e-12
        md.append(f'| {f} | {L:+.4g} | {F:+.4g} | {np.mean(both_e):+.4g} | '
                  f'{np.mean(inter_e):+.4g} | {abs(L)/tot:.2f} | {abs(F)/tot:.2f} |')
    p = os.path.join(SUITE_DIR, 'summary_0713', 'cross_swap.md')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('->', p)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('synth')
    s.add_argument('--tag', default='cross_swap')
    s.add_argument('--config', required=True)
    s.add_argument('--llm_ckpt', required=True)
    s.add_argument('--flow_config', required=True)
    s.add_argument('--flow_ckpt', required=True)
    s.add_argument('--qwen_pretrain_path', default=os.path.join(PM, 'CosyVoice-BlankEN'))
    s.add_argument('--instruct', default='You are a helpful assistant.<|endofprompt|>')
    s.add_argument('--seed', type=int, default=1986)
    s.add_argument('--device', default='cuda')
    a = sp.add_parser('analyze')
    a.add_argument('--tag', default='cross_swap')
    a.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    {'synth': cmd_synth, 'analyze': cmd_analyze}[args.cmd](args)
