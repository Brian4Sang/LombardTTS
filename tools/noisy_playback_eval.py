#!/usr/bin/env python3
"""Closed-loop noisy-playback CER/WER experiment (plan:
claude_logs/cer_noisy_playback_test_plan.md).

Full seed-tts-eval texts (zh 2020 / en 1088), conds = none + 5 types x
{40,60,80} dB, LM K=4 + Flow, speakers 1021 (in-domain) + tianqing + zhihao
(unseen; speech tokens shared across speakers). At eval time each utterance is
mixed with ITS OWN condition's noise at the condition-scaled level
(anchor RMS at 60 dB, x0.1 / x10 for 40 / 80), and whisper large-v3 measures
zh CER / en WER. Base(=none synthesis, stock CosyVoice3) is mixed into every
environment as the "environment-blind" control.

Subcommands:
  synth   --lang zh|en --text_shard I N     synthesize (resumable)
  asr     --lang zh|en --shard I N          mix + whisper (resumable)
  report                                    aggregate both languages

Usage:
  python tools/noisy_playback_eval.py synth --lang zh --text_shard 0 5 ...
  python tools/noisy_playback_eval.py asr --lang zh --shard 0 5 --anchor60 0.016
  python tools/noisy_playback_eval.py report
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import zlib
from collections import defaultdict

import numpy as np
import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lombard_suite import SUITE_DIR, PM, TYPES, DBS, _token2wav, norm_zh, cer  # noqa

META = {'zh': '/data2/niushihao/datasets/lombard/seedtts_texts/zh_meta.lst',
        'en': '/data2/niushihao/datasets/lombard/seedtts_texts/en_meta.lst'}
NOISE_DIR = '/data2/niushihao/datasets/lombard/noise'
BANK = '/data2/niushihao/datasets/lombard/noise_bank.pt'
OUT = os.path.join(SUITE_DIR, 'noisy_playback')
SPKS = ['1021', 'tianqing', 'zhihao']
GAINS = {40: 0.1, 60: 1.0, 80: 10.0}
SR = 16000


def load_texts(lang):
    items = []
    for line in open(META[lang], encoding='utf-8'):
        p = line.rstrip('\n').split('|')
        if len(p) >= 4 and p[3].strip():
            items.append(dict(id=p[0], text=p[3].strip()))
    return items


def norm_en(text):
    return [w for w in re.sub(r"[^a-z' ]", ' ', text.lower()).split() if w]


def cmd_synth(args):
    from hyperpyyaml import load_hyperpyyaml
    from synth_noise import gen_tokens
    from cosyvoice.dataset.processor_noise import noise_vector_from_bank

    device = torch.device(args.device)
    out_dir = os.path.join(OUT, args.lang)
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

    items = load_texts(args.lang)
    shard_i, shard_n = args.text_shard
    items = [it for j, it in enumerate(items) if j % shard_n == shard_i]
    conds = [('none', -1)] + [(t, d) for t in TYPES for d in DBS]

    rows, tok_cache = [], {}
    for k, item in enumerate(items):
        for ntype, db in conds:
            vec = None if ntype == 'none' else noise_vector_from_bank(BANK, ntype, db)
            outs = {s: os.path.join(wav_dir, f"{item['id']}_{ntype}_{db}_{s}.wav") for s in SPKS}
            todo = {s: o for s, o in outs.items() if not os.path.exists(o)}
            if todo:
                with torch.inference_mode():
                    ck = (item['id'], ntype, db)
                    if ck not in tok_cache:
                        tok_cache.clear()
                        tok_cache[ck] = gen_tokens(llm, tokenizer, item['text'], args.instruct,
                                                   device, vec, None, args.seed)
                    for s, o in todo.items():
                        wav = _token2wav(flow, hift, tok_cache[ck], spks[s], device, vec)
                        torchaudio.save(o, wav, 24000)
            for s, o in outs.items():
                rows.append(dict(utt=os.path.basename(o)[:-4], id=item['id'], type=ntype,
                                 db=db, spk=s, text=item['text'], wav=o))
        if (k + 1) % 20 == 0:
            print(f'[shard {shard_i}] {k+1}/{len(items)} texts', flush=True)
    mani = os.path.join(out_dir, f'manifest_shard{shard_i}.csv' if shard_n > 1 else 'manifest.csv')
    with open(mani, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('manifest ->', mani)


def _load16k(path):
    wav, sr = torchaudio.load(path)
    wav = wav.mean(dim=0)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav.numpy().astype(np.float32)


def _crop(noise, n, key):
    rng = np.random.RandomState(zlib.crc32(key.encode()) & 0xffffffff)
    if len(noise) < n:
        noise = np.tile(noise, n // len(noise) + 1)
    off = rng.randint(0, len(noise) - n + 1)
    return noise[off:off + n]


def cmd_asr(args):
    import whisper
    out_dir = os.path.join(OUT, args.lang)
    rows = []
    for f in sorted(glob.glob(os.path.join(out_dir, 'manifest*.csv'))):
        rows += list(csv.DictReader(open(f, encoding='utf-8')))
    by_key = {(r['id'], r['type'], int(r['db']), r['spk']): r for r in rows}
    ids = sorted({r['id'] for r in rows})

    # job list: per (id, spk): clean none + per (t,db): mix(cond) + mix(base)
    jobs = []
    for uid in ids:
        for s in SPKS:
            none = by_key.get((uid, 'none', -1, s))
            if none is None:
                continue
            jobs.append(dict(id=uid, utt=f'{uid}_clean_{s}', model='base', type='clean',
                             db=0, spk=s, text=none['text'], wav=none['wav'], mix=None))
            for t in TYPES:
                for db in DBS:
                    cond = by_key.get((uid, t, db, s))
                    if cond is None:
                        continue
                    jobs.append(dict(id=uid, utt=f'{uid}_{t}_{db}_{s}_cond', model='cond',
                                     type=t, db=db, spk=s, text=cond['text'],
                                     wav=cond['wav'], mix=(t, db)))
                    jobs.append(dict(id=uid, utt=f'{uid}_{t}_{db}_{s}_base', model='base',
                                     type=t, db=db, spk=s, text=none['text'],
                                     wav=none['wav'], mix=(t, db)))
    shard_i, shard_n = args.shard
    # shard by full text id (stable hash; en ids contain '_' so never parse
    # the id back out of the utt name) — one id's jobs stay together for the
    # speech-wav cache
    jobs = [j for j in jobs
            if zlib.crc32(j['id'].encode()) % shard_n == shard_i]

    noises = {t: None for t in TYPES}
    for t in TYPES:
        n = _load16k(os.path.join(NOISE_DIR, f'{t}.wav'))
        noises[t] = n / (np.sqrt(np.mean(n ** 2)) + 1e-9)

    out = os.path.join(out_dir, f'asr_shard{shard_i}.csv')
    done = set()
    if os.path.exists(out):
        done = {r['utt'] for r in csv.DictReader(open(out, encoding='utf-8'))}
    if args.half:
        # load on CPU, halve, then move: peak VRAM ~3.5G instead of ~10G,
        # for sharing a GPU with other jobs (transcribe computes fp16 anyway)
        model = whisper.load_model('large-v3', device='cpu',
                                   download_root='/data2/niushihao/models/whisper')
        model = model.half()
        for m in model.modules():  # whisper LayerNorm computes in fp32
            if isinstance(m, torch.nn.LayerNorm):
                m.float()
        model = model.to(args.device)
    else:
        model = whisper.load_model('large-v3', device=args.device,
                                   download_root='/data2/niushihao/models/whisper')
    lang = args.lang
    cache = {}
    with open(out, 'a' if done else 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        if not done:
            w.writerow(['utt', 'model', 'type', 'db', 'spk', 'snr_db', 'err'])
        n_done = 0
        for j in jobs:
            if j['utt'] in done:
                continue
            if j['wav'] not in cache:
                cache.clear()
                cache[j['wav']] = _load16k(j['wav'])
            sp = cache[j['wav']]
            snr = ''
            if j['mix'] is None:
                mix = sp
            else:
                t, db = j['mix']
                nz = _crop(noises[t], len(sp), f"{j['utt'].rsplit('_', 1)[0]}") \
                    * args.anchor60 * GAINS[db]
                snr = f"{10*np.log10(np.mean(sp**2)/(np.mean(nz**2)+1e-12)):.1f}"
                mix = sp + nz
                pk = np.max(np.abs(mix))
                if pk > 1:
                    mix = mix / pk
            hyp = model.transcribe(mix.astype(np.float32),
                                   language=lang, temperature=0.0)['text']
            if lang == 'zh':
                e = cer(norm_zh(j['text']), norm_zh(hyp))
            else:
                e = cer(norm_en(j['text']), norm_en(hyp))
            w.writerow([j['utt'], j['model'], j['type'], j['db'], j['spk'], snr, f'{e:.4f}'])
            n_done += 1
            if n_done % 100 == 0:
                fh.flush()
                print(f'[shard {shard_i}] {n_done}', flush=True)
    print(f'asr shard {shard_i}: +{n_done} -> {out}')


def cmd_report(args):
    md = ['# Noisy-playback CER/WER (seed-tts-eval texts, LM K=4 + Flow vs base)',
          '', 'Noise level follows the condition (anchor60 RMS x0.1/x1/x10); '
          'base = none synthesis (stock CosyVoice3) placed in the same '
          'environment. zh = CER, en = WER (whisper large-v3).', '']
    for lang in ('zh', 'en'):
        out_dir = os.path.join(OUT, lang)
        rows = []
        for f in glob.glob(os.path.join(out_dir, 'asr_shard*.csv')):
            rows += list(csv.DictReader(open(f, encoding='utf-8')))
        if not rows:
            continue
        md += [f'## {lang} ({len(rows)} utts)', '']
        for spk in SPKS:
            sub = [r for r in rows if r['spk'] == spk]
            if not sub:
                continue
            md += [f'### spk {spk}', '',
                   '| model | clean | 40 dB env | 60 dB env | 80 dB env |',
                   '|---|---:|---:|---:|---:|']
            for m in ('base', 'cond'):
                cells = [m]
                cl = [float(r['err']) for r in sub if r['model'] == 'base' and r['type'] == 'clean']
                cells.append(f'{np.mean(cl):.4f}' if m == 'base' and cl else '—')
                for db in DBS:
                    v = [float(r['err']) for r in sub
                         if r['model'] == m and r['type'] != 'clean' and int(r['db']) == db]
                    cells.append(f'{np.mean(v):.4f}' if v else '—')
                md.append('| ' + ' | '.join(cells) + ' |')
            # SNR gain of Lombard loudness
            gains = []
            for db in DBS:
                sb = np.mean([float(r['snr_db']) for r in sub
                              if r['model'] == 'base' and r['type'] != 'clean'
                              and int(r['db']) == db and r['snr_db']])
                sc = np.mean([float(r['snr_db']) for r in sub
                              if r['model'] == 'cond' and r['type'] != 'clean'
                              and int(r['db']) == db and r['snr_db']])
                gains.append(f'{db}dB: {sc-sb:+.1f}')
            md += ['', 'Lombard SNR gain (cond vs base): ' + ', '.join(gains), '']
    p = os.path.join(OUT, 'report.md')
    open(p, 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('->', p)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('synth')
    s.add_argument('--lang', choices=['zh', 'en'], required=True)
    s.add_argument('--config', required=True)
    s.add_argument('--llm_ckpt', required=True)
    s.add_argument('--flow_config', required=True)
    s.add_argument('--flow_ckpt', required=True)
    s.add_argument('--qwen_pretrain_path', default=os.path.join(PM, 'CosyVoice-BlankEN'))
    s.add_argument('--instruct', default='You are a helpful assistant.<|endofprompt|>')
    s.add_argument('--text_shard', type=int, nargs=2, default=[0, 1], metavar=('I', 'N'))
    s.add_argument('--seed', type=int, default=1986)
    s.add_argument('--device', default='cuda')
    a = sp.add_parser('asr')
    a.add_argument('--lang', choices=['zh', 'en'], required=True)
    a.add_argument('--shard', type=int, nargs=2, default=[0, 1], metavar=('I', 'N'))
    a.add_argument('--anchor60', type=float, required=True)
    a.add_argument('--half', action='store_true',
                   help='load whisper fp16 (low-VRAM, for shared GPUs)')
    a.add_argument('--device', default='cuda')
    r = sp.add_parser('report')
    args = p.parse_args()
    {'synth': cmd_synth, 'asr': cmd_asr, 'report': cmd_report}[args.cmd](args)
