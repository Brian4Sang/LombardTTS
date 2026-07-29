#!/usr/bin/env python3
"""Noisy-ASR intelligibility experiment (weekly plan §2.3).

Mixes each synthesized utterance with THE SAME noise type it was conditioned
on (simulating playback in that environment) at fixed SNRs, then measures
whisper CER. Two loudness settings:
  orig : keep each model's native loudness (Lombard models are louder ->
         higher effective SNR at the same nominal mixing SNR vs their speech)
  norm : RMS-normalize all speech before mixing (removes the loudness
         advantage; any remaining gain = spectral/temporal Lombard traits)

SNR is defined vs the (possibly normalized) speech power, so in `norm` all
systems face identical noise levels. Base TTS (none condition) is mixed with
every noise type. Real Lombard recordings (different speakers — reference
only) are included when --with_real.

Models (suite tags, set B, db=80 conds): base(none of lmflow), LM-only K=4,
Flow-only, LM K=4 + Flow, real.

Subcommands:
  run     mix + whisper CER for one shard  -> noisy_asr/asr_shard<i>.csv
  report  aggregate all shards             -> noisy_asr/report.md

Usage:
  python tools/noisy_asr_eval.py run --shard 0 5 --device cuda
  python tools/noisy_asr_eval.py report
"""
import argparse
import csv
import glob
import os
import sys
import zlib

import numpy as np
import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lombard_suite import norm_zh, cer, _load_manifest, SUITE_DIR, TYPES  # noqa: E402

NOISE_DIR = '/data2/niushihao/datasets/lombard/noise'
OUT_DIR = os.path.join(SUITE_DIR, 'noisy_asr')
SR = 16000
REF_RMS = 0.05
DB = 80  # strongest Lombard condition

MODELS = [  # name, tag, use conditioned wavs (False -> none condition)
    ('base', 'lmflow_ep99', False),
    ('lm_only', 'k4_ep98', True),
    ('flow_only', 'flowonly_ep99', True),
    ('lm_flow', 'lmflow_ep99', True),
]


def _load16k(path):
    wav, sr = torchaudio.load(path)
    wav = wav.mean(dim=0)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav.numpy().astype(np.float32)


def _noise_crop(noise, n, key):
    rng = np.random.RandomState(zlib.crc32(key.encode()) & 0xffffffff)
    if len(noise) < n:
        noise = np.tile(noise, n // len(noise) + 1)
    off = rng.randint(0, len(noise) - n + 1)
    return noise[off:off + n]


def _mix(speech, noise, snr_db, normalize):
    if normalize:
        speech = speech * (REF_RMS / (np.sqrt(np.mean(speech ** 2)) + 1e-9))
    ps = np.mean(speech ** 2)
    pn = np.mean(noise ** 2) + 1e-12
    noise = noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    mix = speech + noise
    peak = np.max(np.abs(mix))
    if peak > 1.0:  # joint scale keeps the SNR
        mix = mix / peak
    return mix.astype(np.float32)


def build_items(n_texts, with_real):
    """-> list of dicts(utt, model, type, text, wav) for set B, db=80 conds."""
    items = []
    for name, tag, conditioned in MODELS:
        mani = _load_manifest(os.path.join(SUITE_DIR, tag))
        rows = [r for r in mani if r['set'] == 'B' and r['spk'] == '1021']
        ids = sorted({r['id'] for r in rows})[:n_texts]
        for r in rows:
            if r['id'] not in ids:
                continue
            if conditioned and r['type'] in TYPES and int(r['db']) == DB:
                items.append(dict(utt=f"{name}_{r['id']}_{r['type']}", id=r['id'],
                                  model=name, type=r['type'], text=r['text'],
                                  wav=r['wav']))
            elif not conditioned and r['type'] == 'none':
                for t in TYPES:  # base doesn't know the environment
                    items.append(dict(utt=f"{name}_{r['id']}_{t}", id=r['id'],
                                      model=name, type=t, text=r['text'],
                                      wav=r['wav']))
    if with_real:
        import json
        evalset = json.load(open(os.path.join(SUITE_DIR, 'evalset.json'),
                                 encoding='utf-8'))
        id2text = {it['id']: it['text'] for it in evalset['B']}
        ids = sorted(id2text)[:n_texts]
        corpus_alias = {'volvo': 'vovlo'}  # corpus spelling of the type name
        for uid in ids:
            for t in TYPES:
                pats = {t, corpus_alias.get(t, t)}
                hits = sorted(h for pt in pats for h in
                              glob.glob(os.path.join(SUITE_DIR, 'real_wav', 'B',
                                                     f'{uid}_{pt}_{DB}db_*.wav')))
                if hits:
                    items.append(dict(utt=f'real_{uid}_{t}', id=uid, model='real',
                                      type=t, text=id2text[uid], wav=hits[0]))
    return items


def cmd_run(args):
    import whisper
    os.makedirs(OUT_DIR, exist_ok=True)
    items = build_items(args.n_texts, args.with_real)
    shard_i, shard_n = args.shard
    # shard by ITEM (not grid element) so the speech-wav cache hits all
    # snr x setting variants of an utterance consecutively
    items = [it for j, it in enumerate(items) if j % shard_n == shard_i]
    grid = [(it, snr, setting) for it in items for snr in args.snrs
            for setting in ('orig', 'norm')]
    out = os.path.join(OUT_DIR, f'asr_shard{shard_i}.csv')
    done = set()
    if os.path.exists(out):
        done = {(r['utt'], r['snr'], r['setting'])
                for r in csv.DictReader(open(out, encoding='utf-8'))}
    noises = {t: _load16k(os.path.join(NOISE_DIR, f'{t}.wav')) for t in TYPES}
    model = whisper.load_model('large-v3', device=args.device,
                               download_root='/data2/niushihao/models/whisper')
    speech_cache = {}
    with open(out, 'a' if done else 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        if not done:
            w.writerow(['utt', 'model', 'type', 'snr', 'setting', 'ref', 'hyp', 'cer'])
        n = 0
        for it, snr, setting in grid:
            if (it['utt'], str(snr), setting) in done:
                continue
            if it['wav'] not in speech_cache:
                speech_cache.clear()
                speech_cache[it['wav']] = _load16k(it['wav'])
            speech = speech_cache[it['wav']]
            noise = _noise_crop(noises[it['type']], len(speech),
                                f"{it['id']}_{it['type']}")
            mixed = _mix(speech, noise, snr, setting == 'norm')
            hyp = model.transcribe(mixed, language='zh', temperature=0.0)['text']
            c = cer(norm_zh(it['text']), norm_zh(hyp))
            w.writerow([it['utt'], it['model'], it['type'], snr, setting,
                        it['text'], hyp.strip(), f'{c:.4f}'])
            n += 1
            if n % 50 == 0:
                fh.flush()
                print(f'[shard {shard_i}] {n}/{len(grid) - len(done)}', flush=True)
    print(f'noisy asr shard {shard_i}/{shard_n}: +{n} -> {out}')


def cmd_report(args):
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT_DIR, 'asr_shard*.csv'))):
        rows += list(csv.DictReader(open(f, encoding='utf-8')))
    print(f'{len(rows)} rows')
    snrs = sorted({int(r['snr']) for r in rows}, reverse=True)
    models = [m for m, _, _ in MODELS] + (['real'] if any(r['model'] == 'real' for r in rows) else [])
    md = ['# Noisy ASR intelligibility (set B, db=80 conds, spk 1021)', '',
          'CER under mixed noise (same type as conditioning). '
          f'norm = speech RMS-normalized to {REF_RMS} before mixing.', '']
    for setting in ('orig', 'norm'):
        md += [f'## {setting}', '',
               '| model | ' + ' | '.join(f'{s} dB' for s in snrs) + ' |',
               '|---|' + '---:|' * len(snrs)]
        for m in models:
            cells = []
            for s in snrs:
                v = [float(r['cer']) for r in rows
                     if r['model'] == m and int(r['snr']) == s and r['setting'] == setting]
                cells.append(f'{np.mean(v):.4f}' if v else '—')
            md.append(f'| {m} | ' + ' | '.join(cells) + ' |')
        md.append('')
    out = os.path.join(OUT_DIR, 'report.md')
    open(out, 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('->', out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run')
    r.add_argument('--shard', type=int, nargs=2, default=[0, 1], metavar=('I', 'N'))
    r.add_argument('--snrs', type=int, nargs='+', default=[0, -5, -10, -15])
    r.add_argument('--n_texts', type=int, default=50)
    r.add_argument('--with_real', action=argparse.BooleanOptionalAction, default=True)
    r.add_argument('--device', default='cuda')
    q = sp.add_parser('report')
    args = p.parse_args()
    {'run': cmd_run, 'report': cmd_report}[args.cmd](args)
