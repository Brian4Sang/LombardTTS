#!/usr/bin/env python3
# Copyright (c) 2024
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Objective acoustic-feature evaluation of the BEATs-noise-conditioned CosyVoice3.

For a fixed speaker, synthesize many texts under every (scene x dB) noise condition
and measure Lombard-relevant acoustic features (energy, F0, spectral centre/tilt,
rate, voiced ratio). Aggregate per condition and check whether features move
monotonically with dB. Optionally measure the SAME features on the REAL Lombard
recordings per condition, so we can see whether the synthetic trend matches reality
(the strongest evidence that the model learned a real Lombard effect, not noise).

Outputs CSV (per-utt) + a printed summary table per feature x condition, for both
synthetic and (optionally) real audio.

Run from examples/libritts/cosyvoice3/.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torchaudio
import librosa
from hyperpyyaml import load_hyperpyyaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_noise import gen_tokens, token2wav, load_spk_embedding  # noqa: E402
from cosyvoice.dataset.processor_noise import noise_vector_from_bank  # noqa: E402

TYPES = ['white', 'babble', 'factory1', 'factory2', 'volvo']
DBS = ['40', '60', '80']
NAME2BANK = {'vovlo': 'volvo'}            # corpus spelling -> bank key
BANK2NAME = {'volvo': 'vovlo'}            # bank key -> corpus filename spelling


def features(wav, sr):
    """Acoustic features for one waveform (1D float np array)."""
    x = wav.astype(np.float64)
    if x.size < sr // 10:
        return None
    dur = x.size / sr
    rms = np.sqrt(np.mean(x ** 2)) + 1e-9
    rms_db = 20 * np.log10(rms)
    # F0 via pyworld harvest (robust)
    import pyworld
    f0, t = pyworld.harvest(x, sr, f0_floor=70.0, f0_ceil=500.0, frame_period=10.0)
    voiced = f0[f0 > 0]
    voiced_ratio = voiced.size / max(f0.size, 1)
    f0_mean = float(np.mean(voiced)) if voiced.size else 0.0
    f0_std = float(np.std(voiced)) if voiced.size else 0.0
    # spectral centroid (Hz) and high-frequency energy ratio (>1kHz) = spectral tilt proxy
    S = np.abs(librosa.stft(x.astype(np.float32), n_fft=1024, hop_length=256)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    power = S.sum(axis=1) + 1e-9
    centroid = float(np.sum(freqs * power) / np.sum(power))
    hf_ratio = float(power[freqs > 1000].sum() / power.sum())
    return dict(dur=dur, rms_db=rms_db, f0_mean=f0_mean, f0_std=f0_std,
                voiced_ratio=voiced_ratio, centroid=centroid, hf_ratio=hf_ratio)


FEAT_KEYS = ['rms_db', 'f0_mean', 'f0_std', 'centroid', 'hf_ratio', 'voiced_ratio', 'dur']


def pick_texts(text_file, n):
    """Distinct texts (one per unique sentence), first n."""
    seen, texts = set(), []
    for line in open(text_file):
        parts = line.rstrip('\n').split(' ', 1)
        if len(parts) < 2:
            continue
        t = parts[1].strip()
        if t and t not in seen:
            seen.add(t)
            texts.append(t)
        if len(texts) >= n:
            break
    return texts


def agg(rows):
    """rows: list of feature dicts -> {feat: (mean, std, n)}."""
    out = {}
    for k in FEAT_KEYS:
        vals = np.array([r[k] for r in rows if r is not None])
        out[k] = (float(vals.mean()), float(vals.std()), vals.size) if vals.size else (float('nan'), 0.0, 0)
    return out


def print_table(title, per_cond):
    """per_cond: {cond: {feat:(mean,std,n)}}. Prints feat rows x (type,dB) cols, with monotonic flag."""
    print(f"\n{'='*100}\n{title}\n{'='*100}")
    for feat in FEAT_KEYS:
        print(f"\n[{feat}]   (mean over utts;  ✓=monotonic with dB)")
        header = "  type     " + "".join(f"{db+'dB':>11s}" for db in DBS) + "    trend"
        print(header)
        for t in TYPES:
            cells, means = "", []
            for db in DBS:
                c = f"{t}_{db}"
                if c in per_cond and per_cond[c][feat][2] > 0:
                    m = per_cond[c][feat][0]; means.append(m); cells += f"{m:11.2f}"
                else:
                    means.append(None); cells += f"{'--':>11s}"
            mono = ''
            if all(m is not None for m in means):
                up = all(means[i+1] >= means[i] for i in range(len(means)-1))
                dn = all(means[i+1] <= means[i] for i in range(len(means)-1))
                mono = '↑' if up else ('↓' if dn else '·')
            print(f"  {t:9s}{cells}    {mono}")
    if 'none' in per_cond and per_cond['none'][FEAT_KEYS[0]][2] > 0:
        nc = per_cond['none']
        print("\n  [none baseline] " + "  ".join(f"{f}={nc[f][0]:.2f}" for f in FEAT_KEYS))


def main(args):
    global TYPES
    if args.types:
        TYPES = args.types
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    pm = args.pretrained_dir

    # ---- build models (noise LLM + pretrained flow/hift) ----
    with open(args.config) as f:
        configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path})
    llm = configs['llm']
    sd = torch.load(args.llm_ckpt, map_location='cpu')
    llm.load_state_dict(sd, strict=False)
    llm = llm.to(device).eval()
    tokenizer = configs['get_tokenizer']()
    with open(os.path.join(pm, 'cosyvoice3.yaml')) as f:
        cv3 = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path})
    flow, hift = cv3['flow'], cv3['hift']
    flow.load_state_dict(torch.load(os.path.join(pm, 'flow.pt'), map_location='cpu'), strict=True)
    hift_sd = {k.replace('generator.', ''): v for k, v in torch.load(os.path.join(pm, 'hift.pt'), map_location='cpu').items()}
    hift.load_state_dict(hift_sd, strict=True)
    flow, hift = flow.to(device).eval(), hift.to(device).eval()
    spk, spk_emb = load_spk_embedding(args.spk_embedding, args.spk)
    print(f'[setup] llm={os.path.basename(args.llm_ckpt)}  spk={spk}  texts={args.n_texts}')

    texts = pick_texts(args.text_file, args.n_texts)
    conds = ['none'] + [f'{t}_{db}' for t in TYPES for db in DBS]
    dbmap = {'40': 0, '60': 1, '80': 2}
    save_wav = args.save_wav

    # ---- SYNTH: each text under every condition ----
    syn_rows = {c: [] for c in conds}
    import csv
    fcsv = open(os.path.join(args.out_dir, 'synth_features.csv'), 'w', newline='')
    wr = csv.writer(fcsv); wr.writerow(['cond', 'text_idx'] + FEAT_KEYS)
    for ci, cond in enumerate(conds):
        if cond == 'none':
            vec, lvl = None, None
        else:
            t, db = cond.rsplit('_', 1)
            vec = noise_vector_from_bank(args.noise_bank, t, int(db)); lvl = dbmap[db]
        for ti, text in enumerate(texts):
            with torch.inference_mode():
                tok = gen_tokens(llm, tokenizer, text, args.instruct, device, vec, lvl, args.seed)
                wav = token2wav(flow, hift, tok, spk_emb, device)
            w = wav.squeeze(0).cpu().numpy()
            ft = features(w, args.sample_rate)
            if ft:
                syn_rows[cond].append(ft)
                wr.writerow([cond, ti] + [f'{ft[k]:.4f}' for k in FEAT_KEYS])
            if save_wav:
                d = os.path.join(args.out_dir, 'wav', cond); os.makedirs(d, exist_ok=True)
                torchaudio.save(os.path.join(d, f't{ti:03d}.wav'), wav.cpu(), args.sample_rate)
        print(f'  [synth {ci+1}/{len(conds)}] {cond:12s} n={len(syn_rows[cond])}')
    fcsv.close()
    syn_agg = {c: agg(r) for c, r in syn_rows.items()}
    print_table(f'SYNTHETIC  (adapter ckpt, spk={spk}, {args.n_texts} texts/cond)', syn_agg)

    # ---- REAL recordings reference ----
    real_agg = None
    if args.real_dir and os.path.isdir(args.real_dir):
        real_rows = {f'{t}_{db}': [] for t in TYPES for db in DBS}
        frcsv = open(os.path.join(args.out_dir, 'real_features.csv'), 'w', newline='')
        wrr = csv.writer(frcsv); wrr.writerow(['cond', 'file'] + FEAT_KEYS)
        for t in TYPES:
            fname_t = BANK2NAME.get(t, t)
            for db in DBS:
                cond = f'{t}_{db}'
                files = glob.glob(os.path.join(args.real_dir, f'*_{fname_t}_{db}db_*.wav'))
                files = sorted(files)[:args.real_per_cond]
                for fp in files:
                    try:
                        w, sr = librosa.load(fp, sr=args.sample_rate, mono=True)
                    except Exception:
                        continue
                    ft = features(w, args.sample_rate)
                    if ft:
                        real_rows[cond].append(ft)
                        wrr.writerow([cond, os.path.basename(fp)] + [f'{ft[k]:.4f}' for k in FEAT_KEYS])
                print(f'  [real ] {cond:12s} n={len(real_rows[cond])}')
        frcsv.close()
        real_agg = {c: agg(r) for c, r in real_rows.items()}
        print_table(f'REAL recordings  (≤{args.real_per_cond}/cond)', real_agg)

    # ---- synth-vs-real trend agreement ----
    if real_agg:
        print(f"\n{'='*100}\nTREND AGREEMENT  (does synthetic dB-direction match real?)\n{'='*100}")
        print("  feature       | types where synth dir == real dir (40->80 slope sign)")
        for feat in FEAT_KEYS:
            agree = []
            for t in TYPES:
                cs = [f'{t}_{db}' for db in DBS]
                if all(c in syn_agg and syn_agg[c][feat][2] > 0 and real_agg[c][feat][2] > 0 for c in cs):
                    ss = syn_agg[cs[-1]][feat][0] - syn_agg[cs[0]][feat][0]
                    rs = real_agg[cs[-1]][feat][0] - real_agg[cs[0]][feat][0]
                    agree.append((t, np.sign(ss) == np.sign(rs)))
            n_ok = sum(1 for _, ok in agree if ok)
            tags = " ".join(f"{t}{'✓' if ok else '✗'}" for t, ok in agree)
            print(f"  {feat:13s} | {n_ok}/{len(agree)}   {tags}")
    print(f"\nCSVs + summary written under {args.out_dir}/")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--qwen_pretrain_path', required=True)
    p.add_argument('--llm_ckpt', required=True)
    p.add_argument('--pretrained_dir', default='pretrained_models/Fun-CosyVoice3-0.5B')
    p.add_argument('--spk_embedding', required=True)
    p.add_argument('--spk', default='tianqing')
    p.add_argument('--noise_bank', default='/data2/niushihao/datasets/lombard/noise_bank.pt')
    p.add_argument('--text_file', default='data/stage1/text')
    p.add_argument('--n_texts', type=int, default=100)
    p.add_argument('--instruct', default='You are a helpful assistant.<|endofprompt|>')
    p.add_argument('--types', nargs='+', default=None, help='override noise types (e.g. DEMAND names); default=5 NOISEX')
    p.add_argument('--real_dir', default='/data2/niushihao/datasets/lombard/stage1_wav')
    p.add_argument('--real_per_cond', type=int, default=80)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--save_wav', action='store_true')
    p.add_argument('--sample_rate', type=int, default=24000)
    p.add_argument('--seed', type=int, default=1986)
    p.add_argument('--device', default='cuda')
    main(p.parse_args())
