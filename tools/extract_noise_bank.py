#!/usr/bin/env python3
# Copyright (c) 2024
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Pre-compute a frozen-BEATs noise bank for environment-conditioned TTS.

For each (noise type x dB level) we randomly crop K windows from the (long,
stationary) NOISEX recording, optionally RMS-normalize + apply a *centered*
SPL gain so the dB level is encoded into the BEATs vector, then store the
pooled 768-d vectors.

Output: noise_bank.pt = { f"{type}_{db}": FloatTensor(K, 768) }

The bank is tiny (5 types x 3 dB x K), so it is cheap to recompute and to load
once at training time. Run on CPU (no GPU needed).
"""
import argparse
import glob
import os
import random

import torch
import torchaudio

from cosyvoice.beats.noise_encoder import BeatsNoiseEncoder


def load_wav(path):
    wav, sr = torchaudio.load(path)
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav.squeeze(0), sr  # (T,), sr


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    enc = BeatsNoiseEncoder(args.beats_ckpt)
    enc.beats.to(args.device)

    wav_paths = sorted(glob.glob(os.path.join(args.noise_dir, '*.wav')))
    assert wav_paths, f'no wav under {args.noise_dir}'
    dbs = [int(x) for x in args.dbs]

    bank = {}
    meta = {'center_db': args.center_db, 'ref_rms': args.ref_rms,
            'normalize': args.normalize, 'scale': args.scale,
            'crop_sec': args.crop_sec, 'num_crops': args.num_crops,
            'types': [], 'dbs': dbs}

    for path in wav_paths:
        ntype = os.path.splitext(os.path.basename(path))[0]
        meta['types'].append(ntype)
        wav, sr = load_wav(path)
        win = int(args.crop_sec * sr)
        assert wav.numel() >= win, f'{ntype}: too short for {args.crop_sec}s window'
        for db in dbs:
            # centered SPL gain: center_db -> x1, +20dB -> x10, -20dB -> x0.1
            gain = 10.0 ** ((db - args.center_db) / 20.0) if args.scale else 1.0
            vecs = []
            for _ in range(args.num_crops):
                start = random.randint(0, wav.numel() - win)
                crop = wav[start:start + win].clone()
                if args.normalize:
                    rms = crop.pow(2).mean().sqrt().clamp_min(1e-8)
                    crop = crop / rms * args.ref_rms
                crop = crop * gain
                vecs.append(enc.extract(crop, sr))
            bank[f'{ntype}_{db}'] = torch.stack(vecs, dim=0)  # (K, 768)
            print(f'{ntype}_{db}: {tuple(bank[f"{ntype}_{db}"].shape)} gain={gain:.4g}')

    torch.save({'bank': bank, 'meta': meta}, args.out)
    print(f'\nsaved {len(bank)} conditions -> {args.out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--noise_dir', required=True, help='dir with the NOISEX *.wav files')
    p.add_argument('--beats_ckpt', default='/data2/niushihao/codes/beats/BEATs_iter3_plus_AS2M.pt')
    p.add_argument('--out', required=True, help='output noise_bank.pt path')
    p.add_argument('--dbs', nargs='+', default=['40', '60', '80'])
    p.add_argument('--center_db', type=float, default=60.0)
    p.add_argument('--ref_rms', type=float, default=0.05)
    p.add_argument('--num_crops', type=int, default=20)
    p.add_argument('--crop_sec', type=float, default=5.0)
    p.add_argument('--normalize', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--scale', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--seed', type=int, default=1986)
    p.add_argument('--device', default='cuda')
    main(p.parse_args())
