# Copyright (c) 2024
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Additive data-pipeline processor for BEATs environment/noise conditioning.

`add_noise_to_batch` runs AFTER the standard `padding` collate. It uses the
preserved `batch['utts']` ordering to look up each utterance's noise condition
(type, dB) and inject a BEATs vector + level index into the batch. This needs no
change to the upstream `padding` / `make_parquet_list` code.

Inputs:
  - utt2noise: path to a JSON `{utt: [type, db]}` (db is int, e.g. 40/60/80).
  - noise_bank: path to the `noise_bank.pt` produced by tools/extract_noise_bank.py,
    a dict {'bank': {f'{type}_{db}': (K,768)}, 'meta': {...}}.

Utterances missing from utt2noise get a zero vector and level -1 (no-condition).
"""
import json
import random

import torch

_CACHE = {}


def dummy_speech_feat(data, token_mel_ratio=2, mode='train'):
    """Lightweight replacement for compute_fbank during LLM-only training.

    The LLM reads speech_token straight from parquet and never uses speech_feat
    (only the flow model does), but the upstream `padding` collate requires the
    field. So instead of computing a real mel-spectrogram (expensive STFT per
    sample, which starves the GPU on a busy machine) we emit a zero tensor sized
    to the token length, preserving `sort` / dynamic-batch frame accounting.
    """
    for sample in data:
        n = len(sample['speech_token']) * token_mel_ratio if 'speech_token' in sample else 1
        sample['speech_feat'] = torch.zeros(max(1, n), 80)
        yield sample


def align_feat_to_token(data, token_mel_ratio=2, mode='train'):
    """Trim speech_feat / speech_token to a consistent length (flow training).

    The OFFLINE speech_token from parquet and the online mel (compute_fbank
    zero-pads the wav to a multiple of 960 samples for online extraction)
    disagree by 1-2 frames; the CFM loss concatenates x/mu/cond frame-wise so
    lengths must match exactly. Trim both to the shorter side (<=2 frames, at
    the utterance tail, harmless).
    """
    for sample in data:
        n_tok = min(len(sample['speech_token']),
                    sample['speech_feat'].size(0) // token_mel_ratio)
        sample['speech_token'] = sample['speech_token'][:n_tok]
        sample['speech_feat'] = sample['speech_feat'][:n_tok * token_mel_ratio]
        yield sample


def noise_vector_from_bank(noise_bank, ntype, db, mode='mean'):
    """Deterministic (768,) noise vector for a given (type, db) condition, for inference.
    `ntype` accepts the corpus spelling too (e.g. 'vovlo' -> 'volvo')."""
    obj = torch.load(noise_bank, map_location='cpu')
    bank = obj['bank']
    ntype = {'vovlo': 'volvo'}.get(ntype, ntype)
    key = f'{ntype}_{int(db)}'
    if key not in bank:
        raise KeyError(f'{key} not in noise bank (keys: {sorted(bank)})')
    vecs = bank[key].float()
    return vecs.mean(dim=0) if mode == 'mean' else vecs[0]


def _load(utt2noise, noise_bank):
    key = (utt2noise, noise_bank)
    if key not in _CACHE:
        with open(utt2noise) as f:
            u2n = {k: (v[0], int(v[1])) for k, v in json.load(f).items()}
        obj = torch.load(noise_bank, map_location='cpu')
        bank = {k: v.float() for k, v in obj['bank'].items()}
        dbs = sorted(obj['meta']['dbs'])
        dim = next(iter(bank.values())).size(1)
        _CACHE[key] = (u2n, bank, {db: i for i, db in enumerate(dbs)}, dim)
    return _CACHE[key]


def add_noise_to_batch(data, utt2noise, noise_bank, mode='train'):
    u2n, bank, db2level, dim = _load(utt2noise, noise_bank)
    for batch in data:
        embs, levels = [], []
        for utt in batch['utts']:
            cond = u2n.get(utt)
            if cond is not None and f'{cond[0]}_{cond[1]}' in bank:
                vecs = bank[f'{cond[0]}_{cond[1]}']            # (K, 768)
                if mode == 'train':
                    emb = vecs[random.randint(0, vecs.size(0) - 1)]
                else:
                    emb = vecs.mean(dim=0)                      # deterministic for cv/eval
                lvl = db2level[cond[1]]
            else:
                emb = torch.zeros(dim)
                lvl = -1
            embs.append(emb)
            levels.append(lvl)
        batch['noise_embedding'] = torch.stack(embs, dim=0)     # (B, 768)
        batch['noise_level'] = torch.tensor(levels, dtype=torch.int64)  # (B,)
        yield batch
