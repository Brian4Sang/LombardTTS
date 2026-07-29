#!/usr/bin/env python3
# Copyright (c) 2024
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Token-level verification that the BEATs noise condition actually steers the LLM.

Loads a trained CosyVoice3NoiseLM (no flow/hift needed), generates speech tokens
for the SAME text under several noise conditions with an identical RNG seed, and
reports how much the generated token sequences differ. If conditioning works, the
sequences should diverge across conditions (and especially across dB within a type).

Example:
  python tools/verify_noise_llm.py \
    --config examples/libritts/cosyvoice3/conf/cosyvoice3_noise.yaml \
    --qwen_pretrain_path pretrained_models/Fun-CosyVoice3-0.5B/CosyVoice-BlankEN \
    --llm_ckpt exp/cosyvoice3_noise/llm/epoch_X.pt \
    --noise_bank /data2/niushihao/datasets/lombard/noise_bank.pt \
    --text "请简要介绍一下你自己。" \
    --conditions white_40 white_80 babble_40 babble_80 volvo_60
"""
import argparse
import difflib

import torch
from hyperpyyaml import load_hyperpyyaml

from cosyvoice.dataset.processor_noise import noise_vector_from_bank


def gen(model, tokenizer, text, instruct, device, noise_vec, level, seed):
    prompt_ids = torch.tensor([tokenizer.encode(instruct, allowed_special='all')], dtype=torch.int32).to(device)
    text_ids = torch.tensor([tokenizer.encode(text, allowed_special='all')], dtype=torch.int32).to(device)
    empty_tok = torch.zeros(1, 0, dtype=torch.int32).to(device)
    ne = None if noise_vec is None else noise_vec.unsqueeze(0).to(device)
    nl = None if level is None else torch.tensor([level]).to(device)
    torch.manual_seed(seed)
    toks = list(model.inference(
        text=text_ids, text_len=torch.tensor([text_ids.shape[1]], dtype=torch.int32).to(device),
        prompt_text=prompt_ids, prompt_text_len=torch.tensor([prompt_ids.shape[1]], dtype=torch.int32).to(device),
        prompt_speech_token=empty_tok, prompt_speech_token_len=torch.tensor([0], dtype=torch.int32).to(device),
        embedding=torch.zeros(0).to(device), noise_embedding=ne, noise_level=nl))
    return toks


def main(args):
    device = torch.device(args.device)
    with open(args.config) as f:
        configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path})
    model = configs['llm']
    sd = torch.load(args.llm_ckpt, map_location='cpu')
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f'loaded {args.llm_ckpt} | missing={len(missing)} unexpected={len(unexpected)}')
    model = model.to(device).eval()
    tokenizer = configs['get_tokenizer']()

    dbs = {'40': 0, '60': 1, '80': 2}
    results = {}
    for cond in args.conditions:
        if cond == 'none':
            vec, lvl = None, None
        else:
            ntype, db = cond.rsplit('_', 1)
            vec = noise_vector_from_bank(args.noise_bank, ntype, int(db))
            lvl = dbs[db]
        toks = gen(model, tokenizer, args.text, args.instruct, device, vec, lvl, args.seed)
        results[cond] = toks
        print(f'[{cond:12s}] #tokens={len(toks)}  head={toks[:12]}')

    print('\npairwise similarity (token-sequence ratio; lower = more divergent):')
    conds = list(results)
    for i in range(len(conds)):
        for j in range(i + 1, len(conds)):
            a, b = results[conds[i]], results[conds[j]]
            r = difflib.SequenceMatcher(a=a, b=b).ratio()
            print(f'  {conds[i]:12s} vs {conds[j]:12s}  ratio={r:.3f}  len {len(a)} vs {len(b)}')
    print('\nIf conditioning works, ratios should be clearly <1.0, and dB pairs within '
          'a type (e.g. white_40 vs white_80) should differ noticeably.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--qwen_pretrain_path', required=True)
    p.add_argument('--llm_ckpt', required=True)
    p.add_argument('--noise_bank', default='/data2/niushihao/datasets/lombard/noise_bank.pt')
    p.add_argument('--text', default='请简要介绍一下你自己。')
    p.add_argument('--instruct', default='You are a helpful assistant.<|endofprompt|>')
    p.add_argument('--conditions', nargs='+',
                   default=['white_40', 'white_80', 'babble_40', 'babble_80', 'volvo_60'])
    p.add_argument('--seed', type=int, default=1986)
    p.add_argument('--device', default='cuda')
    main(p.parse_args())
