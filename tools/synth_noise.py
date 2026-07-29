#!/usr/bin/env python3
# Copyright (c) 2024
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Synthesize audio from the BEATs-noise-conditioned CosyVoice3 LLM.

Full pipeline: noise-LM (text + noise prefix -> speech tokens) -> flow (tokens +
speaker embedding -> mel) -> hift (mel -> waveform). The speaker embedding is held
FIXED across conditions so the ONLY thing that changes is the noise condition,
letting you listen to the Lombard effect at different scene x dB combinations.

The flow/hift are the unchanged pretrained CosyVoice3 modules (loaded from the
pretrained cosyvoice3.yaml + flow.pt/hift.pt). Nothing upstream is modified.

Example:
  python tools/synth_noise.py \
    --config examples/libritts/cosyvoice3/conf/cosyvoice3_noise.yaml \
    --qwen_pretrain_path pretrained_models/Fun-CosyVoice3-0.5B/CosyVoice-BlankEN \
    --llm_ckpt examples/libritts/cosyvoice3/exp/cosyvoice3_noise_adapter/llm/epoch_97_whole.pt \
    --pretrained_dir pretrained_models/Fun-CosyVoice3-0.5B \
    --spk_embedding examples/libritts/cosyvoice3/data/stage1_dev/spk2embedding.pt \
    --out_dir examples/libritts/cosyvoice3/synth_out/adapter_ep97 \
    --conditions none white_40 white_60 white_80 babble_40 babble_60 babble_80 volvo_60
"""
import argparse
import os

import torch
import torchaudio
from hyperpyyaml import load_hyperpyyaml

from cosyvoice.dataset.processor_noise import noise_vector_from_bank


def gen_tokens(model, tokenizer, text, instruct, device, noise_vec, level, seed):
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
    return torch.tensor([toks], dtype=torch.int32)


def load_spk_embedding(path, spk=''):
    """Return (name, (1,192) tensor). Supports two on-disk formats:
       - spk2embedding.pt : {spk: list/array(192,)}
       - spk2info.pt      : {spk: {'embedding': Tensor(1,192), ...}}"""
    obj = torch.load(path, map_location='cpu')
    name = spk if spk in obj else sorted(obj)[0]
    v = obj[name]
    if isinstance(v, dict):
        v = v['embedding']
    emb = torch.as_tensor(v, dtype=torch.float32).reshape(1, -1)
    return name, emb


def token2wav(flow, hift, token, spk_emb, device):
    token_len = torch.tensor([token.shape[1]], dtype=torch.int32).to(device)
    empty_tok = torch.zeros(1, 0, dtype=torch.int32).to(device)
    empty_feat = torch.zeros(1, 0, 80).to(device)
    mel, _ = flow.inference(token=token.to(device),
                            token_len=token_len,
                            prompt_token=empty_tok,
                            prompt_token_len=torch.tensor([0], dtype=torch.int32).to(device),
                            prompt_feat=empty_feat,
                            prompt_feat_len=torch.tensor([0], dtype=torch.int32).to(device),
                            embedding=spk_emb.to(device),
                            streaming=False,
                            finalize=True)
    speech, _ = hift.inference(speech_feat=mel, finalize=True)
    return speech.cpu()


def main(args):
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. noise LLM (+ tokenizer) from the noise config
    with open(args.config) as f:
        configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path})
    llm = configs['llm']
    sd = torch.load(args.llm_ckpt, map_location='cpu')
    missing, unexpected = llm.load_state_dict(sd, strict=False)
    print(f'[llm ] loaded {args.llm_ckpt} | missing={len(missing)} unexpected={len(unexpected)}')
    llm = llm.to(device).eval()
    tokenizer = configs['get_tokenizer']()

    # 2. unchanged pretrained flow + hift from cosyvoice3.yaml
    cv3_yaml = args.cosyvoice3_config or os.path.join(args.pretrained_dir, 'cosyvoice3.yaml')
    with open(cv3_yaml) as f:
        cv3 = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path})
    flow, hift = cv3['flow'], cv3['hift']
    flow.load_state_dict(torch.load(os.path.join(args.pretrained_dir, 'flow.pt'), map_location='cpu'), strict=True)
    hift_sd = {k.replace('generator.', ''): v for k, v in
               torch.load(os.path.join(args.pretrained_dir, 'hift.pt'), map_location='cpu').items()}
    hift.load_state_dict(hift_sd, strict=True)
    flow, hift = flow.to(device).eval(), hift.to(device).eval()
    print('[flow/hift] loaded pretrained weights')

    # 3. fixed speaker embedding (only the noise condition varies)
    spk, spk_emb = load_spk_embedding(args.spk_embedding, args.spk)
    print(f'[spk ] using speaker {spk} (emb dim {spk_emb.shape[1]})')

    dbs = {'40': 0, '60': 1, '80': 2}
    for cond in args.conditions:
        if cond == 'none':
            vec, lvl = None, None
        else:
            ntype, db = cond.rsplit('_', 1)
            vec = noise_vector_from_bank(args.noise_bank, ntype, int(db))
            lvl = dbs.get(db)
        with torch.inference_mode():
            token = gen_tokens(llm, tokenizer, args.text, args.instruct, device, vec, lvl, args.seed)
            wav = token2wav(flow, hift, token, spk_emb, device)
        out = os.path.join(args.out_dir, f'{cond}.wav')
        torchaudio.save(out, wav, args.sample_rate)
        dur = wav.shape[1] / args.sample_rate
        print(f'[{cond:10s}] tokens={token.shape[1]:4d}  {dur:5.2f}s  -> {out}')

    print(f'\nDone. Listen under {args.out_dir}/ (same text + same speaker, noise varies).')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, help='noise LLM config (cosyvoice3_noise[_lora].yaml)')
    p.add_argument('--qwen_pretrain_path', required=True)
    p.add_argument('--llm_ckpt', required=True)
    p.add_argument('--pretrained_dir', default='pretrained_models/Fun-CosyVoice3-0.5B')
    p.add_argument('--cosyvoice3_config', default=None, help='defaults to <pretrained_dir>/cosyvoice3.yaml')
    p.add_argument('--spk_embedding', required=True, help='spk2embedding.pt (campplus 192-d)')
    p.add_argument('--spk', default='', help='speaker id key; default = first sorted')
    p.add_argument('--noise_bank', default='/data2/niushihao/datasets/lombard/noise_bank.pt')
    p.add_argument('--text', default='与同事一起进行头脑风暴，制定一份新产品的营销计划。')
    p.add_argument('--instruct', default='You are a helpful assistant.<|endofprompt|>')
    p.add_argument('--conditions', nargs='+',
                   default=['none', 'white_40', 'white_60', 'white_80',
                            'babble_40', 'babble_60', 'babble_80', 'volvo_60'])
    p.add_argument('--out_dir', required=True, help='directory to write <condition>.wav files')
    p.add_argument('--sample_rate', type=int, default=24000)
    p.add_argument('--seed', type=int, default=1986)
    p.add_argument('--device', default='cuda')
    main(p.parse_args())
