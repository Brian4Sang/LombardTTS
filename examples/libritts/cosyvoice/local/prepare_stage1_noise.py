#!/usr/bin/env python3
# Copyright (c) 2024
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Prepare the Lombard `stage1_instruction` corpus for CosyVoice3 + noise training.

Each utterance filename encodes everything we need:
    {id}_{noisetype}_{db}db_{gender}_{start}_{end}.wav
e.g. 1000_babble_40db_F_3099.13_3104.99.wav
The transcript lives in stage1_instruction_6000.txt as `{stem}. {text}` lines.

Produces a kaldi-style data dir:
    wav.scp / text / utt2spk / spk2utt / instruct   (standard CosyVoice inputs)
    utt2noise.json                                  ({utt: [type, db]} for noise conditioning)

Notes:
- Noise type 'vovlo' in filenames is mapped to 'volvo' to match the noise_bank keys.
- spk = leading id (groups the 3 dB takes of the same content); per-utt embeddings
  are used by default so exact speaker grouping is not critical.
- The 3 dB takes of one id share identical text (parallel across dB).
"""
import argparse
import json
import os
import re

PAT = re.compile(r'^(\d+)_([a-zA-Z0-9]+)_(\d+)db_([FM])_([\d.]+)_([\d.]+)$')
# filename noise-type spelling -> noise_bank.pt key spelling
TYPE_ALIAS = {'vovlo': 'volvo'}
VALID_TYPES = {'babble', 'white', 'factory1', 'factory2', 'volvo'}
VALID_DBS = {40, 60, 80}


def main(args):
    os.makedirs(args.des_dir, exist_ok=True)

    # 1. read transcripts: lines look like "1000_babble_40db_F_3099.13_3104.99. <text>"
    utt2text = {}
    with open(args.meta, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line.strip():
                continue
            key, _, text = line.partition(' ')
            utt = key.rstrip('.')
            utt2text[utt] = text.strip()

    wav_scp, text_lines, utt2spk, instruct_lines = [], [], [], []
    utt2noise, spk2utt = {}, {}
    missing_wav = missing_text = bad = 0

    for utt, text in utt2text.items():
        m = PAT.match(utt)
        if not m:
            bad += 1
            continue
        spk, ntype, db, gender, st, en = m.groups()
        db = int(db)
        ntype = TYPE_ALIAS.get(ntype, ntype)
        if ntype not in VALID_TYPES or db not in VALID_DBS:
            bad += 1
            continue
        wav = os.path.join(args.wav_dir, utt + '.wav')
        if not os.path.exists(wav):
            missing_wav += 1
            continue
        if not text:
            missing_text += 1
            continue
        wav_scp.append(f'{utt} {wav}')
        text_lines.append(f'{utt} {text}')
        utt2spk.append(f'{utt} {spk}')
        instruct_lines.append(f'{utt} {args.instruct}')
        utt2noise[utt] = [ntype, db]
        spk2utt.setdefault(spk, []).append(utt)

    def dump(name, lines):
        with open(os.path.join(args.des_dir, name), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')

    dump('wav.scp', sorted(wav_scp))
    dump('text', sorted(text_lines))
    dump('utt2spk', sorted(utt2spk))
    dump('instruct', sorted(instruct_lines))
    dump('spk2utt', sorted(f'{spk} ' + ' '.join(sorted(u)) for spk, u in spk2utt.items()))
    with open(os.path.join(args.des_dir, 'utt2noise.json'), 'w', encoding='utf-8') as f:
        json.dump(utt2noise, f, ensure_ascii=False, indent=0)

    print(f'kept {len(wav_scp)} utts | spk {len(spk2utt)} | '
          f'missing_wav {missing_wav} | missing_text {missing_text} | bad {bad}')
    print(f'wrote wav.scp/text/utt2spk/spk2utt/instruct/utt2noise.json -> {args.des_dir}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--meta', required=True, help='stage1_instruction_6000.txt')
    p.add_argument('--wav_dir', required=True, help='dir with extracted *.wav')
    p.add_argument('--des_dir', required=True)
    p.add_argument('--instruct', default='You are a helpful assistant.<|endofprompt|>')
    main(p.parse_args())
