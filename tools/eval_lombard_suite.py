#!/usr/bin/env python3
"""Lombard TTS evaluation suite (metrics plan: claude_logs/lombard_tts_metrics_plan.md).

Four metric groups over a FIXED validation set, comparable across checkpoints:
  1. content   : whisper CER, CER_gap vs base(=none condition), bad-case rate
  2. speaker   : campplus cosine SIM, SIM_gap vs base
  3. direction : per-triplet Direction Accuracy (f80>f40) + Monotonicity
  4. magnitude : Delta_syn(80-40), Delta_ratio = Delta_syn / Delta_real

Datasets: A = stage1_instruction dev split (in-domain heldout texts),
          B = stage1_read (cross-text / cross-style generalization).
Deltas are computed within each set; never across sets.

Subcommands (run in order; evalset/realstats/spktable only once):
  evalset    build fixed text list (A: dev ids, B: read ids), deterministic
  realstats  per-triplet features of real recordings -> Delta_real per type
  spktable   build eval speaker table: dev ids (from spk2embedding.pt) +
             B-only ids (campplus computed from read wavs; unseen anywhere)
  synth      synthesize evalset for one ckpt: none + 5 types x 3 dB per text,
             speech tokens generated ONCE per (text, cond) and vocoded per
             speaker (the LLM takes no speaker input). --text_shard i n
             splits texts for multi-GPU runs.
  metrics    features + all four metric groups -> CSVs + markdown summary.
             Direction/Monotonicity are judged AGAINST THE REAL direction of
             the same set+type (sign of Delta_real), not a fixed "up" rule.

Example:
  python tools/eval_lombard_suite.py evalset
  python tools/eval_lombard_suite.py realstats
  python tools/eval_lombard_suite.py synth --tag k4_ep99 \
      --config examples/libritts/cosyvoice3/conf/cosyvoice3_noise_k4.yaml \
      --llm_ckpt .../epoch_99_whole.pt
  python tools/eval_lombard_suite.py metrics --tag k4_ep99 --asr --sim
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_noise_features import features, FEAT_KEYS  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EG = os.path.join(REPO, 'examples/libritts/cosyvoice3')
SUITE_DIR = os.path.join(EG, 'eval_out/lombard_suite')
PM = os.path.join(REPO, 'pretrained_models/Fun-CosyVoice3-0.5B')

TYPES = ['white', 'babble', 'factory1', 'factory2', 'volvo']
DBS = [40, 60, 80]
NAME2BANK = {'vovlo': 'volvo'}
STEM_RE = re.compile(r'^(\d+)_([a-z0-9]+)_(\d+)db_([MF])_[\d.]+_[\d.]+$')

A_TEXT = os.path.join(EG, 'data/stage1_dev/text')
A_WAVSCP = os.path.join(EG, 'data/stage1_dev/wav.scp')
B_WAV_DIR = '/data2/niushihao/datasets/lombard/stage1_read_wav'
B_TXT = os.path.join(B_WAV_DIR, 'stage1_read_6000.txt')
B_LINE_RE = re.compile(r'^(\d+_[a-z0-9]+_\d+db_[MF]_[\d.]+_[\d.]+)\.\s*(.*)$')

DIR_FEATS = ['rms_db', 'hf_ratio', 'centroid', 'f0_mean', 'f0_std', 'voiced_ratio']


def parse_stem(stem):
    m = STEM_RE.match(stem)
    if not m:
        return None
    uid, ntype, db, gender = m.groups()
    return uid, NAME2BANK.get(ntype, ntype), int(db), gender


# ----------------------------------------------------------------- evalset --
def cmd_evalset(args):
    import random
    # A: dev split, one text per id
    a_by_id = {}
    for line in open(A_TEXT, encoding='utf-8'):
        utt, text = line.strip().split(maxsplit=1)
        uid = utt.split('_')[0]
        a_by_id.setdefault(uid, text)
    a_ids = sorted(a_by_id)
    random.Random(args.seed).shuffle(a_ids)
    a_sel = [{'id': i, 'text': a_by_id[i]} for i in a_ids[:args.n_texts]]

    # B: read corpus, one text per id
    b_by_id = {}
    for line in open(B_TXT, encoding='utf-8'):
        m = B_LINE_RE.match(line.strip())
        if m:
            uid = m.group(1).split('_')[0]
            b_by_id.setdefault(uid, m.group(2).strip())
    b_ids = sorted(b_by_id)
    random.Random(args.seed + 1).shuffle(b_ids)
    b_sel = [{'id': i, 'text': b_by_id[i]} for i in b_ids[:args.n_texts]]

    os.makedirs(SUITE_DIR, exist_ok=True)
    out = os.path.join(SUITE_DIR, 'evalset.json')
    json.dump({'seed': args.seed, 'A': a_sel, 'B': b_sel},
              open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'evalset: A={len(a_sel)} texts (dev ids), B={len(b_sel)} texts (read ids) -> {out}')


# ----------------------------------------------------------------- collect --
def _real_paths_by_id():
    """id -> [wav paths] for both corpora (A: dev split, B: read corpus)."""
    a_paths, b_paths = {}, {}
    for line in open(A_WAVSCP):
        utt, path = line.strip().split(maxsplit=1)
        p = parse_stem(utt)
        if p:
            a_paths.setdefault(p[0], []).append(path)
    for fn in os.listdir(B_WAV_DIR):
        if fn.endswith('.wav'):
            p = parse_stem(fn[:-4])
            if p:
                b_paths.setdefault(p[0], []).append(os.path.join(B_WAV_DIR, fn))
    return {'A': a_paths, 'B': b_paths}


def cmd_collect(args):
    """Copy the real recordings matching the evalset (n_texts ids x 3 dB per
    set) into SUITE_DIR/real_wav/{A,B}/ so the testset is self-contained and
    Delta_real can be computed text-paired with synthesis."""
    import shutil
    evalset = json.load(open(os.path.join(SUITE_DIR, 'evalset.json'), encoding='utf-8'))
    by_set = _real_paths_by_id()
    for set_name in ['A', 'B']:
        dst_dir = os.path.join(SUITE_DIR, 'real_wav', set_name)
        os.makedirs(dst_dir, exist_ok=True)
        n = 0
        with open(os.path.join(SUITE_DIR, 'real_wav', f'{set_name}.text'), 'w',
                  encoding='utf-8') as fh:
            for item in evalset[set_name]:
                for src in sorted(by_set[set_name].get(item['id'], [])):
                    dst = os.path.join(dst_dir, os.path.basename(src))
                    if not os.path.exists(dst):
                        shutil.copy2(src, dst)
                    fh.write(f'{os.path.basename(src)[:-4]} {item["text"]}\n')
                    n += 1
        print(f'[{set_name}] {n} real wavs -> {dst_dir}')


# --------------------------------------------------------------- realstats --
def _feat_job(item):
    import librosa
    key, path = item
    try:
        wav, sr = librosa.load(path, sr=None, mono=True)
        f = features(wav, sr)
        return key, f
    except Exception:
        return key, None


def _triplet_rows(utt2meta, out_csv, workers=8):
    """features for every wav; returns rows dict[(uid)] -> {db: feats}"""
    from concurrent.futures import ProcessPoolExecutor
    items = [(k, v['path']) for k, v in utt2meta.items()]
    results = {}
    with ProcessPoolExecutor(workers) as ex:
        for key, f in ex.map(_feat_job, items, chunksize=4):
            if f is not None:
                results[key] = f
    with open(out_csv, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['utt', 'id', 'type', 'db'] + FEAT_KEYS)
        for k, f in sorted(results.items()):
            m = utt2meta[k]
            w.writerow([k, m['id'], m['type'], m['db']] + [f'{f[x]:.6g}' for x in FEAT_KEYS])
    return results


def _collect_real(wavs):
    """wavs: list[(utt_stem, path)] -> utt2meta for complete 3-dB triplets."""
    utt2meta, by_id = {}, {}
    for stem, path in wavs:
        p = parse_stem(stem)
        if p is None:
            continue
        uid, ntype, db, _ = p
        utt2meta[stem] = dict(id=uid, type=ntype, db=db, path=path)
        by_id.setdefault(uid, set()).add(db)
    keep = {u for u, dbs in by_id.items() if dbs == set(DBS)}
    return {k: v for k, v in utt2meta.items() if v['id'] in keep}


def cmd_realstats(args):
    """Features + per-type Delta_real over the COLLECTED evalset real wavs
    (run `collect` first), so the real reference is text-paired with synthesis."""
    summary = {}
    for set_name in ['A', 'B']:
        d = os.path.join(SUITE_DIR, 'real_wav', set_name)
        wavs = [(fn[:-4], os.path.join(d, fn)) for fn in os.listdir(d) if fn.endswith('.wav')]
        meta = _collect_real(wavs)
        print(f'{set_name} real: {len(meta)} wavs ({len(meta)//3} triplets)')
        rows = _triplet_rows(meta, os.path.join(SUITE_DIR, f'real_{set_name}.csv'), args.workers)
        summary[set_name] = _delta_summary(meta, rows)
    json.dump(summary, open(os.path.join(SUITE_DIR, 'real_deltas.json'), 'w'), indent=1)
    print('real deltas ->', os.path.join(SUITE_DIR, 'real_deltas.json'))
    for name in summary:
        print(f'  [{name}] rms_db delta per type:',
              {t: round(v['rms_db'], 2) for t, v in summary[name].items()})


def _delta_summary(meta, rows):
    """mean(f80 - f40) per noise type over complete triplets."""
    tri = {}
    for utt, f in rows.items():
        m = meta[utt]
        tri.setdefault((m['id'], m['type']), {})[m['db']] = f
    out = {}
    for (uid, ntype), by_db in tri.items():
        if set(by_db) != set(DBS):
            continue
        out.setdefault(ntype, []).append(
            {k: by_db[80][k] - by_db[40][k] for k in FEAT_KEYS})
    return {t: {k: float(np.mean([d[k] for d in ds])) for k in FEAT_KEYS}
            for t, ds in out.items()}


# ---------------------------------------------------------------- spktable --
def _campplus_embed(sess, path):
    import torchaudio
    import torchaudio.compliance.kaldi as kaldi
    audio, sr = torchaudio.load(path)
    if sr != 16000:
        audio = torchaudio.transforms.Resample(sr, 16000)(audio)
    feat = kaldi.fbank(audio, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    return torch.tensor(sess.run(None, {sess.get_inputs()[0].name:
                                        feat.unsqueeze(0).numpy()})[0]).flatten()


def cmd_spktable(args):
    import onnxruntime
    table = {}
    dev = torch.load(os.path.join(EG, 'data/stage1_dev/spk2embedding.pt'), map_location='cpu')
    for s in args.dev_spks:
        table[s] = torch.as_tensor(dev[s], dtype=torch.float32).flatten()
    if args.b_spks:
        sess = onnxruntime.InferenceSession(os.path.join(PM, 'campplus.onnx'),
                                            providers=['CPUExecutionProvider'])
        by_id = {}
        for fn in os.listdir(B_WAV_DIR):
            if fn.endswith('.wav'):
                p = parse_stem(fn[:-4])
                if p and p[0] in args.b_spks:
                    by_id.setdefault(p[0], []).append(os.path.join(B_WAV_DIR, fn))
        for uid in args.b_spks:
            embs = [_campplus_embed(sess, p) for p in sorted(by_id[uid])]
            table['b' + uid] = torch.stack(embs).mean(0)
    os.makedirs(SUITE_DIR, exist_ok=True)
    out = os.path.join(SUITE_DIR, 'eval_spk2emb.pt')
    torch.save({k: v.tolist() for k, v in table.items()}, out)
    print(f'speakers: {sorted(table)} -> {out}')


# ------------------------------------------------------------------- synth --
def _token2wav(flow, hift, token, spk_emb, device, noise_vec=None):
    """Like synth_noise.token2wav but can pass a noise vector to a
    noise-conditioned flow (CausalMaskedDiffWithDiTNoise)."""
    kw = {}
    if noise_vec is not None:
        kw['noise_embedding'] = noise_vec.unsqueeze(0).to(device)
    token_len = torch.tensor([token.shape[1]], dtype=torch.int32).to(device)
    empty_tok = torch.zeros(1, 0, dtype=torch.int32).to(device)
    empty_feat = torch.zeros(1, 0, 80).to(device)
    mel, _ = flow.inference(token=token.to(device), token_len=token_len,
                            prompt_token=empty_tok,
                            prompt_token_len=torch.tensor([0], dtype=torch.int32).to(device),
                            prompt_feat=empty_feat,
                            prompt_feat_len=torch.tensor([0], dtype=torch.int32).to(device),
                            embedding=spk_emb.to(device),
                            streaming=False, finalize=True, **kw)
    speech, _ = hift.inference(speech_feat=mel, finalize=True)
    return speech.cpu()


def cmd_synth(args):
    import torchaudio
    from hyperpyyaml import load_hyperpyyaml
    from synth_noise import gen_tokens, load_spk_embedding
    from cosyvoice.dataset.processor_noise import noise_vector_from_bank

    evalset = json.load(open(os.path.join(SUITE_DIR, 'evalset.json'), encoding='utf-8'))
    device = torch.device(args.device)
    out_dir = os.path.join(SUITE_DIR, args.tag)
    wav_dir = os.path.join(out_dir, 'wav')
    os.makedirs(wav_dir, exist_ok=True)

    with open(args.config) as f:
        configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path})
    llm = configs['llm']
    sd = torch.load(args.llm_ckpt, map_location='cpu')
    missing, unexpected = llm.load_state_dict(sd, strict=False)
    print(f'[llm] {args.llm_ckpt} missing={len(missing)} unexpected={len(unexpected)}')
    llm = llm.to(device).eval()
    tokenizer = configs['get_tokenizer']()

    with open(os.path.join(PM, 'cosyvoice3.yaml')) as f:
        cv3 = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path})
    hift = cv3['hift']
    if args.flow_config:
        # noise-conditioned flow (E-F): our subclass + trained whole ckpt
        with open(args.flow_config) as f:
            fcfg = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path,
                                                  'llm': None, 'hift': None, 'hifigan': None})
        flow = fcfg['flow']
        fsd = torch.load(args.flow_ckpt, map_location='cpu')
        fsd = {k: v for k, v in fsd.items() if k not in ('epoch', 'step')}
        fm, fu = flow.load_state_dict(fsd, strict=False)
        print(f'[flow] {args.flow_ckpt} missing={len(fm)} unexpected={len(fu)}')
    else:
        flow = cv3['flow']
        flow.load_state_dict(torch.load(os.path.join(PM, 'flow.pt'), map_location='cpu'), strict=True)
    hift.load_state_dict({k.replace('generator.', ''): v for k, v in
                          torch.load(os.path.join(PM, 'hift.pt'), map_location='cpu').items()}, strict=True)
    flow, hift = flow.to(device).eval(), hift.to(device).eval()
    spk_table = torch.load(os.path.join(SUITE_DIR, 'eval_spk2emb.pt'), map_location='cpu')
    spks = {s: torch.as_tensor(spk_table[s], dtype=torch.float32).reshape(1, -1)
            for s in args.spks}
    print(f'[spk] {sorted(spks)}')

    shard_i, shard_n = args.text_shard
    conds = ['none'] + [f'{t}_{d}' for t in args.types for d in DBS]
    rows = []
    tok_cache = {}
    for set_name in args.sets:
        items = evalset[set_name][:args.n_texts or None]
        items = [it for j, it in enumerate(items) if j % shard_n == shard_i]
        for item in items:
            for cond in conds:
                if cond == 'none':
                    vec, lvl = None, None
                    ntype, db = 'none', -1
                else:
                    ntype, db = cond.rsplit('_', 1)
                    vec = noise_vector_from_bank(args.noise_bank, ntype, int(db))
                    lvl = DBS.index(int(db))
                    db = int(db)
                lm_vec = None if args.no_lm_noise else vec
                flow_vec = vec if args.flow_noise else None
                outs = {s: os.path.join(wav_dir, f'{set_name}_{item["id"]}_{cond}_{s}.wav')
                        for s in spks}
                todo = {s: o for s, o in outs.items() if not os.path.exists(o)}
                if todo:
                    with torch.inference_mode():
                        # LLM takes no speaker input -> tokens shared across spks;
                        # with --no_lm_noise tokens are also shared across conds
                        ck = (item['id'], None if args.no_lm_noise else cond)
                        if ck not in tok_cache:
                            tok_cache.clear()
                            tok_cache[ck] = gen_tokens(llm, tokenizer, item['text'],
                                                       args.instruct, device, lm_vec,
                                                       None if lm_vec is None else lvl,
                                                       args.seed)
                        token = tok_cache[ck]
                        for s, out in todo.items():
                            wav = _token2wav(flow, hift, token, spks[s], device, flow_vec)
                            torchaudio.save(out, wav, 24000)
                for s, out in outs.items():
                    rows.append(dict(utt=os.path.basename(out)[:-4], set=set_name,
                                     id=item['id'], type=ntype, db=db, spk=s,
                                     text=item['text'], wav=out))
        print(f'[{set_name}] {len([r for r in rows if r["set"] == set_name])} utts done')
    mani = os.path.join(out_dir, f'manifest_shard{shard_i}.csv' if shard_n > 1 else 'manifest.csv')
    with open(mani, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('manifest ->', mani)


# ------------------------------------------------------------------- CER ----
CN_DIG = '零一二三四五六七八九'
CN_UNIT4 = ['', '万', '亿']


def _int2cn(n):
    if n == 0:
        return '零'
    parts = []
    ui = 0
    while n > 0 and ui < 3:
        n, rem = divmod(n, 10000)
        if rem or parts:
            parts.insert(0, _four2cn(rem) + CN_UNIT4[ui] if rem else '零')
        ui += 1
    s = ''.join(parts).strip('零')
    return re.sub('零+', '零', s)


def _four2cn(n):
    units = ['', '十', '百', '千']
    s, started = '', False
    for i in range(3, -1, -1):
        d = (n // 10 ** i) % 10
        if d:
            s += CN_DIG[d] + units[i]
            started = True
        elif started:
            s += '零'
    s = s.rstrip('零')
    return re.sub('^一十', '十', s)


def _numstr2cn(s):
    if '.' in s:
        a, b = s.split('.')
        return _int2cn(int(a)) + '点' + ''.join(CN_DIG[int(c)] for c in b)
    if len(s) > 8:  # long digit strings (ids/phones): read digit by digit
        return ''.join(CN_DIG[int(c)] for c in s)
    return _int2cn(int(s))


def norm_zh(text):
    """Normalize for CER: percent/number -> Chinese reading, drop non-CJK."""
    text = re.sub(r'(\d+(?:\.\d+)?)%', lambda m: '百分之' + _numstr2cn(m.group(1)), text)
    text = re.sub(r'\d{4}(?=年)', lambda m: ''.join(CN_DIG[int(c)] for c in m.group(0)), text)
    text = re.sub(r'\d+(?:\.\d+)?', lambda m: _numstr2cn(m.group(0)), text)
    return re.sub(r'[^一-鿿]', '', text)


def cer(ref, hyp):
    r, h = list(ref), list(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=np.int32)
    d[:, 0] = np.arange(len(r) + 1)
    d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[-1, -1] / max(len(r), 1)


# --------------------------------------------------------------------- asr --
def _load_manifest(out_dir):
    manifest = []
    for mani in sorted(glob.glob(os.path.join(out_dir, 'manifest*.csv'))):
        manifest += list(csv.DictReader(open(mani, encoding='utf-8')))
    return manifest


def cmd_asr(args):
    """Whisper CER over one shard of the manifest; resumable (appends only
    missing utts). Run N shards on N GPUs in parallel; `metrics` merges all
    asr*.csv afterwards."""
    import whisper
    out_dir = os.path.join(SUITE_DIR, args.tag)
    shard_i, shard_n = args.shard
    rows = sorted(_load_manifest(out_dir), key=lambda r: r['utt'])
    rows = [r for j, r in enumerate(rows) if j % shard_n == shard_i]
    out = os.path.join(out_dir, f'asr_shard{shard_i}.csv' if shard_n > 1 else 'asr.csv')
    done = set()
    if os.path.exists(out):
        done = {r['utt'] for r in csv.DictReader(open(out, encoding='utf-8'))}
    model = whisper.load_model('large-v3', device=args.device,
                               download_root='/data2/niushihao/models/whisper')
    with open(out, 'a' if done else 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        if not done:
            w.writerow(['utt', 'ref', 'hyp', 'cer'])
        n = 0
        for r in rows:
            if r['utt'] in done:
                continue
            hyp = model.transcribe(r['wav'], language='zh', temperature=0.0)['text']
            c = cer(norm_zh(r['text']), norm_zh(hyp))
            w.writerow([r['utt'], r['text'], hyp.strip(), f'{c:.4f}'])
            n += 1
            if n % 50 == 0:
                fh.flush()
                print(f'[shard {shard_i}] {n}/{len(rows) - len(done)}', flush=True)
    print(f'asr shard {shard_i}/{shard_n}: +{n} -> {out}')


# ----------------------------------------------------------------- metrics --
def cmd_metrics(args):
    out_dir = os.path.join(SUITE_DIR, args.tag)
    manifest = _load_manifest(out_dir)
    utt2meta = {r['utt']: dict(id=r['id'], type=r['type'],
                               db=int(r['db']), path=r['wav'], set=r['set'],
                               spk=r['spk'], text=r['text']) for r in manifest}

    # 1. acoustic features (cached: reuse synth_features.csv when complete)
    feat_csv = os.path.join(out_dir, 'synth_features.csv')
    rows = {}
    if os.path.exists(feat_csv):
        for r in csv.DictReader(open(feat_csv, encoding='utf-8')):
            rows[r['utt']] = {k: float(r[k]) for k in FEAT_KEYS}
    if set(rows) < set(utt2meta):
        rows = _triplet_rows(utt2meta, feat_csv, args.workers)
    print(f'features: {len(rows)}/{len(utt2meta)} -> {feat_csv}')

    # 2. CER: merge asr*.csv written by the `asr` subcommand
    utt2cer = {}
    for f in glob.glob(os.path.join(out_dir, 'asr*.csv')):
        for r in csv.DictReader(open(f, encoding='utf-8')):
            utt2cer[r['utt']] = float(r['cer'])
    if utt2cer:
        print(f'cer: merged {len(utt2cer)} utts from asr*.csv')

    # 3. speaker SIM (optional; cached in sim.csv)
    utt2sim = {}
    sim_csv = os.path.join(out_dir, 'sim.csv')
    if os.path.exists(sim_csv):
        utt2sim = {r['utt']: float(r['sim']) for r in csv.DictReader(open(sim_csv))}
    if args.sim and set(utt2sim) < set(utt2meta):
        utt2sim = _campplus_sim(utt2meta, args)
        with open(sim_csv, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['utt', 'sim'])
            for u, s in sorted(utt2sim.items()):
                w.writerow([u, f'{s:.4f}'])

    # 4. aggregate report
    real = json.load(open(os.path.join(SUITE_DIR, 'real_deltas.json')))
    report = [f'# Lombard suite report: {args.tag}\n']
    for set_name in sorted({m['set'] for m in utt2meta.values()}):
        sub = {u: m for u, m in utt2meta.items() if m['set'] == set_name}
        report += _report_set(set_name, sub, rows, utt2cer, utt2sim, real.get(set_name, {}))
    md = os.path.join(out_dir, 'report.md')
    open(md, 'w', encoding='utf-8').write('\n'.join(report))
    print('\n'.join(report))
    print('report ->', md)


def _campplus_sim(utt2meta, args):
    import onnxruntime
    sess = onnxruntime.InferenceSession(os.path.join(PM, 'campplus.onnx'),
                                        providers=['CPUExecutionProvider'])
    table = torch.load(os.path.join(SUITE_DIR, 'eval_spk2emb.pt'), map_location='cpu')
    refs = {s: torch.as_tensor(v, dtype=torch.float32).flatten() for s, v in table.items()}
    out = {}
    for utt, m in utt2meta.items():
        e = _campplus_embed(sess, m['path'])
        out[utt] = float(torch.nn.functional.cosine_similarity(e, refs[m['spk']], dim=0))
    return out


def _report_set(set_name, utt2meta, rows, utt2cer, utt2sim, real_deltas):
    tri = {}
    for utt, m in utt2meta.items():
        if m['type'] == 'none' or utt not in rows:
            continue
        tri.setdefault((m['id'], m['type'], m['spk']), {})[m['db']] = rows[utt]
    tri = {k: v for k, v in tri.items() if set(v) == set(DBS)}
    spks = sorted({s for (_, _, s) in tri})
    lines = [f'\n## Set {set_name}  ({len(tri)} complete triplets, spks={spks})\n']

    # direction / monotonicity, judged against the REAL direction (sign of
    # Delta_real for this set + noise type); features with a near-zero real
    # delta for a type are skipped for that type. Types WITHOUT a real
    # reference (unseen categories, e.g. DEMAND) fall back to the sign of the
    # set-mean real delta across seen types (Lombard prior).
    prior = {}
    if real_deltas:
        for k in FEAT_KEYS:
            prior[k] = float(np.mean([d[k] for d in real_deltas.values()]))
    obs_types = sorted({t for (_, t, _) in tri})
    unseen_types = [t for t in obs_types if t not in real_deltas]
    if unseen_types:
        lines.append(f'Types without real reference: {unseen_types} — '
                     f'Direction/Mono judged by set-mean prior sign; they are '
                     f'EXCLUDED from Delta_ratio (no matched reference).\n')
    lines.append('| feature | Direction (matches real sign) | Monotonic (in real direction) |')
    lines.append('|---|---:|---:|')
    for k in DIR_FEATS + ['dur']:
        dir_hits, mono_hits = [], []
        for (uid, t, s), v in tri.items():
            ref = real_deltas.get(t, {}).get(k)
            if ref is None:
                ref = prior.get(k)
            if ref is None or abs(ref) < 1e-9:
                continue
            sign = 1 if ref > 0 else -1
            dir_hits.append(sign * (v[80][k] - v[40][k]) > 0)
            mono_hits.append(sign * (v[60][k] - v[40][k]) >= 0 and
                             sign * (v[80][k] - v[60][k]) >= 0)
        if dir_hits:
            lines.append(f'| {k} | {np.mean(dir_hits):.2f} | {np.mean(mono_hits):.2f} |')

    # deltas + ratio vs real
    lines.append('\n| feature | Delta_syn (80-40) | Delta_real | Delta_ratio |')
    lines.append('|---|---:|---:|---:|')
    for k in FEAT_KEYS:
        per_type_syn, per_type_ratio = [], []
        for t in obs_types:
            ds = [v[80][k] - v[40][k] for (uid, tt, s), v in tri.items() if tt == t]
            if not ds:
                continue
            syn = float(np.mean(ds))
            per_type_syn.append(syn)
            if t in real_deltas and abs(real_deltas[t][k]) > 1e-9:
                per_type_ratio.append(syn / real_deltas[t][k])
        real_mean = float(np.mean([real_deltas[t][k] for t in real_deltas])) if real_deltas else float('nan')
        ratio = float(np.mean(per_type_ratio)) if per_type_ratio else float('nan')
        lines.append(f'| {k} | {np.mean(per_type_syn):+.4g} | {real_mean:+.4g} | {ratio:.2f} |')

    # CER / SIM
    if utt2cer:
        base = [utt2cer[u] for u, m in utt2meta.items() if m['type'] == 'none' and u in utt2cer]
        lomb = [utt2cer[u] for u, m in utt2meta.items() if m['type'] != 'none' and u in utt2cer]
        lines.append('\n| metric | base(none) | lombard | gap |')
        lines.append('|---|---:|---:|---:|')
        lines.append(f'| CER | {np.mean(base):.4f} | {np.mean(lomb):.4f} '
                     f'| {np.mean(lomb) - np.mean(base):+.4f} |')
        lines.append(f'| bad>10% | {np.mean([c > .1 for c in base]):.3f} '
                     f'| {np.mean([c > .1 for c in lomb]):.3f} | |')
        lines.append(f'| bad>20% | {np.mean([c > .2 for c in base]):.3f} '
                     f'| {np.mean([c > .2 for c in lomb]):.3f} | |')
    if utt2sim:
        base = [utt2sim[u] for u, m in utt2meta.items() if m['type'] == 'none' and u in utt2sim]
        lomb = [utt2sim[u] for u, m in utt2meta.items() if m['type'] != 'none' and u in utt2sim]
        lines.append(f'\nSIM base={np.mean(base):.4f} lombard={np.mean(lomb):.4f} '
                     f'gap={np.mean(lomb) - np.mean(base):+.4f}')
        per = []
        for s in spks:
            v = [utt2sim[u] for u, m in utt2meta.items() if m['spk'] == s and u in utt2sim]
            per.append(f'{s}={np.mean(v):.3f}')
        lines.append('SIM per spk: ' + '  '.join(per))
    if utt2cer:
        per = []
        for s in spks:
            v = [utt2cer[u] for u, m in utt2meta.items() if m['spk'] == s and u in utt2cer]
            per.append(f'{s}={np.mean(v):.3f}')
        lines.append('CER per spk: ' + '  '.join(per))
    return lines


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='cmd', required=True)

    e = sp.add_parser('evalset')
    e.add_argument('--n_texts', type=int, default=100)
    e.add_argument('--seed', type=int, default=1986)

    c = sp.add_parser('collect')

    r = sp.add_parser('realstats')
    r.add_argument('--workers', type=int, default=8)

    k = sp.add_parser('spktable')
    k.add_argument('--dev_spks', nargs='+', default=['1021', '1166'])
    k.add_argument('--b_spks', nargs='+', default=['1', '10'],
                   help='B-only ids (unseen in any training data); stored as b<id>')

    s = sp.add_parser('synth')
    s.add_argument('--tag', required=True)
    s.add_argument('--config', required=True)
    s.add_argument('--llm_ckpt', required=True)
    s.add_argument('--flow_config', default=None,
                   help='yaml with a noise-conditioned flow (E-F); default: base flow')
    s.add_argument('--flow_ckpt', default=None, help='trained flow whole ckpt')
    s.add_argument('--flow_noise', action='store_true',
                   help='pass the condition vector to the flow')
    s.add_argument('--no_lm_noise', action='store_true',
                   help='LM runs unconditioned (flow-only attribution variant)')
    s.add_argument('--qwen_pretrain_path', default=os.path.join(PM, 'CosyVoice-BlankEN'))
    s.add_argument('--spks', nargs='+', default=['1021', '1166', 'b1', 'b10'])
    s.add_argument('--noise_bank', default='/data2/niushihao/datasets/lombard/noise_bank.pt')
    s.add_argument('--types', nargs='+', default=TYPES,
                   help='noise types to condition on (keys of --noise_bank, '
                        'e.g. DEMAND unseen categories like NRIVER_3)')
    s.add_argument('--instruct', default='You are a helpful assistant.<|endofprompt|>')
    s.add_argument('--sets', nargs='+', default=['A', 'B'])
    s.add_argument('--n_texts', type=int, default=0, help='0 = all in evalset')
    s.add_argument('--text_shard', type=int, nargs=2, default=[0, 1], metavar=('I', 'N'),
                   help='process texts with index %% N == I (multi-GPU sharding)')
    s.add_argument('--seed', type=int, default=1986)
    s.add_argument('--device', default='cuda')

    a = sp.add_parser('asr')
    a.add_argument('--tag', required=True)
    a.add_argument('--shard', type=int, nargs=2, default=[0, 1], metavar=('I', 'N'))
    a.add_argument('--device', default='cuda')

    m = sp.add_parser('metrics')
    m.add_argument('--tag', required=True)
    m.add_argument('--sim', action='store_true')
    m.add_argument('--workers', type=int, default=8)

    args = p.parse_args()
    {'evalset': cmd_evalset, 'collect': cmd_collect, 'realstats': cmd_realstats,
     'spktable': cmd_spktable, 'synth': cmd_synth, 'asr': cmd_asr,
     'metrics': cmd_metrics}[args.cmd](args)
