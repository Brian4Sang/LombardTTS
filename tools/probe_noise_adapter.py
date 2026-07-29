#!/usr/bin/env python3
"""Probe dB / noise-type information in noise representations BEFORE vs AFTER
the trained noise_adapter.

Motivation (weekly plan, Experiment 1): diagnose_noise_bank.py already showed
raw BEATs vectors separate noise type (5-way acc .987) and dB level (3-way acc
1.000, monotonic). The open question is whether the trained Linear adapter
PRESERVES that information, and with how much geometric margin (a full-rank
linear map keeps linear separability in principle, so we care about signal
strength, not mere existence).

Representations probed per bank:
  raw        : L2-normalized BEATs vectors (768-d) -- adapter input at train time
  adapter-*  : noise_adapter(F.normalize(x)) from a given ckpt (896-d prefix emb)

Analyses (all small/closed-form or tiny probes; no TTS training):
  1. nearest-centroid acc      : type N-way + dB 3-way within type (5 seeds)
  2. trained linear probe acc  : same tasks, logistic regression (5 seeds)
  3. ridge regression R^2      : continuous dB target (40/60/80 -> -1/0/+1)
  4. dB monotonic ordering     : centroid projection on global dB axis
  5. dB signal-to-noise        : between-dB centroid dist / within-cond spread

Splits are always 50/50 over crops within each condition (test crops unseen).
Uses only torch (cosyvoice env). CPU is fine (<=1080 vectors).
"""
import argparse
import torch
import torch.nn.functional as F


def load_bank(path):
    obj = torch.load(path, map_location='cpu')
    bank, meta = obj['bank'], obj['meta']
    X, type_lab, db_lab = [], [], []
    for k in bank:
        t, d = k.rsplit('_', 1)
        v = F.normalize(bank[k].float(), dim=1)
        X.append(v)
        type_lab += [t] * v.size(0)
        db_lab += [int(d)] * v.size(0)
    return torch.cat(X, 0), type_lab, db_lab, meta


def load_adapter(ckpt_path):
    sd = torch.load(ckpt_path, map_location='cpu')
    return sd['noise_adapter.weight'].float(), sd['noise_adapter.bias'].float()


def split_by_crop(labels, cond_lab, seed):
    """50/50 split within each condition (type,dB) so test crops are held out."""
    import random
    rng = random.Random(seed)
    by_cond = {}
    for i, c in enumerate(cond_lab):
        by_cond.setdefault(c, []).append(i)
    tr, te = [], []
    for idxs in by_cond.values():
        idxs = idxs[:]
        rng.shuffle(idxs)
        h = len(idxs) // 2
        tr += idxs[:h]
        te += idxs[h:]
    return tr, te


def nearest_centroid(X, labels, cond_lab, classes, seeds=range(5)):
    accs = []
    for s in seeds:
        tr, te = split_by_crop(labels, cond_lab, s)
        cents = torch.stack([X[[i for i in tr if labels[i] == c]].mean(0) for c in classes])
        pred = torch.cdist(X[te], cents).argmin(1)
        gold = torch.tensor([classes.index(labels[i]) for i in te])
        accs.append((pred == gold).float().mean().item())
    return sum(accs) / len(accs)


def linear_probe(X, labels, cond_lab, classes, seeds=range(5), epochs=300):
    accs = []
    y = torch.tensor([classes.index(l) for l in labels])
    for s in seeds:
        tr, te = split_by_crop(labels, cond_lab, s)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        torch.manual_seed(s)
        lin = torch.nn.Linear(X.size(1), len(classes))
        opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-3)
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.cross_entropy(lin(Xtr), y[tr])
            loss.backward()
            opt.step()
        with torch.no_grad():
            accs.append((lin(Xte).argmax(1) == y[te]).float().mean().item())
    return sum(accs) / len(accs)


def ridge_r2(X, db_lab, cond_lab, seeds=range(5), lam=1e-2):
    """Continuous dB probe: target (db-60)/20 in {-1,0,1}, held-out R^2."""
    t = torch.tensor([(d - 60) / 20 for d in db_lab], dtype=torch.float32)
    r2s = []
    for s in seeds:
        tr, te = split_by_crop(db_lab, cond_lab, s)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        A = Xtr.T @ Xtr + lam * len(tr) * torch.eye(X.size(1))
        w = torch.linalg.solve(A, Xtr.T @ (t[tr] - t[tr].mean()))
        pred = Xte @ w + t[tr].mean()
        ss_res = ((t[te] - pred) ** 2).sum()
        ss_tot = ((t[te] - t[te].mean()) ** 2).sum()
        r2s.append((1 - ss_res / ss_tot).item())
    return sum(r2s) / len(r2s)


def db_monotonic(X, type_lab, db_lab, types, dbs):
    def cent(t, d):
        idx = [i for i in range(len(type_lab)) if type_lab[i] == t and db_lab[i] == d]
        return X[idx].mean(0)
    axis = torch.stack([cent(t, dbs[-1]) - cent(t, dbs[0]) for t in types]).mean(0)
    axis = F.normalize(axis, dim=0)
    mono = 0
    for t in types:
        proj = [float(cent(t, d) @ axis) for d in dbs]
        mono += all(proj[i] < proj[i + 1] for i in range(len(proj) - 1))
    return mono


def db_snr(X, type_lab, db_lab, types, dbs):
    """Mean over types of: between-dB centroid distance / within-cond spread."""
    ratios = []
    for t in types:
        cents, spreads = [], []
        for d in dbs:
            idx = [i for i in range(len(type_lab)) if type_lab[i] == t and db_lab[i] == d]
            c = X[idx].mean(0)
            cents.append(c)
            spreads.append(torch.cdist(X[idx], c[None]).mean())
        C = torch.stack(cents)
        bw = torch.cdist(C, C)
        ratios.append((bw[bw > 0].mean() / (sum(spreads) / len(spreads))).item())
    return sum(ratios) / len(ratios)


def main(args):
    reps = {}  # name -> callable(X_raw) -> X
    reps['raw'] = lambda X: X
    for name, ckpt in args.adapter:
        W, b = load_adapter(ckpt)
        reps[f'adapter-{name}'] = (lambda W, b: (lambda X: X @ W.T + b))(W, b)

    for bank_name, bank_path in args.bank:
        X_raw, type_lab, db_lab, meta = load_bank(bank_path)
        types, dbs = meta['types'], meta['dbs']
        cond_lab = [f'{t}_{d}' for t, d in zip(type_lab, db_lab)]
        print(f'\n===== bank: {bank_name}  ({len(types)} types x {len(dbs)} dB x '
              f'{meta["num_crops"]} crops = {X_raw.size(0)} vectors) =====')
        hdr = (f'{"rep":14s} {"type NC":>8s} {"type LP":>8s} {"dB NC":>7s} '
               f'{"dB LP":>7s} {"dB R2":>7s} {"mono":>6s} {"dB SNR":>7s}')
        print(hdr)
        print('-' * len(hdr))
        for rep_name, fn in reps.items():
            X = fn(X_raw)
            t_nc = nearest_centroid(X, type_lab, cond_lab, types)
            t_lp = linear_probe(X, type_lab, cond_lab, types)
            # dB probes are within-type (avoid type shortcut), averaged
            d_nc, d_lp, d_r2 = [], [], []
            for t in types:
                idx = [i for i in range(len(type_lab)) if type_lab[i] == t]
                Xi = X[idx]
                di = [str(db_lab[i]) for i in idx]
                ci = [cond_lab[i] for i in idx]
                d_nc.append(nearest_centroid(Xi, di, ci, [str(d) for d in dbs]))
                d_lp.append(linear_probe(Xi, di, ci, [str(d) for d in dbs]))
                d_r2.append(ridge_r2(Xi, [db_lab[i] for i in idx], ci))
            mono = db_monotonic(X, type_lab, db_lab, types, dbs)
            snr = db_snr(X, type_lab, db_lab, types, dbs)
            print(f'{rep_name:14s} {t_nc:8.3f} {t_lp:8.3f} '
                  f'{sum(d_nc)/len(d_nc):7.3f} {sum(d_lp)/len(d_lp):7.3f} '
                  f'{sum(d_r2)/len(d_r2):7.3f} {mono:>4d}/{len(types):<d} {snr:7.3f}')
    print('\nNC=nearest-centroid acc  LP=trained linear probe acc (5-seed mean, '
          'held-out crops)\ndB probes are within-type; R2=ridge on continuous '
          'level; SNR=between-dB dist / within-cond spread')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bank', nargs=2, action='append', metavar=('NAME', 'PATH'),
                   required=True)
    p.add_argument('--adapter', nargs=2, action='append', metavar=('NAME', 'CKPT'),
                   default=[])
    main(p.parse_args())
