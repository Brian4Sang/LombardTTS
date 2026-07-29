#!/usr/bin/env python3
"""Diagnose separability of the BEATs noise bank.

Answers: are the 5 noise TYPES separable, and (key question) are the 3 dB
LEVELS separable / ordered in BEATs space? If dB levels separate well, the
explicit level_embedding is unnecessary.

Uses only torch/numpy (no sklearn). Vectors are L2-normalized first, matching
the F.normalize applied before the adapter at train time.
"""
import argparse
import torch
import torch.nn.functional as F


def nearest_centroid_acc(X, y, classes, seed=0):
    """Train/test split: centroids from half, accuracy on the other half."""
    g = torch.Generator().manual_seed(seed)
    train_acc_n = test_n = test_correct = 0
    cents = {}
    idx_by_c = {c: (y == c).nonzero(as_tuple=True)[0] for c in classes}
    tr_idx, te_idx = [], []
    for c, idx in idx_by_c.items():
        perm = idx[torch.randperm(len(idx), generator=g)]
        half = len(perm) // 2
        tr_idx.append(perm[:half]); te_idx.append(perm[half:])
        cents[c] = X[perm[:half]].mean(0)
    tr_idx = torch.cat(tr_idx); te_idx = torch.cat(te_idx)
    C = torch.stack([cents[c] for c in classes])  # (n_cls, D)
    for idx_set, is_test in [(te_idx, True)]:
        d = torch.cdist(X[idx_set], C)            # (n, n_cls)
        pred = d.argmin(1)
        gold = torch.tensor([classes.index(int(y[i])) if not isinstance(classes[0], str)
                             else classes.index(y_str[i]) for i in idx_set])
        # handled below for str labels
    return C, tr_idx, te_idx


def acc_from_centroids(X, labels, classes):
    """Simple nearest-centroid accuracy with a 50/50 split per class."""
    import random
    by_c = {c: [i for i, l in enumerate(labels) if l == c] for c in classes}
    rng = random.Random(0)
    train, test = [], []
    for c, idxs in by_c.items():
        idxs = idxs[:]; rng.shuffle(idxs)
        h = len(idxs) // 2
        train += [(i, c) for i in idxs[:h]]
        test += [(i, c) for i in idxs[h:]]
    cents = {}
    for c in classes:
        rows = [i for i, cc in train if cc == c]
        cents[c] = X[rows].mean(0)
    C = torch.stack([cents[c] for c in classes])
    correct = 0
    for i, c in test:
        pred = classes[int(torch.cdist(X[i:i+1], C).argmin())]
        correct += (pred == c)
    return correct / len(test)


def main(args):
    obj = torch.load(args.bank)
    bank, meta = obj['bank'], obj['meta']
    keys = list(bank.keys())
    types = meta['types']; dbs = meta['dbs']

    X, type_lab, db_lab = [], [], []
    for k in keys:
        v = F.normalize(bank[k].float(), dim=1)  # (K,768)
        t, d = k.rsplit('_', 1)
        X.append(v); type_lab += [t] * v.size(0); db_lab += [int(d)] * v.size(0)
    X = torch.cat(X, 0)
    print(f'total vectors: {X.size(0)} (dim {X.size(1)}), '
          f'{len(types)} types x {len(dbs)} dB')

    # 1. TYPE separability (5-way) and full 15-way
    acc_type = acc_from_centroids(X, type_lab, types)
    acc_15 = acc_from_centroids(X, [f'{t}_{d}' for t, d in zip(type_lab, db_lab)], keys)
    print(f'\n[type 5-way] nearest-centroid test acc = {acc_type:.3f} (chance {1/len(types):.3f})')
    print(f'[cond 15-way] nearest-centroid test acc = {acc_15:.3f} (chance {1/len(keys):.3f})')

    # 2. dB separability WITHIN each type (3-way), averaged
    accs = []
    for t in types:
        mask = [i for i, tt in enumerate(type_lab) if tt == t]
        Xi = X[mask]; di = [db_lab[i] for i in mask]
        accs.append(acc_from_centroids(Xi, di, dbs))
    print(f'\n[dB 3-way within-type] mean acc = {sum(accs)/len(accs):.3f} '
          f'(chance {1/len(dbs):.3f}) per-type={[round(a,2) for a in accs]}')

    # 3. dB ordering: project onto global dB axis = mean(highest) - mean(lowest)
    def cond_centroid(t, d):
        return F.normalize(bank[f'{t}_{d}'].float(), dim=1).mean(0)
    axis = torch.stack([cond_centroid(t, dbs[-1]) - cond_centroid(t, dbs[0]) for t in types]).mean(0)
    axis = F.normalize(axis, dim=0)
    print('\n[dB ordering] projection of each (type,dB) centroid on global dB axis:')
    mono = 0
    for t in types:
        proj = [float(cond_centroid(t, d) @ axis) for d in dbs]
        ok = all(proj[i] < proj[i+1] for i in range(len(proj)-1))
        mono += ok
        print(f'  {t:9s} ' + '  '.join(f'{d}dB={p:+.3f}' for d, p in zip(dbs, proj))
              + ('  [monotonic]' if ok else '  [NOT monotonic]'))
    print(f'  -> {mono}/{len(types)} types monotonically ordered by dB')

    # 4. within- vs between-dB centroid distance (per type)
    print('\n[dB centroid spread] within-type, mean pairwise centroid dist between dB levels:')
    for t in types:
        cs = torch.stack([cond_centroid(t, d) for d in dbs])
        bw = torch.cdist(cs, cs)
        within = F.normalize(bank[f'{t}_{dbs[1]}'].float(), dim=1)
        wspread = torch.cdist(within, within.mean(0, keepdim=True)).mean()
        print(f'  {t:9s} between-dB={bw[bw>0].mean():.3f}  within-dB-spread={float(wspread):.3f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bank', default='/data2/niushihao/datasets/lombard/noise_bank.pt')
    main(p.parse_args())
