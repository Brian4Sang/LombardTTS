#!/usr/bin/env python3
"""Prefix-wise interpretability for K-prefix noise adapters (weekly plan Day 7).

Answers two questions about the K=4 / K=8 MLP adapters (and K=1 reference):
  Exp 1  prefix-wise dB probe : how decodable is the dB level from EACH prefix
         token position (within-type NC / linear probe / ridge R^2 / dB SNR)?
  Exp 2  token redundancy     : are the K tokens carrying complementary or
         redundant signals? (pairwise linear CKA, cross-prediction R^2,
         cosine between per-token dB axes)

All analyses run on the NOISEX noise bank crops (what the adapter actually
sees at train time), offline, CPU. NOTE this probes what the adapter EMITS;
if K=8 still emits strong dB info here, the conditioning failure seen in the
acoustic eval must happen at the LLM usage side instead.

Usage:
  python tools/probe_prefix_tokens.py \
    --model k1 <adapter_ep99.pt> --model k4 <k4_ep98.pt> --model k8 <k8_ep78.pt>
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_noise_adapter import (load_bank, nearest_centroid, linear_probe,  # noqa: E402
                                 ridge_r2, db_snr, split_by_crop)

D_LLM = 896


def load_adapter_forward(ckpt_path):
    """Rebuild the adapter (Linear or MLP) from a whole-model ckpt.
    Returns (forward_fn: (N,768)->(N,K,896), K)."""
    sd = torch.load(ckpt_path, map_location='cpu')
    if 'noise_adapter.weight' in sd:  # Linear
        W, b = sd['noise_adapter.weight'].float(), sd['noise_adapter.bias'].float()
        K = W.size(0) // D_LLM

        def fwd(X):
            return (X @ W.T + b).view(X.size(0), K, D_LLM)
        return fwd, K
    W0, b0 = sd['noise_adapter.0.weight'].float(), sd['noise_adapter.0.bias'].float()
    W2, b2 = sd['noise_adapter.2.weight'].float(), sd['noise_adapter.2.bias'].float()
    K = W2.size(0) // D_LLM

    def fwd(X):
        h = F.silu(X @ W0.T + b0)
        return (h @ W2.T + b2).view(X.size(0), K, D_LLM)
    return fwd, K


def linear_cka(X, Y):
    """Linear CKA between (N,D1) and (N,D2), column-centered."""
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    xty = (X.T @ Y).norm() ** 2
    xtx = (X.T @ X).norm()
    yty = (Y.T @ Y).norm()
    return float(xty / (xtx * yty + 1e-12))


def cross_predict_r2(X, Y, cond_lab, lam=1e-2, seeds=range(3)):
    """Held-out R^2 of ridge mapping X (N,Dx) -> Y (N,Dy), averaged over dims."""
    r2s = []
    for s in seeds:
        tr, te = split_by_crop(cond_lab, cond_lab, s)
        mux, sdx = X[tr].mean(0), X[tr].std(0) + 1e-6
        muy = Y[tr].mean(0)
        Xtr, Xte = (X[tr] - mux) / sdx, (X[te] - mux) / sdx
        Ytr, Yte = Y[tr] - muy, Y[te] - muy
        A = Xtr.T @ Xtr + lam * len(tr) * torch.eye(X.size(1))
        Wm = torch.linalg.solve(A, Xtr.T @ Ytr)
        pred = Xte @ Wm
        ss_res = ((Yte - pred) ** 2).sum()
        ss_tot = (Yte ** 2).sum()
        r2s.append(float(1 - ss_res / ss_tot))
    return sum(r2s) / len(r2s)


def db_axis(T, type_lab, db_lab, types, dbs):
    """Per-token dB axis: mean over types of (centroid(80)-centroid(40))."""
    axes = []
    for t in types:
        hi = [i for i in range(len(type_lab)) if type_lab[i] == t and db_lab[i] == dbs[-1]]
        lo = [i for i in range(len(type_lab)) if type_lab[i] == t and db_lab[i] == dbs[0]]
        axes.append(T[hi].mean(0) - T[lo].mean(0))
    return torch.stack(axes).mean(0)


def main(args):
    X_raw, type_lab, db_lab, meta = load_bank(args.bank)
    types, dbs = meta['types'], meta['dbs']
    cond_lab = [f'{t}_{d}' for t, d in zip(type_lab, db_lab)]
    db_str = [str(d) for d in db_lab]
    print(f'bank: {len(types)} types x {len(dbs)} dB x {meta["num_crops"]} crops '
          f'= {X_raw.size(0)} vectors')

    for name, ckpt in args.model:
        fwd, K = load_adapter_forward(ckpt)
        P = fwd(X_raw)                       # (N, K, 896)
        print(f'\n===== {name}  (K={K})  {ckpt} =====')

        # ---- Exp 1: prefix-wise dB probe -------------------------------
        print(f'{"token":>6s} {"dB NC":>7s} {"dB LP":>7s} {"dB R2":>7s} '
              f'{"dB SNR":>7s} {"type NC":>8s} {"|dBaxis|":>9s} {"norm":>7s}')
        axes = []
        for k in range(K):
            T = P[:, k, :]
            d_nc, d_lp, d_r2 = [], [], []
            for t in types:
                idx = [i for i in range(len(type_lab)) if type_lab[i] == t]
                Ti = T[idx]
                di = [db_str[i] for i in idx]
                ci = [cond_lab[i] for i in idx]
                d_nc.append(nearest_centroid(Ti, di, ci, [str(d) for d in dbs]))
                d_lp.append(linear_probe(Ti, di, ci, [str(d) for d in dbs]))
                d_r2.append(ridge_r2(Ti, [db_lab[i] for i in idx], ci))
            snr = db_snr(T, type_lab, db_lab, types, dbs)
            t_nc = nearest_centroid(T, type_lab, cond_lab, types)
            ax = db_axis(T, type_lab, db_lab, types, dbs)
            axes.append(ax)
            print(f'{k:>6d} {np.mean(d_nc):7.3f} {np.mean(d_lp):7.3f} '
                  f'{np.mean(d_r2):7.3f} {snr:7.3f} {t_nc:8.3f} '
                  f'{ax.norm():9.3f} {T.norm(dim=1).mean():7.2f}')

        if K == 1:
            continue

        # ---- Exp 2: token redundancy ------------------------------------
        print('\npairwise linear CKA (upper) / cross-prediction R^2 i->j (lower):')
        M = np.zeros((K, K))
        for i in range(K):
            for j in range(K):
                if i < j:
                    M[i, j] = linear_cka(P[:, i, :], P[:, j, :])
                elif i > j:
                    M[i, j] = cross_predict_r2(P[:, i, :], P[:, j, :], cond_lab)
        hdr = '      ' + ''.join(f't{j:<7d}' for j in range(K))
        print(hdr)
        for i in range(K):
            print(f'  t{i:<3d} ' + ''.join(
                ('   --   ' if i == j else f'{M[i, j]:7.3f} ') for j in range(K)))

        print('\ncosine between per-token dB axes:')
        A = torch.stack([F.normalize(a, dim=0) for a in axes])
        C = (A @ A.T).numpy()
        print(hdr)
        for i in range(K):
            print(f'  t{i:<3d} ' + ''.join(
                ('   --   ' if i == j else f'{C[i, j]:7.3f} ') for j in range(K)))
        off = [abs(C[i, j]) for i in range(K) for j in range(K) if i != j]
        cka = [M[i, j] for i in range(K) for j in range(K) if i < j]
        xr2 = [M[i, j] for i in range(K) for j in range(K) if i > j]
        print(f'\nsummary: mean CKA={np.mean(cka):.3f}  mean cross-R2={np.mean(xr2):.3f}  '
              f'mean |dB-axis cos|={np.mean(off):.3f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bank', default='/data2/niushihao/datasets/lombard/noise_bank.pt')
    p.add_argument('--model', nargs=2, action='append', metavar=('NAME', 'CKPT'),
                   required=True)
    main(p.parse_args())
