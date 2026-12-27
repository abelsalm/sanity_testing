"""Toy for the GPU test: a few real slices of one cell type of mouse 1, a few genes. Plain arrays only (the PyTorch environment has no parquet reader).
 usage: toy_data.py <out.npz> <type> <slices> <cells per slice> <gene,gene,...> <number of extra random genes>"""
import sys, numpy as np, pandas as pd, bayes as B, fast
from bayes import LG, _t10, _lw10
out, t, S, size, genes, extra = sys.argv[1], sys.argv[2].replace("_", " "), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(","), int(sys.argv[6])
D = "/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train/input"; G = open(D + "/genes.txt").read().split("\n"); m = pd.read_parquet(D + "/meta.parquet"); C = np.load(D + "/counts.npy", mmap_mode="r"); m["row"] = np.arange(len(m)); a = m[m.cell_class == t]
c = a.cell_section.value_counts(); keep = (c - size).abs().sort_values(kind="stable").index[:S]; a = a[a.cell_section.isin(keep)]; X = np.asarray(C[a.row.to_numpy()]); N = X.sum(1).astype(float); b = pd.factorize(a.cell_section, sort=True)[0]; P = a[["coord_X", "coord_Y"]].to_numpy()
ok = [g for g in G if g and g not in genes and X[:, G.index(g)].sum() >= 50]; genes += list(np.random.default_rng(0).choice(ok, min(extra, len(ok)), replace=False)); Y = X[:, [G.index(g) for g in genes]].T.astype(int)
g = B.Tissue(P, b); n = max(map(len, g.idx)); p = max(u.shape[1] for r in g.C for u in r); K = len(g.idx); Q = np.zeros((3, K, n, p)); pm = np.zeros((3, K, p)); one = np.zeros((3, K, p)); M = np.zeros((3, 3, K, p, p)); H = np.zeros((3, 3, K, p, p)); xy = np.zeros((K, n, 2)); mask = np.zeros((K, n)); ix = np.full((K, n), -1)
f = fast.Fast.__new__(fast.Fast); f.g = g
for i, j in enumerate(g.idx): xy[i, :len(j)] = g.P[i] - g.P[i].mean(0); mask[i, :len(j)] = 1; ix[i, :len(j)] = j
for r in range(3):
    for i in range(K): u = g.C[r][i]; Q[r, i, :len(u), :u.shape[1]] = u; pm[r, i, :u.shape[1]] = 1; one[r, i, :u.shape[1]] = g.one[r][i]
    for s in range(3):
        if s != r:
            for i, (A, h) in enumerate(f.bridge(r, s)): M[r, s, i, :A.shape[0], :A.shape[1]] = A; H[r, s, i, :len(h), :len(h)] = h
np.savez_compressed(out, genes=np.array(genes, dtype="U"), Y=Y, N=N, P=P, b=b, xy=xy, mask=mask, ix=ix, C=Q, pm=pm, one=one, M=M, H=H, l_mean=g.l_mean, l_sd=g.l_sd, LG=LG[:Y.max() + 1], t=_t10, lw=_lw10); print(out, t, "slices", K, "cells", [len(j) for j in g.idx], "patterns", p, "genes", len(genes), dict(zip(genes[:8], (Y[:8] .mean(1)).round(2))))
