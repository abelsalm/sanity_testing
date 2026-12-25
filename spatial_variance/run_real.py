"""Ladder on real data. usage: run_real.py <Sanity run folder of one mouse> <out> <task: all|cells|half> [--types a,b] [--genes N or list] [--slices N]
 all: every cell, full counts -> estimates, maps.   cells: 10% of the cells hidden.   half: half of the molecules hidden."""
import argparse, os, time, math, numpy as np, pandas as pd
from multiprocessing import Pool
from ladder import *
p = argparse.ArgumentParser(); p.add_argument("src"); p.add_argument("out"); p.add_argument("task"); p.add_argument("--types", default=""); p.add_argument("--genes", default=""); p.add_argument("--slices", type=int, default=0); p.add_argument("--kinds", default="m32,m32"); p.add_argument("--part", default="0/1"); p.add_argument("--shuffle", action="store_true", help="control: positions shuffled among the cells of one type and slice"); p.add_argument("--shuffle-all", action="store_true", help="control: positions AND slices shuffled among the cells of one type"); p.add_argument("--models", default="M1,M2,M3"); a = p.parse_args()
os.makedirs(a.out, exist_ok=True); CPU = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
genes = open(f"{a.src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{a.src}/input/meta.parquet"); Cn = np.load(f"{a.src}/input/counts.npy"); A = np.load(f"{a.src}/input/half.npy") if a.task == "half" else None
types = a.types.split(",") if a.types else meta.cell_class.value_counts().index.tolist(); G = genes if not a.genes else ([genes[i] for i in np.linspace(0, len(genes) - 1, int(a.genes)).astype(int)] if a.genes.isdigit() else a.genes.split(",")); gi = [genes.index(g) for g in G]
if a.slices: keep = meta.cell_section.isin(sorted(meta.cell_section.unique())[::max(1, meta.cell_section.nunique() // a.slices)][:a.slices]).to_numpy().copy()
else: keep = np.ones(len(meta), bool)
if A is not None: keep = keep & (A.sum(1) > 0) & (Cn.sum(1) - A.sum(1) > 0)
rng = np.random.default_rng(11); hidden = rng.random(len(meta)) < .1; T = {}
for t in types:
    i = np.where(keep & (meta.cell_class == t).to_numpy())[0]; P = meta[["coord_X", "coord_Y"]].to_numpy()[i]; b = pd.factorize(meta.cell_section, sort=True)[0][i]
    if a.shuffle:
        rs = np.random.default_rng(3)
        for u in np.unique(b): q = np.where(b == u)[0]; P[q] = P[rs.permutation(q)]
    if a.shuffle_all: q = np.random.default_rng(4).permutation(len(i)); P, b = P[q], b[q]
    if a.task == "cells": h = hidden[i]; T[t] = dict(i=i[~h], j=i[h], geo=Geometry(P[~h], b[~h], P[h], b[h], *a.kinds.split(",")), bj=b[h])
    else: T[t] = dict(i=i, geo=Geometry(P, b, None, None, *a.kinds.split(",")), bj=b)
    T[t]["geo"].warm()
if a.task == "cells": m0i = np.where(keep & ~hidden)[0]
else: m0i = np.where(keep)[0]
NT = Cn.sum(1).astype(float); NA = A.sum(1).astype(float) if A is not None else None
def m0(j): n = (A if A is not None else Cn)[m0i, j]; N = (NA if A is not None else NT)[m0i]; r = fit(n, N, iters=150); return dict(mu=r["mu"], lv=r["lv"], tau2=0, om2=0, fs=None, fh=None, elbo=r["elbo"], it=r["it"], conv=r["conv"], Ls=np.nan, Lh=np.nan)
def one(q):
    t, k = q; d = T[t]; j = gi[k]; i = d["i"]; t0 = time.time(); src = A if A is not None else Cn; N = (NA if A is not None else NT)[i]; n = src[i, j]; rows = []; keepmaps = {}
    if n.sum() < 20: return t, k, [], {}, None
    fits = ladder(n, N, d["geo"], a.models.split(",")); fits = {"M0": M0[k], **fits}; per = {}
    for m, r in fits.items():
        o = dict(type=t, gene=genes[j], model=m, cells=len(i), mean_count=n.mean(), seconds=time.time() - t0, **{x: r[x] for x in ("mu", "lv", "tau2", "om2", "Ls", "Lh", "elbo", "it", "conv")}, lbf=r.get("lbf", np.nan))
        if a.task == "cells": nn = Cn[d["j"], j]; ls = score_cells(r, d["geo"], nn, NT[d["j"]]); o["ntest"] = len(nn)
        elif a.task == "half":
            bb = Cn[i, j] - A[i, j]; NB = NT[i] - NA[i]; ls = score_molecules(r, n, bb, N, NB); st = stats(r, n, N); o["ntest"] = len(bb); o["err"] = float((((bb - NB * st[:, 2])**2 - bb) / NB).mean())
        else: ls = None
        if ls is not None: o["score"] = ls.sum(); per[m] = np.bincount(d["bj"], ls, minlength=64)
        if a.task == "all" and m == "M3": from fitcheck import misfit; o["ks"], o["ks_p"] = misfit(n, N, r)      # warning: is the law right for this gene?
        if a.task == "all" and m in ("M2", "M3"):
            st = stats(r, n, N); e, Se, l, Sl = state(r, len(n), True); keepmaps[m] = np.stack([st[:, 0], np.sqrt(st[:, 1]), e - r["mu"], np.sqrt(Se), l, np.sqrt(Sl)]).astype(np.float32)
        rows.append(o)
    return t, k, rows, keepmaps, per
if __name__ == "__main__":
    t0 = time.time()
    with Pool(CPU) as p: M0 = p.map(m0, gi, 1)
    print(f"M0 done {time.time()-t0:.0f}s", flush=True); a0, b0 = map(int, a.part.split("/"))
    tasks = sorted([(t, k) for t in types for k in range(len(gi))], key=lambda q: -sum(len(x)**3 for x in T[q[0]]["geo"].blocks))[a0::b0]; R, maps, per = [], {}, []
    with Pool(CPU) as p:
        for z, (t, k, rows, km, ps) in enumerate(p.imap_unordered(one, tasks, 1)):
            R += rows; per += [dict(type=t, gene=G[k], model=m, **{f"b{u}": x for u, x in enumerate(v)}) for m, v in (ps or {}).items()]
            for m, v in km.items(): maps.setdefault(t, {})[f"{m}|{G[k]}"] = v
            if z % 500 == 0: print(z, "/", len(tasks), f"{time.time()-t0:.0f}s", flush=True)
    tag = f"{a.task}_{a0}"; pd.DataFrame(R).to_parquet(f"{a.out}/{tag}.parquet")
    if per: pd.DataFrame(per).to_parquet(f"{a.out}/{tag}_perslice.parquet")
    for t, v in maps.items(): np.savez(f"{a.out}/maps_{t.replace('/', '-').replace(' ', '_')}_{a0}.npz", index=T[t]["i"], **v)
    print(f"done {time.time()-t0:.0f}s")
