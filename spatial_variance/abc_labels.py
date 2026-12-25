"""Does v still vary once the atlas' own finer labels are given? usage: abc_labels.py <abc folder> <mouse 1 folder with cells_0.parquet> <out> [max pairs]
2D, 14 slices, 1 mm tiles, 10% hidden cells (same as run_abc.py). Levels: subclass (nothing added), supertype, cluster: each finer label gets its own average level.
The labels were built with the same genes, so 'cluster' can remove real variation too: it is the strict end; subtypes.py (tested gene excluded) is the lenient end.
Genes: those present in both data sets with mean > 0.2; 'called' = v varies in mouse 1 for the matching type."""
import sys, os, time, numpy as np, pandas as pd, scipy.sparse as sp
from multiprocessing import Pool
from ladder import *
SRC, F, OUT = sys.argv[1:4]; LIM = int(sys.argv[4]) if len(sys.argv) > 4 else 0; os.makedirs(OUT, exist_ok=True)
m = pd.read_parquet(f"{SRC}/meta.parquet"); X = sp.load_npz(f"{SRC}/counts.npz").tocsc(); G = open(f"{SRC}/genes.txt").read().split("\n"); G = [g for g in G if g]; assert len(G) == X.shape[1]; hidden = np.random.default_rng(5).random(len(m)) < .1; N = m.N.to_numpy(float)
P = m[["x", "y"]].to_numpy(); sec = pd.factorize(m.brain_section_label, sort=True)[0]; tile = pd.factorize(pd.MultiIndex.from_arrays([np.floor(P[:, 0] / 1000), np.floor(P[:, 1] / 1000)]))[0]; b = tile * 100 + sec
MAP = {"L2/3 IT CTX Glut": "L2/3 IT", "L4/5 IT CTX Glut": "L4/5 IT", "L6 CT CTX Glut": "L6 CT", "Astro-TE NN": "Astro", "Pvalb Gaba": "Pvalb", "L5 IT CTX Glut": "L5 IT", "L6 IT CTX Glut": "L6 IT", "Oligo NN": "Oligo"}
d = pd.read_parquet(f"{F}/cells_0.parquet"); lb = d[d.model == "M3"].set_index(["type", "gene"]).lbf; T = {}; Q = []
for t in [t for t in MAP if (m["sub"] == t).sum() > 1000]:
    i = np.where((m["sub"] == t).to_numpy())[0]; tr, te = i[~hidden[i]], i[hidden[i]]; T[t] = dict(tr=tr, te=te, geo=Geometry(P[tr], b[tr], P[te], b[te])); T[t]["geo"].warm(); mu = np.asarray(X[tr].mean(0)).ravel(); Q += [(t, k, float(lb[(MAP[t], G[k])])) for k in np.where(mu > .2)[0] if (MAP[t], G[k]) in lb.index]
if LIM: Q = [Q[i] for i in np.random.default_rng(0).choice(len(Q), min(LIM, len(Q)), False)]
print({t: sum(q[0] == t for q in Q) for t in T}, "called in mouse 1:", sum(q[2] > 1 for q in Q), flush=True)
def one(q):
    (t, k, l1), lev = q; e = T[t]; tr, te = e["tr"], e["te"]; n, y = (np.asarray(X[:, [k]][u].todense()).ravel() for u in (tr, te)); s = np.ones(len(tr)); s2 = np.ones(len(te))
    if lev != "subclass": a = pd.factorize(m[lev])[0]; K = a.max() + 1; r = n.sum() / N[tr].sum(); f = (np.bincount(a[tr], n, K) + 5) / (np.bincount(a[tr], N[tr], K) * r + 5); s, s2 = f[a[tr]], f[a[te]]
    R = ladder(n, N[tr] * s, e["geo"]); return dict(type=t, gene=G[k], level=lev, lbf_mouse1=l1, mean=n.mean(), lbf=R["M3"]["lbf"], om2=R["M3"]["om2"], **{M: score_cells(R[M], e["geo"], y, N[te] * s2).sum() for M in ("M1", "M2", "M3")})
if __name__ == "__main__":
    t0 = time.time(); J = [(q, l) for l in ("subclass", "supertype", "cluster") for q in sorted(Q, key=lambda q: -len(T[q[0]]["tr"]))]
    with Pool(int(os.environ["SLURM_CPUS_PER_TASK"])) as p: R = pd.DataFrame(p.map(one, J, 1))
    R.to_parquet(f"{OUT}/labels{'_test' if LIM else ''}.parquet"); R["varies"] = R.lbf > 1; R["called_mouse1"] = R.lbf_mouse1 > 1; L = ["subclass", "supertype", "cluster"]
    print(R.groupby(["called_mouse1", "level"]).agg(n=("lbf", "size"), varies=("varies", "mean"), lbf=("lbf", "median"), M1=("M1", "sum"), M2=("M2", "sum"), M3=("M3", "sum")).round(2).to_string()); w = R.pivot_table(index=["type", "gene"], columns="level", values="lbf")[L]; c = w[w.subclass > 1]; q = lambda v: round(float(v), 2); print("varies with subclass only:", len(c), "| still with supertype", q((c.supertype > 1).mean()), "| still with cluster", q((c.cluster > 1).mean()), "| evidence left", q((c.supertype.clip(lower=0) / c.subclass).median()), q((c.cluster.clip(lower=0) / c.subclass).median())); print(R.pivot_table(index="type", columns="level", values="varies")[L].round(2).to_string())
    w["mouse1"] = R.drop_duplicates(["type", "gene"]).set_index(["type", "gene"]).lbf_mouse1; print(w.sort_values("mouse1", ascending=False).head(25).round(1).to_string()); x = pd.crosstab(w.mouse1 > 1, w.subclass > 1); print(x); print(f"done {time.time()-t0:.0f}s")
