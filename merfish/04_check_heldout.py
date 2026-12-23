"""Is the held-out test sensitive to how Sanity's log estimate x +- e is turned into an expected fraction?
 mode: exp(x)    lognormal mean: exp(x + e^2/2)    exact: posterior mean of exp(x) by numerical integration of Poisson(n|N e^x) * Normal(x|mu,v)"""
import sys, numpy as np, pandas as pd
O = sys.argv[1]; genes = open(f"{O}/input/genes.txt").read().split("\n")[:-1]
C = np.load(f"{O}/input/counts.npy").astype(float); A = np.load(f"{O}/input/half.npy").astype(float); d = f"{O}/sanity_half"
k = np.loadtxt(f"{d}/cellID.txt", dtype=int); u = np.sort(np.random.default_rng(0).choice(len(k), 40000, replace=False)); u = u[(C-A)[k[u]].sum(1) > 0]
a = A[k[u]]; b = (C - A)[k[u]]; NA, NB = a.sum(1), b.sum(1)
x = np.load(f"{d}/ltqs_posterior.npy", mmap_mode="r")[:, u].T.astype(float); e = np.load(f"{d}/ltqs_posterior_error_bars.npy", mmap_mode="r")[:, u].T.astype(float)
v = np.load(f"{d}/gene_variances.npy").ravel(); ng = A.sum(0); full = pd.read_csv(f"{O}/tables/genes.csv").set_index("gene").loc[genes]
def exact(j):
    # prior mean m of the gene: solves <x*> relation  m = x* - v (n - N e^x*) for every cell
    m = np.median(x[:, j] - v[j] * (a[:, j] - NA * np.exp(x[:, j])))
    keys, inv = np.unique(np.stack([a[:, j], np.round(np.log(NA), 1)], 1), axis=0, return_inverse=True); s = np.linspace(-8, 8, 801)
    X = m + np.sqrt(v[j]) * s; lp = keys[:, :1] * X - np.exp(keys[:, 1:] + X) - s**2 / 2; w = np.exp(lp - lp.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    return (w @ np.exp(X))[inv.ravel()], m
r = []
for j in range(len(genes)):
    pm, m = exact(j); mse = lambda p: ((b[:, j] - NB * p)**2 / NB).mean(); cal = lambda p: (NB * p).sum() / b[:, j].sum(); f = ng[j] / A.sum(); base = mse(np.full(len(b), f)); z = a[:, j] == 0
    p1, p2, raw = np.exp(x[:, j]), np.exp(x[:, j] + e[:, j]**2 / 2), a[:, j] / NA
    r.append(dict(gene=genes[j], variance=full.variance.iloc[j], s2n=full.signal_to_noise.iloc[j], raw=mse(raw)/base, mode=mse(p1)/base, lognorm=mse(p2)/base, exact=mse(pm)/base, cal_mode=cal(p1), cal_logn=cal(p2), cal_exact=cal(pm),
        zero_obs=(b[z, j].sum()/NB[z].sum())/f, zero_mode=((NB*p1)[z].sum()/NB[z].sum())/f, zero_logn=((NB*p2)[z].sum()/NB[z].sum())/f, zero_exact=((NB*pm)[z].sum()/NB[z].sum())/f))
r = pd.DataFrame(r).sort_values("variance", ascending=False); r.to_csv(f"{O}/tables/heldout_estimators.csv", index=False)
pd.set_option("display.width", 220); print(r[r.s2n > 1].head(16).round(3).to_string(index=False)); print(r.drop(columns="gene").quantile([.1,.5,.9]).round(3).to_string())
for q in ["mode","lognorm","exact"]: print(q, "beats raw in", (r[q] < r.raw).sum(), "of", len(r), "| s2n>1:", ((r[q] < r.raw) & (r.s2n > 1)).sum(), "of", (r.s2n > 1).sum())
