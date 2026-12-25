"""Exploratory (mouse 1 only): given the smooth map of M2, which law describes what is left between cells of one type?
usage: lawcheck.py <Sanity run folder> <M2 maps folder> <out> [type]
n ~ Poisson(L u), L = N exp(smooth map), u = the cell's own multiplier. Laws of u are weights on a fine grid of log u, fitted on 80% of cells, scored on 20%.
 P: u constant | LN: log-normal (Sanity) | TN: bell curve on u itself, cut at 0 | G: gamma (negative binomial) | Z: log-normal + share of silent cells | LN2: two log-normals | NP: free shape
The map has seen every cell, equally for all laws. fano = residual variance / Poisson variance (below 1 = quieter than Poisson).
b: variance of true expression ~ mean^b along the map (2 = constant relative variability, below 2 = relatively quieter where the gene is high).
spill: extra molecules in a cell per molecule in OTHER-type cells within 20 um, beyond what the 100 um surroundings predict."""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.special import gammaln, logsumexp
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import scipy.sparse as sp
src, mp, out = sys.argv[1:4]; only = sys.argv[4] if len(sys.argv) > 4 else None; os.makedirs(out, exist_ok=True)
genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy").astype(float); NT = C.sum(1)
types = meta.cell_class.value_counts().index.tolist(); types = only.split(",") if only else types; X = np.linspace(-7, 4, 221); d = X[1] - X[0]; U = np.exp(X)
def nrm(w): return w - logsumexp(w)
def W(k, p):
    ln = lambda a, s: nrm(-.5 * ((X - a) / np.exp(s))**2)
    if k == "LN": return ln(*p), -np.inf
    if k == "G": f = np.exp(-p[1]); return nrm(f * (X - p[0]) - f * np.exp(X - p[0])), -np.inf
    if k == "TN": return nrm(X - .5 * ((U - np.exp(p[0])) / np.exp(p[0] + p[1]))**2), -np.inf
    q = 1 / (1 + np.exp(-p[2]))
    if k == "Z": return ln(p[0], p[1]) + np.log(q + 1e-300), np.log1p(-q + 1e-300)
    if k == "LN2": return np.logaddexp(ln(p[0], p[1]) + np.log(q + 1e-300), ln(p[0] - np.exp(p[3]), p[1]) + np.log1p(-q + 1e-300)), -np.inf
def nb(n, m, f): r = 1 / f; return gammaln(n + r) - gammaln(r) - gammaln(n + 1) + r * np.log(r / (r + m)) + n * np.log(m / (r + m))
def one(q):
    t, j = q; i = IDX[t]; n = C[i, j]; o = dict(type=t, gene=genes[j], cells=len(n), mean=n.mean())
    if n.sum() < 100: return None
    L = NT[i] * np.exp(MAP[t][genes[j]]); L *= n.sum() / L.sum(); tr = np.random.default_rng(j).random(len(n)) < .8; te = ~tr
    phi0 = max(((n - L)**2 - n).sum() / (L**2).sum(), .01); o.update(fano=((n - L)**2).sum() / L.sum(), phi=((n - L)**2 - n).sum() / (L**2).sum(), sdmap=np.std(np.log(L / NT[i])))
    z = ((n - L)**2 - n); rs = np.random.default_rng(j); bt = [z[k].sum() for k in rs.integers(0, len(n), (200, len(n)))]; o["fano_z"] = z.sum() / np.std(bt)
    P = n[:, None] * (np.log(L)[:, None] + X) - L[:, None] * U - gammaln(n + 1)[:, None]; mx = P.max(1); E = np.exp(P - mx[:, None]); z0 = np.where(n == 0, np.exp(-mx), 0)
    ll = lambda w, m: np.log(E[m] @ np.exp(w[0]) + np.exp(w[1]) * z0[m] + 1e-300) + mx[m]
    Et, z0t, mt = E[tr], z0[tr], mx[tr]; s0 = .5 * np.log(np.log1p(phi0)); best = {}
    f = lambda p, k: -(np.log(Et @ np.exp((w := W(k, p))[0]) + np.exp(w[1]) * z0t + 1e-300)).sum() + .001 * (np.square(p).sum())
    c = n[tr].sum() / L[tr].sum(); o["P"] = (n[te] * np.log(L[te] * c) - L[te] * c - gammaln(n[te] + 1)).sum(); bd = {"LN": [(-6, 3), (-2.6, 1.2)], "G": [(-4, 3), (-5, 3)], "TN": [(-5, 3), (-2.6, 3)]}; bd["Z"] = bd["LN"] + [(-5, 8)]; bd["LN2"] = bd["LN"] + [(-5, 5), (-2, 1.6)]
    for k in ("LN", "G", "TN", "Z", "LN2"):
        st = {"LN": [[-phi0 / 4, s0]], "G": [[0, np.log(phi0)]], "TN": [[0, .5 * np.log(phi0)]]}
        if k in ("Z", "LN2"): b = best["LN"].x; st[k] = [[*b, 3.], [b[0] + .2, b[1] - .4, 1.]] if k == "Z" else [[b[0] + .2, b[1] - .3, 1., 0.], [b[0] + .8, b[1] - .3, -1.5, .3]]
        rr = [minimize(f, np.clip(s, [x[0] for x in bd[k]], [x[1] for x in bd[k]]), (k,), method="L-BFGS-B", bounds=bd[k], options=dict(maxiter=60)) for s in st[k]]; best[k] = min(rr, key=lambda r: r.fun); o[k] = ll(W(k, best[k].x), te).sum(); o[k + "_par"] = ",".join(f"{v:.3f}" for v in best[k].x)
    w = np.exp(W("LN", best["LN"].x)[0]) * .9 + .1 / len(X)
    for _ in range(300): w = w * (Et / (Et @ w)[:, None]).mean(0)
    o["NP"] = ll((np.log(w + 1e-300), -np.inf), te).sum()
    lm = np.log(L / L.mean()) - np.log(NT[i] / NT[i].mean()); h = lambda p, b=None: -nb(n, L * np.exp(p[0]), np.exp(np.clip(p[1] + ((p[2] if b is None else b) - 2) * lm, -9, 6))).sum()
    r2 = minimize(h, [0, np.log(phi0)], (2.,), method="L-BFGS-B"); rb = minimize(h, [*r2.x, 2.], method="L-BFGS-B", bounds=[(-2, 2), (-8, 5), (-3, 7)]); o.update(b=rb.x[2], b_lr=2 * (r2.fun - rb.fun))
    near = NEAR[t] @ C[:, j]; ring = RING[t] @ C[:, j] / np.maximum(RN[t], 1); ex = near - NN[t] * ring; v = ex - ex.mean(); a = (n - L) * v; o.update(spill=a.sum() / (v**2).sum() if v.any() else np.nan, spill_z=a.sum() / np.sqrt((a**2).sum()) if v.any() else np.nan, near=near.mean(), other=C[OTH[t], j].mean())
    return o
IDX, MAP, NEAR, RING, NN, RN, OTH = {}, {}, {}, {}, {}, {}, {}
if __name__ == "__main__":
    xy = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section)[0]; cl = meta.cell_class.to_numpy(); far = xy + sec[:, None] * 1e6; tree = cKDTree(far)
    for t in types:
        z = np.load(f"{mp}/maps_{t.replace('/', '-').replace(' ', '_')}_0.npz"); i = z["index"]; IDX[t] = i; MAP[t] = {g: z[f"M2|{g}"][2].astype(float) for g in genes if f"M2|{g}" in z.files}; OTH[t] = cl != t; tt = cKDTree(far[i])
        for R, D, K in ((20, NEAR, NN), (100, RING, RN)): m = tt.sparse_distance_matrix(tree, R, output_type="coo_matrix"); k = OTH[t][m.col]; D[t] = sp.csr_matrix((np.ones(k.sum()), (m.row[k], m.col[k])), m.shape); K[t] = np.asarray(D[t].sum(1)).ravel()
    q = [(t, genes.index(g)) for t in types for g in MAP[t]]; print(len(q), "pairs", flush=True)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: r = [x for x in p.imap_unordered(one, q, 2) if x]
    pd.DataFrame(r).to_csv(f"{out}/laws{'_' + only.replace("/", "-").replace(" ", "_")[:40] if only else ''}.csv", index=False); print("done", len(r))
