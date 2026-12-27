"""NoVaTeST (Abrar et al. 2023) re-implemented from the paper's equations, for many genes at once.
Steps: (1) normalise by the total count, stabilise the variance (Anscombe), remove the effect of log total; (2) GP with constant noise (RBF kernel, Eqs 1-8);
(3) z = (y - mean)^2 - posterior variance, smoothed by a second GP with zero mean; (4) 10 random 90/10 splits, NLPD of both models on the 10%, Wilcoxon signed-rank on the 10 pairs, Benjamini-Hochberg.
Differences from the original: the range l is chosen on a grid (exact likelihood) instead of a gradient search; blocks (slices) may be independent; variance floor of 1% of the constant noise (the paper takes max(0, .))."""
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import wilcoxon
from scipy.spatial.distance import cdist
def stabilise(C):       # genes in columns. NaiveDE.stabilize: phi from var = mean + phi mean^2, then log(x + 1/(2 phi)); then regress out log total
    N = C.sum(1) if C.ndim == 2 else None; phi = curve_fit(lambda m, p: m + p * m * m, C.mean(0), C.var(0))[0][0]; phi = max(phi, 1e-3); Y = np.log(C + 1 / (2 * phi)); X = np.c_[np.ones(len(N)), np.log(N)]; return Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0] + Y.mean(0)
class GP:
    """y = c + f + noise, f ~ GP(0, sk2 RBF(l)), noise ~ N(0, sn2); maximum likelihood per column of Y."""
    def __init__(g, P, blocks, grid, Pt=None, bt=None):
        g.blocks, g.grid = blocks, grid; g.nt = 0 if Pt is None else len(Pt); g.E = {l: [np.linalg.eigh(np.exp(-cdist(P[i], P[i])**2 / 2 / l / l)) for i in blocks] for l in grid}; g.Kt = {l: [np.exp(-cdist(Pt[j], P[i])**2 / 2 / l / l) for i, j in zip(blocks, bt)] for l in grid} if Pt is not None else None; g.bt = bt
    def fit(g, Y, mean=True):
        n, G = Y.shape; best = np.full(G, np.inf); par = np.zeros((G, 4)); D = np.exp(np.linspace(-7, 7, 29))      # D = sn2 / sk2
        for il, l in enumerate(g.grid):
            R = [(np.maximum(e, 0), V.T @ Y[i], V.T @ np.ones(len(i))) for i, (e, V) in zip(g.blocks, g.E[l])]
            for d in D:
                a = b = q = ld = 0
                for e, y, o in R: w = 1 / (e + d); a = a + (w * o * o).sum(); b = b + (w * o) @ y; q = q + w @ (y * y); ld += np.log(e + d).sum()
                c = b / a if mean else np.zeros(G); rss = q - (2 * c * b - c * c * a if mean else 0); s = np.maximum(rss / n, 1e-12); L = .5 * (n * np.log(s) + ld + n); k = L < best; best[k] = L[k]; par[k] = np.c_[np.full(G, il), c, s, s * d][k]
        return par, best
    def posterior(g, Y, par, new=False):
        n, G = Y.shape; nt = g.nt if new else n; M, S = np.zeros((nt, G)), np.zeros((nt, G))
        for il in np.unique(par[:, 0]).astype(int):
            k = np.where(par[:, 0] == il)[0]; l = g.grid[il]; c, s, sn = par[k, 1], par[k, 2], par[k, 3]
            for q, (i, (e, V)) in enumerate(zip(g.blocks, g.E[l])):
                e = np.maximum(e, 0); d = sn / s; W = 1 / (e[:, None] + d[None]); al = W * (V.T @ (Y[np.ix_(i, k)] - c)); A = (g.Kt[l][q] @ V) if new else V * e; j = g.bt[q] if new else i
                M[np.ix_(j, k)] = c + A @ al; S[np.ix_(j, k)] = np.maximum(s * (1 - (A * A) @ W), 0)
        return M, S
def nlpd(y, m, v): return .5 * (np.log(2 * np.pi * v) + (y - m)**2 / v)
def split_once(Y, P, blocks, grid, rng):
    n = len(Y); te = np.zeros(n, bool); te[rng.choice(n, max(1, n // 10), replace=False)] = True; pos = np.cumsum(~te) - 1; pt = np.cumsum(te) - 1; tr = [i[~te[i]] for i in blocks]; keep = [k for k, i in enumerate(tr) if len(i)]
    g = GP(P[~te], [pos[tr[k]] for k in keep], grid, P[te], [pt[blocks[k][te[blocks[k]]]] for k in keep]); y, yt = Y[~te], Y[te]; par, _ = g.fit(y); m, S = g.posterior(y, par); mt, St = g.posterior(y, par, True)
    z = (y - m)**2 - S; pz, _ = g.fit(z, mean=False); vz, _ = g.posterior(z, pz, True); return nlpd(yt, mt, St + par[:, 3]).mean(0), nlpd(yt, mt, St + np.maximum(vz, .01 * par[:, 3])).mean(0)
def bh(p): o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1); q = np.minimum.accumulate(q[::-1])[::-1]; r = np.empty(len(p)); r[o] = np.minimum(q, 1); return r
def pvalue(H, V): d = H - V; return np.array([wilcoxon(d[:, j]).pvalue if np.any(d[:, j] != 0) else 1. for j in range(d.shape[1])]), d.mean(0)
def full_maps(Y, P, blocks, grid): g = GP(P, blocks, grid); par, _ = g.fit(Y); m, S = g.posterior(Y, par); z = (Y - m)**2 - S; pz, _ = g.fit(z, mean=False); v, _ = g.posterior(z, pz); return m, v, par
