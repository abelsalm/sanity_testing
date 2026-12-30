"""Do some genes vary LESS than Poisson between neighbouring cells of one type? No model of expression is fitted.
 usage: fano_check.py <mouse folder> <out.parquet> [number of types, smoke test]
 Two neighbours i, j of the same type and slice, counts n, exposure M = molecules of the OTHER genes (with the gene included, a frequent gene looks falsely regular: column F_total).
 q = Mi/(Mi+Mj), D = (1-q) ni - q nj, V = (1-q)^2 ni + q^2 nj.  If counts are Poisson with ANY rates, E[D^2 - V] = h^2 (rate_i - rate_j)^2 >= 0, h = MiMj/(Mi+Mj).
 F = sum D^2 / sum V : 1 = Poisson and same rate; above 1 = rates differ; below 1 = impossible for a Poisson law, whatever the rates.
 F_like = partner chosen among the 30 nearest as the most similar in the other genes (removes more real differences).
 F0, C: D^2 = F0 (rate h) + C (rate h)^2, split by depth: F0 = the part like counting noise, C = squared relative spread between neighbours.
 Controls on the same cells: null = Poisson counts around the local mean; sub = counts with 0.7 times the Poisson variance. se: slices left out one by one."""
import sys, numpy as np, pandas as pd; from multiprocessing import Pool; from scipy.spatial import cKDTree
src, out = sys.argv[1:3]; genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy").astype(np.int32); NT = C.sum(1).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; lab = meta.cell_class.to_numpy(); S = sec.max() + 1
def jack(num, den, s):
    a, b = np.bincount(s, num, S), np.bincount(s, den, S); k = b > 0; a, b = a[k], b[k]; n = len(a)
    if n < 3: return np.nan, np.nan
    l = (a.sum() - a) / (b.sum() - b); return a.sum() / b.sum(), np.sqrt((n - 1) / n * ((l - l.mean())**2).sum())
def stat(n, M, i, j, s): q = M[i] / (M[i] + M[j]); return jack(((1 - q) * n[i] - q * n[j])**2, (1 - q)**2 * n[i] + q**2 * n[j], s)
def split(n, M, i, j, s):
    lam = n.sum() / M.sum(); q = M[i] / (M[i] + M[j]); a = lam * M[i] * q[()] * 0 + lam * M[i] * M[j] / (M[i] + M[j]); D = ((1 - q) * n[i] - q * n[j])**2; w = 1 / (a + a * a)**2 if lam > 0 else a; b = a * a; Z = np.stack([np.bincount(s, w * u, S) for u in (a * a, a * b, b * b, a * D, b * D)])
    def sol(z): d = z[0] * z[2] - z[1]**2; return np.array([(z[3] * z[2] - z[4] * z[1]) / d, (z[4] * z[0] - z[3] * z[1]) / d])
    t = Z.sum(1); k = np.where(Z[0] > 0)[0]; L = np.stack([sol(t - Z[:, c]) for c in k]); f = sol(t); return f[0], np.sqrt((len(k) - 1) / len(k) * ((L[:, 0] - L[:, 0].mean())**2).sum()), f[1]
def one(t):
    c = np.where((lab == t) & (NT > 0))[0]; X = C[c].astype(float); N = NT[c]; s = sec[c]; nn = np.full((len(c), 30), -1)
    for u in np.unique(s):
        a = np.where(s == u)[0]; k = min(31, len(a))
        if k > 1: nn[a, :k - 1] = a[cKDTree(XY[c[a]]).query(XY[c[a]], k=k)[1].reshape(len(a), k)[:, 1:]]
    i = np.where(nn[:, 0] >= 0)[0]; nn = nn[i]; Y = np.sqrt(X / N[:, None]); d = np.full(nn.shape, np.inf)
    for r in range(30): k = nn[:, r] >= 0; d[k, r] = ((Y[i[k]] - Y[nn[k, r]])**2).sum(1)
    R = []; rng = np.random.default_rng(1); ii = np.repeat(i, 3); jj = nn[:, :3].ravel(); k = jj >= 0; ii, jj = ii[k], jj[k]
    for g in np.where(X.sum(0) >= 200)[0]:
        n = X[:, g]; M = N - n
        if (M <= 0).any(): M = np.maximum(M, 1)
        dg = d - (Y[i, g][:, None] - Y[nn, g])**2; dg[nn < 0] = np.inf; b = nn[np.arange(len(i)), dg.argmin(1)]; o = dict(type=t, gene=genes[g], cells=len(c), mean=n.mean(), share=n.sum() / N.sum())
        o["F"], o["F_se"] = stat(n, M, ii, jj, s[ii]); o["F_total"], _ = stat(n, N, ii, jj, s[ii]); o["F_like"], o["F_like_se"] = stat(n, M, i, b, s[i]); o["F0"], o["F0_se"], o["C"] = split(n, M, ii, jj, s[ii])
        w = nn >= 0; w[:, 20:] = False; mu = np.zeros(len(c)); mu[i] = M[i] * ((n[nn] * w).sum(1) + n.mean() / M.mean() * 1e-9) / (M[nn] * w).sum(1); z = rng.poisson(mu).astype(float); o["null"], o["null_se"] = stat(z, M, ii, jj, s[ii]); o["null_like"], _ = stat(z, M, i, b, s[i]); o["null_F0"], o["null_F0_se"], _ = split(z, M, ii, jj, s[ii])
        m = mu / .3; f = np.floor(m); z = rng.binomial((f + (rng.random(len(m)) < m - f)).astype(int), .3).astype(float); o["sub"], o["sub_se"] = stat(z, M, ii, jj, s[ii]); R.append(o)
    return R
if __name__ == "__main__":
    T = pd.Series(lab).value_counts(); T = T[T >= 300].index.tolist(); T = T[-int(sys.argv[3]):] if len(sys.argv) > 3 else T
    with Pool(16) as p: d = pd.DataFrame(sum(p.map(one, T, 1), []))
    d.to_parquet(out); print(len(d), "pairs,", d.type.nunique(), "types,", len(NT), "cells, mean molecules per cell", NT.mean().round(0))
    b = pd.cut(d["mean"], [0, .1, 1, 3, 10, 1e4]); pd.set_option("display.width", 220)
    print(d.groupby(b, observed=True)[["F", "F_total", "F_like", "F0", "C", "null", "null_like", "null_F0", "sub"]].median().round(3).assign(n=b.value_counts()).to_string())
    for f in ("F", "F_like", "F0", "null", "null_F0"): se = d[f + "_se"]; z = (d[f] - 1) / se; print(f"{f}: below 1 by more than 4 standard errors {(z < -4).sum()} pairs ({100 * (z < -4).mean():.1f}%), above {(z > 4).sum()} ({100 * (z > 4).mean():.1f}%)")
    print(d[d["mean"] > 1].sort_values("F").head(12)[["type", "gene", "mean", "share", "F", "F_se", "F_total", "F_like", "F0", "C", "null", "sub"]].round(3).to_string())
