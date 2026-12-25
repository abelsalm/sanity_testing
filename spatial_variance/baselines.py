"""Other methods scored on the SAME hidden cells as run_real.py (task cells): log-probability of the hidden counts.
 NB       one negative binomial (gamma law) per type, no space                kNN   mean of the 20 nearest visible cells of the type and slice (shrunk to the type mean), gamma law
 GPc      NoVaTeST's first model: Gaussian process with constant noise        NoVaTeST  its varying-noise model. Both work on transformed values; converted to count probabilities with the interval n-1/2..n+1/2
usage: baselines.py <mouse folder> <out> [patch: hide whole discs of tissue instead of 10% of the cells]"""
import sys, os, time, math, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.special import gammaln, log_ndtr
from scipy.optimize import minimize_scalar, curve_fit
import novatest as nv
from run_mix import patches
FAST = bool(os.environ.get("FAST"))      # only NB and kNN
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy"); N = np.load(f"{src}/input/N.npy") if os.path.exists(f"{src}/input/N.npy") else C.sum(1).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; PATCH = len(sys.argv) > 3 and sys.argv[3] == 'patch'; hidden = patches(XY, sec) if PATCH else np.random.default_rng(11).random(len(meta)) < .1; GRID = [100., 200., 400., 800., 1600.]
def nb(n, mu, r): return gammaln(n + r) - gammaln(r) - gammaln(n + 1) + r * np.log(r / (r + mu)) + n * np.log(np.maximum(mu, 1e-12) / (r + mu))
def rfit(n, mu): o = minimize_scalar(lambda a: -nb(n, mu, math.exp(a)).sum(), bounds=(-5, 9), method="bounded"); return math.exp(o.x)
def ldiff(a, b): return b + np.log1p(-np.exp(np.minimum(a - b, -1e-12)))      # log(exp(b) - exp(a)), b > a
def lp_gauss(n, tr, m, v):      # probability of the interval around n on the transformed scale
    s = np.sqrt(v); hi, lo = (tr(n + .5) - m) / s, np.where(n > 0, (tr(np.maximum(n - .5, 0)) - m) / s, -np.inf); up = lo > 0; a, b = np.where(up, -hi, lo), np.where(up, -lo, hi); return np.maximum(ldiff(log_ndtr(a), log_ndtr(b)), -50)
def one(t):
    i = np.where((meta.cell_class == t).to_numpy() & ~hidden)[0]; j = np.where((meta.cell_class == t).to_numpy() & hidden)[0]; u = np.unique(sec[i]); ok = np.isin(sec[j], u); X, Y = C[i].astype(float), C[j].astype(float); g_ok = X.sum(0) >= 20; R = []
    f = X.sum(0) / N[i].sum(); nnT = np.zeros((len(i), 20), int) - 1; nnV = np.zeros((len(j), 20), int) - 1
    for s in u:
        a, b = np.where(sec[i] == s)[0], np.where(sec[j] == s)[0]; tr = cKDTree(XY[i[a]]); k = min(20, len(a)); 
        if len(b): nnV[b, :k] = a[tr.query(XY[j[b]], k=k)[1].reshape(len(b), k)]
        k1 = min(21, len(a)); q = tr.query(XY[i[a]], k=k1)[1].reshape(len(a), k1); nnT[a, :k1-1] = a[q[:, 1:]]
    def loc(nn, g): w = nn >= 0; c = (X[nn, g] * w).sum(1); d = (N[i][nn] * w).sum(1); return c, d
    if not FAST:
        phi = max(curve_fit(lambda m, p: m + p * m * m, X.mean(0), X.var(0))[0][0], 1e-3); A = np.c_[np.ones(len(i)), np.log(N[i])]; L = np.log(X + 1 / (2 * phi)); B = np.linalg.lstsq(A, L, rcond=None)[0]; mean = L.mean(0); Z = L - A @ B + mean
        pos = [np.where(sec[i] == s)[0] for s in u]; bt = [np.where(sec[j] == s)[0] for s in u]; gp = nv.GP(XY[i], pos, GRID, XY[j], bt); par, _ = gp.fit(Z); m, S = gp.posterior(Z, par); mt, St = gp.posterior(Z, par, True); z = (Z - m)**2 - S; pz, _ = gp.fit(z, mean=False); vz, _ = gp.posterior(z, pz, True); lone = ~ok; mt[lone], St[lone] = par[:, 1], par[:, 2]
    for g in np.where(g_ok)[0]:
        n, y = X[:, g], Y[:, g]; r = rfit(n, N[i] * f[g]); o = {"NB": nb(y, N[j] * f[g], r).sum()}; best = None
        for k0 in (1., 3., 10., 30., 100.):       # strength of the pull to the type mean, chosen on the visible cells
            c, d = loc(nnT, g); mu = N[i] * (c + k0) / (d + k0 / f[g]); rr = rfit(n, mu); l = nb(n, mu, rr).sum()
            if best is None or l > best[0]: best = (l, k0, rr)
        c, d = loc(nnV, g); o["kNN"] = nb(y, N[j] * (c + best[1]) / (d + best[1] / f[g]), best[2]).sum()
        if not FAST: tr = lambda q: np.log(q + 1 / (2 * phi)) - B[0, g] - B[1, g] * np.log(N[j]) + mean[g]; o["GPc"] = lp_gauss(y, tr, mt[:, g], St[:, g] + par[g, 3]).sum(); o["NoVaTeST"] = lp_gauss(y, tr, mt[:, g], St[:, g] + np.maximum(vz[:, g], .01 * par[g, 3])).sum()
        R += [dict(type=t, gene=genes[g], model=k, score=v, ntest=len(j)) for k, v in o.items()]
    return R
if __name__ == "__main__":
    t0 = time.time(); T = meta.cell_class.value_counts().index.tolist()
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: R = sum(p.imap_unordered(one, T, 1), [])
    d = pd.DataFrame(R); d.to_parquet(f"{out}/baselines{"_patch" if PATCH else ""}.parquet"); print(d.groupby("model").score.sum().round(0).to_dict(), f"done {time.time()-t0:.0f}s")
