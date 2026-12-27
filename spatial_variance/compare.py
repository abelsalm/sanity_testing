"""Sanity, NoVaTeST and naive methods on the same 700 random pairs and the same hidden data as our model (PREREGISTRATION.md, "Comparison with ...").
 usage: compare.py <mouse folder> <out.parquet> <cells|patch|half> [types, for a smoke test]
 One row per pair and method: score in each slice (b0..), in90 = share of hidden counts inside the central 90% of the prediction, err = squared error on the hidden half without its counting noise (half only).
 raw = each cell alone | NB = average of the type | kNN = 20 nearest cells | GPc, NoVaTeST = as published | NoVa+ = NoVaTeST's map + gamma count law | Sanity0 = Sanity's formula, all cells together | Sanity = original program (half only)
 half: NB_own, kNN, NoVa+ are updated with the visible count of the cell itself (gamma law -> exact formula)."""
import sys, os, time, math, numpy as np, pandas as pd; from multiprocessing import Pool
from scipy.spatial import cKDTree; from scipy.special import gammaln, log_ndtr, ndtr, betainc, logsumexp, pdtr; from scipy.optimize import minimize_scalar, minimize, curve_fit
import novatest as nv; from run_mix import patches, random_pairs; from mixlaw import flat, score_new, score_half, summary
src, out, task = sys.argv[1:4]; genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy").astype(np.int32); NT = C.sum(1).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; NSEC = sec.max() + 1; GRID = [100., 200., 400., 800., 1600.]; HALF = task == "half"
SRC = np.load(f"{src}/input/half.npy").astype(np.int32) if HALF else C; NS = SRC.sum(1).astype(float); ok = (NS > 0) & (NT - NS > 0) if HALF else np.ones(len(NT), bool); hid = np.random.default_rng(11).random(len(NT)) < .1 if task == "cells" else patches(XY, sec) if task == "patch" else np.zeros(len(NT), bool)
lab = meta.cell_class.to_numpy(); T = {t: dict(i=np.where((lab == t) & ~hid & ok)[0], j=np.where((lab == t) & (ok if HALF else hid))[0]) for t in sorted(set(lab))}; PAIRS = random_pairs(T, SRC, genes, 700)
gh, gw = np.polynomial.hermite_e.hermegauss(40); gw = np.log(gw / gw.sum())
def nb(n, mu, r): return gammaln(n + r) - gammaln(r) - gammaln(n + 1) + r * np.log(r / (r + mu)) + n * np.log(np.maximum(mu, 1e-300) / (r + mu))
def nbcdf(n, mu, r): return np.where(n < 0, 0., betainc(r, np.maximum(n, 0) + 1, r / (r + mu)))
def rfit(n, mu): o = minimize_scalar(lambda a: -nb(n, mu, math.exp(a)).sum(), bounds=(-5, 9), method="bounded"); return math.exp(o.x)
def ldiff(a, b): return b + np.log1p(-np.exp(np.minimum(a - b, -1e-12)))
def lp_gauss(n, tr, m, v):
    s = np.sqrt(v); hi, lo = (tr(n + .5) - m) / s, np.where(n > 0, (tr(np.maximum(n - .5, 0)) - m) / s, -np.inf); up = lo > 0; a, b = np.where(up, -hi, lo), np.where(up, -lo, hi); return np.maximum(ldiff(log_ndtr(a), log_ndtr(b)), -50), np.where(n > 0, ndtr(lo), 0.), ndtr(hi)
def loo(gp, Y, par):
    """Map at each visible cell predicted without that cell (exact formula for a Gaussian process)."""
    M = np.zeros_like(Y)
    for il in np.unique(par[:, 0]).astype(int):
        k = np.where(par[:, 0] == il)[0]
        for i, (e, V) in zip(gp.blocks, gp.E[gp.grid[il]]): W = 1 / (np.maximum(e, 0)[:, None] + (par[k, 3] / par[k, 2])[None]); y = Y[np.ix_(i, k)]; M[np.ix_(i, k)] = y - V @ (W * (V.T @ (y - par[k, 1]))) / ((V * V) @ W)
    return M
def count_law(n, N, m):
    """n ~ gamma-Poisson with mean N exp(a + b m): puts NoVaTeST's map back on the scale of counts. Fitted on visible cells."""
    a0 = math.log(n.sum() / (N * np.exp(m - m.mean())).sum()); z = m - m.mean(); f = lambda p: -nb(n, N * np.exp(np.clip(p[0] + p[1] * z, -30, 2)), math.exp(min(max(p[2], -6), 9))).sum(); o = min((minimize(f, [a0 if b else math.log(n.sum() / N.sum()), b, 0.], method="Nelder-Mead", options=dict(maxiter=400, xatol=1e-3, fatol=1e-2)) for b in (1., 0.)), key=lambda o: o.fun).x; return lambda q: np.exp(np.clip(o[0] + o[1] * (q - m.mean()), -30, 2)), math.exp(min(max(o[2], -6), 9))
def one(t):
    i, j = T[t]["i"], T[t]["j"]; X = SRC[i].astype(float); N = NS[i]; Y = (C[j] - SRC[j] if HALF else C[j]).astype(float); M = NT[j] - NS[j] if HALF else NT[j]; u = np.unique(sec[i]); g_ok = X.sum(0) >= 20; f = X.sum(0) / N.sum(); R = []; G = [g for tt, g in PAIRS if tt == t]
    if not G: return R
    nnT = np.zeros((len(i), 20), int) - 1; nnV = np.zeros((len(j), 20), int) - 1
    for s in u:
        a, b = np.where(sec[i] == s)[0], np.where(sec[j] == s)[0]; tr = cKDTree(XY[i[a]]); k1 = min(21, len(a)); q = tr.query(XY[i[a]], k=k1)[1].reshape(len(a), k1); nnT[a, :k1 - 1] = a[q[:, 1:]]
        if len(b) and not HALF: k = min(20, len(a)); nnV[b, :k] = a[tr.query(XY[j[b]], k=k)[1].reshape(len(b), k)]
    if HALF: nnV = nnT
    def loc(nn, g): w = nn >= 0; return (X[nn, g] * w).sum(1), (N[nn] * w).sum(1)
    phi = max(curve_fit(lambda m, p: m + p * m * m, X.mean(0), X.var(0))[0][0], 1e-3); A = np.c_[np.ones(len(i)), np.log(N)]; L = np.log(X + 1 / (2 * phi)); B = np.linalg.lstsq(A, L, rcond=None)[0]; mean = L.mean(0); Z = L - A @ B + mean
    pos = [np.where(sec[i] == s)[0] for s in u]; bt = [np.where(sec[j] == s)[0] for s in u]; gp = nv.GP(XY[i], pos, GRID, XY[j], bt); par, _ = gp.fit(Z); m, S = gp.posterior(Z, par); mt, St = gp.posterior(Z, par, True); z = (Z - m)**2 - S; pz, _ = gp.fit(z, mean=False); vz, _ = gp.posterior(z, pz, True); lone = ~np.isin(sec[j], u); mt[lone], St[lone] = par[:, 1], par[:, 2]; ml = loo(gp, Z, par)
    for g in G:
        n, y = X[:, g], Y[:, g]; own = SRC[j, g].astype(float); rng = np.random.default_rng(g); ur = rng.random(len(y))
        def add(name, s, lo, hi, rate=None):
            v = lo + ur * (hi - lo); o = dict(type=t, gene=genes[g], model=name, mean=n.mean(), ntest=len(y), score=s.sum(), in90=((v > .05) & (v < .95)).mean(), **{f"b{k}": x for k, x in enumerate(np.bincount(sec[j], s, minlength=NSEC))})
            if HALF and rate is not None: o["err"] = float((((y - M * rate)**2 - y) / M).mean())
            R.append(o)
        def gam(name, rate, r, update):      # gamma law with mean `rate` and shape r; update = use the visible count of the cell too
            if update: rr = r + own; rate = rr / (r / rate + NS[j])
            else: rr = np.full(len(y), r)
            add(name, nb(y, M * rate, rr), nbcdf(y - 1, M * rate, rr), nbcdf(y, M * rate, rr), rate)
        r = rfit(n, N * f[g]); gam("NB", np.full(len(y), f[g]), r, False); best = None
        for k0 in (1., 3., 10., 30., 100.):
            c, d = loc(nnT, g); mu = N * (c + k0) / (d + k0 / f[g]); rr = rfit(n, mu); l = nb(n, mu, rr).sum()
            if best is None or l > best[0]: best = (l, k0, rr)
        c, d = loc(nnV, g); gam("kNN", (c + best[1]) / (d + best[1] / f[g]), best[2], HALF); h, rr = count_law(n, N, ml[:, g]); gam("NoVa+", h(ml[:, g] if HALF else mt[:, g]), rr, HALF)
        if HALF: gam("NB_own", np.full(len(y), f[g]), r, True); rw = (own + .5) / NS[j]; q = own + .5; add("raw", nb(y, M * rw, q), nbcdf(y - 1, M * rw, q), nbcdf(y, M * rw, q), own / NS[j])
        tr = lambda q: np.log(q + 1 / (2 * phi)) - B[0, g] - B[1, g] * np.log(M) + mean[g]; add("GPc", *lp_gauss(y, tr, mt[:, g], St[:, g] + par[g, 3])); add("NoVaTeST", *lp_gauss(y, tr, mt[:, g], St[:, g] + np.maximum(vz[:, g], .01 * par[g, 3])))
        if HALF:
            k = CI[j]; e, s = SAN[0][g, k].astype(float), SAN[1][g, k].astype(float); lam = M * np.exp(np.minimum(e + s * gh[:, None], 0.)); w = np.exp(gw)[:, None]; add("Sanity", logsumexp(y * np.log(lam) - lam - gammaln(y + 1) + gw[:, None], 0), (w * np.where(y > 0, pdtr(y - 1, lam), 0.)).sum(0), (w * pdtr(y, lam)).sum(0), np.exp(e))      # exp(x): the best way to read Sanity's value (merfish/04_check_heldout.py)
    return R
def pool(g):
    """Sanity's own formula (one Gaussian, all cells of all types together), exact integral."""
    v = np.where(~hid & ok)[0]; law = flat(SRC[v, g].astype(int), NS[v], kmax=1)[0][0]; R = []
    for t in [t for t, q in PAIRS if q == g]:
        j = T[t]["j"]; z = np.zeros(len(j)); n = SRC[j, g].astype(int); s = score_half(n, C[j, g].astype(int) - n, NS[j], NT[j] - NS[j], z, z, law) if HALF else score_new(C[j, g].astype(int), NT[j], z, z, law); o = dict(type=t, gene=genes[g], model="Sanity0", mean=SRC[T[t]["i"], g].mean(), ntest=len(j), score=s.sum(), **{f"b{k}": x for k, x in enumerate(np.bincount(sec[j], s, minlength=NSEC))})
        if not HALF: y = C[j, g].astype(float); lam = NT[j] * np.exp(np.minimum(law[1][0] + math.sqrt(law[2][0]) * gh[:, None], 0.)); w = np.exp(gw)[:, None]; lo = (w * np.where(y > 0, pdtr(y - 1, lam), 0.)).sum(0); v_ = lo + np.random.default_rng(g).random(len(y)) * ((w * pdtr(y, lam)).sum(0) - lo); o["in90"] = ((v_ > .05) & (v_ < .95)).mean()
        else: q = summary(n, NS[j], z, z, law)[2]; M = NT[j] - NS[j]; b = C[j, g] - n; o["err"] = float((((b - M * q)**2 - b) / M).mean())
        R.append(o)
    return R
if HALF:
    d = src + "/sanity_half/"; assert open(d + "geneID.txt").read().split() == genes or [x.strip() for x in open(d + "geneID.txt")] == genes; keep = np.where(NS > 0)[0]; SAN = [np.load(d + f"ltqs_posterior{x}.npy", mmap_mode="r") for x in ("", "_error_bars")]; assert SAN[0].shape == (len(genes), len(keep)), (SAN[0].shape, len(keep)); CI = np.full(len(NT), -1); CI[keep] = np.arange(len(keep))
if __name__ == "__main__":
    t0 = time.time(); only = sys.argv[4].split(",") if len(sys.argv) > 4 else None; TL = [t for t in sorted(T, key=lambda t: -len(T[t]["i"])) if not only or t in only]; PAIRS = {p for p in PAIRS if p[0] in TL}
    with Pool(int(os.environ.get("PROCS", 24))) as p: a = p.map_async(one, TL, 1); b = p.map_async(pool, sorted({g for _, g in PAIRS}), 1); R = sum(a.get(), []) + sum(b.get(), [])
    d = pd.DataFrame(R); d.to_parquet(out); print(task, len(PAIRS), "pairs", d.groupby("model").agg(score=("score", "sum"), n=("score", "size"), in90=("in90", "mean")).round(3).to_string(), f"\ndone {time.time() - t0:.0f}s")
