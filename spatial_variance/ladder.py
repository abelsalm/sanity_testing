"""Climb the ladder M1 -> M2 -> M3 for one gene in one cell type, and score hidden cells / hidden molecules."""
import math, numpy as np
from numba import njit
from scipy.spatial.distance import cdist
from core import _cell, _t, _lw, ZQ, WQ, basis, corr, evidence, fit, log_predictive
LS = [100., 200., 400., 800., 1600.]

class Geometry:
    """Positions of the cells of one type; spatial patterns per block are computed once per range and shared by all genes."""
    def __init__(g, P, block, Pnew=None, bnew=None, kind_s="m32", kind_h="m32", tol=0.02):
        g.kind, g.tol, g.n = (kind_s, kind_h), tol, len(P); u = np.unique(block); g.blocks = [np.where(block == b)[0] for b in u]; g.P = [P[i] for i in g.blocks]; g.cache, g.nc = {}, {}; g.new = None
        if Pnew is not None: g.new = [np.where(bnew == b)[0] for b in u]; g.Pn = [Pnew[j] for j in g.new]; g.nnew = len(Pnew)
    def key(g, w, L): return (g.kind[w], L)
    def compute(g, w, L):
        q = [basis(corr(cdist(p, p), L, g.kind[w]), g.tol) for p in g.P]; return [a for a, _ in q], [corr(cdist(pn, p), L, g.kind[w]) @ v for pn, p, (_, v) in zip(g.Pn, g.P, q)] if g.new is not None else None
    def R(g, w, L):
        k = g.key(w, L)
        if k not in g.cache: g.cache[k], g.nc[k] = g.compute(w, L)
        return g.cache[k]
    def Rx(g, w, L): g.R(w, L); return g.nc[g.key(w, L)]
    def warm(g, pool=None):
        for w, G in ((0, LS), (1, LHG)):
            for L in G: g.R(w, L)

def climb(f, grid, start):
    """Hill climbing on a grid of ranges: best evidence bound."""
    k = grid.index(start); seen = {k: f(grid[k], None)}
    while True:
        b = max(seen, key=lambda i: seen[i]["elbo"]); todo = [i for i in (b - 1, b + 1) if 0 <= i < len(grid) and i not in seen]
        if not todo: return grid[b], seen[b]
        for i in todo: seen[i] = f(grid[i], seen[b])

def ladder(n, N, geo, models=("M1", "M2", "M3")):
    out = {"M1": fit(n, N)}; out["M1"]["Ls"] = out["M1"]["Lh"] = np.nan; I = lambda r: dict(mu=r["mu"], lv=r["lv"], tau2=r["tau2"], om2=r["om2"] or None, fs=r["fs"], fh=r["fh"])
    if "M2" in models:
        L, r = climb(lambda L, w: fit(n, N, geo.blocks, geo.R(0, L), init=I(w) if w else None, iters=80), LS, 400.); r["Ls"], r["Lh"] = L, np.nan; out["M2"] = r
    if "M3" in models: out["M3"] = average_variance_field(n, N, geo, out["M2"])
    return out

OM = [.05, .12, .3, .75, 2.]; LHG = [200., 400., 800., 1600.]      # sizes and ranges of the variance field that are averaged over
def average_variance_field(n, N, geo, a):
    """Sanity averages over a grid of variances instead of choosing one. Same idea here for the size om2 and the range L_h of the variance field:
    every grid point is fitted and weighted by its evidence exp(ELBO), with equal prior weights; the prior probability of 'no variation' (M2) is 1/2.
    bf = evidence of 'v varies' / evidence of 'v constant'. Maps are averaged over all points, 'constant' included, so weak data give wide error bars."""
    ref = fit(n, N, geo.blocks, geo.R(0, a["Ls"]), geo.R(1, LHG[-1]), init=dict(mu=a["mu"], lv=a["lv"], tau2=a["tau2"], om2=1e-6, fs=a["fs"], fh=None), iters=60, tol=2e-2, hold_om2=True)      # constant variance, scored the same way
    ref["elbo"] = evidence(n, N, ref); ref["Ls"], ref["Lh"] = a["Ls"], LHG[-1]; fits = [(0.0, np.nan, ref)]; best = ref["elbo"]
    for L in LHG:
        w = a; prev = -np.inf
        for o in OM:
            i = dict(mu=w["mu"], lv=w["lv"], tau2=w["tau2"], om2=o, fs=w["fs"], fh=w["fh"]); r = fit(n, N, geo.blocks, geo.R(0, a["Ls"]), geo.R(1, L), init=i, iters=60, tol=2e-2, hold_om2=True); r["elbo"] = evidence(n, N, r); r["Ls"], r["Lh"] = a["Ls"], L; fits.append((o, L, r)); w = r
            if r["elbo"] < prev and r["elbo"] < best - 8: break        # larger sizes are only worse
            prev = r["elbo"]; best = max(best, prev)
    E = np.array([f[2]["elbo"] for f in fits]); K = len(OM) * len(LHG); lp = E + np.log(np.r_[.5, np.full(len(E) - 1, .5 / K)]); w = np.exp(lp - lp.max()); w /= w.sum()
    lbf = float(np.log(np.exp(E[1:] - E[1:].max()).sum() / K) + E[1:].max() - E[0]); k = int(E.argmax()); r = dict(fits[k][2]); keep = [(float(q), f[2]) for q, f in zip(w, fits) if q > 1e-3]; z = sum(q for q, _ in keep)
    wv = w[1:] / w[1:].sum(); r.update(mix=[(q / z, f) for q, f in keep], mixv=[(float(q), f[2]) for q, f in zip(wv, fits[1:]) if q > 1e-3], lbf=lbf, p_varies=float(1 - w[0]), om2=float(sum(q * f[0] for q, f in zip(w, fits))), elbo=float(np.logaddexp(E[0], E[0] + lbf) - math.log(2)), Lh=fits[int(E[1:].argmax()) + 1][1], conv=all(f[2]["conv"] for f in fits))
    return r

@njit(cache=True)
def posterior_stats(n, lN, lg, eta, Se, lv, Sh, t, lw, zq, wq):
    """Posterior mean and variance of x, and posterior mean of exp(x), averaged over q(s) q(h)."""
    C = len(n); o = np.zeros((C, 3))
    for c in range(C):
        a = b = d = r = 0.0
        for i in range(len(zq)):
            for j in range(len(zq)):
                w = wq[i] * wq[j]; y = eta[c] + math.sqrt(max(Se[c], 0)) * zq[i]; q = _cell(n[c], math.exp(lN[c] + y), math.exp(min(max(lv[c] + math.sqrt(max(Sh[c], 0)) * zq[j], -9.0), 5.0)), lg[c], t, lw)
                m = y + q[5]; a += w * m; b += w * m * m; d += w * (q[6] - q[5]**2); r += w * (n[c] - q[1]) * math.exp(-lN[c])
        o[c, 0] = a; o[c, 1] = b - a * a + d; o[c, 2] = r
    return o

@njit(cache=True)
def log_hidden_molecules(a, b, lNA, lNB, lga, lgab, eta, Se, lv, Sh, t, lw, zq, wq):
    """log p(b | a): b hidden molecules of a cell given the a visible ones, exact given (s, h), averaged over q."""
    C = len(a); o = np.empty(C)
    for c in range(C):
        lNt = math.log(math.exp(lNA[c]) + math.exp(lNB[c])); tot = 0.0; k = lgab[c] - lga[c] - math.lgamma(b[c] + 1) + a[c] * (lNA[c] - lNt) + b[c] * (lNB[c] - lNt)
        for i in range(len(zq)):
            for j in range(len(zq)):
                y = eta[c] + math.sqrt(max(Se[c], 0)) * zq[i]; v = math.exp(min(max(lv[c] + math.sqrt(max(Sh[c], 0)) * zq[j], -9.0), 5.0))
                tot += wq[i] * wq[j] * math.exp(_cell(a[c] + b[c], math.exp(lNt + y), v, lgab[c], t, lw)[0] - _cell(a[c], math.exp(lNA[c] + y), v, lga[c], t, lw)[0] + k)
        o[c] = math.log(max(tot, 1e-300))
    return o

LG = np.array([math.lgamma(k + 1) for k in range(20000)])
def mix(r): return r.get("mix") or [(1.0, r)]
def combine(parts):     # moments of a mixture: parts = [(weight, mean, variance)]
    m = sum(w * a for w, a, _ in parts); return m, sum(w * (v + (a - m)**2) for w, a, v in parts)
def state1(r, n):
    z = np.zeros(n); s, h = r["fs"], r["fh"]; return r["mu"] + (s.m if s else z), (s.S if s else z), r["lv"] + (h.m if h else z), (h.S if h else z)
def state(r, n, maps=False):     # smooth mean and log-variance of each fitted cell, with their uncertainty. maps=True: given that v may vary (without the 'exactly constant' point)
    P = [(w, state1(f, n)) for w, f in (r.get("mixv") if maps and r.get("mixv") else mix(r))]; return *combine([(w, p[0], p[1]) for w, p in P]), *combine([(w, p[2], p[3]) for w, p in P])
def stats(r, n, N):
    P = [(w, posterior_stats(n.astype(float), np.log(N), LG[n.astype(int)], *state1(f, len(n)), _t, _lw, ZQ, WQ)) for w, f in mix(r)]; m, v = combine([(w, p[:, 0], p[:, 1]) for w, p in P]); return np.stack([m, v, sum(w * p[:, 2] for w, p in P)], 1)
def state_new(r, geo):
    m = geo.nnew; e, Se, l, Sl = np.full(m, r["mu"]), np.zeros(m), np.full(m, r["lv"]), np.zeros(m)
    for F, w, L, a, b in ((r["fs"], 0, r["Ls"], e, Se), (r["fh"], 1, r["Lh"], l, Sl)):
        if F:
            b[:] = F.size
            for j, (mm, vv) in zip(geo.new, F.predict(geo.Rx(w, L))): a[j] += mm; b[j] = vv
    return e, Se, l, Sl
def lmix(L): L = np.array(L); m = L.max(0); return m + np.log(np.exp(L - m).sum(0))
def score_cells(r, geo, nnew, Nnew): return lmix([math.log(w) + log_predictive(nnew.astype(float), np.log(Nnew), LG[nnew.astype(int)], *state_new(f, geo), _t, _lw, ZQ, WQ) for w, f in mix(r)])
def score_molecules(r, a, b, NA, NB): return lmix([math.log(w) + log_hidden_molecules(a.astype(float), b.astype(float), np.log(NA), np.log(NB), LG[a.astype(int)], LG[(a + b).astype(int)], *state1(f, len(a)), _t, _lw, ZQ, WQ) for w, f in mix(r)])
