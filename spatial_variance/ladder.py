"""Climb the ladder M1 -> M2 -> M3 for one gene in one cell type, and score hidden cells / hidden molecules."""
import math, numpy as np
from numba import njit
from scipy.spatial.distance import cdist
from core import _cell, _t, _lw, ZQ, WQ, corr, fit, log_predictive
LS, LH = [30., 60., 120., 240., 480., 960., 1920.], [100., 200., 400., 800., 1600., 3200.]

class Geometry:
    """Positions of the cells of one type; correlation matrices per block are computed once per range and shared by all genes."""
    def __init__(g, P, block, Pnew=None, bnew=None, kind_s="exp", kind_h="m32"):
        g.kind = (kind_s, kind_h); g.n = len(P); u = np.unique(block); g.blocks = [np.where(block == b)[0] for b in u]; g.D = [cdist(P[i], P[i]) for i in g.blocks]; g.cache = {}; g.new = None
        if Pnew is not None:
            g.new = [np.where(bnew == b)[0] for b in u]; g.Dx = [cdist(Pnew[j], P[i]) for i, j in zip(g.blocks, g.new)]; g.nnew = len(Pnew); g.orphan = ~np.isin(bnew, u)
    def R(g, w, L):
        if (w, L) not in g.cache: g.cache[w, L] = [corr(d, L, g.kind[w]) for d in g.D]
        return g.cache[w, L]
    def Rx(g, w, L): return [corr(d, L, g.kind[w]) for d in g.Dx]
    def warm(g):
        for L in LS: g.R(0, L)
        for L in LH: g.R(1, L)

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
        L, r = climb(lambda L, w: fit(n, N, geo.blocks, geo.R(0, L), init=I(w) if w else None, iters=80), LS, 120.); r["Ls"], r["Lh"] = L, np.nan; out["M2"] = r
    if "M3" in models:
        a = out["M2"]
        def f(L, w): i = I(w or a); i["om2"] = max(i["om2"] or 0.2, .02); i["fh"] = w["fh"] if w else None; return fit(n, N, geo.blocks, geo.R(0, a["Ls"]), geo.R(1, L), init=i, iters=100)
        L, r = climb(f, LH, 400.); r["Ls"], r["Lh"] = a["Ls"], L; out["M3"] = r
    return out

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
def state(r, n):     # what the fit says about each fitted cell
    z = np.zeros(n); s, h = r["fs"], r["fh"]; return r["mu"] + (s.m if s else z), (s.S if s else z), r["lv"] + (h.m if h else z), (h.S if h else z)
def stats(r, n, N): return posterior_stats(n.astype(float), np.log(N), LG[n.astype(int)], *state(r, len(n)), _t, _lw, ZQ, WQ)
def state_new(r, geo):
    m = geo.nnew; e, Se, l, Sl = np.full(m, r["mu"]), np.zeros(m), np.full(m, r["lv"]), np.zeros(m)
    for F, w, L, a, b in ((r["fs"], 0, r["Ls"], e, Se), (r["fh"], 1, r["Lh"], l, Sl)):
        if F:
            b[:] = F.size
            for j, (mm, vv) in zip(geo.new, F.predict(geo.Rx(w, L))): a[j] += mm; b[j] = vv
    return e, Se, l, Sl
def score_cells(r, geo, nnew, Nnew): return log_predictive(nnew.astype(float), np.log(Nnew), LG[nnew.astype(int)], *state_new(r, geo), _t, _lw, ZQ, WQ)
def score_molecules(r, a, b, NA, NB): return log_hidden_molecules(a.astype(float), b.astype(float), np.log(NA), np.log(NB), LG[a.astype(int)], LG[(a + b).astype(int)], *state(r, len(a)), _t, _lw, ZQ, WQ)
