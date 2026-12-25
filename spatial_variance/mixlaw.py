"""Smooth true expression + a flexible law between cells, for ONE gene in ONE cell type.

    n_c ~ Poisson(N_c exp(s_c + e_c))         counting noise; N_c = total molecules of the cell
    s   ~ GP(0, tau2 R(L))                    smooth map of log expression, slices independent
    e_c ~ sum_k w_k Normal(a_k, v_k)          type average + the cell's own difference: K = 1..4 Gaussians (K = 1 is Sanity's law)

Solved by expectation propagation (EP). Each cell is compared with what its NEIGHBOURS predict (map without the cell: mean m_c, variance S_c). Map error and Gaussian k are both
bell-shaped, so they add up: count given Gaussian k ~ Poisson-log-normal(a_k + m_c, v_k + S_c), a one-dimensional integral (core._cell). Everything below uses only
Z_c = sum_k w_k PLN_k(n_c): its slope and curvature in m_c update the map; its slopes in (w, a, v) update the law; the sum of log Z_c + a correction is the evidence.
"""
import math, numpy as np
from numba import njit
from scipy.optimize import minimize
from core import _cell, _t, _lw, Field, moments
NEG = .8      # how far a cell may widen the map (0 = never, the first version)
LS = [100., 200., 400., 800., 1600.]; KMAX = 4
LG = np.array([math.lgamma(k + 1) for k in range(40000)])

@njit(cache=True)
def terms(n, lN, lg, m, S, w, a, v, t, lw):
    """Per cell: log Z, slope and curvature in m. Summed over cells: slopes in the logits of w, in a, in log v."""
    C, K = len(n), len(w); o = np.empty((C, 3)); G = np.zeros(3 * K); l = np.empty(K); g = np.empty(K); h = np.empty(K); q = np.empty(K); lw_ = np.log(w)
    for c in range(C):
        x = -1e300
        for k in range(K):
            V = v[k] + S[c]; r = _cell(n[c], math.exp(lN[c] + m[c] + a[k]), V, lg[c], t, lw); l[k] = r[0] + lw_[k]; g[k] = r[1]; h[k] = r[2]; q[k] = r[3] * v[k] / V
            if l[k] > x: x = l[k]
        z = 0.0
        for k in range(K): l[k] = math.exp(l[k] - x); z += l[k]
        A = B = 0.0
        for k in range(K): p = l[k] / z; A += p * g[k]; B += p * (h[k] + g[k]**2); G[k] += p - w[k]; G[K + k] += p * g[k]; G[2 * K + k] += p * q[k]
        o[c, 0] = x + math.log(z); o[c, 1] = A; o[c, 2] = B - A * A
    return o, G

@njit(cache=True)
def posterior(n, lN, lg, m, S, w, a, v, t, lw):
    """Per cell and Gaussian k: log weight (not normalised), mean and variance of x = log expression, mean of exp(x)."""
    C, K = len(n), len(w); o = np.empty((C, K, 4))
    for c in range(C):
        for k in range(K): V = v[k] + S[c]; e = m[c] + a[k]; r = _cell(n[c], math.exp(lN[c] + e), V, lg[c], t, lw); o[c, k, 0] = math.log(w[k]) + r[0]; o[c, k, 1] = e + r[5]; o[c, k, 2] = r[6] - r[5]**2; o[c, k, 3] = (n[c] - r[1]) * math.exp(-lN[c])
    return o

def pack(L): return np.r_[np.log(L[0]), L[1], np.log(L[2])]
def unpack(p): K = len(p) // 3; w = np.exp(p[:K] - p[:K].max()); w = np.maximum(w / w.sum(), 1e-6); return w / w.sum(), p[K:2 * K].copy(), np.exp(p[2 * K:])
def fit_law(d, m, S, L, iters=60):
    """Best law given what the neighbours predict (m, S). Very weak pull (worth about one cell) towards ordinary values, so that a Gaussian cannot collapse or run away."""
    n, lN, lg = d; K = len(L[0]); c0 = math.log(max(n.sum(), .5) / np.exp(lN).sum()); x0 = pack(L); x0[:K] -= x0[:K].mean(); bd = [(-7, 7)] * K + [(c0 - 9, c0 + 6)] * K + [(-8, 2.5)] * K
    def f(p):
        w, a, v = unpack(p); o, G = terms(n, lN, lg, m, S, w, a, v, _t, _lw); y = p[2 * K:] - math.log(.3); pen = .5 * (y**2).sum() / 4 + .5 * ((a - c0)**2).sum() / 9 - np.log(w).sum(); G = G.copy(); G[:K] += 1 - K * w; G[K:2 * K] -= (a - c0) / 9; G[2 * K:] -= y / 4
        return -o[:, 0].sum() + pen, -G
    r = minimize(f, np.clip(x0, [b[0] for b in bd], [b[1] for b in bd]), jac=True, method="L-BFGS-B", bounds=bd, options=dict(maxiter=iters, ftol=1e-9, gtol=1e-3)); return unpack(r.x), float(r.fun)
def logz(d, m, S, L): return terms(*d, m, S, *L, _t, _lw)[0][:, 0]

def grow(d, m, S, L):
    """Starting points for one more Gaussian: split each existing one, or add a small low group; keep the best."""
    w, a, v = L; T = []
    for k in range(len(w)): T.append((np.r_[np.delete(w, k), w[k] * .5, w[k] * .5], np.r_[np.delete(a, k), a[k] - .8 * math.sqrt(v[k]), a[k] + .8 * math.sqrt(v[k])], np.r_[np.delete(v, k), v[k] * .4, v[k] * .4]))
    b = (w * a).sum(); T.append((np.r_[w * .9, .1], np.r_[a, b - 2.], np.r_[v, .3])); R = [fit_law(d, m, S, x, 12) for x in T]; return fit_law(d, m, S, min(R, key=lambda r: r[1])[0], 60)[0]

def choose(d, m, S, L1, seed=0, kmax=KMAX):
    """K by 5-fold prediction. Returns the laws for K = 1..kmax fitted on all cells, total held-out scores, the choice (one-standard-error rule) and the plain best."""
    laws = [fit_law(d, m, S, L1)[0]]
    for K in range(2, kmax + 1): laws.append(grow(d, m, S, laws[-1]))
    fold = np.random.default_rng(seed).permutation(len(m)) % 5; P = np.empty((kmax, len(m)))
    for u in range(5):
        a, b = fold != u, fold == u; da, db = tuple(x[a] for x in d), tuple(x[b] for x in d)
        for k, L in enumerate(laws): P[k, b] = logz(db, m[b], S[b], fit_law(da, m[a], S[a], L, 40)[0])
    s = P.sum(1); b = int(s.argmax()); D = P[b] - P; se = D.std(1) * math.sqrt(len(m)); return laws, s, next(k for k in range(kmax) if k == b or D[k].sum() < se[k]) + 1, b + 1

def cut(F):
    """Forbid widening (negative precisions) without changing the pull each cell currently exerts on the map."""
    l = np.maximum(F.lam, 1e-8); F.b = F.b + (l - F.lam) * F.m; F.lam = l
def fit(n, N, blocks, Us, L, tau2=None, init=None, iters=60, tol=.02, inner=6, hold=False):
    """Map and law together. init = Field of a previous fit (its cell summaries are the starting point).
    Cells that hesitate between two Gaussians may widen the map's uncertainty; allowed after 4 steps, and switched off for this fit if it runs out of control (reported as 'cut')."""
    d = (n.astype(float), np.log(N), LG[n.astype(int)]); C = len(n); F = Field(blocks, Us, tau2 or .3 * float((L[0] * L[2]).sum()) + .02, C); neg = NEG
    if init is not None: F.lam, F.b, F.m = init.lam.copy(), init.b.copy(), init.m.copy(); cut(F)
    else: F.b[:] = 0
    F.solve(False); last, conv = -np.inf, False
    for it in range(iters):
        m, S = F.without_self(); Sb = np.maximum(S - F.res, 1e-12); L, _ = fit_law(d, m, S, L, inner); o, _ = terms(*d, m, S, *L, _t, _lw); ev = o[:, 0].sum() + F.joint_correction()
        if it > 5 and abs(ev - last) < tol: conv = True; break
        last = ev; k = np.maximum(1 + Sb * o[:, 2], .05); lam = np.maximum(-o[:, 2] / k, (-neg / np.maximum(Sb, 1e-6)) if neg and it > 3 else 1e-8); b = o[:, 1] + lam * (m + Sb * o[:, 1]); rho = 1. if it < 4 else .6      # EP site: gives the map the mean m + Sb g and variance Sb + Sb^2 h it has once the cell is seen
        F.lam = (1 - rho) * F.lam + rho * lam; F.b = (1 - rho) * F.b + rho * b; keep = F.m.copy(); g = F.solve(True)
        if neg and not F.without_self()[1].max() < 1.5 * F.size:      # what the neighbours predict cannot be (much) vaguer than the prior
            neg = 0; F.m = keep; F.b += g * F.lam; cut(F); g = F.solve(True)
        L = (L[0], L[1] + np.clip(g, -1, 1), L[2])
        if it and not hold: F.size = float(np.clip(F.size * np.clip((F.quad + 1e-9) / max(F.df, 1e-9), .2, 5), 1e-6, 20))
    return dict(F=F, law=L, ev=float(ev), tau2=F.size, it=it, conv=conv, K=len(L[0]), cut=neg != NEG)

def flat(n, N, kmax=KMAX):
    """No map: laws for K = 1..kmax and the chosen K."""
    d = (n.astype(float), np.log(N), LG[n.astype(int)]); z = np.zeros(len(n)); mu, lv = moments(n, N); laws, s, k, b = choose(d, z, z, (np.ones(1), np.r_[mu], np.r_[math.exp(lv)]), kmax=kmax); return laws, s, k, b

def climb(n, N, geo, j, L, tau2=None, sites=None):
    """Range of the map by evidence: start at LS[j], move to a neighbouring range while it improves."""
    seen = {}
    def go(q): w = seen[min(seen, key=lambda u: abs(u - q))] if seen else None; seen[q] = fit(n, N, geo.blocks, geo.R(0, LS[q]), w["law"] if w else L, w["tau2"] if w else tau2, w["F"] if w else sites)
    go(j)
    while True:
        b = max(seen, key=lambda q: seen[q]["ev"]); T = [q for q in (b - 1, b + 1) if 0 <= q < len(LS) and q not in seen]
        if not T: r = seen[b]; r["L"] = LS[b]; return r
        for q in T: go(q)
def full(n, N, geo, ks=(4,)):
    """1) one Gaussian + map; 2) K chosen by prediction inside these cells; 3) map, range and law refitted together with K Gaussians (and for every K in ks)."""
    mu, lv = moments(n, N); r = climb(n, N, geo, 2, (np.ones(1), np.r_[mu], np.r_[math.exp(lv) * .7])); d = (n.astype(float), np.log(N), LG[n.astype(int)]); laws, s, k, best = choose(d, *r["F"].without_self(), r["law"]); R = {1: r}
    for K in sorted(set(ks) | {k} - {1}): R[K] = climb(n, N, geo, LS.index(r["L"]), laws[K - 1], r["tau2"], r["F"])
    return R, dict(k=k, best=best, cv=s)

def summary(n, N, m, S, L, truth=None):
    """x = log expression of each cell: mean, variance, mean of exp(x), weight of each Gaussian; and the position of the true x in its posterior (for coverage)."""
    from scipy.special import ndtr
    o = posterior(n.astype(float), np.log(N), LG[n.astype(int)], m, S, *L, _t, _lw); r = np.exp(o[:, :, 0] - o[:, :, 0].max(1, keepdims=True)); r /= r.sum(1, keepdims=True); x = (r * o[:, :, 1]).sum(1); v = (r * (o[:, :, 2] + o[:, :, 1]**2)).sum(1) - x * x
    return x, v, (r * o[:, :, 3]).sum(1), r, None if truth is None else (r * ndtr((truth[:, None] - o[:, :, 1]) / np.sqrt(o[:, :, 2]))).sum(1)
def new_state(r, geo):
    m, S = np.zeros(geo.nnew), np.full(geo.nnew, r["F"].size)
    for j, (a, b) in zip(geo.new, r["F"].predict(geo.Rx(0, r["L"]))): m[j] = a; S[j] = b
    return m, S
def score_new(n, N, m, S, L): return logz((n.astype(float), np.log(N), LG[n.astype(int)]), m, S, L)
def score_half(a, b, NA, NB, m, S, L):
    """log p(b hidden molecules | a visible ones): the total a + b under the law, divided by a under the law, times the binomial split."""
    T = NA + NB; k = LG[a + b] - LG[a] - LG[b] + a * np.log(NA / T) + b * np.log(NB / T); f = lambda y, M: logz((y.astype(float), np.log(M), LG[y]), m, S, L); return f(a + b, T) - f(a, NA) + k
