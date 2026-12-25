"""Smoothness (range) of the map: averaged instead of chosen, and allowed to change in space. ONE gene in ONE cell type; the rest of the model is mixlaw.py.

A) average():  the range L and the size tau2 of the map are unknown. Every point of a grid (L, tau2) is fitted; its weight is its evidence (probability of the counts under it), with equal
   prior weights. Same idea as Sanity, which averages over the variance v.
B) local():    the range changes in space: log L(r) = l0 + u(r), u ~ GP(0, om^2 R(range Ru)). Large L = flat region, small L = region with fast changes.
   Kernel between cells i and j (Gibbs 1997; Paciorek & Schervish 2006), valid for any L(r) > 0, in 2D:
       K_ij = tau2 * LiLj/A * M32(d_ij / sqrt(A)),   A = (Li^2 + Lj^2)/2
   u is found by maximising the evidence of the counts + its prior (Fisher scoring, exact gradient). The evidence of "L varies" is penalised for the freedom of u (Laplace), so
   it can be compared with "L constant": prior 1/2 against 1/2.
Every result is a list of (weight, fit): the final map is their weighted average, and disagreement between fits widens the error bars."""
import math, numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp, ndtr
from core import basis, corr, Field
from mixlaw import *
OMS = [.35, .7, 1.4]; RUS = [500., 1500.]; LMIN, LMAX = math.log(LS[0]), math.log(LS[-1]); S3 = math.sqrt(3)

TMIN, TMAX = .0025, 10.
def lprior(t2): return .5 * math.log(t2)      # every amplitude tau (sd of the map) equally likely beforehand (Gelman 2006); on a grid in log tau2 this means weight proportional to tau
def sizes(n, N, geo, U, f, stop=6., step=2.):
    """Same range, several map sizes tau2: the best one times 2^k, between TMIN and TMAX. A gene with few counts cannot exclude small or large sizes: the average must say so."""
    t0 = min(max(f["tau2"], TMIN), TMAX); c = fit(n, N, geo.blocks, U, f["law"], t0, f["F"], hold=True); out = {0: c}; best = c["ev"] + lprior(t0)
    for sg in (1, -1):
        p, k = c, sg
        while TMIN * .99 <= t0 * step**k <= TMAX:
            t = t0 * step**k; q = fit(n, N, geo.blocks, U, p["law"], t, p["F"], hold=True); out[k] = q; l = q["ev"] + lprior(t); best = max(best, l)
            if l < best - stop: break
            p = q; k += sg
    for q in out.values(): q.update({z: f[z] for z in ("L", "field", "om", "Ru") if z in f}); q["lp"] = q["ev"] + lprior(q["tau2"])
    return list(out.values())
def average(n, N, geo, r):
    """r = fit at the best range. Returns [(weight, fit)] over ranges x sizes."""
    out = []; j0 = LS.index(r["L"]); best = -np.inf
    for sg in (1, -1):
        w, j = r, j0 if sg == 1 else j0 - 1
        while 0 <= j < len(LS):
            c = w if j == j0 else fit(n, N, geo.blocks, geo.R(0, LS[j]), w["law"], max(w["tau2"], TMIN), w["F"]); c["L"] = LS[j]; q = sizes(n, N, geo, geo.R(0, LS[j]), c); out += q; m = max(f["lp"] for f in q); best = max(best, m)
            if m < best - 8: break
            w = c; j += sg
    return weigh(out, [f["lp"] for f in out])
def weigh(fits, ev, floor=1e-3):
    w = np.exp(np.array(ev) - logsumexp(ev)); k = w > floor; w = w[k] / w[k].sum(); return [(float(a), f) for a, f in zip(w, [f for f, q in zip(fits, k) if q])]

def gibbs(D2, li, lj, grad=False):
    """Correlation between places with log ranges li and lj; with grad: its derivative in li (one row per cell of the first set)."""
    Li2, Lj2 = np.exp(2 * li)[:, None], np.exp(2 * lj)[None]; A = (Li2 + Lj2) / 2; pre = np.sqrt(Li2 * Lj2) / A; d = np.sqrt(D2 / A); e = np.exp(-S3 * d); M = (1 + S3 * d) * e; K = pre * M
    if not grad: return K
    q = Li2 / A; return K, pre * (M * (1 - q) + 1.5 * d * d * e * q)

class Local:
    """Range varying in space. `coef` = weights of the spatial patterns of u in each slice (none for om = 0: one common range, on a continuous scale)."""
    def __init__(s, geo, om, Ru, l0):
        s.geo, s.om, s.Ru, s.l0 = geo, om, Ru, l0
        if (om > 0): s.B = geo.R(0, Ru); s.coef = [np.zeros(b.shape[1]) for b in s.B]
    def lr(s, i, new=False):
        u = 0. if s.om == 0 else (s.geo.Rx(0, s.Ru) if new else s.B)[i] @ s.coef[i]; return np.clip(s.l0 + u + np.zeros(len((s.geo.Pn if new else s.geo.P)[i])), LMIN, LMAX)
    def build(s): s.k = [basis(gibbs(D, l, l), s.geo.tol) for D, l in zip(s.geo.D2, map(s.lr, range(len(s.geo.P))))]; return [a for a, _ in s.k]
    def build_new(s): return [gibbs(cdist(pn, p, "sqeuclidean"), s.lr(i, True), s.lr(i)) @ s.k[i][1] for i, (pn, p) in enumerate(zip(s.geo.Pn, s.geo.P))]
    def prior(s): return 0. if s.om == 0 else sum(float(c @ c) for c in s.coef) / s.om**2 / 2
    def step(s, F, apply=True, damp=1.):
        """Slope and curvature (Fisher) of the evidence in log L at every cell, then one step. Returns the size of the step and the penalty for the freedom of u (Laplace)."""
        g0 = f00 = 0.; ld = 0.; keep = []
        for i, (idx, D) in enumerate(zip(F.blocks, s.geo.D2)):
            w, Li = F.w[i]; A = F.Us[i] @ Li.T; lam = F.lam[idx]; al = F.b[idx] - lam * F.m[idx]; P = -F.size * (lam[:, None] * (A @ A.T) * lam); P[np.diag_indices(len(P))] += lam; l = s.lr(i); K, G = gibbs(D, l, l, True); G = G * F.size
            raw = s.l0 + (0. if s.om == 0 else s.B[i] @ s.coef[i]); G = G * np.atleast_1d((raw > LMIN) & (raw < LMAX) | (np.sign(raw - l) == 0))[:, None]; GP = G @ P; g = al * (G @ al) - (GP * 0 + G * P).sum(1); Fi = P * (GP @ G.T) + GP * GP.T
            one = Fi.sum(1); g0 += g.sum(); f00 += one.sum()
            if s.om:
                B = s.B[i]; H = B.T @ Fi @ B; e = np.linalg.eigvalsh(H); H += np.eye(len(H)) * (max(0., -e[0]) + 1 / s.om**2); c = cho_factor(H, lower=True); ld += 2 * np.log(np.diag(c[0])).sum() + 2 * len(H) * math.log(s.om); keep.append((c, B.T @ g - s.coef[i] / s.om**2, B.T @ one))
        num, sch = g0, f00
        for c, r, x in keep: y = cho_solve(c, x); num -= y @ r; sch -= y @ x
        sch = max(sch, 1e-3) + 1.; pen = .5 * ld + .5 * math.log(sch); size = 0.      # + 1: weak prior of sd 1 on the common log range
        d0 = float(np.clip(num / sch, -.7, .7)) * damp
        if apply:
            new = s.l0 + d0; new = min(max(new, LMIN), LMAX); size = abs(new - s.l0); s.l0 = new
            for i, (c, r, x) in enumerate(keep):
                q = damp * (cho_solve(c, r) - d0 * cho_solve(c, x)); m = np.abs(s.B[i] @ q).max(); q *= min(1., 1. / max(m, 1e-9)); s.coef[i] = s.coef[i] + q; size = max(size, min(m, 1.))
        return size, pen
def local(n, N, geo, r, om, Ru, start=None, steps=12):
    """r = fit with one range (starting point). Alternates one step on L(r) and a few steps on map + law; keeps the best state."""
    if not hasattr(geo, "D2"): geo.D2 = [cdist(p, p, "sqeuclidean") for p in geo.P]
    s = Local(geo, om, Ru, math.log(r["L"]) if start is None else start.l0); best = None; c = fit(n, N, geo.blocks, s.build(), r["law"], r["tau2"], r["F"]); damp = 1.
    for t in range(steps):
        ev = c["ev"] - s.prior()
        if best is None or ev > best[0] + .02: gain = np.inf if best is None else ev - best[0]; best = (ev, c, s.l0, None if om == 0 else [x.copy() for x in s.coef], s.k)
        else: gain = 0.; damp *= .4; s.l0 = best[2]; s.coef = best[3] and [x.copy() for x in best[3]]; c = best[1]
        if t and gain < .05 and damp < .3 or gain and gain < .1 and t > 1: break
        size, _ = s.step(c["F"], damp=damp)
        if size < .01: break
        c = fit(n, N, geo.blocks, s.build(), c["law"], c["tau2"], c["F"], iters=25)
    ev, c, s.l0, s.coef, s.k = best; _, pen = s.step(c["F"], apply=False); c = dict(c); c.update(L=math.exp(s.l0), field=s, om=om, Ru=Ru, lap=ev - pen, steps=t); return c
def vary(n, N, geo, r):
    """Evidence of 'L varies' against 'L constant', both averaged over the map size, and the fits for every (om, Ru). Returns log Bayes factor and [(weight, fit)] given that L varies."""
    c0 = local(n, N, geo, r, 0., 0.); fits = [local(n, N, geo, c0, om, Ru) for Ru in RUS for om in OMS]; top = max(f["lap"] for f in fits); out, lp = [], []; full_ = lambda f: [(q, q["lp"] + f["lap"] - f["ev"]) for q in sizes(n, N, geo, f["F"].Us, f)]
    for f in fits:
        if f["lap"] > top - 5: z = full_(f); out += [q for q, _ in z]; lp += [l for _, l in z]
    return float(logsumexp(lp) - math.log(len(fits)) - logsumexp([l for _, l in full_(c0)])), weigh(out, lp), c0
def combine(avg, var, lbf): p = 1 / (1 + math.exp(-min(max(lbf, -500), 500))); return [(w * (1 - p), f) for w, f in avg if w * (1 - p) > 1e-4] + [(w * p, f) for w, f in var if w * p > 1e-4]

def map_of(mix, geo=None):
    """Averaged map (smooth part + average of the law): mean and variance, for the fitted cells or, with geo, for hidden cells."""
    M = [];
    for w, f in mix: c = float((f["law"][0] * f["law"][1]).sum()); m, S = (f["F"].m, f["F"].S) if geo is None else state(f, geo); M.append((w, m + c, S))
    W = sum(a[0] for a in M); m = sum(w * a for w, a, _ in M) / W; return m, sum(w * (S + (a - m)**2) for w, a, S in M) / W, M
def cdf_map(M, y): W = sum(a[0] for a in M); return sum(w * ndtr((y - a) / np.sqrt(S)) for w, a, S in M) / W
def state(f, geo):
    if "field" not in f: return new_state(f, geo)
    m, S = np.zeros(geo.nnew), np.full(geo.nnew, f["F"].size)
    for j, (a, b) in zip(geo.new, f["F"].predict(f["field"].build_new())): m[j] = a; S[j] = b
    return m, S
def expression(n, N, mix, truth=None):
    """x = log expression: mean, variance, mean of exp(x), position of the truth in the averaged posterior."""
    R = [(w, summary(n, N, *f["F"].without_self(), f["law"], truth)) for w, f in mix]; W = sum(w for w, _ in R); x = sum(w * r[0] for w, r in R) / W; return x, sum(w * (r[1] + (r[0] - x)**2) for w, r in R) / W, sum(w * r[2] for w, r in R) / W, None if truth is None else sum(w * r[4] for w, r in R) / W
def log_mix(mix, score): L = np.stack([math.log(w) + score(f) for w, f in mix]); return logsumexp(L, 0) - math.log(sum(w for w, _ in mix))
def range_of(mix, new=False):
    """Averaged range at every cell (geometric mean)."""
    n = len(mix[0][1]["F"].m); o = np.zeros(n); W = sum(w for w, _ in mix)
    for w, f in mix:
        if "field" in f:
            for i, idx in enumerate(f["F"].blocks): o[idx] += w * f["field"].lr(i)
        else: o += w * math.log(f["L"])
    return np.exp(o / W)
