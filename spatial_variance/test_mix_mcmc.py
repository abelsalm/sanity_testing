"""Map uncertainty of mixlaw against exact sampling (elliptical slice sampling), same fixed law and map size. usage: test_mix_mcmc.py <seed>"""
import sys, math, numpy as np
from scipy.spatial.distance import cdist
import mixlaw as X; from core import corr, basis, Field, _t, _lw
seed = int(sys.argv[1]); rng = np.random.default_rng(seed); C = 150; P = rng.uniform(0, 600, (C, 2)); R = corr(cdist(P, P), 150., "m32"); tau2 = [.3, .8][seed % 2]; N = rng.lognormal(6, .4, C); base = math.log([.005, .02][seed // 2 % 2])
L = [(np.r_[.4, .6], np.r_[base - 2.5, base], np.r_[.2, .1]), (np.r_[.3, .3, .4], np.r_[base - 3, base - 1.2, base + .3], np.r_[.05, .05, .05])][seed // 4 % 2]
s = np.linalg.cholesky(tau2 * R + 1e-9 * np.eye(C)) @ rng.normal(size=C); k = rng.choice(len(L[0]), C, p=L[0]); n = rng.poisson(N * np.exp(s + L[1][k] + np.sqrt(L[2][k]) * rng.normal(size=C))).astype(float); d = (n, np.log(N), X.LG[n.astype(int)]); U = [basis(R, 1e-6)[0]]
def ep(neg):
    X.NEG = neg; F = Field([np.arange(C)], U, tau2, C); F.lam[:] = 1e-8; F.solve(False)
    for it in range(200):
        m, S = F.without_self(); Sb = np.maximum(S - F.res, 1e-12); o, _ = X.terms(*d, m, S, *L, _t, _lw); q = np.maximum(1 + Sb * o[:, 2], .05); lam = np.maximum(-o[:, 2] / q, (-neg / Sb) if neg else 1e-8); b = o[:, 1] + lam * (m + Sb * o[:, 1]); F.lam = .5 * F.lam + .5 * lam; F.b = .5 * F.b + .5 * b; F.solve(False)
    return F.m.copy(), np.sqrt(F.S)
z = np.zeros(C); Ls = np.linalg.cholesky(tau2 * R + 1e-9 * np.eye(C)); f = lambda a: X.logz(d, a, z, L).sum(); a = np.zeros(C); cur = f(a); A = []
for it in range(40000):
    nu = Ls @ rng.normal(size=C); y = cur + math.log(rng.uniform()); th = rng.uniform(0, 2 * math.pi); lo, hi = th - 2 * math.pi, th
    while True:
        q = a * math.cos(th) + nu * math.sin(th); c = f(q)
        if c > y: a, cur = q, c; break
        if th < 0: lo = th
        else: hi = th
        th = rng.uniform(lo, hi)
    if it > 4000: A.append(a)
A = np.array(A); m0, s0 = A.mean(0), A.std(0); h = len(A) // 2; print(f"seed {seed} K {len(L[0])} mean count {n.mean():.1f} | sampler noise {np.abs(A[:h].mean(0)-A[h:].mean(0)).mean():.3f}", *[f"| {t}: sd ratio median {np.median(b/s0):.3f} min {np.min(b/s0):.3f}, mean error rms {np.sqrt(((a-m0)**2).mean()):.3f} (exact sd {s0.mean():.3f})" for t, (a, b) in (("cut", ep(0)), ("full", ep(.8)))])
