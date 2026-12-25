"""Unit checks. usage: test_core.py quad | sanity | mcmc <seed>"""
import sys, math, numpy as np, time
from scipy.spatial.distance import cdist
import core
from core import _cell, _t, _lw, corr, fit
def dense(n, lam, v):      # brute force: 400,001 points over +-14 widths around the peak, widened to the prior on the left where the peak has a long tail
    from scipy.optimize import brentq
    f = lambda x: n - lam*math.exp(min(x, 700)) - x/v; hi = max(1.0, math.log(max(n, 1)/lam)+1); lo = -abs(lam*v)-1; m0 = brentq(f, lo, hi, xtol=1e-13); sd = 1/math.sqrt(lam*math.exp(m0)+1/v)
    x = np.linspace(m0-14*max(sd, math.sqrt(v) if n < 3 else sd), m0+14*sd, 400001); a = n*x - lam*np.exp(np.minimum(x, 700)) - .5*x*x/v; m = a.max(); p = np.exp(a-m); w = x[1]-x[0]; Z = p.sum()*w
    return m + math.log(Z) - .5*math.log(2*math.pi*v) + n*math.log(lam) - math.lgamma(n+1), (p*x).sum()*w/Z
if sys.argv[1] == "quad":
    worst = 0; wm = 0; wd = 0
    for n in (0, 1, 2, 5, 20, 100, 500):
        for lam in (.01, .1, 1, 5, 30, 200):
            for v in (.005, .1, .5, 1.5, 4, 8):
                r = _cell(float(n), lam, v, math.lgamma(n+1), _t, _lw); l, m = dense(n, lam, v); bad = (n, lam, v) if abs(r[0]-l) > worst else (bad if worst else None); worst = max(worst, abs(r[0]-l)); wm = max(wm, abs(r[5]-m))
                h = 1e-4; f = lambda a, b: _cell(float(n), lam*math.exp(a), v*math.exp(b), math.lgamma(n+1), _t, _lw)[0]
                num = [(f(h,0)-f(-h,0))/2/h, (f(h,0)-2*f(0,0)+f(-h,0))/h/h, (f(0,h)-f(0,-h))/2/h, (f(0,h)-2*f(0,0)+f(0,-h))/h/h]; wd = max(wd, max(abs(a-b)/(1+abs(b)) for a, b in zip(num, r[1:5])))
    print(f"quadrature: worst error on log-probability {worst:.1e}, on E[e] {wm:.1e}, derivatives (relative) {wd:.1e}; worst case (n, lam, v) = {bad}")
if sys.argv[1] == "sanity":
    S = "/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train/"; C = np.load(S+"input/counts.npy", mmap_mode="r"); N = np.asarray(C).sum(1).astype(float); G = open(S+"input/genes.txt").read().split("\n")[:-1]
    x = np.load(S+"sanity_real/ltqs_posterior.npy", mmap_mode="r"); V = np.load(S+"sanity_real/gene_variances.npy").ravel(); M = np.load(S+"sanity_real/gene_means.npy").ravel()
    lN = np.log(N)
    def mapx(n, m, v, z0=None):      # maximum a posteriori deviation of each cell, bracketed Newton (Sanity's point estimate)
        lo, hi = np.full(len(n), -60.), np.maximum(np.log(np.maximum(n, 1)) - lN - m, 0) + 1; z = np.zeros(len(n)) if z0 is None else z0
        for _ in range(100):
            e = np.exp(np.minimum(lN+m+z, 500)); g = n - e - z/v; lo = np.where(g > 0, z, lo); hi = np.where(g <= 0, z, hi); q = z + g/(e+1/v); q = np.where((q > lo) & (q < hi), q, (lo+hi)/2); done = np.abs(q-z).max() < 1e-9; z = q
            if done: break
        return z
    def laplace(n, v):      # Sanity's likelihood of v: Gaussian approximation of the integral, mean of the gene integrated with a flat prior
        m = math.log(n.sum()/N.sum()) - v/2
        z = None
        for _ in range(300):
            z = mapx(n, m, v, z); e = N*np.exp(m+z); d = np.clip(z.mean()/(e*v/(1+e*v)).mean(), -1, 1); m += d      # Newton step for the mean
            if abs(d) < 1e-9: break
        z = mapx(n, m, v); e = N*np.exp(m+z); cv = np.log1p(e*v); return (n*(m+z) - e - z*z/2/v).sum() - .5*cv.sum() + .5*math.log(v) - .5*math.log((e*v/(1+e*v)).sum()/len(n)), m
    g = sys.argv[2]; j = G.index(g); n = np.asarray(C[:, j]).astype(float); xs = np.asarray(x[j]).astype(float)
    t = time.time(); r = fit(n, N, iters=150); dt = time.time()-t; _, m = laplace(n, V[j]); X = m + mapx(n, m, V[j])
    vs = V[j]*np.exp(np.linspace(-.3, .3, 5)); L = np.array([laplace(n, v)[0] for v in vs]); k = int(np.clip(L.argmax(), 1, 3)); c = np.polyfit(np.log(vs[k-1:k+2]), L[k-1:k+2], 2); vl = math.exp(-c[1]/2/c[0])
    print(f"{g:9s} same v as Sanity: LTQ correlation {np.corrcoef(xs, X)[0,1]:.7f}, largest gap {np.abs(xs-X).max():.4f} | v: Sanity {V[j]:.3f}, my copy of its approximation {vl:.3f}, exact integral {math.exp(r['lv']):.3f} (conv {r['conv']}, {r['it']} it, {dt:.1f}s)")
if sys.argv[1] == "mcmc":     # exact sampling (elliptical slice sampling) with the same fixed hyperparameters
    seed = int(sys.argv[2]); TOL = .02; rng = np.random.default_rng(seed); C = 120; P = rng.uniform(0, 600, (C, 2)); Dm = cdist(P, P); N = rng.lognormal(math.log(300), .4, C); mu = math.log([.004, .02, .05][seed % 3]); lv, tau2, om2 = math.log(.5), .4, .8
    HARD = len(sys.argv) > 3 and 'hard' in sys.argv[3]; RS = 60. if HARD else 150.; tau2 = 1.2 if HARD else tau2; lv = math.log(.25) if HARD else lv; om2 = 1.5 if HARD else om2; CAV = 'old' not in sys.argv[-1]
    Rs, Rh = corr(Dm, RS, "m32"), corr(Dm, 300., "m32"); Ls = np.linalg.cholesky(tau2*Rs+1e-9*np.eye(C)); Lh = np.linalg.cholesky(om2*Rh+1e-9*np.eye(C)); s = Ls @ rng.normal(size=C); h = Lh @ rng.normal(size=C)
    n = rng.poisson(N*np.exp(mu+s+rng.normal(size=C)*np.exp((lv+h)/2))).astype(float); lg = np.array([math.lgamma(a+1) for a in n])
    r = fit(n, N, [np.arange(C)], [core.basis(Rs, TOL)[0]], [core.basis(Rh, TOL)[0]], init=dict(mu=mu, lv=lv, tau2=tau2, om2=om2), fixed=True, iters=300, tol=1e-6, cavity=CAV)
    from numba import njit
    @njit
    def ll(n, lam, v, lg, t, lw):
        o = 0.0
        for c in range(len(n)): o += _cell(n[c], lam[c], min(max(v[c], 1.3e-4), 148.), lg[c], t, lw)[0]
        return o
    f = lambda a, b: ll(n, N*np.exp(mu+a), np.exp(lv+b), lg, _t, _lw); a, b = np.zeros(C), np.zeros(C); cur = f(a, b); A = []; 
    for k in range(30000):
        for w in (0, 1):
            nu = (Ls if w == 0 else Lh) @ rng.normal(size=C); y = cur + math.log(rng.uniform()); th = rng.uniform(0, 2*math.pi); lo, hi = th-2*math.pi, th; x0 = a if w == 0 else b
            while True:
                xn = x0*math.cos(th)+nu*math.sin(th); c = f(xn, b) if w == 0 else f(a, xn)
                if c > y: break
                if th < 0: lo = th
                else: hi = th
                th = rng.uniform(lo, hi)
            cur = c
            if w == 0: a = xn
            else: b = xn
        if k > 3000 and k % 5 == 0: A.append((a, b))
    A = np.array(A); ms, mh = A[:, 0].mean(0), A[:, 1].mean(0); ss, sh = A[:, 0].std(0), A[:, 1].std(0)
    print(f"{sys.argv[-1]:9s} seed {seed} mean count {n.mean():.2f} | s: corr {np.corrcoef(ms, r['fs'].m)[0,1]:.4f} mean gap/sd {np.abs(ms-r['fs'].m).mean()/ss.mean():.3f} sd ratio {np.median(np.sqrt(r['fs'].S)/ss):.3f} | h: corr {np.corrcoef(mh, r['fh'].m)[0,1]:.4f} bias {(r['fh'].m-mh).mean():+.3f} spread of map ours {r['fh'].m.std():.2f} exact {mh.std():.2f} mean gap/sd {np.abs(mh-r['fh'].m).mean()/sh.mean():.3f} sd ratio {np.median(np.sqrt(r['fh'].S)/sh):.3f} | conv {r['conv']} {r['it']}")

if sys.argv[1] == "evidence":     # log evidence of 'v varies' and of 'v constant' by brute-force importance sampling on tiny data sets, against ours
    seed = int(sys.argv[2]); rng = np.random.default_rng(seed); C = 25; P = rng.uniform(0, 300, (C, 2)); Dm = cdist(P, P); N = np.full(C, 300.); mu, lv, tau2, om2 = math.log(.03), math.log(.3), .6, 1.; Rs, Rh = corr(Dm, 80., "m32"), corr(Dm, 200., "m32"); I = np.eye(C)
    Ls = np.linalg.cholesky(tau2*Rs+1e-9*I); Lh = np.linalg.cholesky(om2*Rh+1e-9*I); n = rng.poisson(N*np.exp(mu+Ls@rng.normal(size=C)+rng.normal(size=C)*np.exp((lv+(Lh@rng.normal(size=C) if seed % 2 else 0))/2))).astype(float); lg = np.array([math.lgamma(a+1) for a in n]); Us, Uh = core.basis(Rs, 1e-6)[0], core.basis(Rh, 1e-6)[0]
    for name, o in (("om2 .05", .05), ("om2 .2", .2), ("om2 .6", .6), ("om2 2", 2.)):
        r = fit(n, N, [np.arange(C)], [Us], [Uh], init=dict(mu=mu, lv=lv, tau2=tau2, om2=o), fixed=True, iters=300, tol=1e-7); K = 25000; Lho = np.linalg.cholesky(o*Rh+1e-10*I); w = np.empty(K)
        fsd, fhd = r["fs"], r["fh"]; Cs = np.linalg.inv(np.linalg.inv(tau2*Rs+1e-9*I)+np.diag(fsd.lam))*1.3; Ch = np.linalg.inv(np.linalg.inv(o*Rh+1e-9*I)+np.diag(fhd.lam))*1.3; As, Ah = np.linalg.cholesky(Cs), np.linalg.cholesky(Ch+1e-12*I); Ps, Ph = np.linalg.cholesky(tau2*Rs+1e-9*I), np.linalg.cholesky(o*Rh+1e-9*I)
        from scipy.linalg import solve_triangular as st
        zs, zh = rng.normal(size=(C, K)), rng.normal(size=(C, K)); s = fsd.m[:, None]+As@zs; h = fhd.m[:, None]+Ah@zh
        lp = lambda L, x: -.5*(st(L, x, lower=True)**2).sum(0)-np.log(np.diag(L)).sum()
        lw = lp(Ps, s)+lp(Ph, h)+.5*(zs**2).sum(0)+np.log(np.diag(As)).sum()+.5*(zh**2).sum(0)+np.log(np.diag(Ah)).sum(); ll = np.array([sum(_cell(n[c], N[c]*math.exp(mu+s[c, k]), math.exp(lv+h[c, k]), lg[c], _t, _lw)[0] for c in range(C)) for k in range(K)]); a = lw+ll; m = a.max(); W = np.exp(a-m)
        print(f"seed {seed} v {name:8s} exact log-evidence {m+math.log(W.mean()):.3f} +- {W.std()/W.mean()/math.sqrt(K):.3f}  ours {r['elbo']:.3f}  new {core.evidence(n, N, r):.3f}")
