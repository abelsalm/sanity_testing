"""One model, one posterior. ONE gene in ONE cell type. Every unknown has a prior; the answer is a set of draws from the posterior (no grid, no chosen number of Gaussians, no mix of separate fits).

    n_c ~ Poisson(N_c exp(s(r_c) + e_c))
    s   ~ GP(0, tau^2 R)       R_ij = Gibbs-Matern 3/2 with local range L(r);     log L(r) = l0 + om * g(r),  g ~ GP(0, 1, Matern 3/2 of range Ru)
    e_c ~ sum_k w_k Normal(a_k, sd_k^2)
Priors
    tau, om, sd_k ~ Exponential(mean 1)      natural-log units; 0 is always allowed: no map / same range everywhere / no difference between cells (penalised-complexity priors, Simpson et al. 2017)
    l0  ~ Normal(half-way between log(cell spacing) and log(tissue size), sd = a quarter of that gap)   95% between the two: no value in um is fixed by hand
    Ru  ~ 1/8, 1/4 or 1/2 of the tissue size, equally likely
    w   ~ Dirichlet(1/KT, ..., 1/KT)          approximates a Dirichlet process of concentration 1: useless Gaussians get a weight near 0;   KT = 4 is a limit for the computer
    a_k ~ Normal(log mean rate, 3^2)
Computation. s and e are integrated out (expectation propagation, EP): this gives log p(counts | theta). theta = (tau, l0, om, g, Ru, w, a, sd) is sampled by Markov chain Monte Carlo:
    law         Hamiltonian steps on a cheap version of the target (neighbour predictions computed once with a reference law), then accepted or refused with the EP value ('surrogate transition', Liu 2001)
    tau,l0,om   random-walk Metropolis with a quick exact pre-test; common level   Metropolis        g   elliptical slice sampling, slice by slice (Murray 2010)        Ru   Metropolis"""
import math, numpy as np
from scipy.linalg.lapack import dpotrf, dtrtri, dpstrf
from scipy.linalg.blas import dsyrk
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from scipy.special import logsumexp, ndtr
from core import _t, _lw, corr, moments, basis
from mixlaw import terms, posterior, LG
from numba import njit
from numpy.polynomial.hermite import hermgauss
_t10, _w10 = hermgauss(10); _lw10 = np.log(_w10) + _t10**2      # 10 points: log Z within 1e-5 of 20 points
@njit(cache=True, fastmath=True)
def cells(n, lN, lg, m, S, w, a, v, t, lw):
    """Per cell: log Z, slope and curvature in m (same as mixlaw.terms, only what EP needs; Gaussians with a share below 1e-7 are skipped)."""
    C, K, Q = len(n), len(w), len(t); o = np.empty((C, 3)); l = np.empty(K); g = np.empty(K); h = np.empty(K); y = np.empty(Q); f = np.empty(Q)
    for c in range(C):
        top = -1e300; nc = n[c]
        for k in range(K):
            if w[k] < 1e-7: l[k] = -1e300; g[k] = h[k] = 0.; continue
            V = v[k] + S[c]; iv = 1 / V; eta = lN[c] + m[c] + a[k]; lam = math.exp(eta); x = min(math.log(nc / lam), 50.) if nc > lam else 0.; r = 0.
            for _ in range(60):
                r = lam * math.exp(x); d = (nc - r - x * iv) / (r + iv); x += d
                if abs(d) < 1e-7: break
            sd = 1 / math.sqrt(r + iv); M = -1e300
            for q in range(Q):
                y[q] = x + 1.4142135623730951 * sd * t[q]; f[q] = nc * y[q] - lam * math.exp(y[q]) - .5 * y[q] * y[q] * iv + lw[q]
                if f[q] > M: M = f[q]
            s0 = s1 = s2 = 0.
            for q in range(Q): p = math.exp(f[q] - M); s0 += p; s1 += p * y[q]; s2 += p * y[q] * y[q]
            m1 = s1 / s0; l[k] = M + math.log(s0 * sd) - .5 * math.log(V) - .5723649429247001 + nc * eta - lg[c] + math.log(w[k]); g[k] = m1 * iv; h[k] = (s2 / s0 - m1 * m1) * iv * iv - iv
            if l[k] > top: top = l[k]
        z = A = B = 0.
        for k in range(K): p = math.exp(l[k] - top); z += p; A += p * g[k]; B += p * (h[k] + g[k] * g[k])
        o[c, 0] = top + math.log(z); o[c, 1] = A / z; o[c, 2] = B / z - (A / z)**2
    return o
@njit(cache=True, fastmath=True)
def gibbs_(D2, l):
    """Lower half of the Gibbs-Matern matrix of scale.gibbs."""
    n = len(l); K = np.zeros((n, n)); e = np.exp(2 * l); r = np.exp(l)
    for i in range(n):
        for j in range(i + 1): A = .5 * (e[i] + e[j]); d = 1.7320508075688772 * math.sqrt(D2[i, j] / A); K[i, j] = r[i] * r[j] / A * (1 + d) * math.exp(-d)
    return K
from scale import gibbs
import os; KT = 4; TOL = float(os.environ.get("TOL", 1e-4)); LLO, LHI = math.log(10.), math.log(20000.)

class Tissue:
    """Positions of the cells of one type, per slice, and what depends only on them."""
    def __init__(g, P, sec, Pn=None, sn=None):
        u = np.unique(sec); g.idx = [np.where(sec == b)[0] for b in u]; g.P = [P[i] for i in g.idx]; g.D2 = [cdist(p, p, "sqeuclidean") for p in g.P]; g.n = len(P)
        d = np.concatenate([cKDTree(p).query(p, k=2)[0][:, 1] for p in g.P if len(p) > 1]); g.space = float(np.median(d)); g.size = float(np.median([np.linalg.norm(np.ptp(p, 0)) for p in g.P if len(p) > 1])); a, b = math.log(g.space), math.log(g.size); g.l_mean, g.l_sd = (a + b) / 2, (b - a) / 4; g.Rus = [g.size / 8, g.size / 4, g.size / 2]
        q = [[basis(corr(np.sqrt(D), r, "m32")) for D in g.D2] for r in g.Rus]; g.C = [[a for a, _ in x] for x in q]; g.one = [[np.linalg.lstsq(a, np.ones(len(a)), rcond=None)[0] for a, _ in x] for x in q]      # main patterns of g (2% of its variance left out) and the combination closest to a constant
        if Pn is not None:
            g.new = [np.where(sn == b)[0] for b in u]; g.nnew = len(Pn); g.Pn = [Pn[j] for j in g.new]; g.D2n = [cdist(a, b, "sqeuclidean") for a, b in zip(g.Pn, g.P)]
            g.W = [[corr(np.sqrt(D), r, "m32") @ v for (_, v), D in zip(x, g.D2n)] for r, x in zip(g.Rus, q)]      # g at a new cell = W @ xi + noise of variance 1 - sum W^2

def lowrank(D2, l):
    """R ~ U U' (pivoted Cholesky, at most TOL = 0.0001 of the variance of any cell left out; it is given back as `res`)."""
    c, p, k, _ = dpstrf(gibbs_(D2, l), lower=1, tol=TOL); U = np.empty((len(l), k), order="F"); U[p - 1] = np.tril(c)[:, :k]; return U, np.maximum(1 - (U * U).sum(1), 0)
def solve(U, res, z, lam, b):
    """Map of one slice given what each cell says (precision lam, linear term b): mean, variance, variance without res, log determinant."""
    q = lam > 0
    while True:
        B = dsyrk(z, U * np.sqrt(np.maximum(lam, 0))[:, None], trans=1, lower=1)
        if not q.all(): V = U[~q] * np.sqrt(-lam[~q])[:, None]; B = B - dsyrk(z, V, trans=1, lower=1)
        B[np.diag_indices(len(B))] += 1; L, bad = dpotrf(B, lower=1, clean=1)
        if not bad: break
        lam = np.where(q, lam, np.where(lam < -1e-9, lam / 2, 1e-8)); q = lam > 0
    Li, _ = dtrtri(L, lower=1); A = U @ Li.T; m = z * (A @ (A.T @ b)); Sb = z * (A * A).sum(1); return m, Sb, 2 * np.log(np.diag(L)).sum(), lam, A
def ep(d, U, res, z, law, lam, b, **k):
    """ep_ from the previous summaries; if the calculation breaks down, once more from scratch; then 'impossible' (-inf)."""
    for l0, b0 in ((lam, b), (np.full(len(lam), 1e-8), np.zeros(len(lam)))):
        try:
            r = ep_(d, U, res, z, law, l0, b0, **k)
            if np.isfinite(r["ev"]): return r
        except ZeroDivisionError: pass
    return dict(ev=-np.inf, lam=lam, b=b)
def ep_(d, U, res, z, law, lam, b, iters=25, tol=.01):
    """One slice: log p(its counts | theta) with s and e integrated out. (lam, b) = starting summaries. Returns them updated, with the map and the neighbours' prediction of each cell."""
    last = -np.inf; neg = .8; r = z * res; n = len(lam)
    for it in range(iters):
        m, Sb, ld, lam, A = solve(U, res, z, lam, b); q = np.maximum(1 - lam * Sb, 1e-3); mc = (m - Sb * b) / q; Sc = np.maximum(Sb / q, 1e-12)
        if neg and Sc.max() > 1.5 * z + 1e-9: neg = 0.; l = np.maximum(lam, 1e-8); b = b + (l - lam) * m; lam = l; continue
        if not np.abs(mc).max() < 30: return dict(ev=-np.inf)
        o = cells(*d, mc, Sc + r, *law, _t10, _lw10); g = -.5 * np.log(np.maximum(1 + lam * Sc, 1e-12)) + .5 * (b + mc / Sc)**2 / (lam + 1 / Sc) - .5 * mc * mc / Sc; ev = o[:, 0].sum() + .5 * float(b @ m) - .5 * ld - g.sum()
        if abs(ev - last) < tol: break
        last = ev; k = np.maximum(1 + Sc * o[:, 2], .05); l = np.maximum(-o[:, 2] / k, -neg / np.maximum(Sc, 1e-6) if neg else 1e-8); bb = o[:, 1] + l * (mc + Sc * o[:, 1]); rho = 1. if it < 2 else .7; lam = (1 - rho) * lam + rho * l; b = (1 - rho) * b + rho * bb
    return dict(ev=float(ev), lam=lam, b=b, m=m, S=Sb + r, mc=mc, Sc=Sc + r, A=A, it=it)

class Chain:
    def __init__(s, n, N, tis, seed=0, c0=None):
        s.g, s.rng = tis, np.random.default_rng(seed); s.d = (n.astype(float), np.log(N), LG[n.astype(int)]); s.ds = [tuple(x[i] for x in s.d) for i in tis.idx]; s.c0 = math.log(max(n.sum(), .5) / N.sum()) if c0 is None else c0; mu, lv = moments(n, N); C = len(n)
        s.phi = np.array([math.log(.5), tis.l_mean, math.log(.3)]); s.ru = 1; s.xi = [np.zeros(u.shape[1]) for u in tis.C[1]]      # phi = log tau, l0, log om
        v = math.exp(lv) * .7; s.q = np.r_[np.log([.55, .25, .15, .05][:KT]) , mu + math.sqrt(v) * np.array([.2, -.8, -2., 1.2][:KT]), .5 * np.log(v * np.array([.6, .6, 1., .5][:KT]))]      # law: log gamma weights, centres, log sd
        s.E = [dict(lam=np.full(len(i), 1e-8), b=np.zeros(len(i))) for i in tis.idx]; s.U = [lowrank(D, l) for D, l in zip(tis.D2, s.ranges())]; s.E = s.run(); s.lp = s.total(s.E)
        for t0, w0 in ((.5, 1.), (.1, .5), (.1, 1.5), (.02, 1.5), (.02, 2.)):      # a start where the calculation works
            if np.isfinite(s.lp): break
            s.phi[0] = math.log(t0); s.q[2 * KT:] = math.log(w0); s.E = [dict(lam=np.full(len(i), 1e-8), b=np.zeros(len(i))) for i in tis.idx]; s.E = s.run(); s.lp = s.total(s.E)
        if not np.isfinite(s.lp): raise FloatingPointError("no valid starting point")
        s.cov = np.diag([.15, .1, .3]); s.st = .4; s.ss = .05; s.hist = []; s.acc = dict(law=[], phi=[], comp=[], tau=[], second=[], shift=[], ru=[], ess=[], hmc=[]); s.leap = 5; s.eps = .35; s.sc = 1.; s.mass = None
    def law(s, q=None): q = s.q if q is None else q; w = np.exp(q[:KT] - q[:KT].max()); w = np.maximum(w / w.sum(), 1e-9); return w / w.sum(), q[KT:2 * KT].copy(), np.exp(2 * np.clip(q[2 * KT:], -6, 2))
    def ranges(s, phi=None, ru=None, xi=None, only=None): phi = s.phi if phi is None else phi; ru = s.ru if ru is None else ru; xi = s.xi if xi is None else xi; I = range(len(s.g.idx)) if only is None else only; return [np.clip(phi[1] + math.exp(phi[2]) * (s.g.C[ru][i] @ xi[i]), LLO, LHI) for i in I]
    def run(s, U=None, phi=None, law=None, E=None, **k): U = s.U if U is None else U; z = math.exp(2 * (s.phi if phi is None else phi)[0]); law = s.law() if law is None else law; E = s.E if E is None else E; return [ep(d, u, r, z, law, e["lam"], e["b"], **k) for d, (u, r), e in zip(s.ds, U, E)]
    def total(s, E): return sum(e["ev"] for e in E)
    def prior_phi(s, p): return p[0] - math.exp(p[0]) + p[2] - math.exp(p[2]) - .5 * ((p[1] - s.g.l_mean) / s.g.l_sd)**2
    def prior_law(s, q, grad=False):
        g, a, l = q[:KT], q[KT:2 * KT], q[2 * KT:]; e, v = np.exp(np.minimum(g, 50)), np.exp(l); p = (g / KT - e).sum() - .5 * ((a - s.c0)**2).sum() / 9 + (l - v).sum()
        return (p, np.r_[1 / KT - e, -(a - s.c0) / 9, 1 - v]) if grad else p
    def cheap(s, q):
        """Surrogate log target of the law and its slope: neighbours' predictions held fixed."""
        o, G = terms(*s.d, s.rm, s.rS, *s.law(q), _t10, _lw10); G = G.copy(); G[2 * KT:] *= 2; p, g = s.prior_law(q, True); return o[:, 0].sum() + p, G + g
    def field(s, k, E=None): o = np.empty(s.g.n); [o.__setitem__(i, e[k]) for i, e in zip(s.g.idx, E or s.E)]; return o
    def step_law(s):
        R = s.run(law=s.ref) if s.ref is not None else s.E
        if not np.isfinite(s.total(R)): R = s.E      # rare: the reference law is impossible here
        s.rm, s.rS = s.field("mc", R), s.field("Sc", R); q = s.q.copy(); k = s.rng.integers(KT)      # a Gaussian without cells: new place and width from the prior
        w = s.law(q)[0]; f0, g0 = s.cheap(q)
        if w[k] < .02: t = q.copy(); t[KT + k] = s.c0 + 3 * s.rng.normal(); t[2 * KT + k] = math.log(s.rng.exponential() + 1e-3); f1, g1 = s.cheap(t); pr = lambda y: -.5 * (y[KT + k] - s.c0)**2 / 9 + y[2 * KT + k] - math.exp(y[2 * KT + k]); (q, f0, g0) = (t, f1, g1) if math.log(s.rng.random()) < f1 - f0 - pr(t) + pr(q) else (q, f0, g0)
        for _ in range(2):
            M = s.mass; p = s.rng.normal(size=len(q)); h0 = f0 - .5 * p @ p; y, f, g = q.copy(), f0, g0; e = s.eps * s.rng.uniform(.7, 1.2)
            for _ in range(s.leap):
                p = p + .5 * e * (M.T @ g); y = y + e * (M @ p)
                if not np.isfinite(y).all() or np.abs(y[KT:2 * KT] - s.c0).max() > 40 or y[2 * KT:].max() > 2 or y[:KT].max() > 20: f = -np.inf; break
                f, g = s.cheap(y); p = p + .5 * e * (M.T @ g)
            a = math.log(s.rng.random()) < f - .5 * p @ p - h0; s.acc["hmc"].append(a)
            if a: q, f0, g0 = y, f, g
        if (q == s.q).all(): return
        E = s.run(law=s.law(q)); T = s.total(E); a = T + s.prior_law(q) - s.lp - s.prior_law(s.q) - f0 + s.cheap(s.q)[0]; ok = math.log(s.rng.random()) < a; s.acc["law"].append(ok)
        if ok: s.q, s.E, s.lp = q, E, T
    def set_mass(s):
        """Shape of the cheap target around the current law (finite differences of the slope)."""
        s.rm, s.rS = s.field("mc"), s.field("Sc"); g0 = s.cheap(s.q)[1]; n = len(s.q); H = np.empty((n, n)); h = 1e-3
        for j in range(n): y = s.q.copy(); y[j] += h; H[j] = -(s.cheap(y)[1] - g0) / h
        w, V = np.linalg.eigh((H + H.T) / 2); s.mass = V / np.sqrt(np.maximum(np.abs(w), .15))
    def quick(s, U, z, E):
        """Cheap stand-in for the EP value when only the map settings change: what each cell says (E) is held fixed, everything is Gaussian."""
        o = 0.
        for (u, r), e in zip(U, E):
            m, _, ld, lam, _ = solve(u, r, z, e["lam"], e["b"]); o += .5 * float(e["b"] @ m) - .5 * ld
            if lam is not e["lam"]: return -np.inf
        return o
    def step_phi(s):
        """tau, l0, om. One time in three l0 or om moves while g compensates, so that the ranges themselves hardly change. A proposal must first pass the quick test, then the
        EP value corrects it exactly (delayed acceptance, Christen & Fox 2005)."""
        t = s.phi.copy(); xi = s.xi; jac = 0.; u = s.rng.random(); comp = u < .3; n = sum(map(len, xi)); same = False; key = "comp" if comp else "phi"
        if comp:
            if u < .15: dl = s.rng.normal() * .6 * math.exp(t[2]) / math.sqrt(len(xi)); t[1] += dl; xi = [x - dl / math.exp(t[2]) * o for x, o in zip(xi, s.g.one[s.ru])]
            else: dl = s.rng.normal() * 2. / math.sqrt(n); t[2] += dl; xi = [x * math.exp(-dl) for x in xi]; jac = -dl * n; same = True
            jac += .5 * sum(float(x @ x) for x in s.xi) - .5 * sum(float(x @ x) for x in xi)
        elif u < .45: t[0] += s.rng.normal() * s.st; same = True; key = "tau"
        else: t[:3] += s.sc * (np.linalg.cholesky(s.cov + 1e-8 * np.eye(3)) @ s.rng.normal(size=3)) if s.rng.random() < .9 else s.rng.normal(size=3) * [1., .5, 1.]
        s.hist.append(s.phi[:3].copy())
        if t[0] > 3 or t[0] < -12 or t[2] < -12 or t[2] > 2: s.acc[key].append(False); return
        dp = s.prior_phi(t) - s.prior_phi(s.phi) + jac
        if same and comp:
            ok = math.log(s.rng.random()) < dp; s.acc[key].append(ok)
            if ok: s.phi, s.xi = t, xi
            return
        z0, z1 = math.exp(2 * s.phi[0]), math.exp(2 * t[0]); U = s.U if same else [lowrank(D, l) for D, l in zip(s.g.D2, s.ranges(t, xi=xi))]; a1 = s.quick(U, z1, s.E) - s.quick(s.U, z0, s.E) + dp
        if not math.log(s.rng.random()) < a1: s.acc[key].append(False); return
        E = s.run(U, t); T = s.total(E); ok = False
        if np.isfinite(T): a2 = s.quick(s.U, z0, E) - s.quick(U, z1, E) - dp; ok = math.log(s.rng.random()) < T - s.lp + dp + min(0., a2) - min(0., a1)
        s.acc[key].append(ok); s.acc["second"].append(ok)
        if ok: s.phi, s.xi, s.U, s.E, s.lp = t, xi, U, E, T
    def step_shift(s):
        """All centres of the law move together (the map takes the difference)."""
        q = s.q.copy(); q[KT:2 * KT] += s.rng.normal() * s.ss; E = s.run(law=s.law(q)); T = s.total(E); ok = math.log(s.rng.random()) < T + s.prior_law(q) - s.lp - s.prior_law(s.q); s.acc["shift"].append(ok)
        if ok: s.q, s.E, s.lp = q, E, T
    def step_g(s):
        """Elliptical slice sampling of the range field: slices of tissue are independent given the rest."""
        z, law = math.exp(2 * s.phi[0]), s.law(); cnt = 0
        for i in range(len(s.g.idx)):
            y = s.E[i]["ev"] + math.log(s.rng.random()); nu = s.rng.normal(size=len(s.xi[i])); th = s.rng.uniform(0, 2 * math.pi); lo, hi = th - 2 * math.pi, th
            while True:
                x = s.xi[i] * math.cos(th) + nu * math.sin(th); l = np.clip(s.phi[1] + math.exp(s.phi[2]) * (s.g.C[s.ru][i] @ x), LLO, LHI); U = lowrank(s.g.D2[i], l); e = ep(s.ds[i], *U, z, law, s.E[i]["lam"], s.E[i]["b"]); cnt += 1
                if e["ev"] > y: s.xi[i], s.U[i], s.E[i] = x, U, e; break
                if hi - lo < 1e-3: break      # back at the current state: stay
                lo, hi = (th, hi) if th < 0 else (lo, th); th = s.rng.uniform(lo, hi)
        s.lp = s.total(s.E); s.acc["ess"].append(cnt / len(s.g.idx))
    def step_ru(s):
        """New Ru: the first pattern weights are kept (patterns are ordered from broad to fine), missing ones are drawn from their prior."""
        t = int(s.rng.integers(3))
        if t == s.ru: return
        xi = []
        for x, u in zip(s.xi, s.g.C[t]): k = u.shape[1]; xi.append(x[:k].copy() if k <= len(x) else np.r_[x, s.rng.normal(size=k - len(x))])
        U = [lowrank(D, l) for D, l in zip(s.g.D2, s.ranges(ru=t, xi=xi))]; E = s.run(U); T = s.total(E); ok = math.log(s.rng.random()) < T - s.lp; s.acc["ru"].append(ok)
        if ok: s.ru, s.xi, s.U, s.E, s.lp = t, xi, U, E, T
    def sweep(s): s.step_law(); [s.step_phi() for _ in range(16)]; s.step_shift(); s.step_g(); s.rng.random() < .3 and s.step_ru()
    def warm(s, n=60):
        """Finds the likely region and learns the size of the moves; these sweeps are thrown away."""
        s.ref = None; s.set_mass()
        for t in range(n):
            s.sweep()
            if t in (5, 15, 30, 45): s.set_mass()
            if t >= 10 and t % 5 == 0: H = np.array(s.hist[len(s.hist) // 2:]); s.cov = np.cov(H.T) + np.diag([1e-3, 1e-3, 1e-3]); s.st = float(np.clip(s.st * math.exp(np.mean(s.acc["tau"][-15:] or [.4]) - .4), .02, 2.)); s.ss = float(np.clip(s.ss * math.exp(np.mean(s.acc["shift"][-10:]) - .4), .001, 1.)); s.sc = float(np.clip(s.sc * math.exp(np.mean(s.acc["phi"][-30:] or [.25]) - .25), .3, 2.)); s.eps = float(np.clip(s.eps * math.exp(np.mean(s.acc["hmc"][-10:]) - .75), .03, .8)); s.leap = int(np.clip(s.leap + np.sign(np.mean(s.acc["law"][-10:] or [.35]) - .35), 2, 8))
        s.ref = s.law(); s.set_mass(); [v.clear() for v in s.acc.values()]
    def new(s):
        """Map at the hidden cells for the current draw: mean and variance."""
        g = s.g; m, S = np.zeros(g.nnew), np.full(g.nnew, math.exp(2 * s.phi[0])); z = math.exp(2 * s.phi[0]); om = math.exp(s.phi[2]); L = s.ranges()
        for i, j in enumerate(g.new):
            if not len(j): continue
            W = g.W[s.ru][i]; ln = np.clip(s.phi[1] + om * (W @ s.xi[i] + np.sqrt(np.maximum(1 - (W * W).sum(1), 0)) * s.rng.normal(size=len(j))), LLO, LHI); K = z * gibbs(g.D2n[i], ln, L[i]); e = s.E[i]; m[j] = K @ (e["b"] - e["lam"] * e["m"]); Q = (K * e["lam"]) @ e["A"]; S[j] = np.maximum(z - (K * K * e["lam"]).sum(1) + z * (Q * Q).sum(1), 1e-9)
        return m, S

def sample(n, N, tis, seed=0, warm=60, draws=200, thin=4, new=None, truth=None, true_s=None, half=None, keep=0, c0=None, quant=0, Engine=None):
    """Runs the chain and accumulates everything over the draws. Outputs per cell: x (log expression) mean and variance, split into 'cell' (what one draw does not know) and 'model' (disagreement between draws); same for the map."""
    s = (Engine or Chain)(n, N, tis, seed, c0); s.warm(warm); C = len(n); M = 0; a = {k: np.zeros(C) for k in ("x", "x2", "vx", "rate", "s", "s2", "vs", "lr", "u", "us", "low")}; L = []; T = []; ex = []; Z = []
    for t in range(draws):
        s.sweep(); T.append(np.r_[s.phi[:3], s.lp, s.ru, *s.law()])
        if t % thin: continue
        if Engine: s.polish(new is not None)      # fast engine: the kept draws are recomputed in double precision
        M += 1; w, c, v = s.law(); mc, Sc, m, S = (s.field(k) for k in ("mc", "Sc", "m", "S")); o = posterior(*s.d, mc, Sc, w, c, v, _t, _lw); r = np.exp(o[:, :, 0] - o[:, :, 0].max(1, keepdims=True)); r /= r.sum(1, keepdims=True); x = (r * o[:, :, 1]).sum(1); vx = (r * (o[:, :, 2] + o[:, :, 1]**2)).sum(1) - x * x; lev = float(w @ c)
        for k, y in dict(x=x, x2=x * x, vx=vx, rate=(r * o[:, :, 3]).sum(1), s=m + lev, s2=(m + lev)**2, vs=S, lr=np.concatenate(s.ranges())[np.argsort(np.concatenate(s.g.idx))]).items(): a[k] += y
        if truth is not None: a["u"] += (r * ndtr((truth[:, None] - o[:, :, 1]) / np.sqrt(o[:, :, 2]))).sum(1)
        if true_s is not None: a["us"] += ndtr((true_s - m + m.mean()) / np.sqrt(S))
        if new is not None: L.append(terms(new[0].astype(float), np.log(new[1]), LG[new[0].astype(int)], *s.new(), w, c, v, _t, _lw)[0][:, 0])
        if half is not None: b, NB = half; TT = N + NB; k = LG[n + b] - LG[n] - LG[b] + n * np.log(N / TT) + b * np.log(NB / TT); f = lambda y, Q: terms(y.astype(float), np.log(Q), LG[y], mc, Sc, w, c, v, _t, _lw)[0][:, 0]; L.append(f(n + b, TT) - f(n, N) + k)
        if quant:      # `quant` random values of x per cell and draw: they give the plausible range of each cell
            cr = r.cumsum(1)
            for _ in range(quant): k = (s.rng.random(C)[:, None] > cr).sum(1).clip(0, KT - 1); I = np.arange(C); Z.append((o[I, k, 1] + np.sqrt(o[I, k, 2]) * s.rng.normal(size=C)).astype(np.float32))
        if len(ex) < keep: ex.append((s.phi.copy(), s.law(), m + lev, S))
    a = {k: v / M for k, v in a.items()}; T = np.array(T); return dict(x=a["x"], v_cell=a["vx"], v_model=np.maximum(a["x2"] - a["x"]**2, 0), rate=a["rate"], s=a["s"], vs_cell=a["vs"], vs_model=np.maximum(a["s2"] - a["s"]**2, 0), lr=a["lr"], u=a["u"], us=a["us"], trace=T, acc={k: float(np.mean(v)) if v else np.nan for k, v in s.acc.items()}, score=None if not L else logsumexp(L, 0) - math.log(len(L)), extra=ex, xs=np.array(Z) if Z else None)
def ess(x):
    """Effective number of independent draws of a trace."""
    x = np.asarray(x) - np.mean(x); n = len(x); v = x @ x / n
    if v < 1e-14: return float(n)
    r = np.array([x[:n - k] @ x[k:] / n / v for k in range(1, n // 2)]); p = r[:-1:2] + r[1::2]; k = np.argmax(p < 0) if (p < 0).any() else len(p); return float(n / max(1 + 2 * p[:k].sum() + 0, 1 / n * 1.))
