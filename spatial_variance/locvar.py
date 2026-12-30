"""Local variance of ONE gene in ONE cell type, from close and alike cells (PREREGISTRATION.md, "Local variance, step 1").
    n = count, M = molecules of the OTHER genes in the cell, mu = expected count from the neighbours alone, rel = squared relative error of mu
    (the model gives the share p of the total; here mu = M p / (1 - p): with the gene inside its own total, a frequent gene looks falsely regular)
    r2 = (n - mu)^2      E[r2] = floor + rel mu^2 + c2(r) mu^2      floor = mu (chance)
    phi(r) = 1 + c2(r) m(r): variance / Poisson variance for a cell of typical size at r (m = its expected count)
    c2(r) = [sum w u (r2 - floor - rel mu^2) + k0 b ctr2] / [sum w u mu^2 + k0 b]      w = closeness, u = mu^2 / V^2 gives less weight to cells whose square is noisy, ctr2 = general trend"""
import math, numpy as np; from scipy.optimize import minimize; from scipy.spatial.distance import cdist; from scipy.spatial import cKDTree
FS, K0 = (.5, 1., 2., 4.), (10., 30., 100., 300., np.inf); SQ3 = math.sqrt(3)
def patterns(X, N, sec, folds=10, k=10, seed=0):
    """Main patterns of the other genes. Returns (fold of each gene, [scores computed without the genes of that fold])."""
    f = X.sum(0) / N.sum(); m = N[:, None] * f; Z = np.clip((X - m) / np.sqrt(m + .1 * m * m + 1e-9), -5, 5).astype(np.float32); s = np.unique(sec, return_inverse=True)[1]; c = np.bincount(s)
    Z -= np.stack([np.bincount(s, Z[:, g]) / c for g in range(Z.shape[1])], 1)[s].astype(np.float32); fold = np.random.default_rng(seed).permutation(Z.shape[1]) % folds; G = Z.T @ Z; out = []
    for u in range(folds): a = np.where(fold != u)[0]; w, V = np.linalg.eigh(G[np.ix_(a, a)].astype(float)); y = Z[:, a] @ V[:, -k:]; out.append(np.clip(y / y.std(0), -4, 4))
    return fold, out
def nearby(n, M, P, sec, v, c2, ks=(12, 40)):
    """Plain average of the k nearest visible cells, never the cell itself: expected share and squared relative error (chance and cell differences of those k cells)."""
    out = []; f = n[v].sum() / M[v].sum()
    for k in ks:
        m, e = np.full(len(n), f), np.full(len(n), 0.)
        for u in np.unique(sec):
            a = np.where(sec == u)[0]; j = a[v[a]]
            if len(j) < 5: continue
            q = min(k + 1, len(j)); I = np.atleast_2d(cKDTree(P[j]).query(P[a], k=q)[1]).reshape(len(a), q); keep = (j[I] != a[:, None]) & (np.cumsum(j[I] != a[:, None], 1) <= k); x, w = n[j][I] * keep, M[j][I] * keep; m[a] = (x.sum(1) + f * 2 * M.mean()) / (w.sum(1) + 2 * M.mean()); y = m[a][:, None] * w; e[a] = (y + c2 * y * y).sum(1) / np.maximum(y.sum(1), 1e-9)**2
        out.append((m, e))
    return out
def alike(n, mu, F, train, c2, folds=5, ridge=5., seed=0):
    """Expected count corrected by what the other genes say: mu exp(b0 + b F), fitted on other cells. Also returns the coefficients (mean over folds)."""
    A = np.c_[np.ones(len(F)), F]; k = np.random.default_rng(seed).permutation(len(n)) % folds; out = np.empty(len(n)); BB = 0; R = ridge * np.eye(A.shape[1]); R[0, 0] = 1e-6
    for u in range(folds):
        tr = train & (k != u); b = np.zeros(A.shape[1]); a, y, m = A[tr], n[tr], mu[tr]
        for _ in range(25):
            e = m * np.exp(np.clip(a @ b, -3, 3)); w = 1 / (1 + c2 * e); d = np.linalg.solve((a * (w * e)[:, None]).T @ a + R, a.T @ (w * (y - e)) - R @ b); b += np.clip(d, -1, 1)
            if np.abs(d).max() < 1e-5: break
        q = k == u; out[q] = mu[q] * np.exp(np.clip(A[q] @ b, -3, 3)); BB = BB + b / folds
    return out, BB
def against_neighbours(F, lr, P, sec):
    """State of a cell minus the average state of its neighbours (same distances as the map; the map already contains the smooth part)."""
    o = np.empty_like(F, float); L = np.exp(np.clip(lr, math.log(20.), math.log(20000.)))
    for u in np.unique(sec): a = np.where(sec == u)[0]; d = SQ3 * cdist(P[a], P[a]) / L[a][:, None]; w = (1 + d) * np.exp(-d) * (1 - np.eye(len(a))); o[a] = F[a] - (w @ F[a]) / (w.sum(1, keepdims=True) + 1e-3)
    return o
def ds(r2, V): return -np.log(V) - r2 / V
def trends(r2, fl, er, mu, lev):
    """Same variance rule everywhere: Poisson | constant ratio to Poisson | constant relative difference | relative difference that follows the level."""
    f = lambda V: -ds(r2, V).sum(); mm = lambda h, x0, bd: minimize(h, x0, method="L-BFGS-B", bounds=bd).x; x = np.clip(lev, *np.quantile(lev, [.01, .99])); s0 = max((r2 - fl - er).sum() / (mu * mu).sum(), 1e-4)
    p = mm(lambda q: f(fl * math.exp(q[0]) + er), [.1], [(-1.5, 6)])[0]; c = mm(lambda q: f(fl + er + math.exp(q[0]) * mu * mu), [math.log(s0)], [(-14, 5)])[0]; g = min((minimize(lambda q: f(fl + er + np.exp(np.clip(q[0] + q[1] * (x - x.mean()), -30, 6)) * mu * mu), [c, b0], method="L-BFGS-B", bounds=[(-14, 5), (-4, 3)]) for b0 in (0., -.7)), key=lambda o: o.fun).x
    xm, lo, hi = x.mean(), x.min(), x.max(); cc = np.exp(np.clip(g[0] + g[1] * (x - xm), -30, 6)); V = fl + er + cc * mu * mu; h = cc * mu * mu / V; J = np.c_[h, h * (x - xm)]; Hi = np.linalg.pinv(J.T @ J + 1e-9 * np.eye(2)); e = (r2 - V) / V; S = Hi @ ((J * e[:, None]).T @ (J * e[:, None])) @ Hi; pen = np.linalg.inv(np.linalg.inv(S + 1e-12 * np.eye(2)) + np.diag([1 / 9., 1.]))
    def se(l): d = np.clip(l, lo, hi) - xm; return np.exp(np.clip(g[0] + g[1] * d, -30, 6)) * np.sqrt(np.minimum(pen[0, 0] + 2 * d * pen[0, 1] + d * d * pen[1, 1], 4.))
    return dict(phi=math.exp(p), c2=math.exp(c), a=g[0], b=g[1], se=se, f=lambda l: np.exp(np.clip(g[0] + g[1] * (np.clip(l, lo, hi) - xm), -30, 6)))
SYS = .2      # the stated error of the expected count is itself uncertain by about 20% (measured on development fake genes)
rel_ = lambda s: s.er / s.mu**2
class Local:
    def __init__(s, n, N, mu, rel, lr, P, sec, hid=None):
        s.v = ~hid if hid is not None else np.ones(len(n), bool); s.n, s.N, s.mu, s.P, s.sec, s.L = n.astype(float), N, np.maximum(mu, 1e-6), P, sec, np.exp(np.clip(lr, math.log(20.), math.log(20000.))); s.r2 = (s.n - s.mu)**2; s.fl = s.mu.copy(); s.er = np.minimum(rel, 5) * s.mu**2; s.Nt = np.median(N); s.lev = np.log(s.mu / N * s.Nt); v = s.v; s.tr = trends(s.r2[v], s.fl[v], s.er[v], s.mu[v], s.lev[v]); s.ct = s.tr["f"](s.lev); s.V = s.fl + s.er + s.ct * s.mu**2
        u = s.mu**2 / s.V**2; s.A = u * (s.r2 - s.fl - s.er); s.B = u * s.mu**2; s.b = s.B[v].mean(); s.sl = [np.where(sec == a)[0] for a in np.unique(sec)]; s.D = [cdist(P[a], P[a[v[a]]]) for a in s.sl]; s.noise = ((s.A - s.B * s.ct)[v]**2).sum() / s.B[v].sum()
        s.mt = np.exp(s.lev); s.sh = np.ones(len(n))
    def weights(s, f, ring=0.): return [((1 + SQ3 * d / (f * s.L[a])[:, None]) * np.exp(-SQ3 * d / (f * s.L[a])[:, None])) * (a[:, None] != a[s.v[a]][None]) * (d >= ring * s.L[a][:, None]) for a, d in zip(s.sl, s.D)]      # a cell never counts for itself
    def sums(s, W): A, B = np.zeros(len(s.n)), np.zeros(len(s.n)); [(A.__setitem__(a, w @ s.A[a[s.v[a]]]), B.__setitem__(a, w @ s.B[a[s.v[a]]])) for a, w in zip(s.sl, W)]; return A, B
    def c2(s, A, B, k0): return s.ct if np.isinf(k0) else (A + k0 * s.b * s.ct) / (B + k0 * s.b)
    def phi(s, c): return np.maximum(1 + c * s.mt / s.sh, .1)
    def var(s, c): return np.where(c >= 0, s.fl + np.maximum(c, 0) * s.mu**2, s.fl * s.phi(c)) + s.er
    def fit(s):
        v = s.v; best = None; s.grid = {}
        for f in FS:
            W = s.weights(f); A, B = s.sums(W)
            for k in K0:
                q = ds(s.r2[v], s.var(s.c2(A, B, k))[v]).sum(); s.grid[f, k] = q
                if best is None or q > best[0]: best = (q, f, k, A, B, W)
        _, s.f, s.k0, A, B, W = best; s.c = s.c2(A, B, s.k0); s.gain = best[0] - s.grid[1., np.inf]; s.p = s.phi(s.c)
        if np.isinf(s.k0): s.se = np.zeros(len(s.n)); s.neff = np.full(len(s.n), float(v.sum())); s.se = np.sqrt((SYS * np.minimum(rel_(s), 5))**2 + s.tr['b']**2 * s.ct**2 * np.minimum(rel_(s), 1) + s.tr["se"](s.lev)**2 + s.noise / s.B[v].sum() * .25); return s      # no local part: only the error of the trend
        K = s.k0 * s.b; e2 = np.zeros(len(s.n)); w1 = np.zeros(len(s.n)); w2 = np.zeros(len(s.n))
        for a, w in zip(s.sl, W): j = a[v[a]]; e2[a] = (w * w) @ ((s.A - s.B * s.c)[j]**2); w1[a] = w.sum(1); w2[a] = (w * w).sum(1)
        s.neff = w1**2 / np.maximum(w2, 1e-12); e0 = w2 * s.noise * s.b; s.se = np.sqrt((SYS * np.minimum(rel_(s), 5))**2 + (K / (B + K))**2 * s.tr['b']**2 * s.ct**2 * np.minimum(rel_(s), 1) + (K / (B + K) * s.tr["se"](s.lev))**2 + (np.maximum(e2, .5 * e0)) / (B + K)**2 + (K / (B + K))**2 * s.noise / K); return s
    def test(s, R=199, seed=0):
        """Do tight and loose cells gather in space, beyond the level? Scores shuffled between cells of the same slice and similar level.
        Cells closer than half the map distance are left out: they share the error of their expected count, which looks like a pattern (seen on perfect Poisson fake genes)."""
        v = np.where(s.v)[0]; q = np.clip((s.r2 / s.V)[v], 0, 20); rng = np.random.default_rng(seed); g = np.empty(len(v), int); ps = {c: k for k, c in enumerate(v)}; S = [np.array([ps[c] for c in a[s.v[a]]], int) for a in s.sl]
        for k, a in enumerate(S): g[a] = k * 5 + np.minimum(np.argsort(np.argsort(s.lev[v[a]])) * 5 // max(len(a), 1), 4)
        q = q - (np.bincount(g, q, g.max() + 1) / np.maximum(np.bincount(g, minlength=g.max() + 1), 1))[g]; Ws = []
        for f in (1., 2.): W = s.weights(f, .5); Ws.append([w[s.v[a]] / np.maximum(w[s.v[a]].sum(1, keepdims=True), 1e-9) for a, w in zip(s.sl, W)])
        o = np.argsort(g, kind="stable"); Q = np.empty((R + 1, len(q))); Q[0] = q
        for r in range(R): Q[r + 1, o] = q[np.lexsort((rng.random(len(q)), g))]
        T = np.stack([sum(((Q[:, a] @ w.T) * Q[:, a]).sum(1) for a, w in zip(S, W)) for W in Ws]); Z = ((T - T[:, 1:].mean(1, keepdims=True)) / T[:, 1:].std(1, keepdims=True)).max(0); return float((Z >= Z[0]).mean()), float(Z[0])
def measure(n, N, mu, rel, lr, P, sec, F=None, hid=None, test=True):
    """Everything for one pair. F = patterns of the other genes (None: neighbours only).
    Expected count = model map ^ (1 - a - b) x average of 12 neighbours ^ a x average of 40 neighbours ^ b [x effect of the state of the cell]; a and b are learned: 0 if the model map is enough. None of them has seen the cell."""
    v = ~hid if hid is not None else np.ones(len(n), bool); n = n.astype(float); p = np.clip(mu / N, 1e-9, .9); M = np.maximum(N - n, 1.); mu = M * p / (1 - p); rel = rel / (1 - p)**2; mu = mu * n[v].sum() / mu[v].sum()
    c0 = max((((n - mu)**2 - mu)[v]).sum() / (mu[v]**2).sum(), .01); K = nearby(n, M, P, sec, v, c0); A = np.stack([np.log(M * m / mu) for m, _ in K], 1)
    if F is not None: m = np.log(M) - np.log(M).mean(); A = np.c_[A, against_neighbours(np.c_[F, m, m * m], lr, P, sec)]
    m0 = mu; mu, b = alike(n, m0, A, v, c0)
    for _ in range(2):      # a negative weight for an average of neighbours makes no sense: leave it out
        if (b[1:3] < 0).any(): A[:, :2] *= (b[1:3] > 0); mu, b = alike(n, m0, A, v, c0); b[1:3] = np.maximum(b[1:3], 0) * (np.abs(A[:, :2]).sum(0) > 0)
    mu = mu * n[v].sum() / mu[v].sum(); rel = (abs(1 - b[1] - b[2]) * np.sqrt(rel) + abs(b[1]) * np.sqrt(K[0][1]) + abs(b[2]) * np.sqrt(K[1][1]))**2      # the three share the same neighbours: errors add up fully (cautious)
    o = Local(n, M, mu, rel, lr, P, sec, hid).fit(); o.pt = o.test() if test else (np.nan, np.nan); o.mix = b[1:3]; o.mu_model = m0; return o
