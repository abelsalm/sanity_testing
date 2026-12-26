"""Fast engine for the model of bayes.py. SAME model, SAME priors, SAME posterior; only the way to compute it changes.

What is different
 1. Algebra: the map is updated with one direct formula instead of a 'compressed' factor that was almost as large as the full matrix. Nothing is left out any more (before: up to .0001 of the variance).
    The walk uses single precision (log p within .001 to .1 per gene, below the stopping rule of EP); every kept draw is recomputed in double precision before anything is reported (`polish`).
 2. Loops in C (fast_loops.c, fast_ep.c), several cells at once.
 3. Moves of the map (tau, l0, om, Ru, g): many cheap moves, then ONE exact check ('surrogate transition', Liu 2001). The cheap target replaces what each cell says by a Gaussian summary taken at a fixed
    reference map (chosen during the warm-up, then frozen) and the current law. The exact check accepts or refuses the whole set of moves, so the draws still come from the exact posterior: a poor cheap target would cost time, not truth.
Run: bayes.sample(..., Engine=fast.Fast)"""
import math, numpy as np, bayes as B, fastlib as F
from bayes import KT, LLO, LHI, LG, _t10, _lw10
FLOOR = 1e-3      # smallest precision of a Gaussian summary in the cheap target
f32 = lambda x: np.ascontiguousarray(x, np.float32)
TRIES = ((None, .8, .7, 25), (0, .8, .4, 80), (0, 0., .4, 120))      # start, limit on negative precisions, step, rounds
def settle(f, e, n, strict=True):
    """EP until it really settles (the frozen version kept the last value after 25 rounds even when it was still moving: sometimes a false high value in which the walk got stuck).
    First from the previous summaries; else from scratch with shorter steps; else without negative precisions (always calmer); else 'impossible'."""
    for start, neg, rho, iters in TRIES:
        r = f(e if start is None else dict(lam=np.full(n, 1e-4), b=np.zeros(n)), neg=neg, rho=rho, iters=iters); good = np.isfinite(r["ev"]) and np.isfinite(r["m"]).all() and np.isfinite(r["Sc"]).all()
        if good and (r["ok"] or not strict): COUNT[neg == 0., start is None] += 1; return r
    COUNT["impossible"] += 1; r["ev"] = -np.inf; return r
from collections import Counter; COUNT = Counter()
class Fast(B.Chain):
    gain = 3.      # largest gain in log p that the summary of one cell can promise (see sites)
    p_ru = .03; kref = {}
    force = None   # tests only: True / False imposes the local / map mode
    inner, ng = 20, 5      # cheap moves of the map settings, and of the range field, for each exact check
    def __init__(s, n, N, tis, seed=0, c0=None):
        s.off = []; s.g, s.rng = tis, np.random.default_rng(seed); s.d = (n.astype(float), np.log(N), LG[n.astype(int)]); s.ds = [tuple(np.ascontiguousarray(x[i]) for x in s.d) for i in tis.idx]; s.c0 = math.log(max(n.sum(), .5) / N.sum()) if c0 is None else c0; mu, lv = B.moments(n, N)
        s.X = [(np.ascontiguousarray(p[:, 0] - p[:, 0].mean()), np.ascontiguousarray(p[:, 1] - p[:, 1].mean())) for p in tis.P]; s.X4 = [(f32(x), f32(y)) for x, y in s.X]; s.I = range(len(tis.idx)); s.back = np.argsort(np.concatenate(tis.idx))
        s.phi = np.array([math.log(.5), tis.l_mean, math.log(.3)]); s.ru = 1; s.xi = [np.zeros(u.shape[1]) for u in tis.C[1]]; v = math.exp(lv) * .7; s.q = np.r_[np.log([.55, .25, .15, .05][:KT]), mu + math.sqrt(v) * np.array([.2, -.8, -2., 1.2][:KT]), .5 * np.log(v * np.array([.6, .6, 1., .5][:KT]))]
        s.l = s.ranges(); zero = lambda: [dict(lam=np.full(len(i), 1e-8), b=np.zeros(len(i))) for i in tis.idx]; s.E = s.run(E=zero()); s.lp = s.total(s.E)
        for t0, w0 in ((.5, 1.), (.1, .5), (.1, 1.5), (.02, 1.5), (.02, 2.)):
            if np.isfinite(s.lp): break
            s.phi[0] = math.log(t0); s.q[2 * KT:] = math.log(w0); s.E = s.run(E=zero()); s.lp = s.total(s.E)
        if not np.isfinite(s.lp): raise FloatingPointError("no valid starting point")
        s.cov = np.diag([.15, .1, .3]); s.st = .4; s.ss = .05; s.hist = []; s.acc = {k: [] for k in ("law", "phi", "comp", "tau", "second", "shift", "ru", "ess", "hmc", "gap", "fall", "slices")}; s.leap = 5; s.eps = .35; s.sc = 1.; s.mass = None; s.fix = None; s.beta = np.zeros(7); s.seen = []; s.local = False
    def ep(s, i, l, z, law, e, **k):
        """log p(counts of slice i) for a log range l, map variance z and law, starting from the summaries e."""
        return settle(lambda e, **q: F.ep32(s.ds[i], *s.X4[i], f32(l), z, law, e["lam"], e["b"], _t10, _lw10, **{**q, **k}), e, len(l), "iters" not in k)
    def run(s, l=None, phi=None, law=None, E=None, **k):
        z = math.exp(2 * (s.phi if phi is None else phi)[0]); law = s.law() if law is None else law; return [s.ep(i, a, z, law, e, **k) for i, a, e in zip(s.I, l or s.l, E or s.E)]
    def polish(s, factor):
        """Double precision for a draw that is kept (the walk itself goes on with the same log p)."""
        z, law = math.exp(2 * s.phi[0]), s.law(); E = []
        for i, e in zip(s.I, s.E):
            M = F.inverse(*s.X[i], s.l[i]); r = settle(lambda e, **q: F.ep(s.ds[i], M, z, law, e["lam"], e["b"], _t10, _lw10, factor=factor, **q), e, len(s.l[i])); r["ev"], r["gone"] = e["ev"], r["ev"] - e["ev"]
            if not np.isfinite(r["gone"]):      # rare: settles in single but not in double precision. Then one double-precision pass with the settled summaries, without moving them further
                r = F.ep(s.ds[i], M, z, law, e["lam"], e["b"], _t10, _lw10, factor=factor, iters=1); r["gone"] = r["ev"] - e["ev"]; r["ev"] = e["ev"]; COUNT["one pass"] += 1
            if not np.isfinite(r["gone"]): raise FloatingPointError("double precision failed where single precision passed")
            E.append(r)
        s.off.append(sum(r["gone"] for r in E))
        s.E = E
    def cheap(s, q): o, G = F.cells(*s.d, s.rm, s.rS, *s.law(q), _t10, _lw10, grad=True); G[2 * KT:] *= 2; p, g = s.prior_law(q, True); return o[:, 0].sum() + p, G + g
    def step_law(s):
        """As bayes.step_law, but the two kinds of cheap moves come in a random order (the frozen version always starts with the new Gaussian: not exactly reversible)."""
        R = s.run(law=s.ref, E=s.fix[2], **s.kref) if s.ref is not None else s.E      # few rounds are enough: any fixed function of the map will do
        if not np.isfinite(s.total(R)): R = s.E
        s.rm, s.rS = s.field("mc", R), s.field("Sc", R); q = s.q.copy(); f0, g0 = start, _ = s.cheap(q); rng = s.rng
        def born(q, f0, g0):      # a Gaussian without cells: new place and width from the prior
            k = rng.integers(KT); e = math.log(rng.random())
            if s.law(q)[0][k] >= .02: return q, f0, g0
            t = q.copy(); t[KT + k] = s.c0 + 3 * rng.normal(); t[2 * KT + k] = math.log(rng.exponential() + 1e-12); f1, g1 = s.cheap(t); pr = lambda y: -.5 * (y[KT + k] - s.c0)**2 / 9 + y[2 * KT + k] - math.exp(y[2 * KT + k]); return (t, f1, g1) if e < f1 - f0 - pr(t) + pr(q) else (q, f0, g0)
        def hmc(q, f0, g0):
            M = s.mass; p = rng.normal(size=len(q)); h0 = f0 - .5 * p @ p; y, f, g = q.copy(), f0, g0; e = s.eps * math.exp(rng.uniform(-1.5, .2))      # wide choice of step size: never stuck where the tuned one is too long
            for _ in range(s.leap):
                p = p + .5 * e * (M.T @ g); y = y + e * (M @ p)
                if not np.isfinite(y).all() or np.abs(y[KT:2 * KT] - s.c0).max() > 40 or y[2 * KT:].max() > 2 or y[:KT].max() > 20: f = -np.inf; break
                f, g = s.cheap(y); p = p + .5 * e * (M.T @ g)
            a = math.log(rng.random()) < f - .5 * p @ p - h0; s.acc["hmc"].append(a); return (y, f, g) if a else (q, f0, g0)
        for move in ((born, hmc, hmc) if rng.random() < .5 else (hmc, hmc, born)): q, f0, g0 = move(q, f0, g0)
        if (q == s.q).all(): return
        E = s.run(law=s.law(q)); T = s.total(E); a = T + s.prior_law(q) - s.lp - s.prior_law(s.q) - f0 + start; ok = bool(np.isfinite(T)) and math.log(rng.random()) < a; s.acc["law"].append(ok)
        if ok: s.q, s.E, s.lp = q, E, T
    def reference(s):
        """Gaussian summary of every cell at the reference map, for the SHAPE of the current law (its level set to a reference level): a function of the law only, which is what makes the check exact.
        When all centres move by d, the summaries follow exactly (the cell sees s + d): this is `cheap_value`."""
        if s.fix is None: s.lev = s.level(s.q); return s.sites(s.E)
        z, E0, s.lev = s.fix[1:3] + (s.fix[5],); w, a, v = s.law(); law = (w, a - (s.level(s.q) - s.lev), v); E = [s.ep(i, l, z, law, e, iters=8 if s.local else 3) for i, l, e in zip(s.I, s.fix[0], E0)]; return s.sites([e if np.isfinite(e["ev"]) else e0 for e, e0 in zip(E, E0)])
    def level(s, q):
        """Level of a law: log of its mean expression (wide Gaussians capped). Moves by d when all centres move by d."""
        w, a, v = s.law(q); m = a.max(); return float(m + math.log(w @ np.exp(a - m + np.minimum(.5 * v, 1.))))
    def sites(s, E):
        """Summary of a cell: same slope as in EP at the present map value, and enough curvature (precision) that the cell can never gain more than `gain` in log p by moving away.
        Without this limit a cell between two Gaussians of the law (no curvature, but a slope) promises an unlimited gain when the map gets stronger."""
        o = []
        for i, e in zip(s.I, E): l = np.maximum(e["lam"], np.maximum(FLOOR, (e["b"] - e["lam"] * e["m"])**2 / (2 * s.gain))) if "m" in e else np.maximum(e["lam"], FLOOR); b = e["b"] + (l - e["lam"]) * e["m"]; y = np.sqrt(np.abs(l)); w = np.argsort(l < 0, kind="stable"); X, Y = s.X4[i]; o.append((w, X[w], Y[w], f32(y[w]), f32((b / y)[w]), int((l > 0).sum()), f32((np.sign(l) * y)[w]), float(b.sum()), float(l.sum())))      # cells with a negative precision last
        return o
    def value(s, r, l, z, d=0.):
        """Cheap log p of one slice. d: how far all centres of the law are from the level of the summaries."""
        w, X, Y, y, c, k, Jy, B, L = r; return F.quick(X, Y, f32(l[w]), y, c - np.float32(d) * Jy, k, z) + B * d - .5 * L * d * d
    def shape(s, l, z, d=0.):
        """Few numbers describing a map: strength, mean and spread of the log range (from the reference), and their squares."""
        x = np.concatenate(l); t, m, d_ = .5 * math.log(z / s.fix[1]), x.mean() - s.fix[3], math.log(x.std() + .05) - s.fix[4]; t, m, d_, d = (c * math.tanh(v / c) for v, c in ((t, 1.), (m, 1.), (d_, 1.5), (d, 1.))); return np.array([t, m, d_, t * t, m * m, t * m, d])      # bounded: a quadratic would explode when the map vanishes (log tau -> -inf)
    def learn(s):
        """Smooth part of (exact - cheap), learnt from the exact checks of the warm-up; it is added to the cheap target and frozen with it."""
        if len(s.seen) < 8: return
        A = np.array([a for a, _ in s.seen]); g = np.array([b for _, b in s.seen]); w = 1 / (1 + np.abs(g - A @ s.beta) / 3); s.beta = np.linalg.solve((A * w[:, None]).T @ A + np.diag([.02] * 7), (A * w[:, None]).T @ g)
    def freeze(s, l, z):
        E = s.run(l, [.5 * math.log(z)]); s.fix = (l, z, [e if np.isfinite(e["ev"]) else k for e, k in zip(E, s.E)], np.concatenate(l).mean(), math.log(np.concatenate(l).std() + .05), s.level(s.q)); s.beta = np.zeros(7); s.seen = []
    def field_l(s, phi, ru, xi, i): return np.clip(phi[1] + math.exp(phi[2]) * (s.g.C[ru][i] @ xi[i]), LLO, LHI)
    def bridge(s, a, b):
        """To change the scale Ru without tearing the field: new weights = M old weights + noise. M carries the old field over to the new patterns as well as they can draw it.
        (old, new) are jointly Gaussian, each with its own prior N(0, 1), and the way back uses M transposed: exactly reversible for the prior, so the check only needs log p of the counts."""
        B_ = s.g.__dict__.setdefault("bridges", {})
        if (a, b) not in B_:
            lo, hi = min(a, b), max(a, b); o = []
            for P, Q in zip(s.g.C[lo], s.g.C[hi]):
                W = np.linalg.solve(Q.T @ Q + 1e-3 * np.trace(Q.T @ Q) / Q.shape[1] * np.eye(Q.shape[1]), Q.T @ P); u, d, v = np.linalg.svd(W, full_matrices=False); o.append((u * np.minimum(d, .995)) @ v)      # lo -> hi
            half = lambda M: np.linalg.cholesky(np.eye(len(M)) - M @ M.T + 1e-10 * np.eye(len(M))); B_[lo, hi] = [(M, half(M)) for M in o]; B_[hi, lo] = [(M.T, half(M.T)) for M in o]
        return B_[a, b]
    def step_map(s):
        R = s.reference(); one = lambda i, l, z, d: s.value(R[i], l, z, d); rng = s.rng; phi, ru, xi, l, q_ = s.phi.copy(), s.ru, list(s.xi), list(s.l), s.q; d = s.level(q_) - s.lev; z = math.exp(2 * phi[0]); Q = np.array([one(i, l[i], z, d) for i in s.I]); Q0 = Q.sum()
        if not np.isfinite(Q0): s.acc["second"].append(False); return      # the reference summaries are impossible for the current map
        cor = (lambda l, z, d: float(s.beta @ s.shape(l, z, d))) if s.fix is not None else (lambda *a: 0.); K = K0 = cor(l, z, d); when = {int(s.inner * (2 * j + 1) / (2 * s.ng)) - 1 for j in range(s.ng)}; moved = False
        for k in range(s.inner):      # each move is drawn at random and the range field moves sit symmetrically: the whole sequence reads the same backwards, which the exact check needs
            if rng.random() < s.p_ru:      # another scale Ru for the changes of the range
                r = int(rng.integers(3))
                if r != ru:
                    y = [M @ x + H @ rng.normal(size=len(H)) for x, (M, H) in zip(xi, s.bridge(ru, r))]; m = [s.field_l(phi, r, y, i) for i in s.I]; q = np.array([one(i, m[i], z, d) for i in s.I]); kk = cor(m, z, d); ok = math.log(rng.random()) < q.sum() + kk - Q.sum() - K; s.acc["ru"].append(ok)
                    if ok: ru, xi, l, Q, K = r, y, m, q, kk; moved = True
            if rng.random() < .15 and s.st:      # all centres of the law move together, the map takes the difference
                y = q_.copy(); y[KT:2 * KT] += rng.normal() * s.ss; e = d + y[KT] - q_[KT]; q = np.array([one(i, l[i], z, e) for i in s.I]); kk = cor(l, z, e); ok = math.log(rng.random()) < q.sum() + kk - Q.sum() - K + s.prior_law(y) - s.prior_law(q_); s.acc["shift"].append(ok)
                if ok: q_, d, Q, K = y, e, q, kk; moved = True
            t = phi.copy(); y = xi; jac = 0.; u = rng.random(); comp = u < .3; key = "comp" if comp else "tau" if u < .45 else "phi"; same = False
            if u < .15: dl = rng.normal() * .6 * math.exp(t[2]) / math.sqrt(len(xi)); t[1] += dl; y = [x - dl / math.exp(t[2]) * o for x, o in zip(xi, s.g.one[ru])]
            elif comp: n = sum(map(len, xi)); dl = rng.normal() * 2. / math.sqrt(n); t[2] += dl; y = [x * math.exp(-dl) for x in xi]; jac = -dl * n; same = True
            elif u < .45: t[0] += rng.normal() * s.st; same = True
            else: t += s.sc * (np.linalg.cholesky(s.cov + 1e-8 * np.eye(3)) @ rng.normal(size=3)) if rng.random() < .9 else rng.normal(size=3) * [1., .5, 1.]
            if comp: jac += .5 * sum(float(x @ x) for x in xi) - .5 * sum(float(x @ x) for x in y)
            s.hist.append(phi.copy()); ok = False
            if not (t[0] > 3 or t[0] < -12 or t[2] < -12 or t[2] > 2):
                dp = s.prior_phi(t) - s.prior_phi(phi) + jac; e = math.log(rng.random())
                if same and comp: ok = e < dp; q, m, kk = Q, l, K
                else: zt = math.exp(2 * t[0]); m = l if same else [s.field_l(t, ru, y, i) for i in s.I]; q = np.array([one(i, m[i], zt, d) for i in s.I]); kk = cor(m, zt, d); ok = e < q.sum() + kk - Q.sum() - K + dp
            s.acc[key].append(ok)
            if ok: phi, xi, l, Q, z, K = t, y, m, q, math.exp(2 * t[0]), kk; moved = True
            if k in when:      # range field: elliptical slice sampling, slice by slice, on the cheap target
                l, xi = list(l), list(xi); cnt = 0      # (the correction term is not used inside; the change it makes is corrected by the test just after)
                keep = (l[:], xi[:], Q.copy(), K)
                for i in s.I:
                    c = Q[i] + math.log(rng.random()); nu = rng.normal(size=len(xi[i])); th = rng.uniform(0, 2 * math.pi); lo, hi = th - 2 * math.pi, th
                    while True:
                        x = xi[i] * math.cos(th) + nu * math.sin(th); a = np.clip(phi[1] + math.exp(phi[2]) * (s.g.C[ru][i] @ x), LLO, LHI); v = one(i, a, z, d); cnt += 1
                        if v > c: xi[i], l[i], Q[i] = x, a, v; moved = True; break
                        if hi - lo < 1e-3: break
                        lo, hi = (th, hi) if th < 0 else (lo, th); th = rng.uniform(lo, hi)
                K = cor(l, z, d)
                if not math.log(rng.random()) < K - keep[3]: l, xi, Q, K = keep
                s.acc["ess"].append(cnt / len(s.I))
        if not moved: return
        E = s.run(l, phi, s.law(q_)); T = s.total(E); raw = T - s.lp - (Q.sum() - Q0); gap = raw - (K - K0); s.fix is not None and np.isfinite(raw) and abs(raw) < 200 and s.seen.append((s.shape(l, z, d) - s.shape(s.l, math.exp(2 * s.phi[0]), s.level(s.q) - s.lev), raw)); ok = bool(np.isfinite(T)) and math.log(rng.random()) < gap; s.acc["second"].append(ok); s.acc["gap"].append(abs(gap) if np.isfinite(gap) else 99.)
        if ok: s.phi, s.ru, s.xi, s.l, s.q, s.E, s.lp = phi, ru, xi, l, q_, E, T
    def step_local(s, n=12):
        """For genes where one summary cannot serve for a whole set of moves. Settings: one move at a time, pre-test with the summaries of the CURRENT state, then the exact value corrects it
        (delayed acceptance, as in bayes.step_phi). Range field: cheap moves with the fixed reference, exact check slice by slice (slices are independent given the rest)."""
        rng = s.rng; val = lambda R, l, z: sum(s.value(R[i], l[i], z) for i in s.I); R = None
        for k in range(n):
            t = s.phi.copy(); xi = s.xi; jac = 0.; u = rng.random(); comp = u < .3; key = "comp" if comp else "tau" if u < .5 else "phi"; same = False
            if u < .15: dl = rng.normal() * .6 * math.exp(t[2]) / math.sqrt(len(xi)); t[1] += dl; xi = [x - dl / math.exp(t[2]) * o for x, o in zip(xi, s.g.one[s.ru])]
            elif comp: m = sum(map(len, xi)); dl = rng.normal() * 2. / math.sqrt(m); t[2] += dl; xi = [x * math.exp(-dl) for x in xi]; jac = -dl * m; same = True
            elif u < .5: t[0] += rng.normal() * s.st; same = True
            else: t += s.sc * (np.linalg.cholesky(s.cov + 1e-8 * np.eye(3)) @ rng.normal(size=3)) if rng.random() < .9 else rng.normal(size=3) * [1., .5, 1.]
            if comp: jac += .5 * sum(float(x @ x) for x in s.xi) - .5 * sum(float(x @ x) for x in xi)
            s.hist.append(s.phi.copy())
            if t[0] > 3 or t[0] < -12 or t[2] < -12 or t[2] > 2: s.acc[key].append(False); continue
            dp = s.prior_phi(t) - s.prior_phi(s.phi) + jac
            if same and comp:
                ok = math.log(rng.random()) < dp; s.acc[key].append(ok)
                if ok: s.phi, s.xi = t, xi
                continue
            z0, z1 = math.exp(2 * s.phi[0]), math.exp(2 * t[0]); l = s.l if same else [s.field_l(t, s.ru, xi, i) for i in s.I]
            if R is None: R = s.sites(s.E); v0 = val(R, s.l, z0)
            a1 = val(R, l, z1) - v0 + dp
            if not math.log(rng.random()) < a1: s.acc[key].append(False); continue
            E = s.run(l, t); T = s.total(E); ok = False
            if np.isfinite(T): R1 = s.sites(E); v1 = val(R1, l, z1); a2 = val(R1, s.l, z0) - v1 - dp; ok = math.log(rng.random()) < T - s.lp + dp + min(0., a2) - min(0., a1)
            s.acc[key].append(ok); s.acc["fall"].append(ok)
            if ok: s.phi, s.xi, s.l, s.E, s.lp, R, v0 = t, xi, l, E, T, R1, v1
    def step_field(s):
        R = s.reference(); rng = s.rng; z = math.exp(2 * s.phi[0]); law = s.law(); cnt = 0; good = []; s.l, s.E, s.xi = list(s.l), list(s.E), list(s.xi); d = s.level(s.q) - s.lev
        for i in s.I:
            one = lambda l: s.value(R[i], l, z, d); xi, l = s.xi[i], s.l[i]; v0 = v = one(l)
            if not np.isfinite(v0): continue
            for _ in range(s.ng):
                c = v + math.log(rng.random()); nu = rng.normal(size=len(xi)); th = rng.uniform(0, 2 * math.pi); lo, hi = th - 2 * math.pi, th
                while True:
                    x = xi * math.cos(th) + nu * math.sin(th); a = np.clip(s.phi[1] + math.exp(s.phi[2]) * (s.g.C[s.ru][i] @ x), LLO, LHI); w = one(a); cnt += 1
                    if w > c: xi, l, v = x, a, w; break
                    if hi - lo < 1e-3: break
                    lo, hi = (th, hi) if th < 0 else (lo, th); th = rng.uniform(lo, hi)
            if l is s.l[i]: continue
            e = s.ep(i, l, z, law, s.E[i]); ok = bool(np.isfinite(e["ev"])) and math.log(rng.random()) < e["ev"] - s.E[i]["ev"] - (v - v0); good.append(ok)
            if ok: s.xi[i], s.l[i], s.E[i] = xi, l, e
        s.lp = s.total(s.E); s.acc["ess"].append(cnt / len(s.I) / s.ng); s.acc["slices"].append(np.mean(good or [0.]))
    def ranges(s, *a, **k): return s.l if not (a or k) and hasattr(s, "l") else super().ranges(*a, **k)
    def sweep(s): s.step_law(); (s.step_local(), s.step_field(), s.rng.random() < .3 and s.step_ru(), s.step_shift()) if s.local else (s.step_map(), s.step_local(3))      # the few one-by-one moves prevent long stays where the common summaries fit badly
    def step_ru(s): n, g, k, s.inner, s.ng = s.inner, s.ng, len(s.acc["second"]), 1, 1; s.p_ru = 1.; s.step_map(); s.inner, s.ng, s.p_ru = n, g, .03; del s.acc["second"][k:]      # (the scale Ru changes in step_map only)
    def warm(s, n=60):
        s.ref = None; s.fix = None; s.set_mass(); half = max(n // 3, 5); cuts = [half, n // 2, 3 * n // 4]; Ls, zs = [], []
        for t in range(n):
            if t in cuts: k = cuts.index(t); u = cuts[k - 1] if k else half // 2; s.freeze([np.mean([x[i] for x in Ls[u:]], 0) for i in s.I], math.exp(np.mean(zs[u:])))      # reference map = mean of the rounds since the last cut
            if t >= n - 15 and s.local: s.step_map()      # last rounds: both ways are tried, then the choice is made
            s.sweep(); s.fix is not None and t % 3 == 0 and s.learn(); Ls.append(list(s.l)); zs.append(2 * s.phi[0]); m = lambda k, u, d: np.mean(s.acc[k][-u:] or [d])
            if t == n - 1 or t == half + 8: s.local = m("second", 12, 0.) < .5      # which way of moving suits this gene
            if s.force is not None: s.local = s.force
            if t in (5, 15, 30, 45, 90): s.set_mass()
            if t >= 5 and t % 5 == 0: H = np.array(s.hist[len(s.hist) // 2:]); s.cov = np.cov(H.T) + np.diag([1e-3] * 3); s.st = float(np.clip(s.st * math.exp(m("tau", 15, .4) - .4), .02, 2.)); s.ss = float(np.clip(s.ss * math.exp(m("shift", 10, .4) - .4), .001, 1.)); s.sc = float(np.clip(s.sc * math.exp(m("phi", 30, .25) - .25), .3, 2.)); s.eps = float(np.clip(s.eps * math.exp(m("hmc", 10, .75) - .75), .03, .8)); s.leap = int(np.clip(s.leap + np.sign(m("law", 10, .35) - .35), 2, 8))
        s.learn(); w, a, v = s.law(); s.ref = (w, a, v); s.fix = s.fix[:2] + (s.run(s.fix[0], [.5 * math.log(s.fix[1])], s.ref, s.fix[2]),) + s.fix[3:]; s.set_mass(); [v.clear() for v in s.acc.values()]      # from here nothing is tuned any more: reference map, correction and step sizes are frozen
