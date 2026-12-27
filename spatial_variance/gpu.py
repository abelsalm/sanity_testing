"""The model of bayes.py in PyTorch, for a GPU. SAME model, priors and EP value of log p; all genes and all slices advance together (one 'batch').
Pure Python: the only compiled parts are PyTorch's own. Differences with fast.py (C engine), none of them in the model:
  - EP in double precision (data-centre GPUs lose only a factor ~2; the formula (K^-1 + diag(lam))^-1 needs no special case for negative lam); the cheap target in single precision
  - no learnt correction of the cheap target; the few one-by-one moves use the exact value directly; both kinds of map moves (all slices at once, slice by slice) are made in every round
  - the kind of move is drawn once for all genes (it does not depend on their state, so each chain stays valid)
Models: 'nomap' (law only), 'const1' (map, one range everywhere, 1 Gaussian), 'const4' (same, 4 Gaussians), 'local4' (full model)."""
import math, time, numpy as np, torch
LLO, LHI, NUG, FLOOR, GAIN = math.log(10.), math.log(20000.), 1e-6, 1e-3, 3.
TRIES = ((None, .8, .7, 25), (0, .8, .4, 80), (0, 0., .4, 120)); D, F = torch.float64, torch.float32
BASE = 64
def chol_inv(A):
    """Cholesky A = L L' and V = L^-1, by halves: nearly all the work is matrix products, what a GPU does best. A is overwritten. Returns V (lower), log det A, failed."""
    n = A.shape[-1]
    if n <= BASE: L, bad = torch.linalg.cholesky_ex(A); d = L.diagonal(dim1=-2, dim2=-1); return torch.linalg.solve_triangular(L, torch.eye(n, dtype=A.dtype, device=A.device).expand_as(L), upper=False), 2 * d.clamp_min(1e-300 if A.dtype == D else 1e-38).log().sum(-1), bad > 0
    h = (n // 2 + BASE - 1) // BASE * BASE if n > 2 * BASE else n // 2; V1, l1, b1 = chol_inv(A[..., :h, :h]); L21 = A[..., h:, :h] @ V1.mT; V2, l2, b2 = chol_inv(torch.baddbmm(A[..., h:, h:], L21, L21.mT, alpha=-1)); V = torch.zeros_like(A); V[..., :h, :h] = V1; V[..., h:, h:] = V2; V[..., h:, :h] = -(V2 @ (L21 @ V1)); return V, l1 + l2, b1 | b2
@torch.compile(dynamic=True)
def matern(D2, r, y):
    """y K y, K = Gibbs-Matern 3/2 with ranges r. Compiled: the whole formula in one pass over the matrix instead of about fifteen."""
    e = r * r; A = .5 * (e[:, :, None] + e[:, None]); d = (3 * D2 / A).sqrt(); f = r * y; return f[:, :, None] * f[:, None] / A * (1 + d) * (-d).exp()
def forward(L, c, block=128):
    """L^-1 c, block after block."""
    c = c[..., None].clone(); n = L.shape[-1]
    for i in range(0, n, block):
        j = min(i + block, n); c[:, i:j] = torch.linalg.solve_triangular(L[:, i:j, i:j], c[:, i:j], upper=False)
        if j < n: c[:, j:] -= L[:, j:, i:j] @ c[:, i:j]
    return c[..., 0]
def cells(n, lN, lg, m, S, w, a, v, t, lw, grad=False):
    """Per cell: log of sum_k w_k int Poisson(n | N e^x) Normal(x | a_k + m, v_k + S) dx, slope and curvature in m. n, m, S: (batch, cells); law: (batch, K). grad: also the slopes in the law, per cell."""
    w, a, v = w[:, None], a[:, None], v[:, None]; nn = n[..., None]; V = v + S[..., None]; iv = 1 / V; eta = (lN + m)[..., None] + a; lam = eta.exp(); x = ((nn + 1e-300).log() - eta).clamp(0, 50)
    for it in range(60):
        r = lam * x.exp(); d = (nn - r - x * iv) / (r + iv); x = x + d
        if it % 5 == 4 and float(d.abs().max()) < 1e-7: break
    sd = (lam * x.exp() + iv).rsqrt(); y = x[..., None] + math.sqrt(2) * sd[..., None] * t; f = nn[..., None] * y - lam[..., None] * y.exp() - .5 * y * y * iv[..., None] + lw; M = f.amax(-1); p = (f - M[..., None]).exp(); s0 = p.sum(-1); m1 = (p * y).sum(-1) / s0; m2 = (p * y * y).sum(-1) / s0
    l = M + (s0 * sd).log() - .5 * V.log() - .5723649429247001 + nn * eta - lg[..., None] + w.log(); g = m1 * iv; h = (m2 - m1 * m1) * iv * iv - iv; r = l.softmax(-1); A = (r * g).sum(-1); q = h + g * g; o = (l.logsumexp(-1), A, (r * q).sum(-1) - A * A)
    return (o, torch.cat([r - w, r * g, r * v * q], -1)) if grad else o
class Toy:
    """Positions, counts and patterns of the range field, on the GPU, slices filled up to the same size."""
    def __init__(s, z, genes, dev):
        T = lambda x, d=D: torch.as_tensor(np.asarray(x), dtype=d, device=dev); s.dev = dev; s.mask = T(z["mask"]); s.S, s.n = s.mask.shape; ix = z["ix"].clip(0); Y = z["Y"][genes]; s.B = len(Y); y = Y[:, ix] * z["mask"]; s.cn = T(y).reshape(-1, s.n); s.lN = T(np.log(z["N"])[ix] * z["mask"]).repeat(s.B, 1); s.lg = T(z["LG"][y.astype(int)] * z["mask"]).reshape(-1, s.n); s.fm = s.mask.repeat(s.B, 1); s.nc = s.fm.sum(1)
        p = T(z["xy"]); d = torch.cdist(p, p, compute_mode="donot_use_mm_for_euclid_dist")**2; far = s.mask[:, :, None] * s.mask[:, None] == 0; d[far] = 1e14; d.diagonal(dim1=1, dim2=2).zero_(); s.D2, s.D2f = d, d.to(F); s.C, s.pm, s.one, s.M, s.H = (T(z[k]) for k in ("C", "pm", "one", "M", "H")); s.t, s.lw = T(z["t"]), T(z["lw"]); s.l_mean, s.l_sd = float(z["l_mean"]), float(z["l_sd"])
        tot = Y.sum(1); s.c0 = T(np.log(np.maximum(tot, .5) / z["N"].sum())); r = Y / z["N"]; mu = Y.sum(1) / z["N"].sum(); ex = ((Y - mu[:, None] * z["N"])**2 - mu[:, None] * z["N"]).sum(1) / (mu**2 * (z["N"]**2).sum()); lv = np.log1p(np.clip(ex, .05, 50)); s.mu, s.lv = T(np.log(mu) - lv / 2), T(lv)      # rough start only
class GPU:
    inner, ng, p_ru = 20, 5, .03
    def __init__(s, toy, model="local4", seed=0):
        s.t = t = toy; s.model = model; s.K = K = 1 if model == "const1" else 4; s.B, s.S, s.n, dev = t.B, t.S, t.n, t.dev; s.r = torch.Generator(dev); s.r.manual_seed(seed); s.py = np.random.default_rng(seed); s.sid = torch.arange(s.S, device=dev).repeat(s.B); s.gid = torch.arange(s.B, device=dev).repeat_interleave(s.S); s.map = model != "nomap"; s.local = model == "local4"; s.clock = {}; s.count = {}
        s.phi = torch.tensor([math.log(.5), t.l_mean, math.log(.3)], dtype=D, device=dev).repeat(s.B, 1); s.ru = torch.ones(s.B, dtype=torch.long, device=dev); s.xi = torch.zeros(s.B, s.S, t.C.shape[-1], dtype=D, device=dev); f = lambda x: torch.tensor(x[:K], dtype=D, device=dev); v = t.lv[:, None] * .7
        s.q = torch.cat([f([.55, .25, .15, .05]).log().repeat(s.B, 1), t.mu[:, None] + v.sqrt() * f([.2, -.8, -2., 1.2]), .5 * (v * f([.6, .6, 1., .5])).log()], 1); N = s.B * s.S; s.zero = torch.zeros(N, s.n, dtype=D, device=dev)
        s.E = dict(lam=s.zero + 1e-4, b=s.zero.clone()); s.l = s.field_l(s.phi, s.ru, s.xi); s.R = s.inverse(s.l); s.E = s.run()
        for t0, w0 in ((.5, 1.), (.1, .5), (.1, 1.5), (.02, 1.5), (.02, 2.)):
            bad = ~s.total(s.E).isfinite()
            if not bad.any(): break
            s.phi[bad, 0] = math.log(t0); s.q[bad, 2 * K:] = math.log(w0); s.E = s.run(E=dict(lam=s.zero + 1e-4, b=s.zero))
        s.lp = s.total(s.E); assert s.lp.isfinite().all(), "no valid start"; one = torch.ones(s.B, dtype=D, device=dev); s.st, s.sc, s.ss, s.eps = .4 * one, 1. * one, .05 * one, .35 * one; s.cov = torch.diag(torch.tensor([.15, .1, .3], dtype=D, device=dev)).repeat(s.B, 1, 1); s.leap = 5; s.hist = []; s.acc = {}; s.fix = None; s.ref = None
    # ---- small tools
    def rn(s, *z): return torch.randn(*z, dtype=D, device=s.t.dev, generator=s.r)
    def lu(s, *z): return torch.rand(*z, dtype=D, device=s.t.dev, generator=s.r).clamp_min(1e-300).log()
    def note(s, k, ok): s.acc.setdefault(k, []).append(ok.double())
    def rate(s, k, u, d): return torch.stack(s.acc[k][-u:]).mean(0) if s.acc.get(k) else torch.full((s.B,), d, dtype=D, device=s.t.dev)
    def tick(s, k, t0): torch.cuda.synchronize() if s.t.dev != "cpu" else None; s.clock[k] = s.clock.get(k, 0) + time.perf_counter() - t0
    def law(s, q=None): q = s.q if q is None else q; K = s.K; w = q[:, :K].softmax(1).clamp_min(1e-9); return w / w.sum(1, keepdim=True), q[:, K:2 * K], (2 * q[:, 2 * K:].clamp(-6, 2)).exp()
    def level(s, q): w, a, v = s.law(q); return (w.log() + a + (.5 * v).clamp_max(1.)).logsumexp(1)
    def field_l(s, phi, ru, xi):
        l = phi[:, 1, None, None].expand(s.B, s.S, s.n)
        if s.local: l = l + phi[:, 2].exp()[:, None, None] * torch.stack([(s.t.C[int(r)] @ x[..., None])[..., 0] for r, x in zip(ru.tolist(), xi)])
        return (l.clamp(LLO, LHI) * s.t.mask).reshape(-1, s.n)
    def kern(s, l, sid, dt=D):
        l = l.to(dt); one = torch.ones_like(l); return matern((s.t.D2 if dt == D else s.t.D2f)[sid], l.exp(), one)
    def inverse(s, l, sid=None):
        """R^-1 and log det R of every slice."""
        if not s.map: return None
        R = s.kern(l, s.sid if sid is None else sid); R.diagonal(dim1=1, dim2=2).add_(NUG); V, ld, bad = chol_inv(R); return V.mT @ V, torch.where(bad, torch.nan, ld)
    # ---- exact value (EP)
    def ep(s, I, R, z, law, lam, b, neg0, rho0, iters, tol=.01):
        """Items I (gene x slice) of the batch. Same steps as ep() in fast_ep.c; an item leaves the batch as soon as it is settled. Returns a dict and 'ok'."""
        t = s.t; N = len(I); lam, b = lam.clone(), b.clone(); m, S, mc, Sc = (torch.zeros_like(lam) for _ in range(4)); ev = torch.full((N,), -math.inf, dtype=D, device=t.dev); ok = torch.zeros(N, dtype=torch.bool, device=t.dev); last = ev.clone(); om, oS = m.clone(), m + 1; neg = torch.full((N,), neg0, dtype=D, device=t.dev); it = torch.zeros(N, dtype=torch.long, device=t.dev); tries = it.clone(); A = torch.arange(N, device=t.dev); w, a, v = law; mask = t.fm[I]
        while len(A):
            j = I[A]; la, ba, za, ma = lam[A], b[A], z[A, None], mask[A]; P = R[0][A] / z[A, None, None]; dg = P.diagonal(dim1=1, dim2=2); dg.copy_(torch.where(ma > 0, dg + la, 1.)); P *= 1.; V, ld, bad = chol_inv(P)      # padding: independent cells that say nothing
            s.count["matrices"] = s.count.get("matrices", 0) + len(A)
            if bad.any():
                k = A[bad]; x = lam[k]; lam[k] = torch.where(x <= 0, torch.where(x < -1e-9, x / 2, 1e-8), x); tries[k] += 1; g = ~bad; dead = tries[k] > 60; A_ = torch.cat([A[g], k[~dead]]) if dead.any() else None
            else: g = None
            M_ = (V.mT @ (V @ ba[..., None]))[..., 0]; S_ = (V * V).sum(1); q = (1 - la * S_).clamp_min(1e-3); c_ = (M_ - S_ * ba) / q; C_ = (S_ / q).clamp_min(1e-12); top = (C_ * ma).amax(1); flip = (neg[A] > 0) & (top > 1.5 * z[A] + 1e-9)
            if g is not None: flip &= g
            if flip.any(): k = A[flip]; l = lam[k].clamp_min(1e-8); b[k] = b[k] + (l - lam[k]) * M_[flip]; lam[k] = l; neg[k] = 0.; it[k] += 1
            go = ~flip & ~((c_.abs() * ma).amax(1) >= 30) & c_.isfinite().all(1); stay = flip & (it[A] < iters)
            if g is not None: go &= g; stay |= bad & (tries[A] <= 60)
            keep = [A[stay]]
            if go.any():
                k, j = A[go], j[go]; la, ba, M_, S_, c_, C_, ma = la[go], ba[go], M_[go], S_[go], c_[go], C_[go], ma[go]; gi = s.gid[j]; o0, o1, o2 = cells(t.cn[j], t.lN[j], t.lg[j], c_, C_, w[gi], a[gi], v[gi], t.t, t.lw)
                h = ba + c_ / C_; e = ((o0 + .5 * (1 + la * C_).clamp_min(1e-12).log() - .5 * h * h / (la + 1 / C_) + .5 * c_ * c_ / C_ + .5 * ba * M_) * ma).sum(1) - .5 * (R[1][k] + t.nc[j] * z[k].log() + ld[go]); kl = ((.5 * (M_ - om[k])**2 / S_ + .25 * (S_ / oS[k] - 1)**2) * ma).sum(1); kl = torch.where(it[k] == 0, math.inf, kl)
                fin = e.isfinite(); done = fin & (kl < 2 * tol) & ((e - last[k]).abs() < tol); ev[k] = e; m[k], S[k], mc[k], Sc[k], om[k], oS[k], last[k] = M_, S_, c_, C_, M_, S_, e; ok[k[done]] = True
                rho = torch.where((it[k] < 2) & (rho0 >= .7), 1., rho0)[:, None]; u = (1 + C_ * o2).clamp_min(.05); ng = neg[k, None]; lo = torch.where(ng > 0, -ng / C_.clamp_min(1e-6), 1e-8); l = torch.maximum(-o2 / u, lo); up = (fin & ~done)[:, None]; lam[k] = torch.where(up, (1 - rho) * la + rho * l, la); b[k] = torch.where(up, (1 - rho) * ba + rho * (o1 + l * (c_ + C_ * o1)), ba); it[k] += 1; keep.append(k[fin & ~done & (it[k] < iters)])
            A = torch.cat(keep)
        return dict(lam=lam, b=b, m=m, S=S, mc=mc, Sc=Sc, ev=torch.where(ev.isfinite(), ev, -math.inf)), ok
    def run(s, R=None, phi=None, law=None, E=None, items=None, iters=None):
        """EP until it settles, for all items (or some). iters: a fixed small number of rounds instead."""
        t0 = time.perf_counter(); I = torch.arange(s.B * s.S, device=s.t.dev) if items is None else items; law = s.law() if law is None else law; E = s.E if E is None else E; t = s.t
        if not s.map:      # no map: every cell is independent
            w, a, v = (x[s.gid] for x in law); O = cells(t.cn, t.lN, t.lg, s.zero, s.zero + 1e-300, w, a, v, t.t, t.lw); return dict(lam=s.zero, b=s.zero, m=s.zero, S=s.zero, mc=s.zero, Sc=s.zero + 1e-300, ev=(O[0] * t.fm).sum(1))
        R = s.R if R is None else R; z = (2 * (s.phi if phi is None else phi)[:, 0]).exp()[s.gid[I]]; pick = (lambda x: x) if items is None else (lambda x: x[I]); lam, b = pick(E["lam"]), pick(E["b"]); out, ok = s.ep(I, R, z, law, lam, b, .8, .7, iters or 25)
        if iters is None:
            for _, neg, rho, its in TRIES[1:]:
                bad = (~ok).nonzero()[:, 0]
                if not len(bad): break
                o, k = s.ep(I[bad], (R[0][bad], R[1][bad]), z[bad], law, torch.full_like(lam[bad], 1e-4), torch.zeros_like(b[bad]), neg, rho, its); [out[x].__setitem__(bad, o[x]) for x in out]; ok[bad] = k
            out["ev"] = torch.where(ok, out["ev"], -math.inf)
        s.tick("exact", t0); return out
    def total(s, E): return E["ev"].reshape(s.B, s.S).sum(1)
    def prior_phi(s, p): return p[:, 0] - p[:, 0].exp() + p[:, 2] - p[:, 2].exp() - .5 * ((p[:, 1] - s.t.l_mean) / s.t.l_sd)**2
    def prior_law(s, q, grad=False):
        K = s.K; g, a, l = q[:, :K], q[:, K:2 * K], q[:, 2 * K:]; e, v, c = g.clamp_max(50).exp(), l.exp(), s.t.c0[:, None]; p = (g / K - e).sum(1) - .5 * ((a - c)**2).sum(1) / 9 + (l - v).sum(1); return (p, torch.cat([1 / K - e, -(a - c) / 9, 1 - v], 1)) if grad else p
    # ---- the law
    def cheap(s, q):
        t = s.t; w, a, v = (x[s.gid] for x in s.law(q)); o, G = cells(t.cn, t.lN, t.lg, s.rm, s.rS, w, a, v, t.t, t.lw, True); per = lambda x: x.reshape(s.B, s.S, *x.shape[1:]).sum(1); p, g = s.prior_law(q, True); return per((o[0] * t.fm).sum(1)) + p, per((G * t.fm[..., None]).sum(1)) + g
    def set_mass(s):
        s.rm, s.rS = s.E["mc"], s.E["Sc"]; g0 = s.cheap(s.q)[1]; n = 3 * s.K; H = torch.empty(s.B, n, n, dtype=D, device=s.t.dev)
        for j in range(n): y = s.q.clone(); y[:, j] += 1e-3; H[:, j] = -(s.cheap(y)[1] - g0) / 1e-3
        w, V = torch.linalg.eigh((H + H.mT) / 2); s.mass = V / w.abs().clamp_min(.15).sqrt()[:, None]
    def step_law(s):
        R = s.run(law=s.ref, E=s.fix["E"]) if s.ref is not None and s.map else s.E; t0 = time.perf_counter(); bad = ~s.total(R).isfinite(); K = s.K; B = s.B
        s.rm, s.rS = R["mc"], R["Sc"]
        if bad.any(): h = bad[s.gid][:, None]; s.rm, s.rS = torch.where(h, s.E["mc"], s.rm), torch.where(h, s.E["Sc"], s.rS)
        q = s.q.clone(); f0, g0 = start, _ = s.cheap(q); sel = lambda ok, x, y: torch.where(ok.reshape(-1, *[1] * (x.dim() - 1)), x, y)
        def born(q, f0, g0):
            k = torch.randint(K, (B, 1), device=s.t.dev, generator=s.r); free = s.law(q)[0].gather(1, k)[:, 0] < .02; e = s.lu(B); a_, l_ = s.t.c0 + 3 * s.rn(B), (-s.lu(B) + 1e-12).log()
            if not free.any(): return q, f0, g0
            y = q.scatter(1, K + k, a_[:, None]).scatter(1, 2 * K + k, l_[:, None]); f1, g1 = s.cheap(y); pr = lambda x: -.5 * (x.gather(1, K + k)[:, 0] - s.t.c0)**2 / 9 + x.gather(1, 2 * K + k)[:, 0] - x.gather(1, 2 * K + k)[:, 0].exp(); ok = free & (e < f1 - f0 - pr(y) + pr(q)); return sel(ok, y, q), sel(ok, f1, f0), sel(ok, g1, g0)
        def hmc(q, f0, g0):
            M = s.mass; p = s.rn(B, 3 * K); h0 = f0 - .5 * (p * p).sum(1); y, g = q, g0; e = (s.eps * (torch.rand(B, dtype=D, device=s.t.dev, generator=s.r) * 1.7 - 1.5).exp())[:, None]; good = torch.ones(B, dtype=torch.bool, device=s.t.dev)
            for _ in range(s.leap):
                p = p + .5 * e * (M.mT @ g[..., None])[..., 0]; y = y + e * (M @ p[..., None])[..., 0]; good &= y.isfinite().all(1) & ((y[:, K:2 * K] - s.t.c0[:, None]).abs().amax(1) <= 40) & (y[:, 2 * K:].amax(1) <= 2) & (y[:, :K].amax(1) <= 20); y = sel(good, y, q); f, g = s.cheap(y); p = p + .5 * e * (M.mT @ g[..., None])[..., 0]
            ok = good & (s.lu(B) < f - .5 * (p * p).sum(1) - h0); s.note("hmc", ok); return sel(ok, y, q), sel(ok, f, f0), sel(ok, g, g0)
        for mv in ((born, hmc, hmc) if s.py.random() < .5 else (hmc, hmc, born)): q, f0, g0 = mv(q, f0, g0)
        s.tick("cheap law", t0); E = s.run(law=s.law(q)); T = s.total(E); ok = T.isfinite() & (s.lu(B) < T + s.prior_law(q) - s.lp - s.prior_law(s.q) - f0 + start); s.note("law", ok); s.take(ok, E, T, q=q)
    def take(s, ok, E, T, **k):
        """Genes where the exact check said yes move to the new state."""
        for x, y in k.items(): o = getattr(s, x); setattr(s, x, torch.where((ok if len(o) == s.B else ok[s.gid]).reshape(-1, *[1] * (o.dim() - 1)), y, o))
        i = ok[s.gid]; s.E = {x: torch.where(i.reshape(-1, *[1] * (E[x].dim() - 1)), E[x], s.E[x]) for x in E}; s.lp = torch.where(ok, T, s.lp)
    def keepR(s, i, R): j = i.nonzero()[:, 0]; s.R[0][j] = R[0][j]; s.R[1][j] = R[1][j]
    # ---- the map: cheap target
    def sites(s, E): m = s.t.fm; l = torch.maximum(E["lam"], ((E["b"] - E["lam"] * E["m"])**2 / (2 * GAIN)).clamp_min(FLOOR)); b = E["b"] + (l - E["lam"]) * E["m"]; y = l.sqrt() * m; return y.to(F), (b * m / l.sqrt()).to(F), (b * m).sum(1), (l * m).sum(1)
    def quick(s, r, l, z, d, I=None):
        """Cheap log p of the items I: what each cell says is a fixed Gaussian."""
        I = torch.arange(s.B * s.S, device=s.t.dev) if I is None else I; y, c, b, L = (x[I] for x in r); dd = d[s.gid[I]]; c = c - dd.to(F)[:, None] * y; A = matern(s.t.D2f[s.sid[I]], l.to(F).exp(), y * z[s.gid[I]].to(F).sqrt()[:, None]); A.diagonal(dim1=1, dim2=2).add_(1.); G, bad = torch.linalg.cholesky_ex(A); u = forward(G, c); s.count["quick"] = s.count.get("quick", 0) + len(I)
        o = .5 * ((c * c).sum(1) - (u * u).sum(1)).to(D) - G.diagonal(dim1=1, dim2=2).log().sum(1).to(D) + b * dd - .5 * L * dd * dd; return torch.where((bad > 0) | ~o.isfinite(), -math.inf, o)
    def reference(s):
        if s.fix is None: s.lev = s.level(s.q); return s.sites(s.E)
        s.lev = s.fix["lev"]; w, a, v = s.law(); law = (w, a - (s.level(s.q) - s.lev)[:, None], v); E = s.run(s.fix["R"], s.fix["phi"], law, s.fix["E"], iters=4); g = E["ev"].isfinite(); return s.sites({k: torch.where(g.reshape(-1, *[1] * (E[k].dim() - 1)), E[k], s.fix["E"][k]) for k in E})
    def freeze(s, l, lt): phi = s.phi.clone(); phi[:, 0] = lt; R = s.inverse(l); E = s.run(R, phi); g = E["ev"].isfinite(); s.fix = dict(R=R, phi=phi, l=l, lev=s.level(s.q), E={k: torch.where(g.reshape(-1, *[1] * (E[k].dim() - 1)), E[k], s.E[k]) for k in E})
    def propose(s, phi, ru, xi):
        """One of four moves of (tau, l0, om): l0 with the field compensating, om with the field compensating, tau alone, all three. Returns the proposal, log ratio of priors, 'range changed', name."""
        u = s.py.random(); B = s.B; t = phi.clone(); x = xi; jac = 0.
        if not s.local and u < .3: u = s.py.uniform(.3, 1)
        if u < .15: dl = s.rn(B) * .6 * t[:, 2].exp() / math.sqrt(s.S); t[:, 1] += dl; x = xi - (dl / t[:, 2].exp())[:, None, None] * s.t.one[ :, :][ru]; k = "l0+field"
        elif u < .3: n = s.t.pm[ru].sum((1, 2)); dl = s.rn(B) * 2 / n.sqrt(); t[:, 2] += dl; x = xi * (-dl).exp()[:, None, None]; jac = -dl * n; k = "om+field"
        elif u < .45: t[:, 0] += s.rn(B) * s.st; k = "tau"
        else: k = "phi"; t = t + (s.sc[:, None] * (torch.linalg.cholesky(s.cov) @ s.rn(B, 3, 1))[..., 0] if s.py.random() < .9 else s.rn(B, 3) * torch.tensor([1., .5, 1.], dtype=D, device=s.t.dev))
        good = (t[:, 0] <= 3) & (t[:, 0] >= -12) & (t[:, 2] >= -12) & (t[:, 2] <= 2); dp = s.prior_phi(t) - s.prior_phi(phi) + jac + (.5 * (xi * xi).sum((1, 2)) - .5 * (x * x).sum((1, 2)) if x is not xi else 0.); return torch.where(good[:, None], t, phi), x, torch.where(good, dp, -math.inf), k
    def ess(s, R, phi, ru, xi, l, Q, z, d, times):
        """Elliptical slice sampling of the range field, every slice of every gene on its own."""
        p = xi.shape[-1]; B, S = s.B, s.S; C = s.t.C[ru].reshape(B * S, s.n, p); xi = xi.reshape(B * S, p); pm = s.t.pm[ru].reshape(B * S, p); e, l0 = phi[:, 2].exp()[s.gid], phi[:, 1][s.gid]
        for _ in range(times):
            c = Q + s.lu(B * S); nu = s.rn(B * S, p) * pm; th = torch.rand(B * S, dtype=D, device=s.t.dev, generator=s.r) * 2 * math.pi; lo, hi = th - 2 * math.pi, th.clone(); A = Q.isfinite().nonzero()[:, 0]; x0 = xi.clone()
            for _ in range(14):      # stopping after 14 trials = staying where we are: still a valid move
                x = x0[A] * th[A].cos()[:, None] + nu[A] * th[A].sin()[:, None]; a = (l0[A, None] + e[A, None] * (C[A] @ x[..., None])[..., 0]).clamp(LLO, LHI) * s.t.fm[A]; v = s.quick(R, a, z, d, A); y = v > c[A]; k = A[y]; xi[k], l[k], Q[k] = x[y], a[y], v[y]; A = A[~y]
                if not len(A): break
                neg = th[A] < 0; lo[A] = torch.where(neg, th[A], lo[A]); hi[A] = torch.where(neg, hi[A], th[A]); th[A] = lo[A] + (hi[A] - lo[A]) * torch.rand(len(A), dtype=D, device=s.t.dev, generator=s.r)
        return xi.reshape(B, S, p), l, Q
    def step_map(s):
        R = s.reference(); t0 = time.perf_counter(); B = s.B; phi, ru, xi, l, q, d = s.phi.clone(), s.ru.clone(), s.xi.clone(), s.l.clone(), s.q.clone(), s.level(s.q) - s.lev; z = (2 * phi[:, 0]).exp(); Q = s.quick(R, l, z, d); per = lambda x: x.reshape(B, s.S).sum(1); Q0 = per(Q); when = {int(s.inner * (2 * j + 1) / (2 * s.ng)) - 1 for j in range(s.ng)} if s.local else ()
        def swap(ok, *pairs): return [torch.where((ok if len(o) == B else ok[s.gid]).reshape(-1, *[1] * (o.dim() - 1)), n, o) for n, o in pairs]
        for k in range(s.inner):
            if s.local and s.py.random() < s.p_ru * 3:      # a new scale Ru, field carried over (see fast.bridge); the scale proposed is the same shift for all genes
                r = (ru + int(s.py.integers(1, 3))) % 3; y = torch.stack([(s.t.M[a, b] @ x[..., None] + s.t.H[a, b] @ s.rn(s.S, x.shape[-1], 1))[..., 0] for a, b, x in zip(ru.tolist(), r.tolist(), xi)]) * s.t.pm[r]; m = s.field_l(phi, r, y); v = s.quick(R, m, z, d); ok = s.lu(B) < per(v) - per(Q); s.note("ru", ok); ru, xi, l, Q = swap(ok, (r, ru), (y, xi), (m, l), (v, Q))
            if s.py.random() < .15:
                e = s.rn(B) * s.ss; y = q.clone(); y[:, s.K:2 * s.K] += e[:, None]; v = s.quick(R, l, z, d + e); ok = s.lu(B) < per(v) - per(Q) + s.prior_law(y) - s.prior_law(q); s.note("shift", ok); q, d, Q = swap(ok, (y, q), (d + e, d), (v, Q))
            t, x, dp, name = s.propose(phi, ru, xi); s.hist.append(phi)
            if name == "om+field": ok = s.lu(B) < dp; phi, xi = swap(ok, (t, phi), (x, xi))
            else: zt = (2 * t[:, 0]).exp(); m = l if name == "tau" else s.field_l(t, ru, x); v = s.quick(R, m, zt, d); ok = s.lu(B) < per(v) - per(Q) + dp; phi, xi, l, Q, z = swap(ok, (t, phi), (x, xi), (m, l), (v, Q), (zt, z))
            s.note(name, ok)
            if k in when: xi, l, Q = s.ess(R, phi, ru, xi, l.clone(), Q.clone(), z, d, 1)
        s.tick("cheap map", t0); t0 = time.perf_counter(); Ri = s.inverse(l); s.tick("inverse", t0); E = s.run(Ri, phi, s.law(q)); T = s.total(E); ok = T.isfinite() & Q0.isfinite() & (s.lu(B) < T - s.lp - (per(Q) - Q0)); s.note("second", ok); s.keepR(ok[s.gid], Ri); s.take(ok, E, T, phi=phi, ru=ru, xi=xi, l=l, q=q)
    def step_single(s, n=3):
        """One move at a time, exact value directly."""
        for _ in range(n):
            t, x, dp, k = s.propose(s.phi, s.ru, s.xi)
            if k == "om+field": ok = s.lu(s.B) < dp; s.phi = torch.where(ok[:, None], t, s.phi); s.xi = torch.where(ok[:, None, None], x, s.xi); continue
            m = s.l if k == "tau" else s.field_l(t, s.ru, x); t0 = time.perf_counter(); R = s.R if k == "tau" else s.inverse(m); s.tick("inverse", t0); E = s.run(R, t); T = s.total(E); ok = T.isfinite() & (s.lu(s.B) < T - s.lp + dp); s.note("single", ok); k == "tau" or s.keepR(ok[s.gid], R); s.take(ok, E, T, phi=t, xi=x, l=m)
    def step_field(s, times=5):
        """Range field, exact check slice by slice."""
        r = s.reference(); t0 = time.perf_counter(); d = s.level(s.q) - s.lev; z = (2 * s.phi[:, 0]).exp(); Q0 = s.quick(r, s.l, z, d); x, l, Q = s.ess(r, s.phi, s.ru, s.xi.clone(), s.l.clone(), Q0.clone(), z, d, times); s.tick("cheap map", t0); t0 = time.perf_counter(); R = s.inverse(l); s.tick("inverse", t0); E = s.run(R); ok = E["ev"].isfinite() & Q0.isfinite() & (s.lu(len(Q)) < E["ev"] - s.E["ev"] - Q + Q0); s.acc.setdefault("slices", []).append(ok.double().reshape(s.B, s.S).mean(1))
        s.keepR(ok, R); s.xi = torch.where(ok.reshape(s.B, s.S, 1), x, s.xi); s.l = torch.where(ok[:, None], l, s.l); s.E = {k: torch.where(ok.reshape(-1, *[1] * (E[k].dim() - 1)), E[k], s.E[k]) for k in E}; s.lp = s.total(s.E)
    def sweep(s):
        s.step_law()
        if s.map: s.step_map(); s.step_single()
        if s.local: s.step_field()
    def warm(s, n):
        s.set_mass(); half = max(n // 3, 5); cuts = [half, n // 2, 3 * n // 4]; Ls, zs = [], []
        for t in range(n):
            if t in cuts and s.map: k = cuts.index(t); u = cuts[k - 1] if k else half // 2; s.freeze(torch.stack(Ls[u:]).mean(0), torch.stack(zs[u:]).mean(0))
            s.sweep(); Ls.append(s.l); zs.append(s.phi[:, 0])
            if t in (5, 15, 30, 45, 90): s.set_mass()
            if t >= 5 and t % 5 == 0:
                s.eps = (s.eps * (s.rate("hmc", 10, .75) - .75).exp()).clamp(.03, .8)
                if s.map: H = torch.stack(s.hist[len(s.hist) // 2:]); H = H - H.mean(0); s.cov = torch.einsum("tbi,tbj->bij", H, H) / len(H) + 1e-3 * torch.eye(3, dtype=D, device=s.t.dev); s.st = (s.st * (s.rate("tau", 15, .4) - .4).exp()).clamp(.02, 2); s.ss = (s.ss * (s.rate("shift", 10, .4) - .4).exp()).clamp(.001, 1); s.sc = (s.sc * (s.rate("phi", 30, .25) - .25).exp()).clamp(.3, 2)
        if s.map: s.ref = tuple(x.clone() for x in s.law()); E = s.run(s.fix["R"], s.fix["phi"], s.ref, s.fix["E"]); g = E["ev"].isfinite(); s.fix["E"] = {k: torch.where(g.reshape(-1, *[1] * (E[k].dim() - 1)), E[k], s.fix["E"][k]) for k in E}
        s.set_mass(); s.acc.clear(); s.hist = []; s.clock.clear(); s.count.clear()      # from here nothing is tuned
def summary(w, a, v): m = (w * a).sum(-1); return m, ((w * (v + a * a)).sum(-1) - m * m) ** .5      # level and spread of the law
def sample(toy, model, warm, draws, seed=0, thin=4):
    t0 = time.perf_counter(); s = GPU(toy, model, seed); s.warm(warm); t1 = time.perf_counter(); T = []; m = m2 = S = 0; M = 0
    for t in range(draws):
        s.sweep(); T.append(torch.cat([s.phi, s.lp[:, None], s.ru[:, None], *(x[:, None] for x in summary(*s.law()))], 1))
        if t % thin == 0: M += 1; lev = s.level(s.q)[s.gid][:, None]; y = s.E["m"] + lev; m = m + y; m2 = m2 + y * y; S = S + s.E["S"]
    T = torch.stack(T, 1).cpu().numpy(); t2 = time.perf_counter(); f = lambda x: (x / M).reshape(s.B, s.S, s.n).cpu().numpy(); mm = f(m); return dict(trace=T, m=mm, sd=np.sqrt(np.maximum(f(m2) - mm**2 + f(S), 0)), warm_s=t1 - t0, draw_s=t2 - t1, clock={k: v / draws for k, v in s.clock.items()}, count={k: v / draws for k, v in s.count.items()}, acc={k: torch.stack(v).mean(0).cpu().numpy() for k, v in s.acc.items()})
