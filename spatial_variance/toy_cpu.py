"""C engine on the toy of toy_data.py: the reference for gpu.py. One process per gene, one thread each.
 usage: toy_cpu.py values <toy.npz> <out.npz>                                   exact log p for fixed settings (double precision)
        toy_cpu.py chains <toy.npz> <out.npz> <model> <genes> <warm> <draws> <walks> <processes>"""
import sys, os, time, math, numpy as np; mode, toy, out = sys.argv[1:4]; model = sys.argv[4] if mode == "chains" else "local4"
import bayes as B
if model == "const1": B.KT = 1
import fast, fastlib as F; from bayes import LG, _t10, _lw10; from multiprocessing import Pool
z = dict(np.load(toy)); T = B.Tissue(z["P"], z["b"]); K = B.KT
if model.startswith("const"): fast.Fast.p_ru = 0; fast.Fast.step_ru = lambda s: None
if model.startswith("const"): T.C = [[np.zeros((len(u), 1)) for u in r] for r in T.C]; T.one = [[np.zeros(1) for _ in r] for r in T.one]      # no pattern: the range is l0 everywhere, the rest of the engine is unchanged
class NoMap(fast.Fast):
    """Law only: every cell on its own."""
    def ep(s, i, l, zz, law, e, **k): n = len(l); o = np.zeros(n); return dict(ev=float(F.cells(*s.ds[i], o, o + 1e-300, *law, _t10, _lw10)[:, 0].sum()), lam=o, b=o, m=o, S=o, mc=o, Sc=o + 1e-300, ok=True)
    def sweep(s): s.step_law()
    def warm(s, n):
        s.ref = None; s.set_mass()
        for t in range(n):
            s.sweep(); t in (5, 15, 30, 45, 90) and s.set_mass()
            if t >= 5 and t % 5 == 0: s.eps = float(np.clip(s.eps * math.exp(np.mean(s.acc["hmc"][-10:] or [.75]) - .75), .03, .8))
        s.set_mass(); [v.clear() for v in s.acc.values()]
def level(w, a, v): m = a.max(); return float(m + math.log(w @ np.exp(a - m + np.minimum(.5 * v, 1.))))
def one(job):
    g, seed, warm, draws = job; n = z["Y"][g]; t0 = time.perf_counter(); s = (NoMap if model == "nomap" else fast.Fast)(n, z["N"], T, seed); s.warm(warm); t1 = time.perf_counter(); R = []; m = m2 = S = 0; M = 0
    for t in range(draws):
        s.sweep(); w, a, v = s.law(); c = w @ a; R.append([*s.phi, s.lp, s.ru, c, math.sqrt(w @ (v + a * a) - c * c)])
        if t % 4 == 0: M += 1; y = s.field("m") + level(w, a, v); m = m + y; m2 = m2 + y * y; S = S + s.field("S")
    m = m / M; return np.array(R), m, np.sqrt(np.maximum(m2 / M - m * m + S / M, 0)), t1 - t0, time.perf_counter() - t1
if __name__ == "__main__":
    if mode == "values":
        r = np.random.default_rng(1); G = min(16, len(z["Y"])); o = dict(phi=[], ru=[], xi=[], q=[], ev=[], m=[], ok=[])
        for g in range(G):
            n = z["Y"][g].astype(int); s = fast.Fast(n, z["N"], T, 0); s.phi = np.array([math.log(r.choice([.1, .3, .7, 1.2])), T.l_mean + r.normal() * T.l_sd, math.log(r.choice([.1, .5, 1.]))]); s.ru = int(r.integers(3)); s.xi = [r.normal(size=u.shape[1]) for u in T.C[s.ru]]; s.q = s.q + r.normal(size=12) * .2; l = [s.field_l(s.phi, s.ru, s.xi, i) for i in s.I]; zz = math.exp(2 * s.phi[0]); E = []
            for i in s.I: Mi = F.inverse(*s.X[i], l[i]); E.append(fast.settle(lambda e, **q: F.ep(s.ds[i], Mi, zz, s.law(), e["lam"], e["b"], _t10, _lw10, **q), dict(lam=np.full(len(l[i]), 1e-4), b=np.zeros(len(l[i]))), len(l[i])))
            x = np.zeros((len(s.I), z["C"].shape[-1])); [x.__setitem__((i, slice(0, len(v))), v) for i, v in enumerate(s.xi)]; [o[k].append(v) for k, v in dict(phi=s.phi, ru=s.ru, xi=x, q=s.q, ev=[e["ev"] for e in E], m=s.field("m", E), ok=[e["ok"] for e in E]).items()]
        np.savez(out, **{k: np.array(v) for k, v in o.items()}); print("values", G, "genes; settled", np.mean(o["ok"]))
    else:
        G, warm, draws, W, P = map(int, sys.argv[5:10]); t0 = time.perf_counter()
        with Pool(P) as p: R = p.map(one, [(g, w, warm, draws) for g in range(G) for w in range(W)], chunksize=1)
        f = lambda k: np.array([r[k] for r in R]); np.savez(out, trace=f(0).reshape(G, W, draws, -1), m=f(1).reshape(G, W, -1), sd=f(2).reshape(G, W, -1), warm_s=f(3).reshape(G, W), draw_s=f(4).reshape(G, W)); print(model, f"{G} genes x {W} walks, {warm}+{draws} rounds: {f(3).mean() + f(4).mean():.1f} s per gene on one thread, {time.perf_counter() - t0:.0f} s in all; per round {1e3 * f(4).mean() / draws:.0f} ms", flush=True)
