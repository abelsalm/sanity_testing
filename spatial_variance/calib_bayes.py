"""Why do the settings miss their 90% bars? Small tissue (4 slices of Pvalb), genes drawn from the model's own priors.
 usage: calib_bayes.py <out> <seed> <genes> [walks, separated by commas]
 walks: short (as used), long (10 times more rounds), truth (as used, but started at the true settings). If short fails and long is right -> walk too short. If long fails too -> the probability is biased.
 exact: log p(counts | settings) by importance sampling against the EP value, for the true settings and the map strength times .6 and 1.6."""
import sys, os, time, math, numpy as np, pandas as pd; from multiprocessing import Pool; from scipy.special import logsumexp; import bayes as B
S = "/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train/input"
def gene(rng, g, N):
    K = B.KT
    while True:
        c0 = math.log(rng.choice([.1, .3, 1, 3, 10]) / N.mean()); tau, om = rng.exponential(size=2); l0 = rng.normal(g.l_mean, g.l_sd); ru = int(rng.integers(3)); gm = np.log(np.maximum(rng.gamma(1 / K, size=K), 1e-300)); w = np.exp(gm - gm.max()); w /= w.sum(); a = rng.normal(c0, 3, K); sd = rng.exponential(size=K); xi = [rng.normal(size=u.shape[1]) for u in g.C[ru]]; s = np.zeros(g.n)
        for i, u, D, y in zip(g.idx, g.C[ru], g.D2, xi): l = np.clip(l0 + om * u @ y, B.LLO, B.LHI); s[i] = np.linalg.cholesky(B.gibbs(D, l, l) + 1e-6 * np.eye(len(i))) @ rng.normal(size=len(i)) * tau
        k = rng.choice(K, g.n, p=w); x = s + a[k] + sd[k] * rng.normal(size=g.n); r = N * np.exp(x)
        if r.max() < 5000 and r.sum() > 30: return rng.poisson(r), x, s, dict(c0=c0, phi=np.array([math.log(tau), l0, math.log(om)]), ru=ru, xi=xi, q=np.r_[np.maximum(gm, -40), a, np.log(sd)])
def exact(c, rng, M=4000):
    """log p(n | current settings) by importance sampling in the pattern weights of the map (EP bell curve as proposal, tails widened)."""
    z = math.exp(2 * c.phi[0]); o, bad = 0., 1.; law = c.law()
    for d, (U, res), e in zip(c.ds, c.U, c.E):
        V = U * math.sqrt(z); P = np.eye(V.shape[1]) + (V * e["lam"][:, None]).T @ V; L = np.linalg.cholesky(P); mu = np.linalg.solve(P, V.T @ e["b"]); h = np.linalg.solve(L.T, rng.normal(size=(V.shape[1], M))); t = np.sqrt(20 / rng.chisquare(20, M)); H = mu[:, None] + h * t; k = len(mu); y = L.T @ (H - mu[:, None]); lq = np.log(np.diag(L)).sum() - (20 + k) / 2 * np.log1p((y * y).sum(0) / 20) + math.lgamma((20 + k) / 2) - math.lgamma(10) - k / 2 * math.log(20) ; lp = -.5 * (H * H).sum(0) - k / 2 * math.log(2); F = V @ H; ll = np.array([B.cells(*d, F[:, j], z * res + 1e-12, *law, B._t10, B._lw10)[:, 0].sum() for j in range(M)]); W = ll + lp - lq; o += logsumexp(W) - math.log(M); p = np.exp(W - logsumexp(W)); bad = min(bad, 1 / (p @ p) / M)
    return o, bad
def one(z):
    seed, r, mode = z; g, N = T["g"], T["N"]; rng = np.random.default_rng([seed, r]); n, x, s, q = gene(rng, g, N); t0 = time.time(); out = dict(rep=r, mode=mode, realised=n.mean(), tau=math.exp(q["phi"][0]), L=math.exp(q["phi"][1]), om=math.exp(q["phi"][2]))
    try:
        if mode == "exact":
            for f, name in ((1., "1"), (.6, "lo"), (1.6, "hi")):
                c = B.Chain(n, N, g, r, q["c0"]); c.phi = q["phi"] + [math.log(f), 0, 0]; c.ru, c.xi, c.q = q["ru"], q["xi"], q["q"]; c.U = [B.lowrank(D, l) for D, l in zip(g.D2, c.ranges())]; c.E = [dict(lam=np.full(len(i), 1e-8), b=np.zeros(len(i))) for i in g.idx]; c.E = c.run(tol=1e-4, iters=100); out["ep_" + name] = c.total(c.E); out["is_" + name], out["eff_" + name] = exact(c, rng)
        else:
            old = B.Chain.__init__
            if mode == "truth":
                def init(c, *a, **k): old(c, *a, **k); c.phi = q["phi"].copy(); c.ru, c.xi, c.q = q["ru"], [y.copy() for y in q["xi"]], q["q"].copy(); c.U = [B.lowrank(D, l) for D, l in zip(g.D2, c.ranges())]; c.E = [dict(lam=np.full(len(i), 1e-8), b=np.zeros(len(i))) for i in g.idx]; c.E = c.run(); c.lp = c.total(c.E)
                B.Chain.__init__ = init
            try: f = B.sample(n, N, g, seed=r, truth=x, true_s=s - s.mean(), c0=q["c0"], **(dict(warm=200, draws=1600, thin=10) if mode == "long" else dict(warm=60, draws=160, thin=4)))
            finally: B.Chain.__init__ = old
            P = f["trace"]; out.update({"pit_" + k: float((P[:, j] < q["phi"][j]).mean()) for j, k in enumerate(("tau", "L", "om"))}, cover_s=((f["us"] > .05) & (f["us"] < .95)).mean(), cover_x=((f["u"] > .05) & (f["u"] < .95)).mean(), ess_tau=B.ess(P[:, 0]), ess_lp=B.ess(P[:, 3]), lp=P[:, 3].mean(), seconds=time.time() - t0)
    except Exception as e: print("FAILED", z, repr(e), flush=True); return None
    return out
if __name__ == "__main__":
    out, seed, G = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); m = pd.read_parquet(S + "/meta.parquet"); b = pd.factorize(m.cell_section, sort=True)[0]; NT = np.load(S + "/counts.npy").sum(1).astype(float); k = np.where((m.cell_class == "Pvalb").to_numpy() & np.isin(b, [6, 12, 18, 24]))[0]; T = dict(g=B.Tissue(m[["coord_X", "coord_Y"]].to_numpy()[k], b[k]), N=NT[k]); print(len(k), "cells", flush=True); MD = sys.argv[4].split(",") if len(sys.argv) > 4 else ["long", "short", "truth", "exact"]; J = [(seed, r, md) for md in MD for r in range(G)]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: d = pd.DataFrame([x for x in p.imap_unordered(one, J, 1) if x])
    d.to_parquet(out); print("done", len(d))
