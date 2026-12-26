"""One posterior (bayes.py) on simulated genes: the SAME genes as sim_scale.py for the same seed, so results are paired. usage: sim_bayes.py <out.parquet> <seed> <reps> <scenarios> [old: also run the previous models]
 PR = every unknown drawn from the model's own priors: the 90% intervals must then contain the truth 90% of the time, otherwise the computation is wrong."""
import sys, os, time, math, numpy as np, pandas as pd
from multiprocessing import Pool
import sim_scale as Q; from sim_scale import S, TY, Geometry, cdist, make; from scale import *; import bayes as B
ENGINE = __import__("fast").Fast if os.environ.get("ENGINE") == "fast" else None      # ENGINE=fast: same model, faster computation (fast.py)
WARM, DRAWS = map(int, os.environ["ROUNDS"].split(",")) if os.environ.get("ROUNDS") else (180, 960) if ENGINE else (60 * int(os.environ.get("LONG", 3)), 160 * int(os.environ.get("LONG", 3)))      # rounds thrown away, rounds used (40 of them kept)
def prior_gene(rng, W):
    g, N = W["tis"], W["N"]; C = len(N)
    while True:
        c0 = math.log(rng.choice([.1, .3, 1, 3, 10]) / N.mean()); tau, om = rng.exponential(size=2); l0 = rng.normal(g.l_mean, g.l_sd); ru = rng.integers(3); w = rng.dirichlet(np.full(B.KT, 1 / B.KT)); a = rng.normal(c0, 3, B.KT); sd = rng.exponential(size=B.KT); s, lt = np.zeros(C), np.zeros(C)
        for i, u, D in zip(g.idx, g.C[ru], g.D2): lt[i] = np.clip(l0 + om * u @ rng.normal(size=u.shape[1]), B.LLO, B.LHI); s[i] = np.linalg.cholesky(gibbs(D, lt[i], lt[i]) + 1e-6 * np.eye(len(i))) @ rng.normal(size=len(i)) * tau
        k = rng.choice(B.KT, C, p=w); x = s + a[k] + sd[k] * rng.normal(size=C); r = N * np.exp(x)
        if r.max() < 5000 and r.sum() > 30: n = rng.poisson(r); break
    return n, x, s, int((w > .02).sum()), dict(mean_count=n.mean(), tau2=tau**2, L=math.exp(l0), v=float(w @ sd**2), om=om), lt, c0
def one(z):
    try: return one_(z)
    except Exception as e: print('FAILED', z, repr(e), flush=True); return []
def one_(z):
    sc, t, r, seed = z; W = T[t]; geo, N = W["geo"], W["N"]; t0 = time.time(); out = []; kw = {}
    if sc == "PR": n, x, s, K, q, lt, c0 = prior_gene(np.random.default_rng([seed, 99, TY.index(t), r]), W); kw["c0"] = c0
    else: n, x, s, K, q, lt = make(sc, np.random.default_rng([seed, Q.SC.index(sc), TY.index(t), r]), W)
    if n.sum() < 20: return out
    base = dict(scenario=sc, type=t, rep=r, true_K=K, realised=n.mean(), **{"true_" + k: v for k, v in q.items()}); s0 = s - s.mean()
    def row(m, xh, xv, u, us, sh, sv, lr, **k): d = sh - sh.mean() - s0; out.append(dict(base, model=m, rmse_x=float(np.sqrt(((xh - x)**2).mean())), rmse_s=float(np.sqrt((d**2).mean())), cover_x=float(((u > .05) & (u < .95)).mean()), cover_s=float(((us > .05) & (us < .95)).mean()), sd_s=float(np.sqrt(sv).mean()), sd_x=float(np.sqrt(xv).mean()), size_map=float(sh.std()), true_size=float(s.std()), err_L=float(np.sqrt(((lr - lt)**2).mean())), seconds=time.time() - t0, **k))
    f = B.sample(n, N, W["tis"], Engine=ENGINE, seed=r, warm=WARM, draws=DRAWS, thin=DRAWS // 40, truth=x, true_s=s0, **kw); P = f["trace"]; pit = lambda v, y: float((v < y).mean()); row("FB", f["x"], f["v_cell"] + f["v_model"], f["u"], f["us"], f["s"], f["vs_cell"] + f["vs_model"], f["lr"], share_model_s=float(f["vs_model"].mean() / (f["vs_cell"] + f["vs_model"]).mean()), share_model_x=float(f["v_model"].mean() / (f["v_cell"] + f["v_model"]).mean()), tau=float(np.exp(P[:, 0]).mean()), om=float(np.exp(P[:, 2]).mean()), pit_tau=pit(P[:, 0], .5 * math.log(q["tau2"])), pit_L=pit(P[:, 1], math.log(q["L"])), pit_om=pit(P[:, 2], math.log(q["om"])) if "om" in q else np.nan, K_used=float((P[:, 5:5 + B.KT] > .02).sum(1).mean()), ess_tau=B.ess(P[:, 0]), ess_L=B.ess(P[:, 1]), ess_om=B.ess(P[:, 2]), ess_lp=B.ess(P[:, 3]), **{"acc_" + k: v for k, v in f["acc"].items()})
    if OLD:
        F, c = full(n, N, geo, ks=()); h = F[c["k"]]; av = average(n, N, geo, h); lbf, va, _ = vary(n, N, geo, h)
        for m, mix in (("M2K", [(1., h)]), ("LOC", combine(av, va, lbf))): xh, xv, _, u = expression(n, N, mix, x); m_, v_, Z = map_of(mix); row(m, xh, xv, u, cdf_map(Z, s0 + m_.mean()), m_, v_, np.log(range_of(mix)))
    return out
if __name__ == "__main__":
    out, seed, reps, sc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(","); OLD = len(sys.argv) > 5; m = pd.read_parquet(f"{S}/meta.parquet"); b = pd.factorize(m.cell_section, sort=True)[0]; XY = m[["coord_X", "coord_Y"]].to_numpy(); NT = np.load(f"{S}/counts.npy").sum(1).astype(float); T = {}; t0 = time.time()
    for t in TY: i = np.where((m.cell_class == t).to_numpy())[0]; g = Geometry(XY[i], b[i]); [g.R(0, L) for L in (LS + RUS if OLD else [])]; g.D2 = [cdist(p, p, "sqeuclidean") for p in g.P]; T[t] = dict(P=XY[i], geo=g, N=NT[i], tis=B.Tissue(XY[i], b[i]))
    LONG = int(os.environ.get("LONG", 3)); J = [(s, t, r, seed) for t in os.environ.get("TYPES", "Astro+L5 IT+Pvalb").split("+") for s in sc for r in range(reps)]; R = []; print("ready", time.time() - t0, flush=True)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p:
        for k, r in enumerate(p.imap_unordered(one, J, 1)): R += r; pd.DataFrame(R).to_parquet(out) if k % 20 == 19 else None
    d = pd.DataFrame(R); d.to_parquet(out); print(f"done {len(d)} rows {time.time()-t0:.0f}s, longest {d.seconds.max():.0f}s")
