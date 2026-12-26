"""Data switched off: the sampler must give back the priors. usage: test_prior.py [chains]. Every move can be tested alone."""
import sys, os, math, numpy as np, pandas as pd; from multiprocessing import Pool; import bayes as B
S = "/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train/input"
B.ep = lambda d, U, res, z, law, lam, b, **k: dict(ev=0., lam=lam, b=b, m=0 * b, S=0 * b + z, mc=0 * b, Sc=0 * b + z)
B.Chain.quick = lambda s, U, z, E: 0.
def one(z):
    seed, mode = z; rng = np.random.default_rng(seed); s = B.Chain(np.zeros(T.n, int) + 1, np.full(T.n, 200.), T, seed); s.step_law = lambda: None; s.step_shift = lambda: None
    s.phi = np.array([math.log(rng.exponential()), rng.normal(T.l_mean, T.l_sd), math.log(rng.exponential())]); s.ru = int(rng.integers(3)); s.xi = [rng.normal(size=u.shape[1]) for u in T.C[s.ru]]; s.U = [B.lowrank(D, l) for D, l in zip(T.D2, s.ranges())]; s.cov = np.diag([.5, .3, .5]); s.st = .8
    if mode == "no_g": s.step_g = lambda: None
    if mode == "no_ru": s.step_ru = lambda: None
    P = []
    for t in range(600): s.sweep(); P.append([*s.phi, s.ru, sum(float(x @ x) for x in s.xi) / sum(map(len, s.xi))])
    P = np.array(P); return dict(mode=mode, l=P[:, 1].mean(), l2=((P[:, 1] - T.l_mean)**2).mean(), tau=np.exp(P[:, 0]).mean(), om=np.exp(P[:, 2]).mean(), om2=np.exp(2 * P[:, 2]).mean(), ru0=(P[:, 3] == 0).mean(), ru2=(P[:, 3] == 2).mean(), xi=P[:, 4].mean())
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60; m = pd.read_parquet(S + "/meta.parquet"); b = pd.factorize(m.cell_section, sort=True)[0]; k = np.where((m.cell_class == "Pvalb").to_numpy() & np.isin(b, [6, 12, 18, 24]))[0][::4]; T = B.Tissue(m[["coord_X", "coord_Y"]].to_numpy()[k], b[k])
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: d = pd.DataFrame(p.map(one, [(i, md) for md in ("all", "no_g", "no_ru") for i in range(n)], 1))
    d["sd_l"] = d.pop("l2")**.5; g = d.groupby("mode"); print("cells", len(k), "prior: l mean %.3f, l sd %.3f; tau 1, om 1 (cut at 7.4), om2 about 1.95, ru 1/3, xi 1" % (T.l_mean, T.l_sd)); print(g.mean().round(3).to_string()); print("standard error"); print(g.sem().round(3).to_string())
