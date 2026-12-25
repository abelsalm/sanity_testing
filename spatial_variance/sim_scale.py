"""Simulated genes with known truth: one range chosen (M2K) vs ranges averaged (AVG) vs range varying in space (VAR = given that it varies; LOC = AVG and VAR weighted by their evidence).
usage: sim_scale.py <out.parquet> <seed> <reps> <scenarios>
 G1, G3, ON  one range for the whole tissue (drawn between 100 and 1000 um, not on the model's grid); 1 Gaussian, 3 Gaussians, on/off     FL  no map at all
 NS   range varying smoothly in space between ~100 and ~1600 um (the model's own assumption)       SB  territories with sharp borders      ED  flat, one steep border, flat (not the model's assumption)
ORA = one range, with the TRUE range and size given (G1, G3, ON only): what remains when only these two are known."""
import sys, os, time, math, numpy as np, pandas as pd
from multiprocessing import Pool
import sim_mix as M; from sim_mix import S, TY, gp, Geometry, cdist; from scale import *
SC = ["G1", "G3", "ON", "FL", "NS", "SB", "ED"]
def make(sc, rng, W):
    P, geo, N = W["P"], W["geo"], W["N"]; C = len(P); u = lambda a, b: math.exp(rng.uniform(math.log(a), math.log(b))); q = dict(mean_count=u(.1, 30), tau2=u(.05, 1), L=u(100, 1000), v=u(.04, .5)); lt = np.full(C, math.log(q["L"])); s = np.zeros(C)
    if sc in ("G1", "G3", "ON"): s = gp(rng, geo.blocks, P, q["L"])
    elif sc == "NS":
        z = gp(rng, geo.blocks, P, 1500.); lt = np.clip(math.log(400) + 1.1 * z, math.log(100), math.log(1600))
        for i, D in zip(geo.blocks, geo.D2): s[i] = np.linalg.cholesky(gibbs(D, lt[i], lt[i]) + 1e-6 * np.eye(len(i))) @ rng.normal(size=len(i))
    elif sc == "SB": s = np.sign(gp(rng, geo.blocks, P, 800.))
    elif sc == "ED":
        for i in geo.blocks: a = rng.uniform(0, 2 * math.pi); p = P[i] @ [math.cos(a), math.sin(a)]; s[i] = np.tanh((p - np.quantile(p, rng.uniform(.3, .7))) / 75.)
    s = math.sqrt(q["tau2"]) * s; K = {"G3": 3, "FL": 3, "ON": 2}.get(sc, 1); e = math.sqrt(q["v"]) * rng.normal(size=C)
    if K > 1: w = .08 + (1 - .08 * K) * rng.dirichlet(np.full(K, 2.)); a = np.r_[0, 3.] if sc == "ON" else np.r_[0, np.cumsum(rng.uniform(1, 2.5, K - 1))]; v = q["v"] * np.exp(rng.uniform(-.7, .3, K)); k = rng.choice(K, C, p=w); e = a[k] + np.sqrt(v[k]) * rng.normal(size=C)
    x = s + e; x += math.log(q["mean_count"]) - math.log((N * np.exp(x)).mean()); x = np.minimum(x, 0); return rng.poisson(N * np.exp(x)), x, s, K, q, lt
def one(z):
    sc, t, r, seed = z; W = T[t]; geo = W["geo"]; rng = np.random.default_rng([seed, SC.index(sc), TY.index(t), r]); n, x, s, K, q, lt = make(sc, rng, W); N = W["N"]; out = []
    if n.sum() < 20: return out
    base = dict(scenario=sc, type=t, rep=r, true_K=K, realised=n.mean(), **{"true_" + k: v for k, v in q.items()}); s0 = s - s.mean(); t0 = time.time()
    def add(m, mix, **kw):
        xh, xv, rh, u = expression(n, N, mix, x); m_, v_, Q = map_of(mix); d = m_ - m_.mean() - s0; rg = range_of(mix); y = s0 + m_.mean(); p = cdf_map(Q, y)
        out.append(dict(base, model=m, rmse_x=float(np.sqrt(((xh - x)**2).mean())), rmse_s=float(np.sqrt((d**2).mean())), cover_x=float(((u > .05) & (u < .95)).mean()), cover_s=float(((p > .05) & (p < .95)).mean()), sd_s=float(np.sqrt(v_).mean()), err_L=float(np.sqrt(((np.log(rg) - lt)**2).mean())), cor_L=float(np.corrcoef(np.log(rg), lt)[0, 1]) if sc == "NS" and np.ptp(rg) > 1 else np.nan, spread_L=float(np.log(rg).std()), parts=len(mix), seconds=time.time() - t0, **kw))
    F, c = full(n, N, geo, ks=()); f = F[c["k"]]; add("M2K", [(1., f)], K=c["k"]); av = average(n, N, geo, f); add("AVG", av); lbf, va, c0 = vary(n, N, geo, f); add("VAR", va, lbf=lbf, om=sum(w * g["om"] for w, g in va)); add("LOC", combine(av, va, lbf), lbf=lbf)
    if sc in ("G1", "G3", "ON"): o = fit(n, N, geo.blocks, [basis(gibbs(D, lt[i], lt[i]))[0] for i, D in zip(geo.blocks, geo.D2)], f["law"], q["tau2"], f["F"], hold=True); o["L"] = q["L"]; add("ORA", [(1., o)])
    return out
if __name__ == "__main__":
    out, seed, reps, sc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(","); m = pd.read_parquet(f"{S}/meta.parquet"); b = pd.factorize(m.cell_section, sort=True)[0]; XY = m[["coord_X", "coord_Y"]].to_numpy(); NT = np.load(f"{S}/counts.npy").sum(1).astype(float); T = {}; t0 = time.time()
    for t in TY: i = np.where((m.cell_class == t).to_numpy())[0]; g = Geometry(XY[i], b[i]); [g.R(0, L) for L in LS + RUS]; g.D2 = [cdist(p, p, "sqeuclidean") for p in g.P]; T[t] = dict(P=XY[i], geo=g, N=NT[i])
    J = [(s, t, r, seed) for t in ("Astro", "L5 IT", "Pvalb") for s in sc for r in range(reps)]; print("ready", time.time() - t0, flush=True)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: R = sum(p.imap_unordered(one, J, 1), [])
    pd.DataFrame(R).to_parquet(out); d = pd.DataFrame(R); print(f"done {len(R)} rows {time.time()-t0:.0f}s, longest gene {d.seconds.max():.0f}s")
