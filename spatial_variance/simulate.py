"""Simulated genes with known truth, on the REAL positions, cell totals and types of mouse 1.
Scenarios (truth in brackets): what varies, and which law the cells follow.
 S1  our model: smooth mean and smooth variance                                   S2  no biology: Poisson only
 S2b constant own variance, nothing in space                                      S3  TRAP: smooth mean, constant variance
 S4  smooth variance, flat mean                                                   S5a gamma law instead of log-normal, smooth mean, constant shape
 S5b gamma law, smooth shape (variance varies)                                    S5c on/off cells (20-80% on), smooth mean, constant
 S5d mean with sharp borders, constant variance                                   S5e variance with sharp borders
 S5f rough mean (exponential law), constant variance
 S6a leakage: gene of a neighbouring type, 10% of the molecules of touching cells leak; own expression constant
 S6b wrong labels: 5% of the cells, taken near the border with another type, express 10x more
 S6c hidden subtypes: two subtypes (3x apart) whose proportion changes in space (true variance varies because the mix varies)
Expression of the mean of exp(x) is kept equal between cells with different v only in S4b (variance varies, mean of exp(x) flat)."""
import argparse, os, time, math, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
from ladder import *
S = "/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train"; SC = ["S1", "S2", "S2b", "S3", "S4", "S4b", "S5a", "S5b", "S5c", "S5d", "S5e", "S5f", "S6a", "S6b", "S6c"]; VARIES = {"S1", "S4", "S4b", "S5b", "S5e", "S6c"}
def gp(rng, blocks, P, size, L, kind):
    out = np.zeros(len(P))
    for i in blocks: K = corr(cdist(P[i], P[i]), L, kind); out[i] = np.linalg.cholesky(K + 1e-6 * np.eye(len(i))) @ rng.normal(size=len(i))
    return math.sqrt(size) * out
def simulate(sc, rng, W, mean_count, tau2, Ls, v0, om2, Lh):
    """Returns counts, true x (log expression), true log-variance field (deviation from its mean), true smooth mean."""
    P, bl, N = W["P"], W["geo"].blocks, W["N"]; C = len(P); s = np.zeros(C); h = np.zeros(C); e = None; lv = math.log(v0)
    if sc in ("S1", "S3", "S5a", "S5b", "S5c"): s = gp(rng, bl, P, tau2, Ls, "m32")
    if sc == "S5f": s = gp(rng, bl, P, tau2, Ls, "exp")
    if sc in ("S1", "S4", "S4b", "S5b"): h = gp(rng, bl, P, om2, Lh, "m32")
    if sc in ("S5d", "S5e"): b = np.sign(gp(rng, bl, P, 1, 800., "m32")); s, h = (b * math.sqrt(tau2), h) if sc == "S5d" else (s, b * math.sqrt(om2))
    v = np.exp(lv + h); z = rng.normal(size=C)
    if sc == "S2": e = np.zeros(C)
    elif sc in ("S5a", "S5b"): k = 1 / np.expm1(v); g = np.maximum(rng.gamma(k), 1e-12) / k; e = np.log(g)        # same mean and variance of the expression as the log-normal
    elif sc == "S5c": p = rng.uniform(.2, .8); e = np.where(rng.random(C) < p, 0.0, -3.0) + .2 * z; e -= e.mean()
    elif sc == "S6c": f = 1 / (1 + np.exp(-gp(rng, bl, P, 3., Lh, "m32"))); sub = rng.random(C) < f; e = sub * math.log(3) + math.sqrt(.1) * z; tv = f * (1 - f) * math.log(3)**2 + .1; h = np.log(tv); s = f * math.log(3); e = e - s
    else: e = np.sqrt(v) * z
    if sc == "S4b": e = e - v / 2
    x = s + e; x += math.log(mean_count) - math.log((N * np.exp(x)).mean())
    n = rng.poisson(N * np.exp(np.minimum(x, 0)))
    if sc == "S6a": n = n + rng.poisson(.1 * W["leak"] * mean_count * 10)                     # leak: number of touching cells of the source type; the source expresses 10x more
    if sc == "S6b": w = np.where(W["border"])[0]; w = rng.choice(w, min(len(w), int(.05 * C)), replace=False); x[w] += math.log(10); n[w] = rng.poisson(N[w] * np.exp(np.minimum(x[w], 0)))
    return n, x, h - h.mean(), s - s.mean()
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--types", default="Astro,L5 IT,Pvalb"); p.add_argument("--reps", type=int, default=60); p.add_argument("--scen", default=",".join(SC)); p.add_argument("--part", default="0/1"); p.add_argument("--slices", type=int, default=0); p.add_argument("--seed", type=int, default=0); p.add_argument("--save", action="store_true"); a = p.parse_args()
    os.makedirs(a.out, exist_ok=True); m = pd.read_parquet(f"{S}/input/meta.parquet"); b = pd.factorize(m.cell_section, sort=True)[0]; XY = m[["coord_X", "coord_Y"]].to_numpy(); W = {}
    for t in a.types.split(","):
        i = np.where((m.cell_class == t).to_numpy() & ((b % (33 // a.slices) == 0) if a.slices else True))[0]; src = {"Astro": "L5 IT", "L5 IT": "Oligo", "Pvalb": "L5 IT"}.get(t, "Astro"); leak = np.zeros(len(i)); d = np.full(len(i), 1e9)
        for u in np.unique(b[i]):
            q = np.where(b[i] == u)[0]; o = np.where((b == u) & (m.cell_class == src).to_numpy())[0]
            if len(o): tr = cKDTree(XY[o]); leak[q] = [len(r) for r in tr.query_ball_point(XY[i[q]], 15)]; d[q] = tr.query(XY[i[q]])[0]
        W[t] = dict(P=XY[i], geo=Geometry(XY[i], b[i]), N=m.N.to_numpy()[i].astype(float), leak=leak, border=d < np.quantile(d, .3), idx=i); W[t]["geo"].warm()
    def one(q):
        sc, t, r = q; rng = np.random.default_rng([a.seed, SC.index(sc), a.types.split(",").index(t), r]); w = W[t]; t0 = time.time()
        par = dict(mean_count=float(np.exp(rng.uniform(math.log(.1), math.log(10)))), tau2=float(np.exp(rng.uniform(math.log(.1), math.log(2)))), Ls=float(rng.choice([100., 200., 400., 800.])), v0=float(np.exp(rng.uniform(math.log(.1), math.log(1.5)))), om2=float(rng.choice([.1, .3, 1.])), Lh=float(rng.choice([200., 400., 800.])))
        n, x, h, s = simulate(sc, rng, w, **par); N = w["N"]; f = ladder(n, N, w["geo"]); o = dict(scenario=sc, type=t, rep=r, varies=sc in VARIES, realised=n.mean(), **{"true_" + k: v for k, v in par.items()})
        for M, z in f.items():
            st = stats(z, n, N); e, Se, l, Sl = state(z, len(n), True); u = st[:, 0]; sd = np.sqrt(st[:, 1])
            o.update({f"{M}_elbo": z["elbo"], f"{M}_v": math.exp(z["lv"]), f"{M}_tau2": z["tau2"], f"{M}_om2": z["om2"], f"{M}_Ls": z["Ls"], f"{M}_Lh": z["Lh"], f"{M}_conv": z["conv"], f"{M}_rmse_x": float(np.sqrt(((u - x)**2).mean())), f"{M}_err_rate": float((N * (st[:, 2] - np.exp(x))**2).mean() / np.exp(x).mean()), f"{M}_cover_x": float((np.abs(u - x) < 1.645 * sd).mean())})
            if M != "M1": sv = e - e.mean(); o[f"{M}_corr_s"] = float(np.corrcoef(sv, s)[0, 1]) if s.std() > 0 and sv.std() > 1e-9 else np.nan
            if M == "M3": o["lbf"] = z["lbf"]; lh = l; o["M3_corr_mean_var"] = float(np.corrcoef(e, l)[0, 1]) if e.std() > 1e-9 and l.std() > 1e-9 else np.nan; dv = lh - (h + math.log(par["v0"]) if sc in ("S1", "S4", "S4b", "S5b", "S5e", "S3", "S2b", "S5a", "S5d", "S5f") else lh); o.update(M3_corr_h=float(np.corrcoef(l, h)[0, 1]) if h.std() > 0 and l.std() > 1e-9 else np.nan, M3_sd_h=float(l.std()), true_sd_h=float(h.std()), M3_rmse_h=float(np.sqrt(((l - l.mean() - h)**2).mean())), M3_cover_h=float((np.abs(l - l.mean() - h) < 1.645 * np.sqrt(Sl)).mean()), M3_bias_lv=float(dv.mean()))
        o["seconds"] = time.time() - t0; return o, (n.astype(np.int32), x.astype(np.float32), h.astype(np.float32)) if a.save else None
    a0, b0 = map(int, a.part.split("/")); tasks = [(sc, t, r) for t in sorted(W, key=lambda t: -len(W[t]["P"])) for sc in a.scen.split(",") for r in range(a.reps)][a0::b0]; t0 = time.time(); R = []; keep = {}
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        for k, (o, d) in enumerate(pool.imap_unordered(one, tasks, 1)):
            R.append(o)
            if d: keep[f"{o['scenario']}|{o['type']}|{o['rep']}"] = d
            if k % 200 == 0: print(k, "/", len(tasks), f"{time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(R).to_parquet(f"{a.out}/sim_{a.seed}_{a0}.parquet"); print(f"done {time.time()-t0:.0f}s")
    if keep: import pickle; pickle.dump(keep, open(f"{a.out}/data_{a.seed}_{a0}.pkl", "wb"))
