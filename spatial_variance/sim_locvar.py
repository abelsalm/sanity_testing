"""Fake genes with known local variance, on real positions, sizes and other genes of mouse 1. usage: sim_locvar.py <out.parquet> <seed> <genes per scenario and type> [scenarios]"""
import sys, os, time, math, numpy as np, pandas as pd; from multiprocessing import Pool; from scipy.spatial.distance import cdist
import run_mean as R, bayes as B, locvar as V; SRC = "/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train"; TY = os.environ.get("TYPES", "Astro+L5 IT+Pvalb").split("+"); SC = ["P0", "TR", "OO", "SB", "LT", "LV", "SU", "MX", "ST"]
def gp(rng, W, L): o = np.zeros(len(W["i"])); [o.__setitem__(i, np.linalg.cholesky((lambda d: (1 + d) * np.exp(-d))(V.SQ3 * np.sqrt(D) / L) + 1e-6 * np.eye(len(i))) @ rng.normal(size=len(i))) for i, D in zip(W["tis"].idx, W["tis"].D2)]; return o
def make(sc, rng, W):
    """Returns counts, true relative variance c2 of the rate given the place (and the other genes for ST), true expected rate."""
    C = len(W["i"]); m = rng.choice([1., 3., 10., 30.]); N0 = W["N"]; s = .6 * gp(rng, W, rng.choice([200., 400., 800.])); z = rng.normal(size=C); ln = lambda c2: (lambda v: np.exp(np.sqrt(v) * z - v / 2))(np.log1p(c2)); sub = np.zeros(C, bool); extra = np.ones(C)
    if sc == "SB": q = gp(rng, W, 600.); s = np.where(q > np.quantile(q, .6), .6, -.6)
    if sc == "MX": s = .3 * s
    lam = np.exp(s); lam /= lam.mean(); c2 = np.zeros(C)
    if sc in ("TR", "SB"): c2[:] = .16; e = ln(c2)
    elif sc == "LT": c2 = .25 * lam**-.8; e = ln(c2)
    elif sc == "LV": c2 = np.minimum(.12 * np.exp(1.1 * gp(rng, W, rng.choice([400., 800.]))), 2.); e = ln(c2)
    elif sc in ("OO", "MX"): p = np.full(C, .5) if sc == "OO" else 1 / (1 + np.exp(-1.3 * gp(rng, W, 600.))); lo = .1; on = rng.random(C) < p; r = np.where(on, 1., lo); mr = p + (1 - p) * lo; vr = p * (1 - p) * (1 - lo)**2; e = r / mr; c2 = vr / mr**2
    elif sc == "SU": q = gp(rng, W, 600.); sub = q > np.quantile(q, .75); c2 = np.where(sub, 0., .09); e = ln(c2)
    elif sc == "ST": f = W["F"][1][0][:, -1]; f = (f - f.mean()) / f.std(); extra = np.exp(.45 * f); extra /= extra.mean(); c2[:] = .04; e = ln(c2)
    else: e = np.ones(C)
    r = m / N0.mean() * lam * extra; mu = N0 * r * e; n = rng.poisson(mu)
    if sub.any(): k = mu / .4; f = np.floor(k); n = np.where(sub, rng.binomial((f + (rng.random(C) < k - f)).astype(int), .4), n)
    return n, c2, sub, m * lam * extra, m
def one(z):
    sc, t, r = z; W = T[t]; rng = np.random.default_rng([SEED, SC.index(sc), TY.index(t), r])
    try:
        t0 = time.time(); n, c2, sub, lt, m = make(sc, rng, W); N = W["N"] + n; e = R.expected(n, N, W["tis"], r); out = []; keep = None
        for nm, F in (("place", None), ("alike", W["F"][1][r % 10])):
            o = V.measure(n, N, e["mu"], e["rel"], e["lr"], W["P"], W["sec"], F); ct = np.where(sub, -.4 / o.mt, c2); pt = np.where(sub, .6, 1 + c2 * o.mt); d = 1.645 * o.se; up = o.p + 1.96 * o.se * o.mt; g = np.corrcoef(np.log(o.p), np.log(pt))[0, 1] if pt.std() > 1e-9 and o.p.std() > 1e-9 else np.nan
            out.append(dict(scenario=sc, type=t, rep=r, how=nm, m=m, cover=((ct > o.c - d) & (ct < o.c + d)).mean(), c2_true=ct.mean(), c2_est=o.c.mean(), phi_true=pt.mean(), phi_est=o.p.mean(), corr_phi=g, corr_c=np.corrcoef(o.c, ct)[0, 1] if ct.std() > 1e-9 and o.c.std() > 1e-9 else np.nan, rmse=np.sqrt(((np.log(o.p) - np.log(pt))**2).mean()), below=(up < 1).mean(), below_in=(up[sub] < 1).mean() if sub.any() else np.nan, below_out=(up[~sub] < 1).mean(), phi_in=np.median(o.p[sub]) if sub.any() else np.nan, p=o.pt[0], z=o.pt[1], f=o.f, k0=o.k0, gain=o.gain, b=o.tr["b"], c2_flat=o.tr["c2"], phi_flat=o.tr["phi"], sd_c=np.log(np.maximum(o.c, 1e-3)).std(), mean_err=np.sqrt(((np.log(o.mt / o.mt.mean()) - np.log(lt / lt.mean()))**2).mean()), seconds=time.time() - t0))
        if KEEP: np.savez_compressed(f"{KEEP}/{sc}_{t.replace(' ', '_')}_{r}.npz", n=n, N=N, mu=e["mu"], rel=e["rel"], lr=e["lr"], c2=c2, sub=sub, lt=lt)
        return out
    except Exception as x: print("FAILED", z, repr(x), flush=True); return []
if __name__ == "__main__":
    outf, SEED, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); SCN = sys.argv[4].split(",") if len(sys.argv) > 4 else SC; KEEP = outf.replace(".parquet", "_genes"); os.makedirs(KEEP, exist_ok=True); meta = pd.read_parquet(f"{SRC}/input/meta.parquet"); C = np.load(f"{SRC}/input/counts.npy"); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; T = {}; t0 = time.time()
    for t in TY: i = np.where((meta.cell_class == t).to_numpy())[0]; X = C[i]; N = X.sum(1).astype(float); T[t] = dict(i=i, P=XY[i], sec=sec[i], N=N, tis=B.Tissue(XY[i], sec[i]), F=V.patterns(X, N, sec[i]))
    J = [(s, t, r) for t in sorted(TY, key=lambda t: -len(T[t]["i"])) for s in SCN for r in range(reps)]; print(len(J), "genes, ready", round(time.time() - t0), flush=True)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: d = pd.DataFrame(sum(p.imap_unordered(one, J, 1), []))
    d.to_parquet(outf); pd.set_option("display.width", 250); print(f"done {time.time() - t0:.0f}s, longest {d.seconds.max():.0f}s"); d["local"] = d.p < .05; print(d.groupby(["how", "scenario"])[["cover", "phi_true", "phi_est", "corr_phi", "corr_c", "rmse", "below", "below_in", "below_out", "phi_in", "local", "z", "gain", "b", "mean_err"]].mean().round(3).to_string())
