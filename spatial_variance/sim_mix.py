"""Simulated genes with known truth on the REAL positions and cell totals of mouse 1 (types Astro, L5 IT, Pvalb).
usage: sim_mix.py <out.parquet> <seed> <reps> <scenarios>
 G1..G4  1 to 4 true Gaussians between cells + smooth map            FL  three Gaussians, NO map (does the model invent one?)
 ON      on/off cells + smooth map (off = 20 times less)             GA  gamma law + smooth map (a law that is not a sum of Gaussians on log expression)
 SB, SBON  map with sharp borders, one Gaussian / on-off cells       P   no biology at all: counting noise only
Methods: raw = log((n+.5)/N); knn = mean of the 20 nearest cells of the type; M1 = one Gaussian, no map (Sanity inside one type); M1K = K Gaussians, no map; M2 = map + one Gaussian; M2K = map + K chosen; M2_4 = map + 4."""
import sys, os, time, math, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from ladder import Geometry; from core import corr
from mixlaw import *
SC = ["G1", "G2", "G3", "G4", "FL", "ON", "GA", "SB", "SBON", "P"]; S = "/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train/input"; TY = ["Astro", "L5 IT", "Pvalb"]
def gp(rng, blocks, P, L, kind="m32"):
    o = np.zeros(len(P))
    for i in blocks: o[i] = np.linalg.cholesky(corr(cdist(P[i], P[i]), L, kind) + 1e-6 * np.eye(len(i))) @ rng.normal(size=len(i))
    return o
def make(sc, rng, W):
    P, geo, N = W["P"], W["geo"], W["N"]; C = len(P); u = lambda a, b: math.exp(rng.uniform(math.log(a), math.log(b))); q = dict(mean_count=u(.1, 30), tau2=u(.05, 1), L=float(rng.choice([100., 200., 400., 800.])), v=u(.04, .5)); K = {"G2": 2, "G3": 3, "G4": 4, "FL": 3, "ON": 2, "SBON": 2}.get(sc, 1)
    s = np.zeros(C) if sc in ("FL", "P") else math.sqrt(q["tau2"]) * (np.sign(gp(rng, geo.blocks, P, 800.)) if sc in ("SB", "SBON") else gp(rng, geo.blocks, P, q["L"])); w = np.ones(1)
    if K > 1: w = .08 + (1 - .08 * K) * rng.dirichlet(np.full(K, 2.)); a = np.r_[0, np.cumsum(rng.uniform(1, 2.5, K - 1))] if sc not in ("ON", "SBON") else np.r_[0, 3.]; v = q["v"] * np.exp(rng.uniform(-.7, .3, K)); k = rng.choice(K, C, p=w); e = a[k] + np.sqrt(v[k]) * rng.normal(size=C)
    elif sc == "GA": g = 1 / np.expm1(q["v"]); e = np.log(np.maximum(rng.gamma(g, size=C), 1e-9) / g)
    elif sc == "P": e = np.zeros(C)
    else: e = math.sqrt(q["v"]) * rng.normal(size=C)
    x = s + e; x += math.log(q["mean_count"]) - math.log((N * np.exp(x)).mean()); x = np.minimum(x, 0); return rng.poisson(N * np.exp(x)), x, s, K, q
def one(z):
    sc, t, r, seed = z; W = T[t]; rng = np.random.default_rng([seed, SC.index(sc), TY.index(t), r]); n, x, s, K, q = make(sc, rng, W); N = W["N"]; t0 = time.time(); R = []
    if n.sum() < 20: return R
    base = dict(scenario=sc, type=t, rep=r, true_K=K, realised=n.mean(), cells=len(n), **{"true_" + k: v for k, v in q.items()}); rate = np.exp(x); sc_ = s - s.mean()
    def add(m, xh, rh, u=None, sm=None, sv=None, **kw):
        o = dict(base, model=m, rmse_x=float(np.sqrt(((xh - x)**2).mean())), err_rate=float((N * (rh - rate)**2).mean() / rate.mean()), **kw)
        if u is not None: o["cover_x"] = float(((u > .05) & (u < .95)).mean())
        if sm is not None: d = sm - sm.mean() - sc_; o["rmse_s"] = float(np.sqrt((d**2).mean())); o["cover_s"] = float((np.abs(d) < 1.645 * np.sqrt(sv)).mean()); o["sd_map"] = float(sm.std())
        R.append(o)
    add("raw", np.log((n + .5) / N), n / N); nn = W["nn"]; w = nn >= 0; f = n.sum() / N.sum(); k_ = ((n[nn] * w).sum(1) + 1) / ((N[nn] * w).sum(1) + 1 / f); add("knn", np.log(k_), k_, sm=np.log(k_), sv=np.zeros(len(n)))
    laws, _, k0, _ = flat(n, N); z0 = np.zeros(len(n))
    for m, L in (("M1", laws[0]), ("M1K", laws[k0 - 1])): p = summary(n, N, z0, z0, L, x); add(m, p[0], p[2], p[4], z0, z0, K=len(L[0]))
    M, c = full(n, N, W["geo"], ks=(4,))
    for m, k in (("M2", 1), ("M2K", c["k"]), ("M2_4", 4)): g = M[k]; F = g["F"]; p = summary(n, N, *F.without_self(), g["law"], x); add(m, p[0], p[2], p[4], F.m, F.S, K=k, best=c["best"], tau2=g["tau2"], L=g["L"], conv=g["conv"], cut=g["cut"], ev=g["ev"], cvgain=c["cv"][k - 1] - c["cv"][0])
    for o in R: o["seconds"] = time.time() - t0
    return R
if __name__ == "__main__":
    out, seed, reps, sc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(","); m = pd.read_parquet(f"{S}/meta.parquet"); b = pd.factorize(m.cell_section, sort=True)[0]; XY = m[["coord_X", "coord_Y"]].to_numpy(); NT = np.load(f"{S}/counts.npy").sum(1).astype(float); T = {}
    for t in TY:
        i = np.where((m.cell_class == t).to_numpy())[0]; g = Geometry(XY[i], b[i]); [g.R(0, L) for L in LS]; nn = np.full((len(i), 20), -1)
        for a in g.blocks: k = min(21, len(a)); nn[a, :k - 1] = a[cKDTree(XY[i[a]]).query(XY[i[a]], k=k)[1].reshape(len(a), k)[:, 1:]]
        T[t] = dict(P=XY[i], geo=g, N=NT[i], nn=nn)
    J = [(s, t, r, seed) for t in ("Astro", "L5 IT", "Pvalb") for s in sc for r in range(reps)]; t0 = time.time()
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: R = sum(p.imap_unordered(one, J, 1), [])
    os.makedirs(os.path.dirname(out), exist_ok=True); pd.DataFrame(R).to_parquet(out); print(f"done {len(R)} rows {time.time()-t0:.0f}s")
