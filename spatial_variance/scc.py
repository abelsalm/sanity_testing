"""The paper's carcinoma sample (patient 6, replicate 1, 3650 Visium spots; no cell types). usage: scc.py nova | ours [ngenes]
 nova: NoVaTeST (re-implementation) on every gene with two independent sets of 10 splits.   ours: ladder M1-M2-M3 on a spread of genes."""
import sys, os, time, math, numpy as np, pandas as pd
from multiprocessing import Pool
D = "/data-master/runs/2026-12-24-spatial-variance/novatest/scc/"; O = D + "scc.npz"
if not os.path.exists(O):
    d = pd.read_csv(D + "GSE144239_ST_Visium_counts.txt.gz", sep="\t", index_col=0, skiprows=[1, 2], low_memory=False); d = d.loc[:, d.columns.str.startswith("P6_") & d.columns.str.endswith("_1")]; bc = d.columns.str.replace("P6_", "").str.replace(r"_1$", "", regex=True)
    p = pd.read_csv(D + "GSM4565825_P6_rep1_tissue_positions_list.csv.gz", header=None, index_col=0); XY = p.loc[bc, [4, 5]].to_numpy(float); g = d.index.astype(str); C = d.to_numpy(float).T; ok = (C.sum(0) >= 3) & ~g.str.upper().str.startswith(("ERCC", "MT-")); np.savez_compressed(O, C=C[:, ok].astype(np.int32), XY=XY, genes=g[ok].to_numpy().astype(str), N=C.sum(1))
z = np.load(O); C, XY, G, N = z["C"].astype(float), z["XY"], z["genes"], z["N"]; from scipy.spatial import cKDTree
u = np.median(cKDTree(XY).query(XY, k=2)[0][:, 1]); XY = XY / u * 100       # spots of Visium are 100 um apart
print("spots, genes", C.shape, "(paper 3650, 15725); median molecules per spot", np.median(N), "neighbour distance", round(u, 1), "pixels = 100 um"); bl = [np.arange(len(N))]; t0 = time.time()
if sys.argv[1] == "nova":
    import novatest as nv
    Y = nv.stabilise(C); GR = [100., 200., 400., 800., 1600.]
    def f(s): return nv.split_once(Y, XY, bl, GR, np.random.default_rng(s))
    with Pool(20) as p: r = p.map(f, range(20), 1)
    o = pd.DataFrame(dict(gene=G, mean=C.mean(0)))
    for k in (0, 1): H, V = (np.array([q[w] for q in r[10*k:10*k+10]]) for w in (0, 1)); o[f"p{k}"], o[f"gain{k}"] = nv.pvalue(H, V); o[f"call{k}"] = (nv.bh(o[f"p{k}"].to_numpy()) < .05) & (o[f"gain{k}"] > 0)
    m, v, par = nv.full_maps(Y, XY, bl, GR); from scipy.stats import spearmanr; o["mean_var_rho"] = [spearmanr(m[:, j], v[:, j])[0] for j in range(len(G))]; o.to_csv(D + "nova.csv", index=False); print("noisy genes, two sets of splits:", o.call0.sum(), o.call1.sum(), "common", (o.call0 & o.call1).sum(), "(paper 771)", f"{time.time()-t0:.0f}s"); c = o[o.call0 & o.call1]; print("called genes: |rho(mean, noise)| median", c.mean_var_rho.abs().median().round(2), "share > .5:", (c.mean_var_rho.abs() > .5).mean().round(2))
else:
    from ladder import *
    from core import moments
    mu = C.mean(0); nv_ = pd.read_csv(D + "nova.csv"); rng = np.random.default_rng(0); hidden = rng.random(len(N)) < .1; both = np.where(nv_.call0 & nv_.call1 & (nv_["mean"] > .05))[0]; none = list(np.where((nv_["mean"] > .05) & ~nv_.call0 & ~nv_.call1)[0]); k = int(sys.argv[2]); A = rng.choice(both, min(k, len(both)), False); B = []      # same expression in both groups
    for j in A: q = int(np.argmin([abs(math.log(mu[i] / mu[j])) for i in none])); B.append(none.pop(q))
    print("called twice by NoVaTeST:", int((nv_.call0 & nv_.call1).sum()), "of which mean > 0.05:", len(both)); J = np.r_[A, B].astype(int); g = Geometry(XY[~hidden], np.zeros((~hidden).sum(), int), XY[hidden], np.zeros(hidden.sum(), int)); g.warm(); print("patterns", {a[1]: b[0].shape[1] for a, b in g.cache.items()}, f"{time.time()-t0:.0f}s", flush=True)
    def one(j): n = C[~hidden, j]; r = ladder(n, N[~hidden], g); return dict(gene=G[j], mean=mu[j], nova=bool(nv_.call0[j] and nv_.call1[j]), lbf=r["M3"]["lbf"], v=math.exp(r["M2"]["lv"]), tau2=r["M2"]["tau2"], Ls=r["M2"]["Ls"], om2=r["M3"]["om2"], **{m: score_cells(r[m], g, C[hidden, j], N[hidden]).sum() for m in ("M1", "M2", "M3")})
    with Pool(int(os.environ["SLURM_CPUS_PER_TASK"])) as p: R = pd.DataFrame(p.map(one, J, 1))
    R.to_csv(D + "ours_matched.csv", index=False); R["varies"] = R.lbf > 1; print(R.groupby("nova").agg(n=("lbf", "size"), varies=("varies", "mean"), mean=("mean", "median"), gain_space=("M2", lambda x: (x - R.M1[x.index]).sum()), gain_var=("M3", lambda x: (x - R.M2[x.index]).sum())).round(2).to_string(), f"{time.time()-t0:.0f}s")
