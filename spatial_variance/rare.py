"""Rare genes (kept on the side): what can the counts of one gene in one cell type tell us?  usage: rare.py <run folder with all_*.parquet and maps_*.npz> <Sanity run folder> <out.csv>
 known_cell  share of the variation between cells (log expression) that the counts of the cell itself + neighbours resolve: 1 - mean posterior variance / total variance. 0 = every cell gets the average, 1 = each cell is known
 known_map   same for the smooth map: variance of the estimated map / (that + its mean error variance)
 p_noise     could counting noise alone (map x type average, Poisson) give this much spread, sum((n - expected)^2 - n)? share of 400 simulated genes with at least as much. < .025 means real differences between cells
 p0          share of cells with zero molecules;   lod = expression (molecules per average cell) at which a cell shows at least one molecule 95% of the time: 3 molecules"""
import sys, glob, math, numpy as np, pandas as pd
rng = np.random.default_rng(3)
def noise(n, mu): f = lambda y: ((y - mu)**2 - y).sum(-1); o = f(n); s = np.concatenate([f(rng.poisson(mu, (40, len(mu)))) for _ in range(10)]); return (1 + (s >= o).sum()) / 401
run, src, out = sys.argv[1:4]; genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy"); N = C.sum(1).astype(float); R = []
law = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{run}/all_*.parquet")]); law = law[law.model == "M2K"].set_index(["type", "gene"])
def job(f):
    R = []; global rng; rng = np.random.default_rng(3)
    z = np.load(f); i = z["index"]; t = meta.cell_class.iloc[i[0]]
    for g in z.files:
        if g == "index" or (t, g) not in law.index: continue
        q = z[g][5:].astype(float); n = C[i, genes.index(g)].astype(float); m, sm, x, sx = q[:4]; L = law.loc[(t, g)]; w, a, v = (np.array(L[k]) for k in "wav"); vl = (w * (v + a * a)).sum() - (w * a).sum()**2; tot = x.var() + (sx**2).mean(); r = np.exp(m); r *= n.sum() / (N[i] * r).sum(); mu = N[i] * r
        R.append(dict(type=t, gene=g, cells=len(i), mean=n.mean(), total=n.sum(), p0=(n == 0).mean(), p0_poisson=np.exp(-mu).mean(), max=n.max(), K=len(w), known_cell=1 - (sx**2).mean() / tot, known_map=m.var() / (m.var() + (sm**2).mean()), var_law=vl, p_noise=noise(n, mu)))
    return R
from multiprocessing import Pool; import os
with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 4))) as p: R = sum(p.map(job, sorted(glob.glob(f'{run}/maps_*.npz')), 1), [])
d = pd.DataFrame(R); d.to_csv(out, index=False); pd.set_option("display.width", 200); b = pd.cut(d["mean"], [0, .03, .1, .3, 1, 3, 10, 1e4]); print(d.groupby(b, observed=True).agg(pairs=("gene", "size"), molecules=("total", "median"), zeros=("p0", "median"), zeros_if_Poisson=("p0_poisson", "median"), known_cell=("known_cell", "median"), known_map=("known_map", "median"), above_noise=("p_noise", lambda s: (s < .025).mean()), several=("K", lambda s: (s > 1).mean())).round(3).to_string())
