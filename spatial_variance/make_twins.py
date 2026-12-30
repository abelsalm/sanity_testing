"""Twins: fake copies of real pairs. Same cells, same fitted map, variance following ONLY the general trend (gamma law), nothing local. usage: make_twins.py <mouse folder> <means folder> <locvar folder> <out folder> <number>   env PART"""
import sys, os, numpy as np, pandas as pd; from multiprocessing import Pool; import run_mean as R, bayes as B; from scipy.spatial import cKDTree
def one(z):
    t, g = z; f0 = f"{t.replace('/', '-').replace(' ', '_')}__{g}.npz"; f = f"{out}/{f0}"
    if os.path.exists(f): return
    try:
        a, m = np.load(f"{means}/{f0}"), np.load(f"{loc}/maps/{f0}"); i, h = a["i"], a["hid"]; G = genes.index(g); rng = np.random.default_rng(G); mu = m["place_mu"].astype(float); c2 = np.maximum(m["place_ct"].astype(float), 1e-6); n = rng.poisson(mu * rng.gamma(1 / c2, c2)); N = NT[i] - C[i, G] + n; v = ~h; tis = B.Tissue(XY[i[v]], sec[i[v]], XY[i[h]], sec[i[h]]); e = R.expected(n[v].astype(int), N[v], tis, G, y=n[h].astype(int), M=N[h]); L = np.empty(len(i)); L[v] = e["lr"]
        for u in np.unique(sec[i[h]]): p, q = np.where(v & (sec[i] == u))[0], np.where(h & (sec[i] == u))[0]; L[q] = L[p[cKDTree(XY[i[p]]).query(XY[i[q]])[1]]] if len(p) else e["lr"].mean()
        A, r = np.empty(len(i)), np.empty(len(i)); A[v], A[h], r[v], r[h] = e["mu"], e["muh"], e["rel"], e["relh"]; np.savez(f, i=i, mu=A.astype(np.float32), rel=r.astype(np.float32), lr=L.astype(np.float32), hid=h, n=n)
    except Exception as x: print("FAILED", z, repr(x), flush=True)
if __name__ == "__main__":
    src, means, loc, out, k = sys.argv[1:6]; os.makedirs(out, exist_ok=True); genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy", mmap_mode="r"); NT = np.asarray(C.sum(1)).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]
    J = pd.read_csv("/data-master/runs/2026-12-30-local-variance/pairs.csv").iloc[:int(k)].sort_values("cells", ascending=False)[["type", "gene"]].values.tolist(); a, b = map(int, os.environ.get("PART", "0/1").split("/"))
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: p.map(one, J[a::b], 1)
    print("done", len(J[a::b]))
