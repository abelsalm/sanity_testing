"""2D against 3D on the atlas: 14 consecutive slices, same cells, same hidden cells, same 1 mm tiles.
 2D: cells of a tile share information within one slice.   3D+slice: half shared across slices, half specific to the slice (added after a smoke test on 6 Pvalb genes).   3D: also across slices (distance uses x, y and the slice position z).
usage: run_abc.py <abc folder> <out> [--types ..] [--ngenes 40] [--tile 1000]"""
import argparse, os, time, math, numpy as np, pandas as pd, scipy.sparse as sp
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
from ladder import *
import ladder as LD
p = argparse.ArgumentParser(); p.add_argument("src"); p.add_argument("out"); p.add_argument("--types", default="L2/3 IT CTX Glut,L4/5 IT CTX Glut,L6 CT CTX Glut,Astro-TE NN,Oligo NN,Pvalb Gaba"); p.add_argument("--ngenes", type=int, default=40); p.add_argument("--tile", type=float, default=1000.); p.add_argument("--models", default="M1,M2,M3"); p.add_argument("--maxcells", type=int, default=0); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
CPU = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)); m = pd.read_parquet(f"{a.src}/meta.parquet"); X = sp.load_npz(f"{a.src}/counts.npz").tocsc(); G = open(f"{a.src}/genes.txt").read().split("\n"); rng = np.random.default_rng(5); hidden = rng.random(len(m)) < .1
def cor(A, B, L, d):
    r = corr(cdist(A[:, :3], B[:, :3]), L, "m32")
    return r if d != "3D+slice" else .5 * r + .5 * r * (A[:, None, 3] == B[None, :, 3])      # half of the smooth variation is shared across slices, half belongs to the slice
types = a.types.split(","); XYZ = m[["x", "y", "z"]].to_numpy(); sec = pd.factorize(m.brain_section_label, sort=True)[0]; XYZS = np.c_[XYZ, sec]; tile = pd.factorize(pd.MultiIndex.from_arrays([np.floor(XYZ[:, 0] / a.tile), np.floor(XYZ[:, 1] / a.tile)]))[0]
# genes: per type, spread over the abundance range among genes with mean count > 0.2 (chosen without looking at space)
T = {}; t0 = time.time()
for t in types:
    i = np.where((m["sub"] == t).to_numpy())[0]; tr, te = i[~hidden[i]], i[hidden[i]]; mu = np.asarray(X[tr].mean(0)).ravel(); g = np.where(mu > .2)[0]; g = g[np.argsort(-mu[g])]; g = g[np.unique(np.linspace(0, len(g) - 1, min(a.ngenes, len(g))).astype(int))]; T[t] = dict(tr=tr, te=te, g=g)
    for d in ("2D", "3D", "3D+slice"):
        b = tile * 100 + sec if d == "2D" else tile; T[t][d] = Geometry(XYZS[tr], b[tr], XYZS[te], b[te]); geo = T[t][d]
        with ThreadPool(min(CPU, 40)) as tp:
            for w, L, k in [(0, L, None) for L in LS] + [(1, L, None) for L in LD.LHG if L not in LS]:
                q = tp.map(lambda P: basis(cor(P, P, L, d), geo.tol), geo.P); geo.cache[geo.key(w, L)] = [u for u, _ in q]; geo.nc[geo.key(w, L)] = [cor(pn, pp, L, d) @ v for pn, pp, (_, v) in zip(geo.Pn, geo.P, q)]
        print(t, d, "cells", len(tr), "blocks", len(geo.blocks), "largest", max(map(len, geo.blocks)), "patterns", {k[1]: int(np.mean([u.shape[1] for u in v])) for k, v in geo.cache.items()}, f"{time.time()-t0:.0f}s", flush=True)
N = m.N.to_numpy().astype(float)
def one(q):
    t, k, d = q; D = T[t]; j = D["g"][k]; n = np.asarray(X[:, [j]][D["tr"]].todense()).ravel(); y = np.asarray(X[:, [j]][D["te"]].todense()).ravel(); t1 = time.time(); f = ladder(n, N[D["tr"]], D[d], a.models.split(",")); R = []
    for M, r in f.items(): R.append(dict(type=t, gene=G[j], dim=d, model=M, mean_count=n.mean(), score=score_cells(r, D[d], y, N[D["te"]]).sum(), ntest=len(y), elbo=r["elbo"], lbf=r.get("lbf", np.nan), Ls=r["Ls"], Lh=r["Lh"], tau2=r["tau2"], om2=r["om2"], v=math.exp(r["lv"]), conv=r["conv"], seconds=time.time() - t1))
    return R
if __name__ == "__main__":
    tasks = [(t, k, d) for t in types for d in ("3D", "3D+slice", "2D") for k in range(len(T[t]["g"]))]; R = []
    with Pool(CPU) as pool:
        for z, r in enumerate(pool.imap_unordered(one, tasks, 1)):
            R += r
            if z % 100 == 0: print(z, "/", len(tasks), f"{time.time()-t0:.0f}s", flush=True); pd.DataFrame(R).to_parquet(f"{a.out}/abc.parquet")
    d = pd.DataFrame(R); d.to_parquet(f"{a.out}/abc.parquet"); p = d.pivot_table(index=["type", "gene"], columns=["dim", "model"], values="score"); print((p.sub(p["2D"]["M1"], axis=0)).groupby("type").sum().round(0).to_string()); print(f"done {time.time()-t0:.0f}s")
