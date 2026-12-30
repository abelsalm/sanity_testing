"""What do the neighbours alone expect for each cell? Current model (bayes.py, fast engine), not changed: we only record, for every kept draw, the prediction of the map WITHOUT the cell (EP cavity).
 usage: run_mean.py <mouse folder> <out folder> <cells|all> <pairs.csv: type,gene>      env PART=k/m, ROUNDS=warm,draws
 One file per pair: i (cells), mu (expected count), rel (squared relative error of mu), lr (log range), hid (hidden cell), n, N."""
import sys, os, time, math, numpy as np, pandas as pd; from multiprocessing import Pool
import bayes as B, fast
WARM, DRAWS = map(int, os.environ.get("ROUNDS", "80,160").split(",")); CAV, NEW = [], []
class Rec(fast.Fast):
    def polish(s, factor): super().polish(factor); CAV.append((s.field("mc"), s.field("Sc")))
    def new(s): m, S = super().new(); NEW.append((m, S)); return m, S
def expected(n, N, tis, seed, y=None, M=None):
    CAV.clear(); NEW.clear(); f = B.sample(n, N, tis, Engine=Rec, seed=seed, warm=WARM, draws=DRAWS, thin=max(DRAWS // 40, 1), **({} if y is None else dict(new=(y, M)))); A = B2 = 0; H = H2 = 0
    for k, (m, S) in enumerate(CAV):
        r = np.exp(np.minimum(m + S / 2, 20.)); q = n.sum() / (N * r).sum(); r = r * q; A = A + r; B2 = B2 + r * r * np.exp(np.minimum(S, 3.))      # the level of each draw is set so that expected and seen totals agree
        if y is not None: m, S = NEW[k]; r = q * np.exp(np.minimum(m + S / 2, 20.)); H = H + r; H2 = H2 + r * r * np.exp(np.minimum(S, 3.))
    K = len(CAV); A, B2 = A / K, B2 / K; out = dict(mu=N * A, rel=B2 / A**2 - 1, lr=f["lr"], trace=f["trace"])
    if y is not None: H, H2 = H / K, H2 / K; out.update(muh=M * H, relh=H2 / H**2 - 1)
    return out
def one(z):
    t, g = z; f = f"{out}/{t.replace('/', '-').replace(' ', '_')}__{g}.npz"
    if os.path.exists(f): return 0.
    try:
        t0 = time.time(); W = T[t]; i, j = W["i"], W["j"]; G = genes.index(g); n = C[i, G].astype(int); kw = dict(y=C[j, G].astype(int), M=NT[j]) if len(j) else {}; e = expected(n, NT[i], W["tis"], G, **kw); L = e["lr"]; I = i; h = np.zeros(len(i), bool)
        if len(j):
            from scipy.spatial import cKDTree
            Lh = np.zeros(len(j))
            for u in np.unique(sec[j]):
                a, b = np.where(sec[i] == u)[0], np.where(sec[j] == u)[0]; Lh[b] = L[a[cKDTree(XY[i[a]]).query(XY[j[b]])[1]]] if len(a) else L.mean()
            I = np.r_[i, j]; h = np.r_[h, np.ones(len(j), bool)]; L = np.r_[L, Lh]; e["mu"] = np.r_[e["mu"], e["muh"]]; e["rel"] = np.r_[e["rel"], e["relh"]]
        np.savez(f + ".tmp.npz", i=I.astype(np.int32), mu=e["mu"].astype(np.float32), rel=e["rel"].astype(np.float32), lr=L.astype(np.float32), hid=h, trace=e["trace"]); os.rename(f + ".tmp.npz", f); return time.time() - t0
    except Exception as x: print("FAILED", z, repr(x), flush=True); return 0.
if __name__ == "__main__":
    src, out, task, pf = sys.argv[1:5]; os.makedirs(out, exist_ok=True); genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy", mmap_mode="r"); NT = np.asarray(C.sum(1)).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; lab = meta.cell_class.to_numpy(); hid = np.random.default_rng(11).random(len(NT)) < .1 if task == "cells" else np.zeros(len(NT), bool)
    J = [(t, g) for t, g in pd.read_csv(pf)[["type", "gene"]].itertuples(index=False) if (lab == t).sum() > 100 and C[lab == t, genes.index(g)].sum() >= 20]; T = {}
    for t in {t for t, _ in J}: i, j = np.where((lab == t) & ~hid)[0], np.where((lab == t) & hid)[0]; T[t] = dict(i=i, j=j)
    J = sorted(J, key=lambda z: -len(T[z[0]]["i"])); k, m = map(int, os.environ.get("PART", "0/1").split("/")); J = J[k::m]
    for t in {t for t, _ in J}: W = T[t]; i, j = W["i"], W["j"]; W["tis"] = B.Tissue(XY[i], sec[i], *((XY[j], sec[j]) if len(j) else (None, None)))
    t0 = time.time(); print(len(J), "pairs", flush=True); S = []
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p:
        for u, s in enumerate(p.imap_unordered(one, J, 1)): S.append(s); print(u + 1, f"{time.time() - t0:.0f}s", flush=True) if u % 50 == 49 else None
    print(f"done {time.time() - t0:.0f}s longest {max(S):.0f}s cpu {sum(S) / 3600:.1f}h")
