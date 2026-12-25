"""Is 'v varies' only a changing mix of hidden subtypes? usage: subtypes.py <src> <folder with cells_0.parquet> <n subgroups> [max pairs, for a quick test]
For every called gene: split the cell type into subgroups with all OTHER genes (the tested gene is excluded, so no circularity), give each subgroup its own average level
of the tested gene (learned on visible cells only), and refit. If v no longer varies, the variation was explained by cell composition.
Noisy genes make imperfect subgroups, so the share explained is a lower bound. Same hidden cells as run_real.py."""
import sys, os, time; SRC, F, KMAX = sys.argv[1], sys.argv[2], int(sys.argv[3]); LIM = int(sys.argv[4]) if len(sys.argv) > 4 else 0
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from ladder import *
genes = open(f"{SRC}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{SRC}/input/meta.parquet"); Cn = np.load(f"{SRC}/input/counts.npy"); NT = Cn.sum(1).astype(float); hidden = np.random.default_rng(11).random(len(meta)) < .1; b = pd.factorize(meta.cell_section, sort=True)[0]; XY = meta[["coord_X", "coord_Y"]].to_numpy()
d = pd.read_parquet(f"{F}/cells_0.parquet"); w = d.pivot_table(index=["type", "gene"], columns="model", values="score"); lb = d[d.model == "M3"].set_index(["type", "gene"]).lbf; rs = np.random.default_rng(0); call = lb.index[lb > 1]; rest = lb.index[lb <= 1]; Q = [(*k, True) for k in call] + [(*rest[i], False) for i in rs.choice(len(rest), 200, False)]
if LIM: Q = [Q[i] for i in rs.choice(len(Q), LIM, False)]
size = meta.cell_class.value_counts(); Q = sorted(Q, key=lambda q: -size[q[0]]); T = {}
for t in {q[0] for q in Q}:
    i = np.where((meta.cell_class == t).to_numpy())[0]; h = hidden[i]; T[t] = dict(i=i[~h], j=i[h], geo=Geometry(XY[i[~h]], b[i[~h]], XY[i[h]], b[i[h]])); T[t]["geo"].warm()
def one(q):
    t, gn, called = q; e = T[t]; i, j = e["i"], e["j"]; g = genes.index(gn); o = np.delete(np.arange(len(genes)), g); f = lambda c: np.log1p(Cn[c][:, o] / np.maximum(NT[c] - Cn[c, g], 1)[:, None] * 200.)
    A, B = f(i), f(j); ok = A.std(0) > 0; mu, sd = A[:, ok].mean(0), A[:, ok].std(0); A, B = (A[:, ok] - mu) / sd, (B[:, ok] - mu) / sd; pc = PCA(min(15, len(i) - 1), random_state=0).fit(A); K = max(2, min(KMAX, len(i) // 150)); km = KMeans(K, n_init=3, random_state=0).fit(pc.transform(A)); la, lc = km.labels_, km.predict(pc.transform(B))
    n = Cn[i, g].astype(float); r = n.sum() / NT[i].sum(); s = (np.bincount(la, n, K) + 5) / (np.bincount(la, NT[i], K) * r + 5); R = ladder(n, NT[i] * s[la], e["geo"]); nn = Cn[j, g]
    return dict(type=t, gene=gn, called=called, K=K, spread=float(np.log(s).std()), lbf_before=lb[(t, gn)], lbf_after=R["M3"]["lbf"], v_before=np.nan, v_after=math.exp(R["M2"]["lv"]), M1=w.M1[(t, gn)], M2=w.M2[(t, gn)], M3=w.M3[(t, gn)], **{m + "sub": score_cells(R[m], e["geo"], nn, NT[j] * s[lc]).sum() for m in ("M1", "M2", "M3")})
if __name__ == "__main__":
    t0 = time.time(); R = []
    with Pool(int(os.environ["SLURM_CPUS_PER_TASK"])) as p:
        for k, r in enumerate(p.imap_unordered(one, Q, 1)):
            R.append(r)
            if k % 100 == 0: print(k, "/", len(Q), f"{time.time()-t0:.0f}s", flush=True)
    R = pd.DataFrame(R); R.to_csv(f"{F}/subtypes_{KMAX}{'_test' if LIM else ''}.csv", index=False); R["still"] = R.lbf_after > 1; print(f"done {time.time()-t0:.0f}s"); print(R.groupby("called").agg(n=("still", "size"), varies_after=("still", "mean"), before=("lbf_before", "median"), after=("lbf_after", "median"), **{m: (m, "sum") for m in ("M1", "M2", "M3", "M1sub", "M2sub", "M3sub")}).round(2).to_string())
    c = R[R.called]; print("share of the evidence left (median over called):", (c.lbf_after.clip(lower=0) / c.lbf_before).median().round(2)); print(c.groupby("type").still.agg(["size", "mean"]).round(2).sort_values("size", ascending=False).head(12).T.to_string()); print(c.sort_values("lbf_before", ascending=False).head(20)[["type", "gene", "lbf_before", "lbf_after", "spread", "M2", "M3", "M2sub", "M3sub"]].round(1).to_string(index=False))
