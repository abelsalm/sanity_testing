"""Who are the cells of the low group? usage: groups.py <Sanity run folder> <folder with all_*.parquet and maps_*.npz> <out.csv>
For each type: genes with several Gaussians whose lowest one is a minority (<= 40% of the cells), mean > 1 molecule. r = probability that a cell is in that low group.
 ratio: variance over cells of 'number of genes in which the cell is low' / its value when cells are shuffled gene by gene inside groups of the same slice and similar total count. 1 = different cells for each gene.
 Then the 5% of cells that are low in most genes are compared with the others: total count, distance to the edge of their type, and whether another type's average profile explains their counts better than their own label."""
import sys, glob, numpy as np, pandas as pd
from scipy.spatial import cKDTree
src, F, out = sys.argv[1:4]; genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy").astype(float); N = C.sum(1); sec = pd.factorize(meta.cell_section)[0]; XY = meta[["coord_X", "coord_Y"]].to_numpy() + sec[:, None] * 1e6; cl = meta.cell_class.to_numpy(); TY = meta.cell_class.value_counts().index.tolist()
d = pd.concat(map(pd.read_parquet, glob.glob(f"{F}/all_*.parquet"))); d = d[d.model == "M2K"]; rng = np.random.default_rng(0); prof = np.stack([(C[cl == t].sum(0) + .5) / (N[cl == t].sum() + .5 * len(genes)) for t in TY]); best = np.empty(len(C), int); second = np.empty(len(C))
for a in range(0, len(C), 20000): l = C[a:a + 20000] @ np.log(prof).T; best[a:a + 20000] = l.argmax(1); own = l[np.arange(len(l)), [TY.index(t) for t in cl[a:a + 20000]]]; second[a:a + 20000] = (l.max(1) - own) / N[a:a + 20000]
R = []
for t in TY:
    q = d[(d.type == t) & (d.K > 1) & (d["mean"] > 1)]; lo = np.array([w[int(np.argmin(a))] for w, a in zip(q.w, q.a)]); q = q[lo <= .4] if len(q) else q; row = dict(type=t, cells=int((cl == t).sum()), genes_above_1=int(((d.type == t) & (d["mean"] > 1)).sum()), genes_used=len(q))
    if len(q) >= 5:
        z = np.load(f"{F}/maps_{t.replace('/', '-').replace(' ', '_')}.npz"); i = z["index"]; r = np.stack([z[g][9] for g in q.gene], 1).astype(float); s = r.sum(1); st = sec[i] * 10 + pd.qcut(N[i], 5, labels=False, duplicates="drop"); o = np.argsort(st, kind="stable"); null = []
        for _ in range(20):
            p = np.empty_like(r)
            for g in range(r.shape[1]): k = np.lexsort((rng.random(len(i)), st)); p[o, g] = r[k, g]
            null.append(p.sum(1).var())
        c = np.corrcoef(r.T); top = s >= np.quantile(s, .95); wrong = best[i] != TY.index(t); near, _ = cKDTree(XY[i]).query(XY[i], k=6)
        row.update(ratio=s.var() / np.mean(null), pair_corr=np.nanmean(c[np.triu_indices(len(c), 1)]), low_genes_top=s[top].mean() / len(q), low_genes_rest=s[~top].mean() / len(q), N_top=np.median(N[i][top]), N_rest=np.median(N[i][~top]), other_type_top=wrong[top].mean(), other_type_rest=wrong[~top].mean(), nn_top=np.median(near[top, 5]), nn_rest=np.median(near[~top, 5]))
        u = pd.Series(best[i][top & wrong]).value_counts(normalize=True).head(2); row["which"] = ", ".join(f"{TY[k]} {v:.0%}" for k, v in u.items())
    R.append(row)
R = pd.DataFrame(R); R.to_csv(out, index=False); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(R.round(2).to_string())
