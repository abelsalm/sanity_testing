"""Almost-silent pairs (< 0.1 molecule per cell): where can their few molecules come from? usage: rare2.py <Sanity run folder> <rare.csv>
Compares each such pair with the type where the gene is highest, and asks whether cells with >= 1 molecule sit closer to cells of strongly expressing types (distance < 15 um) than the other cells of the same type and slice."""
import sys, numpy as np, pandas as pd; from scipy.spatial import cKDTree
src, f = sys.argv[1:3]; d = pd.read_csv(f); G = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; m = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy"); XY = m[["coord_X", "coord_Y"]].to_numpy(); ty = m.cell_class.to_numpy(); sec = pd.factorize(m.cell_section)[0]; P = np.c_[XY, sec * 1e6]; TY = np.unique(ty); mean = pd.DataFrame([C[ty == t].mean(0) for t in TY], index=TY, columns=G)
q = d[d["mean"] < .1].copy(); q["ratio"] = [mean[g].max() / x for g, x in zip(q.gene, q["mean"])]; near = {}; tree = {t: cKDTree(P[ty == t]) for t in TY}
def close(t, g):      # odds ratio of having the gene when a strongly expressing cell (type mean >= 10 x) is within 15 um
    S = [u for u in TY if u != t and mean.loc[u, g] >= 10 * mean.loc[t, g]]
    if not S: return np.nan
    for u in S:
        if (t, u) not in near: near[t, u] = tree[u].query(P[ty == t], distance_upper_bound=15.)[0] < 15
    c = np.any([near[t, u] for u in S], 0); y = C[ty == t, G.index(g)] > 0; a, b, e, h = (y & c).sum() + .5, (y & ~c).sum() + .5, (~y & c).sum() + .5, (~y & ~c).sum() + .5; return a * h / b / e
q["near_or"] = [close(t, g) for t, g in zip(q.type, q.gene)]; q.to_csv(f.replace(".csv", "_low.csv"), index=False); r = q.p_noise < .025
print("pairs < .1 molecule per cell:", len(q), "| more than counting noise:", r.mean().round(3)); print("another type expresses it >= 10 times more: all", (q.ratio >= 10).mean().round(3), "| among pairs above noise", (q[r].ratio >= 10).mean().round(3), "| among the others", (q[~r].ratio >= 10).mean().round(3))
print("odds of seeing the gene next to a strong expresser (median, quartiles):", q.near_or.quantile([.25, .5, .75]).round(2).tolist(), "share > 1.5:", (q.near_or > 1.5).mean().round(3), "n", q.near_or.notna().sum()); print("largest count, quantiles:", q["max"].quantile([.1, .5, .9]).tolist())
