"""Summary of one mouse: gains per hidden-data test. usage: look_real.py <folder>. Sums of log p over all hidden values; intervals: bootstrap over slices."""
import sys, glob, os, numpy as np, pandas as pd
F = sys.argv[1]; rng = np.random.default_rng(0); pd.set_option("display.width", 220); ML = ["M0", "M0_4", "M1", "M1K", "M2", "M2K", "M2_4"]
def ci(x): b = x[rng.integers(0, len(x), (4000, len(x)))].sum(1); return f"{x.sum():11,.0f} [{np.quantile(b,.025):,.0f}, {np.quantile(b,.975):,.0f}]"
for task in ("cells", "patch", "half"):
    f = glob.glob(f"{F}/{task}_*.parquet")
    if not f: continue
    d = pd.concat(map(pd.read_parquet, f)); s = pd.concat(map(pd.read_parquet, glob.glob(f"{F}/slices_{task}_*.parquet"))).set_index(["type", "gene", "model"]); w = d[d.type != "POOL"].pivot_table(index=["type", "gene"], columns="model", values="score"); P = {m: x.droplevel("model").sum().to_numpy() for m, x in s.groupby(level="model")}
    print(f"\n== {task}: {len(w)} pairs, {d[d.model=='M1'].ntest.sum():,} hidden values, converged {d.conv.dropna().astype(float).mean():.4f}")
    if "M0" in P: print("  (pooled M0 uses all genes, also pairs under 20 molecules)", {m: round(P[m].sum()) for m in P})
    for a, b in (("M0", "M1"), ("M0", "M0_4"), ("M1", "M1K"), ("M1", "M2"), ("M1K", "M2K"), ("M2", "M2K"), ("M2K", "M2_4")):
        if a in P and b in P: g = (w[b] - w[a]) if a in w and b in w else None; print(f"  {a:>4} -> {b:<4} {ci(P[b] - P[a])}" + ("" if g is None else f"   pairs better by >1: {(g>1).sum()}, worse by >1: {(g<-1).sum()}"))
    q = d[d.model == "M2K"]; print("  K chosen:", q.K.value_counts().sort_index().to_dict(), "| by molecules per cell:", {str(k): v.round(2).to_dict() for k, v in q.groupby(pd.cut(q["mean"], [0, .3, 1, 3, 1000]), observed=True).K.apply(lambda x: x.value_counts(normalize=True).sort_index()).unstack(fill_value=0).T.items()})
    if task == "half": e = d.pivot_table(index=["type", "gene"], columns="model", values="err"); print("  error to the hidden half relative to M1, median:", e.div(e.M1, axis=0).median().round(3).to_dict(), "| sum over pairs weighted by mean:", (e.sum() / e.M1.sum()).round(3).to_dict())
    b = f"{F}/baselines{'_patch' if task == 'patch' else ''}.parquet"
    if os.path.exists(b) and task != "half": b = pd.read_parquet(b).pivot_table(index=["type", "gene"], columns="model", values="score"); j = w.join(b, how="inner"); D = j.sub(j.M1, axis=0); print(f"  against M1, {len(j)} shared pairs:\n", D.sum().sort_values().round().to_string()); print("  best method per pair:", D.drop(columns=["M2_4"]).idxmax(axis=1).value_counts().to_dict())
