"""Summary of one mouse. usage: summarise_real.py <folder with cells_0, cells_0_perslice, half_0, baselines (all .parquet)>
Gains are sums of log-probabilities (natural log). Interval: bootstrap over slices, all genes and types of a slice together."""
import sys, os, numpy as np, pandas as pd
F = sys.argv[1]; pd.set_option("display.width", 220); rng = np.random.default_rng(0)
def boot(x):  # x: total per slice
    b = x[rng.integers(0, len(x), (5000, len(x)))].sum(1); return f"{x.sum():12.0f}  [{np.quantile(b,.025):.0f}, {np.quantile(b,.975):.0f}]"
for task in ("cells", "half"):
    if not os.path.exists(f"{F}/{task}_0.parquet"): continue
    d = pd.read_parquet(f"{F}/{task}_0.parquet"); s = pd.read_parquet(f"{F}/{task}_0_perslice.parquet").set_index(["type", "gene", "model"]); w = d.pivot_table(index=["type", "gene"], columns="model", values="score"); P = {m: s.xs(m, level="model").sum().to_numpy() for m in ("M0", "M1", "M2", "M3")}
    use = P["M0"] != 0; nt = d[d.model == "M1"].ntest.sum(); print(f"\n== hidden {task}: {len(w)} gene x type pairs, {nt} hidden values, converged {d.conv.mean():.3f}")
    for a, b in (("M0", "M1"), ("M1", "M2"), ("M2", "M3")): g = w[b] - w[a]; print(f" {a}->{b}: gain {boot((P[b]-P[a])[use])}   better in {(g>0).sum()}/{len(g)} pairs, by more than 1: {(g>1).sum()}, worse by more than 1: {(g<-1).sum()}")
    m3 = d[d.model == "M3"].set_index(["type", "gene"]); call = m3.lbf > 1; g = (w.M3 - w.M2); print(" v varies (log BF > 1):", int(call.sum()), "of", len(call), "| gain M2->M3 in called pairs", round(g[call].sum()), "in the others", round(g[~call].sum()))
    print(pd.DataFrame(dict(pairs=call.groupby("type").size(), varies=call.groupby("type").mean().round(2), M1=(w.M1-w.M0).groupby("type").sum().round(), M2=(w.M2-w.M1).groupby("type").sum().round(), M3=g.groupby("type").sum().round())).sort_values("varies", ascending=False).to_string())
    print(" top gains M3:", [(k[0], k[1], round(v, 1), round(m3.lbf[k], 1)) for k, v in g.sort_values(ascending=False).head(15).items()]); print(" worst:", [(k[0], k[1], round(v, 1)) for k, v in g.sort_values().head(6).items()])
    if task == "half": e = d.pivot_table(index=["type", "gene"], columns="model", values="err"); r = e.div(e.M0, axis=0); print(" error to the true rate relative to M0, median:", r.median().round(3).to_dict())
    if task == "cells" and os.path.exists(f"{F}/baselines.parquet"):
        b = pd.read_parquet(f"{F}/baselines.parquet").pivot_table(index=["type", "gene"], columns="model", values="score"); j = w.join(b, how="inner"); n = nt / len(w) * len(j); print(" total log-probability relative to M1 (one lognormal per type), same cells:"); print((j.sub(j.M1, axis=0).sum()).round(0).sort_values().to_string()); print(" best method per pair:", j.idxmax(axis=1).value_counts().to_dict())
