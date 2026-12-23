import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/data-master/runs/2026-12-23-spatial-prior-check"; MM = [("mouse1_train", "Mouse 1", "#2a78d6"), ("mouse2_test", "Mouse 2", "#1baf7a")]
top = ["Cldn5","Flt1","Igf2","Sox10","Opalin","Unc5b","Cspg4","Bgn","Plekhg3","Vtn","Enpp6","Cd14"]; F = "type+space+cell, >20um"
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8)); plt.rcParams["font.size"] = 10; rr = []
for m, n, col in MM:
    g = pd.read_csv(f"{O}/tables/{m}/spatial_covariance.csv").set_index("gene"); mid = [int(c[5:]) for c in g if c.startswith("same_")]
    ax[0].plot(mid, [np.median(g[f"same_{d}"] / g.var_within) for d in mid], "-o", color=col, label=f"{n}, same type"); ax[0].plot(mid, [np.median(g[f"cross_{d}"] / g.var_within) for d in mid], "--o", mfc="w", color=col, label=f"{n}, different types")
    e = pd.read_csv(f"{O}/tables/{m}/heldout_true_error.csv", index_col=0); r = e.div(e.Sanity, axis=0); rr.append((n, col, r)); q = e.div(e["type+cell"], axis=0); q["share45"] = g.same_45 / g.var_within
    print(n, "relative to Sanity, medians:", r.median().round(3).to_dict()); print(" top12:", r.loc[top].median().round(3).to_dict()); print(" gain of space over type+cell, >20um:", q.sort_values(F)[[F, "shuffled", "space only", "share45"]].head(15).round(2).to_string())
    print(" gain>10%:", (q[F] < .9).sum(), " space beats shuffled:", (q[F] < q.shuffled).sum(), " Otof/Cux2/Rspo1/Gfap:", q[F].reindex(["Otof", "Cux2", "Rspo1", "Gfap"]).round(2).to_dict())
ax[0].axvspan(6, 20, color="#e34948", alpha=.1, lw=0); ax[0].text(6.5, .27, "molecules\nmay leak\nbetween\ncells", fontsize=8, color="#444"); ax[0].set(xscale="log", xlabel="distance between the two cells (µm)", ylabel="similarity (1 = identical, 0 = unrelated)", title="1. Within a type, near cells are alike", xlim=(6, 4000), ylim=(-.02, None)); ax[0].legend(frameon=False, fontsize=8)
names = [("Sanity", "Sanity today"), ("cell (no type)", "linear Sanity-like, no type"), ("space only", "type + space only"), ("type+cell", "type + own variation"), ("shuffled", "type + own + shuffled space"), (F, "type + own + space")]
for k, (c, lab) in enumerate(names):
    for j, (n, col, r) in enumerate(rr): v = r[c].median(); ax[1].barh(k + (j - .5) * .38, v, .34, color=col, label=n if k == 0 else None); ax[1].text(v + .01, k + (j - .5) * .38, f"{v:.2f}", va="center", fontsize=8)
ax[1].set_yticks(range(len(names)), [l for _, l in names]); ax[1].invert_yaxis(); ax[1].set(xlim=(0, 1.15), xlabel="error on hidden molecules, relative to Sanity (median gene)", title="2. Cell type helps most, space adds to it")
for (m, n, col) in MM:
    d = pd.read_csv(f"{O}/tables/{m}/direction.csv").groupby("from_um")[["across", "along"]].median(); x = np.sqrt(d.index.to_numpy(float) * (d.index.to_numpy(float) * 2)); ax[2].plot(x, d.along, "-o", color=col, label=f"{n}, along the layer"); ax[2].plot(x, d.across, ":o", mfc="w", color=col, label=f"{n}, across layers")
ax[2].set(xscale="log", xlabel="distance between the two cells (µm)", ylabel="similarity", title="3. Neurons: along vs across layers"); ax[2].legend(frameon=False, fontsize=8); ax[2].axhline(0, color="#aaa", lw=.8)
ax[0].set_xticks([10, 100, 1000], ["10", "100", "1000"]); ax[2].set_xticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"]); ax[2].minorticks_off()
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(f"{O}/figures/spatial_prior_check.png", dpi=140)
