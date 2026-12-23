"""Choose genes and slices, write the page data (RUN/report/site/data) and static figures (OUT/figures).  usage: 05_export.py RUN mouse_folder"""
import sys, os, json, base64, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
RUN, me = sys.argv[1:3]; O = f"{RUN}/{me}"; S = f"{RUN}/report/site/data"; os.makedirs(S, exist_ok=True); os.makedirs(f"{O}/figures", exist_ok=True)
T = {d: pd.read_csv(f"{RUN}/{d}/tables/genes.csv").set_index("gene") for d in ["mouse1_train","mouse2_test"]}
a, b = T.values(); b = b.loc[a.index]; ok = (a.signal_to_noise > 1) & (b.signal_to_noise > 1)
mr = (a["rank"] + b["rank"])[ok] / 2                              # the rank is computed in each mouse on its own, then averaged
top = mr.sort_values().index[:12].tolist(); rest = mr.index.difference(top)
spatial = ((a.moran_raw + b.moran_raw) / 2)[rest].sort_values(ascending=False).index[:4].tolist(); rest = rest.difference(spatial)
gain = (((a.mse_ratio_raw - a.mse_ratio_sanity) + (b.mse_ratio_raw - b.mse_ratio_sanity)) / 2)[rest].sort_values(ascending=False).index[:4].tolist()
sets = {"variable": top, "spatial": spatial, "gain": gain}; G = top + spatial + gain
genes = open(f"{O}/input/genes.txt").read().split("\n")[:-1]; J = [genes.index(g) for g in G]
m = pd.read_parquet(f"{O}/input/meta.parquet"); C = np.load(f"{O}/input/counts.npy"); N = m.N.to_numpy()
x = np.load(f"{O}/sanity_real/ltqs_posterior.npy", mmap_mode="r"); e = np.load(f"{O}/sanity_real/ltqs_posterior_error_bars.npy", mmap_mode="r")
n = m.groupby("cell_section").size(); big = sorted(n[n >= 3000].index, key=lambda s: int(re.search(r"slice(\d+)", s)[1]))
sl = [big[int(round(q * (len(big) - 1)))] for q in (0.08, 0.36, 0.64, 0.92)]
FAM = {"L2/3 IT":"#7cc5e8","L4/5 IT":"#3f9bd6","L5 IT":"#2468b4","L6 IT":"#1d3f8f","L6 IT Car3":"#5a6ee0","L5 ET":"#8d5bd0","L5/6 NP":"#c39be8","L6 CT":"#6a2c9c","L6b":"#b04fc4",
 "Pvalb":"#d92b3a","Sst":"#f2683c","Vip":"#f5a03a","Lamp5":"#e8508a","Sncg":"#a3123f","Astro":"#2f9e5b","Oligo":"#8fbf3f","OPC":"#17776b","Micro":"#5f6b73","PVM":"#9aa5ab","Endo":"#a8743a","Peri":"#d3ac6c","SMC":"#6f4a22","VLMC":"#c9b400"}
types = list(FAM); b64 = lambda v: base64.b64encode(v.tobytes()).decode()
idx = [np.where(m.cell_section == s)[0] for s in sl]; allc = np.concatenate(idx)
meta = dict(mouse=str(m.mouse.iloc[0]), cells=len(m), slices=[dict(id=s, sample=m.sample_id[i[0]], n=len(i)) for s, i in zip(sl, idx)], types=types, colors=list(FAM.values()), sets=sets,
   x=b64(np.round(m.coord_X.to_numpy()[allc]).astype("<i2")), y=b64(np.round(m.coord_Y.to_numpy()[allc]).astype("<i2")), t=b64(np.array([types.index(c) for c in m.cell_class.to_numpy()[allc]], "u1")),
   N=b64(N[allc].astype("<u2")), scale=b64(m.scale.to_numpy()[allc].astype("<f4")), genes={})
P1000 = np.log10(1000)
def rng(g, j): z = x[j] / np.log(10) + P1000; return [float(np.percentile(z, 5)), float(np.percentile(z, 99.5))]   # log10 molecules per 1,000, all cells of the mouse
for g, j in zip(G, J):
    r = T[me].loc[g]; meta["genes"][g] = dict(domain=rng(g, j), **{k: float(r[k]) for k in ["variance","signal_to_noise","frac_zero","rank","mse_ratio_raw","mse_ratio_sanity","moran_raw","moran_sanity","total"]})
    json.dump(dict(n=b64(C[allc, j].astype("<u2")), x=b64(np.round(np.asarray(x[j])[allc] * 1000).astype("<i2")), e=b64(np.round(np.asarray(e[j])[allc] * 1000).astype("<u2"))), open(f"{S}/{me}_{g}.json", "w"))
json.dump(meta, open(f"{S}/{me}.json", "w"))
cm = LinearSegmentedColormap.from_list("b", ["#dcecf8","#9ccbed","#4c9be0","#1c5cab","#0b2447"])
for g, j in zip(G, J):
    lo, hi = meta["genes"][g]["domain"]; fig, ax = plt.subplots(4, 4, figsize=(17, 16), layout="constrained")
    for r, (s, i) in enumerate(zip(sl, idx)):
        X, Y, c = m.coord_X.to_numpy()[i], m.coord_Y.to_numpy()[i], C[i, j].astype(float); z = c == 0; F = np.log10(np.where(z, 1, c) / N[i] * 1000); sx = np.asarray(x[j])[i] / np.log(10) + P1000
        for k in range(4): ax[r, k].set_aspect("equal"); ax[r, k].axis("off")
        ax[r, 0].scatter(X, Y, s=4, c=[FAM[q] for q in m.cell_class.to_numpy()[i]], lw=0); ax[r, 0].text(-.04, .5, s, transform=ax[r, 0].transAxes, fontsize=10, rotation=90, va='center', ha='right')
        for k, val in ((1, c), (2, F)):
            ax[r, k].scatter(X[z], Y[z], s=3, c="#e3e1dc", lw=0); o = np.where(~z)[0]; o = o[np.argsort(val[o])]
            h = ax[r, k].scatter(X[o], Y[o], s=4, c=val[o], cmap=cm, lw=0, vmin=1 if k == 1 else lo, vmax=max(2, np.percentile(C[C[:, j] > 0, j], 98)) if k == 1 else hi); plt.colorbar(h, ax=ax[r, k], shrink=.5)
        o = np.argsort(sx); h = ax[r, 3].scatter(X[o], Y[o], s=4, c=sx[o], cmap=cm, lw=0, vmin=lo, vmax=hi); plt.colorbar(h, ax=ax[r, 3], shrink=.5)
    for k, q in enumerate(["Cell type", "Raw count (grey = 0)", "Measured: log10 molecules per 1,000 (grey = 0)", "Sanity: log10 molecules per 1,000"]): ax[0, k].set_title(q, fontsize=11)
    fig.legend(handles=[plt.Line2D([], [], ls="", marker="o", ms=4, c=v, label=k) for k, v in FAM.items()], fontsize=9, ncol=12, loc="outside lower center", frameon=False)
    fig.suptitle(f"{g}, {meta['mouse']}", fontsize=15); fig.savefig(f"{O}/figures/{g}.png", dpi=95); plt.close(fig)
print(me, sets, sl); print("log-variance correlation between mice: all genes %.4f, s2n>1 %.4f" % (np.corrcoef(np.log(a.variance), np.log(b.variance))[0, 1], np.corrcoef(np.log(a.variance[ok]), np.log(b.variance[ok]))[0, 1]))
