"""Measures for ONE mouse after 02_run_sanity.sh. Writes OUT/tables/*.csv and summary.json.  usage: 03_analyze.py OUT"""
import sys, os, json, numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.special import xlogy
O = sys.argv[1]; os.makedirs(f"{O}/tables", exist_ok=True)
m = pd.read_parquet(f"{O}/input/meta.parquet"); genes = open(f"{O}/input/genes.txt").read().split("\n")[:-1]; G = len(genes)
C = np.load(f"{O}/input/counts.npy").astype(np.float64); A = np.load(f"{O}/input/half.npy").astype(np.float64); N = C.sum(1)
def load(k):
    d = f"{O}/sanity_{k}"; ids = open(f"{d}/geneID.txt").read().split("\n")[:-1]; assert ids == genes, k
    r = {f: np.load(f"{d}/{f}.npy") for f in ["ltqs_posterior","ltqs_posterior_error_bars","gene_means","gene_variances","gene_signal_to_noise"]}
    r["cells"] = np.loadtxt(f"{d}/cellID.txt", dtype=int); return r
R, H, Z = load("real"), load("half"), load("null")
assert (R["cells"] == np.arange(len(C))).all()
X = R["ltqs_posterior"].T.astype(np.float64)            # cells x genes, natural log of the fraction of the cell's molecules
v, s2n, mu = (R[k].ravel() for k in ["gene_variances","gene_signal_to_noise","gene_means"])
F = C / N[:, None]
t = pd.DataFrame(dict(gene=genes, total=C.sum(0).astype(int), mean_count=C.mean(0), frac_zero=(C == 0).mean(0), mean_ltq=mu, variance=v,
    signal_to_noise=s2n, sd_denoised=X.std(0), null_variance=Z["gene_variances"].ravel(), null_s2n=Z["gene_signal_to_noise"].ravel(), null_sd_denoised=Z["ltqs_posterior"].std(1)))

# --- held-out molecules: predict half B from half A
k = H["cells"]; a, b = A[k], (C - A)[k]; NA, NB = a.sum(1), b.sum(1); u = NB > 0; a, b, NA, NB, k = a[u], b[u], NA[u], NB[u], k[u]
fbar = a.sum(0) / a.sum()
xh = H["ltqs_posterior"].T[u].astype(np.float64)
ct = m.cell_class.to_numpy()[k]; P_ct = np.zeros_like(a)
for c in np.unique(ct): q = ct == c; P_ct[q] = a[q].sum(0) / a[q].sum()
preds = {"gene_mean": np.broadcast_to(fbar, a.shape), "raw": a / NA[:, None], "raw_pseudocount": (a + 10 * fbar) / (NA[:, None] + 10),
         "sanity": np.exp(xh),   # exp(x), NOT exp(x + e^2/2): see 04_check_heldout.py
          "cell_type_mean": np.maximum(P_ct, fbar * 1e-3)}
def mse(p): return ((b - NB[:, None] * p)**2 / NB[:, None]).mean(0)      # error on held-out counts, weighted by depth
def dev(p): q = NB[:, None] * p; return 2 * (xlogy(b, b / np.where(q > 0, q, 1)) - b + q).mean(0)
M = {n: mse(p) for n, p in preds.items()}; D = {n: dev(p) for n, p in preds.items() if n != "raw"}   # raw: predicted 0 but observed >0 gives an infinite deviance
for n in preds:
    if n != "gene_mean": t[f"mse_ratio_{n}"] = M[n] / M["gene_mean"]
    if n in D and n != "gene_mean": t[f"dev_expl_{n}"] = 1 - D[n] / D["gene_mean"]
del preds, P_ct, xh

# --- spatial coherence (Moran's I): correlation of a cell with the mean of its 10 nearest neighbours, within slices
xy = m[["coord_X","coord_Y"]].to_numpy(); sec = m.cell_section.to_numpy()
def moran(V):
    num, den = np.zeros(V.shape[1]), np.zeros(V.shape[1])
    for s, nb in NB_IDX.items():
        W = V[s_idx[s]]; W = W - W.mean(0); num += (W * W[nb].mean(1)).sum(0); den += (W**2).sum(0)
    return num / den
s_idx = {s: np.where(sec == s)[0] for s in np.unique(sec)}; NB_IDX = {s: cKDTree(xy[i]).query(xy[i], 11)[1][:, 1:] for s, i in s_idx.items()}
def eta2(V):
    g = pd.Series(m.cell_class).astype("category").cat.codes.to_numpy(); n = np.bincount(g); tot = ((V - V.mean(0))**2).sum(0)
    S = np.stack([V[g == i].mean(0) for i in range(len(n))]); return (n[:, None] * (S - V.mean(0))**2).sum(0) / tot
Zx = Z["ltqs_posterior"].T.astype(np.float64); L = np.log1p(F * np.median(N))
for n, V in {"raw": L, "sanity": X, "null": Zx}.items(): t[f"moran_{n}"] = moran(V); t[f"eta2_{n}"] = eta2(V)
lN = (np.log(N) - np.log(N).mean()) / np.log(N).std()
for n, V in {"raw": L, "sanity": X, "null": Zx}.items(): t[f"corr_depth_{n}"] = ((V - V.mean(0)) / V.std(0) * lN[:, None]).mean(0)
# how much of the total posterior mass still sums to one
summ = dict(cells=len(C), genes=G, median_N=float(np.median(N)), zero_frac=float((C == 0).mean()), sum_exp_x=[float(q) for q in np.percentile(np.exp(X).sum(1), [5, 50, 95])],
            moran_logN=float(moran(np.log(N)[:, None])[0]), eta2_logN=float(eta2(np.log(N)[:, None])[0]), genes_s2n_above_1=int((s2n > 1).sum()), null_s2n_max=float(t.null_s2n.max()))
# independent check: fluorescence of Gad1/Gad2 (never given to Sanity) against Slc32a1, another marker of the same inhibitory neurons
I = pd.read_parquet(f"{O}/input/intensity_genes.parquet"); j = genes.index("Slc32a1")
summ["spearman_Slc32a1"] = {g: dict(raw=float(pd.Series(F[:, j]).corr(I[g], method="spearman")), sanity=float(pd.Series(X[:, j]).corr(I[g], method="spearman"))) for g in ["Gad1","Gad2"]}
# in cells with 0 molecules of a gene, x can only depend on the total N_c: share of the spread of x that comes from these cells
z = C == 0; summ["zero_cells_spearman_x_vs_N_Cldn5"] = float(pd.Series(X[z[:, genes.index("Cldn5")], genes.index("Cldn5")]).corr(pd.Series(N[z[:, genes.index("Cldn5")]]), method="spearman"))
t["zero_share_of_variance"] = [np.var(X[z[:, i], i]) * z[:, i].mean() / np.var(X[:, i]) for i in range(G)]
t["rank"] = np.nan; ok = t.signal_to_noise > 1; t.loc[ok, "rank"] = t[ok].variance.rank(ascending=False)
t.sort_values("variance", ascending=False).to_csv(f"{O}/tables/genes.csv", index=False)
bt = pd.DataFrame(dict(ct=m.cell_class, cls=m["class"], N=N)).groupby(["cls","ct"]).N.agg(cells="size", median="median", q25=lambda q: q.quantile(.25), q75=lambda q: q.quantile(.75)).reset_index(); bt.to_csv(f"{O}/tables/molecules_per_cell_type.csv", index=False)
json.dump(summ, open(f"{O}/tables/summary.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(json.dumps(summ)); print(bt.sort_values("median").to_string(index=False))
print(t[ok].sort_values("rank").head(20)[["gene","total","frac_zero","mean_ltq","variance","signal_to_noise","mse_ratio_raw","mse_ratio_sanity","mse_ratio_cell_type_mean","zero_share_of_variance","moran_raw","moran_sanity","eta2_raw","eta2_sanity"]].round(3).to_string(index=False))
print("top variance but s2n<=1:", t[~ok].sort_values("variance", ascending=False).head(12)[["gene","total","variance","signal_to_noise"]].round(3).to_string(index=False))
q = [c for c in t if c.startswith(("mse_","dev_","moran","eta2","corr_depth","null","sd_")) or c in ("variance","signal_to_noise")]
print(t[q].quantile([.05,.25,.5,.75,.95]).T.round(4).to_string())
print("sanity beats raw (mse) in", (t.mse_ratio_sanity < t.mse_ratio_raw).sum(), "genes; beats gene mean", (t.mse_ratio_sanity < 1).sum(), "; beats pseudocount (dev)", (t.dev_expl_sanity > t.dev_expl_raw_pseudocount).sum(), "; beats type mean (dev)", (t.dev_expl_sanity > t.dev_expl_cell_type_mean).sum(), "of", G)
