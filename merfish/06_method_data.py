"""Numbers for the method page.  usage: 06_method_data.py RUN"""
import sys, os, json, numpy as np, pandas as pd
RUN = sys.argv[1]; S = f"{RUN}/report/method"; os.makedirs(S, exist_ok=True); out = {}
top = json.load(open(f"{RUN}/report/site/data/mouse1_train.json"))["sets"]["variable"]
for d in ["mouse1_train","mouse2_test"]:
    O = f"{RUN}/{d}"; t = pd.read_csv(f"{O}/tables/genes.csv").set_index("gene"); genes = open(f"{O}/input/genes.txt").read().split("\n")[:-1]
    C = np.load(f"{O}/input/counts.npy"); m = pd.read_parquet(f"{O}/input/meta.parquet"); N = m.N.to_numpy().astype(float)
    x = np.load(f"{O}/sanity_real/ltqs_posterior.npy", mmap_mode="r"); v = np.load(f"{O}/sanity_real/gene_variances.npy").ravel(); demo = {}
    for g in ["Cldn5","Cux2","Pdlim5","Gpc6"]:
        j = genes.index(g); q = np.asarray(x[j], float); r = q - v[j] * (C[:, j] - N * np.exp(q)); mm = float(np.median(r))
        y = np.full(len(q), mm)                                # solve x = m + v (n - N e^x) by Newton and compare with Sanity's output
        for _ in range(200): f = y - mm - v[j] * (C[:, j] - N * np.exp(y)); y = y - np.clip(f / (1 + v[j] * N * np.exp(y)), -2, 2)
        demo[g] = dict(m=mm, v=float(v[j]), max_err=float(np.abs(y - q).max()))
    red = 1 - t.mse_ratio_sanity / t.mse_ratio_raw; o = t.signal_to_noise > 1
    o2 = o & ~t.index.isin(top); tm = pd.read_csv(f"{O}/timing.tsv", sep="\t", keep_default_na=False); bt = pd.read_csv(f"{O}/tables/molecules_per_cell_type.csv").sort_values("median")
    z = C == 0; j = genes.index("Cldn5"); q = np.asarray(x[j], float); zz = z[:, j]
    out[d] = dict(summary=json.load(open(f"{O}/tables/summary.json")), timing=tm.to_dict("records"), demo=demo,
        error_reduction=dict(all=float(red.median()), top12=float(red[top].median()), top12_range=[float(red[top].min()), float(red[top].max())], other_s2n=float(red[o2].median()), s2n_low=float(red[~o].median())),
        wins=dict(raw=int((t.mse_ratio_sanity < t.mse_ratio_raw).sum()), mean=int((t.mse_ratio_sanity < 1).sum()), type=int((t.mse_ratio_sanity < t.mse_ratio_cell_type_mean).sum()), raw_worse_than_mean=int((t.mse_ratio_raw > 1).sum())),
        moran=dict(raw=float(t.moran_raw.median()), sanity=float(t.moran_sanity.median()), null=float(t.moran_null.median()), up=int((t.moran_sanity > t.moran_raw).sum())),
        eta=dict(raw=float(t.eta2_raw.median()), sanity=float(t.eta2_sanity.median()), up=int((t.eta2_sanity > t.eta2_raw).sum()), top_raw=float(t.eta2_raw[top].median()), top_sanity=float(t.eta2_sanity[top].median())),
        sd=dict(real=float(t.sd_denoised.median()), null=float(t.null_sd_denoised.median())), zero_share=[float(t.zero_share_of_variance.median()), float(t.zero_share_of_variance[top].median())],
        cldn5_zero=dict(per1000_lowN=float(1000*np.exp(np.median(q[zz & (N < 60)]))), per1000_highN=float(1000*np.exp(np.median(q[zz & (N > 900)])))),
        types=bt[["ct","cls","cells","median"]].to_dict("records"), genes=[[g, round(float(r.mse_ratio_raw), 3), round(float(r.mse_ratio_sanity), 3), round(float(r.variance), 2), round(float(r.signal_to_noise), 2)] for g, r in t.iterrows()])
json.dump(out, open(f"{S}/data.json", "w"))
for d, q in out.items(): print(d, json.dumps({k: w for k, w in q.items() if k not in ("types", "genes", "summary")}, indent=0))
