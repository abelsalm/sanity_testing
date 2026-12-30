"""Verdict on the local variance (PREREGISTRATION.md, "Local variance, step 1"). usage: judge_locvar.py <run folder> <out.json>  -> reads real_mouse1, real_mouse2, twins_mouse1 (whatever exists)"""
import sys, os, json, numpy as np, pandas as pd; from scipy.stats import spearmanr
O, outf = sys.argv[1:3]; pd.set_option("display.width", 230); OUT = {}; K = ["type", "gene"]
def boot(M, R=2000):      # M: pairs x slices; slices drawn again
    n = M.shape[1]; w = np.random.default_rng(0).multinomial(n, np.ones(n) / n, R); v = w @ M.sum(0); return [float(M.sum()), *map(float, np.quantile(v, [.025, .975]))]
def ratio(d, c, R=2000):      # observed variance / Poisson of a set of hidden cells, one vote per molecule; pairs drawn again
    X = np.array(d[c].tolist(), float); X = X[X[:, 6] > 0]
    if len(X) < 3: return None
    f = lambda Y: ((Y[:, 0] - Y[:, 2]).sum() / Y[:, 1].sum()); r = np.random.default_rng(0); b = [f(X[r.integers(len(X), size=len(X))]) for _ in range(R)]; g = lambda Y: (Y[:, 4] - Y[:, 2]).sum() / Y[:, 1].sum(); q = (X[:, 0] - X[:, 2]) / X[:, 1]; p = (X[:, 4] - X[:, 2]) / X[:, 1]; k = X[:, 6] >= 20
    return dict(pairs=len(X), cells=int(X[:, 6].sum()), observed=float(f(X)), lo=float(np.quantile(b, .025)), hi=float(np.quantile(b, .975)), predicted=float(g(X)), med_obs=float(np.median(q[k])) if k.any() else None, med_pred=float(np.median(p[k])) if k.any() else None)
D = {}
for name in ("real_mouse1", "real_mouse2", "twins_mouse1"):
    f = f"{O}/{name}/pairs.parquet"
    if os.path.exists(f): D[name] = pd.read_parquet(f)
if "twins_mouse1" in D: a = D["twins_mouse1"][K].drop_duplicates(); D["same100_mouse1"] = D["real_mouse1"].merge(a, on=K)
for name, d0 in D.items():
    for how in ("alike", "place"):
        d = d0[d0.how == how]; S = {k: np.array([x[k] for x in d.by_slice]) for k in ("poisson", "phi", "c2", "trend", "local")}; o = dict(pairs=len(d), hidden=int(d.hid.sum()))
        for a, b, n in (("phi", "poisson", "ratio_over_poisson"), ("c2", "phi", "c2_over_ratio"), ("trend", "c2", "R1_trend_over_c2"), ("local", "trend", "R2_local_over_trend")): M = S[a] - S[b]; v = M.sum(1); o[n] = boot(M) + [float((v > 0).mean()), float((v > 1).mean()), float((v < -1).mean())]
        for lo, hi, n in ((.3, 1, "low"), (1, 3, "mid"), (3, 1e9, "high")): k = ((d["mean"] >= lo) & (d["mean"] < hi)).to_numpy(); o["R2_" + n] = boot((S["local"] - S["trend"])[k]) + [int(k.sum())]
        X = {c: np.array(d[c].tolist(), float) for c in ("tight", "middle", "loose")}; k = d.k0.replace(np.inf, 0).gt(0).to_numpy(); rel = lambda c, j: (X[c][k][:, 0].sum() if j else X[c][k][:, 4].sum()); o["R3"] = {c: dict(obs_vs_trend=float(np.mean(X[c][k][:, 0] / X[c][k][:, 5])), pred_vs_trend=float(np.mean(X[c][k][:, 4] / X[c][k][:, 5]))) for c in X} if k.any() else None
        o["R3_order"] = float((X["loose"][k][:, 0] / X["loose"][k][:, 5] > X["tight"][k][:, 0] / X["tight"][k][:, 5]).mean()) if k.any() else None; o["R4"] = {c: ratio(d, c) for c in ("sub", "psub", "low10", "high10")}
        o.update(local_p05=float((d.p < .05).mean()), local_p01=float((d.p < .01).mean()), chosen_local=float(k.mean()), below_cells=float(d.below.mean()), point_below=float(d.point_below.mean()), pairs_any_below=float((d.below > .01).mean()), phi_med=float(d.phi_med.median()), phi_q=[float(x) for x in d.phi_med.quantile([.05, .25, .5, .75, .95])], min_phi=float(d.phi_med.min()), b_med=float(d.b.median()), b_neg=float((d.b < 0).mean()), corr_level=float(d.corr_level.median()), f_counts=d.f[k].value_counts().to_dict(), L=float(d.L.median()), nb_weight=float((d.a12 + d.a40).median()), nb_over20=float(((d.a12 + d.a40) > .2).mean()), nb_over50=float(((d.a12 + d.a40) > .5).mean()), mean_gain=boot(np.array(d.mean_gain.tolist())), c2_med=float(d.c2.median()))
        OUT[f"{name}_{how}"] = o; print(f"\n== {name} {how}"); [print("  ", a, np.round(b, 3).tolist() if isinstance(b, list) else b) for a, b in o.items()]
if "real_mouse2" in D:
    for how in ("alike", "place"):
        a, b = (D[m][D[m].how == how].set_index(K) for m in ("real_mouse1", "real_mouse2")); j = a.join(b, lsuffix="_1", rsuffix="_2", how="inner"); q = lambda x, y: float(spearmanr(x, y)[0]); r = dict(pairs=len(j), c2=q(j.c2_1, j.c2_2), phi=q(j.phi_med_1, j.phi_med_2), b=q(j.b_1, j.b_2), z=q(j.z_1, j.z_2), local_both=float(((j.p_1 < .05) & (j.p_2 < .05)).mean()), local_1=float((j.p_1 < .05).mean()), local_2=float((j.p_2 < .05).mean()), nb=q(j.a12_1 + j.a40_1, j.a12_2 + j.a40_2)); OUT["repeat_" + how] = r; print("repeat between mice", how, r)
json.dump(OUT, open(outf, "w"))
