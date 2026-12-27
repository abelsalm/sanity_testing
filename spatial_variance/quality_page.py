"""Numbers for the page that explains the quality tests. Made AFTER the mouse 2 verdict: exploratory, it changes no rule and no model.
 1. The gain of the new model over "one Gaussian, no map" (M1) mixes two things. Split with the saved models: M1K = several Gaussians, no map; M2 = map, one Gaussian; M2K = both.
 2. Would the models WITHOUT a map also pass the error-bar rule (88-92% of the hidden counts inside the central 90%)? If yes, the rule is necessary but not demanding.
 usage: quality_page.py <out folder>"""
import sys, glob, json, numpy as np, pandas as pd; from scipy.special import pdtr
O = sys.argv[1]; R = "/data-master/runs/"; k = ["type", "gene"]; rng = np.random.default_rng(0); out = {}
get = lambda f, t: pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(f"{R}{f}/{t}_*.parquet"))], ignore_index=True)
SRC = {"mouse2": ("2026-12-26-mouse2/scores", "2026-12-26-mouse2/baselines/loc", "2026-12-26-mouse2/baselines/m1"), "mouse1": ("2026-12-25-full-bayes/mouse1/scores", "2026-12-25-local-smoothness/mouse1/scale", "2026-12-25-smooth-mixture/mouse1")}
for mouse, (fb, loc, m1) in SRC.items():
    for task in ("cells", "patch"):
        F, L, M = (get(x, "slices_" + task) for x in (fb, loc, m1)); b = [c for c in F if c[0] == "b" and c[1:].isdigit()]; S = {"FB": F.set_index(k)[b], "LOC": L[L.model == "LOC"].drop_duplicates(k).set_index(k)[b]}; S.update({m: M[M.model == m].drop_duplicates(k).set_index(k)[b] for m in ("M1", "M1K", "M2", "M2K")}); i = S["FB"].index
        for m in S: i = i.intersection(S[m].index)
        A = {m: S[m].loc[i].to_numpy(float) for m in S}; n = len(b); w = np.random.default_rng(0).multinomial(n, np.ones(n) / n, 2000); s = get(fb, task).drop_duplicates(k).set_index(k).loc[i]; T = s.ntest.sum(); print(f"\n== {mouse} {task}: {len(i)} pairs, {T:.0f} hidden values")
        for a, c in (("M1K", "M1"), ("M2", "M1"), ("FB", "M1"), ("FB", "M1K"), ("FB", "M2"), ("M2K", "M1K"), ("FB", "M2K"), ("FB", "LOC")):
            v = A[a] - A[c]; q = np.quantile(w @ np.nansum(v, 0), [.025, .975]); p = np.nansum(v, 1); out[f"{mouse}_{task}_{a}_{c}"] = [float(p.sum()), *map(float, q), float((p > 0).mean())]; print(f"{c} -> {a}: {p.sum():.0f} [{q[0]:.0f}, {q[1]:.0f}]  per hidden value {p.sum() / T:.4f}, better in {(p > 0).mean():.2f} of pairs")
        out[f"{mouse}_{task}_n"] = [len(i), int(T)]
        d = pd.DataFrame({m: np.nansum(A[m], 1) for m in A}, index=i).join(s[[c for c in ("ntest", "mean", "in90") if c in s]]); d["ess"] = s[["ess_tau", "ess_L", "ess_lp"]].min(axis=1); d.to_csv(f"{O}/pairs_{mouse}_{task}.csv")
        if mouse == "mouse2": out[task + "_pit_FB"] = (lambda z: (z / z.sum(1, keepdims=True)).mean(0).tolist())(np.stack(s.pit[s["mean"] >= 1]).astype(float))
# 2. the same error-bar test for the models without a map, hidden cells and patches of mouse 2
from run_mix import patches
src = R + "2026-12-23-sanity-merfish-luna/mouse2_test"; genes = open(src + "/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(src + "/input/meta.parquet"); C = np.load(src + "/input/counts.npy"); NT = C.sum(1).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]
for task in ("cells", "patch"):
    hid = np.random.default_rng(11).random(len(NT)) < .1 if task == "cells" else patches(XY, sec); m = pd.read_parquet(f"{R}2026-12-26-mouse2/baselines/m1/{task}_ALL.parquet"); f = get("2026-12-26-mouse2/scores", task).set_index(k)
    for name in ("M1", "M1K"):
        r, pit = [], []
        for z in m[m.model == name].itertuples():
            if f.loc[(z.type, z.gene), "mean"] < 1: continue
            j = np.where((meta.cell_class == z.type).to_numpy() & hid)[0]; assert len(j) == z.ntest; y = C[j, genes.index(z.gene)].astype(float); q = rng.choice(len(z.w), (800, len(j)), p=np.asarray(z.w) / np.sum(z.w)); lam = NT[j] * np.exp(np.asarray(z.a)[q] + np.sqrt(np.asarray(z.v)[q]) * rng.normal(size=q.shape))
            lo = np.where(y > 0, pdtr(y - 1, lam), 0.).mean(0); u = lo + rng.random(len(y)) * (pdtr(y, lam).mean(0) - lo); r.append(((u > .05) & (u < .95)).mean()); pit.append(np.bincount((u * 20).astype(int).clip(0, 19), minlength=20) / len(u))
        r = np.array(r); out[f"{task}_in90_{name}"] = float(r.mean()); out[f"{task}_pit_{name}"] = np.mean(pit, 0).tolist(); print(f"{task} {name}: inside the central 90%: {r.mean():.4f} over {len(r)} pairs, sd between pairs {r.std():.3f}")
    print(task, "FB: %.4f, sd between pairs %.3f" % (f.in90[f["mean"] >= 1].mean(), f.in90[f["mean"] >= 1].std())); [print("  histogram (1 = perfect)", x, np.round(np.array(out[f"{task}_pit_{x}"]) * 20, 2).tolist()) for x in ("FB", "M1", "M1K")]
json.dump(out, open(O + "/numbers.json", "w"))
