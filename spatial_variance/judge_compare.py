"""Our final model against Sanity, NoVaTeST and naive methods (rules in PREREGISTRATION.md). usage: judge_compare.py <comparison folder>   -> judge.json
 Positive difference = our model gives more chance to the hidden counts. 95% interval: slices drawn again 2000 times."""
import sys, glob, os, json, numpy as np, pandas as pd; pd.set_option("display.width", 230); O = sys.argv[1]; R = "/data-master/runs/"; k = ["type", "gene"]; out = {}
rd = lambda f: pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(f))], ignore_index=True)
FB = {("mouse2", t): R + "2026-12-26-mouse2/scores" for t in ("cells", "patch")} | {("mouse1", t): R + "2026-12-26-fast-inference/mouse1" for t in ("cells", "patch")} | {(m, "half"): f"{O}/half_{m}" for m in ("mouse1", "mouse2")}
REF = {"mouse1": R + "2026-12-25-smooth-mixture/mouse1", "mouse2": R + "2026-12-26-mouse2/baselines/m1"}
if len(sys.argv) > 2: FB["mouse1", "patch"] = FB["mouse1", "cells"] = R + "2026-12-25-full-bayes/mouse1/scores"
for m in ("mouse2", "mouse1"):
    for t in ("cells", "patch", "half"):
        d = FB[m, t]; ff = glob.glob(f"{d}/slices_{t}_*.parquet")
        if not ff and (m, t) == ("mouse1", "patch"): d = R + "2026-12-25-full-bayes/mouse1/scores"; ff = glob.glob(f"{d}/slices_{t}_*.parquet")
        prev = t == "half" and (not ff or not glob.glob(f"{d}/{t}_*.parquet") or len(rd(f"{d}/{t}_*.parquet")) < 700)      # final model not finished: the earlier version (map + K chosen) stands in, and the output says so
        if prev: d = REF[m] if m == "mouse1" else f"{O}/base/m1_half_mouse2"; ff = glob.glob(f"{d}/slices_{t}_*.parquet")
        if not ff or not os.path.exists(f"{O}/base/{m}_{t}.parquet"): print("missing", m, t); continue
        F, f = rd(f"{d}/slices_{t}_*.parquet"), rd(f"{d}/{t}_*.parquet"); F, f = (x[x.model == ("M2K" if prev else "FB")].drop_duplicates(k).set_index(k) for x in (F, f)); b = [c for c in F if c[0] == "b" and c[1:].isdigit()]; B = pd.read_parquet(f"{O}/base/{m}_{t}.parquet"); r = f"{O}/base/m1_half_mouse2" if (m, t) == ("mouse2", "half") else REF[m]; M = rd(f"{r}/slices_{t}_*.parquet"); Mm = rd(f"{r}/{t}_*.parquet")
        S = {"FB": F[b]} | {n: x.set_index(k)[b] for n, x in B.groupby("model")} | {n: M[M.model == n].drop_duplicates(k).set_index(k)[b] for n in ("M1", "M1K", "M2K")}; i = S["FB"].index
        for x in S.values(): i = i.intersection(x.index)
        n = len(b); w = np.random.default_rng(0).multinomial(n, np.ones(n) / n, 2000); A = {q: x.loc[i].fillna(0).to_numpy(float) for q, x in S.items()}; f = f.loc[i]; T = B[B.model == "NB"].set_index(k).ntest.loc[i]; hi = f["mean"] >= 1; print(f"\n== {m} {t}{' (EARLIER VERSION of our model)' if prev else ''}: {len(i)} pairs, {T.sum()} hidden values, {hi.sum()} pairs with mean >= 1; our scores from {d.replace(R, '')}")
        E = B.pivot_table(index=k, columns="model", values="err").loc[i] if t == "half" else None; I = B.pivot_table(index=k, columns="model", values="in90").loc[i]
        if t == "half": E = E.join(Mm[Mm.model.isin(["M1", "M1K", "M2K"])].drop_duplicates(k + ["model"]).pivot_table(index=k, columns="model", values="err"))
        bins = pd.cut(f["mean"], [0, .1, 1, 3, 1e4], labels=["<.1", ".1-1", "1-3", ">3"]); rows = []
        for q in S:
            if q == "FB": rows.append(dict(model=q, diff=0, in90=f.in90[hi].mean() if "in90" in f else np.nan, err=1.)); continue
            v = A["FB"] - A[q]; p = v.sum(1); lo, up = np.quantile(w @ v.sum(0), [.025, .975]); o = dict(model=q, diff=p.sum(), lo=lo, up=up, per=p.sum() / T.sum(), better=(p > 0).mean(), clear=(p > 1).mean(), worse=(p < -1).mean(), without50=np.sort(p)[:-50].sum(), in90=I[q][hi].mean() if q in I else np.nan)
            if E is not None and q in E: o["err"] = (E[q] / f.err)[hi & (f.err > 0)].median()
            for c in bins.cat.categories: o[c] = p[(bins == c).to_numpy()].sum() / T[bins == c].sum()
            rows.append(o)
        z = pd.DataFrame(rows).set_index("model").sort_values("diff"); print(z.round(4).to_string()); print("pairs / hidden values by expression", {c: (int((bins == c).sum()), int(T[bins == c].sum())) for c in bins.cat.categories}); out[f"{m}_{t}"] = dict(prev=prev, n=len(i), values=int(T.sum()), hi=int(hi.sum()), table=json.loads(z.to_json(orient="index")))
        if "ess_tau" in f: e = f[["ess_tau", "ess_L", "ess_lp"]].min(axis=1); print("pairs with few effective draws", (e < 10).sum(), "| failed", int(f.failed.notna().sum()) if "failed" in f else 0)
json.dump(out, open(O + "/judge.json", "w"))
