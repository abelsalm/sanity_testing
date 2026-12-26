"""The rule written before the results (PREREGISTRATION.md), on mouse 1. usage: judge_bayes.py <folder with FB scores> <folder of LOC> <folder of M1>
 Total score = sum of log p(hidden count). 95% interval: slices drawn again with replacement (2000 times)."""
import sys, glob, numpy as np, pandas as pd; pd.set_option("display.width", 200)
fb, loc, m1 = sys.argv[1:4]; k = ["type", "gene"]; b = [f"b{u}" for u in range(33)]; rng = np.random.default_rng(0)
get = lambda f, t: pd.concat([pd.read_parquet(x) for x in glob.glob(f"{f}/{t}_*.parquet")])
for task in ("cells", "patch"):
    S = {}; F = get(fb, "slices_" + task); assert not F.duplicated(k).any(); S["FB"] = F.set_index(k)[b]
    for f, ms in ((loc, ("M2K", "AVG", "LOC")), (m1, ("M1", "M1K"))): d = get(f, "slices_" + task); S.update({m: d[d.model == m].drop_duplicates(k).set_index(k)[b] for m in ms})
    s = get(fb, task); print(f"\n== {task}: {len(s)} random pairs asked, scored {len(F)}, failed {int(s.failed.notna().sum()) if 'failed' in s else 0}")
    idx = S["FB"].index
    for m in S: idx = idx.intersection(S[m].index)
    print("pairs present for every model:", len(idx)); A = {m: S[m].loc[idx].to_numpy(float) for m in S}; w = rng.multinomial(33, np.ones(33) / 33, 2000)
    def ci(x): v = x.sum(0); q = np.quantile(w @ v, [.025, .975]); return v.sum(), *q
    for a, c in (("LOC", "M1"), ("FB", "M1"), ("FB", "M2K"), ("FB", "AVG"), ("FB", "LOC")): print(f"{a} - {c}: %.0f [%.0f, %.0f]" % ci(A[a] - A[c]))
    g = (A["LOC"] - A["M1"]).sum(); lo = ci(A["FB"] - A["LOC"])[1]; print(f"RULE (c) {task}: lower end {lo:.0f} against limit {-.001 * g:.0f}:", "PASS" if lo > -.001 * g else "FAIL")
    q = s.set_index(k).loc[idx].copy(); q["d"] = (A["FB"] - A["LOC"]).sum(1); print("FB better than LOC in", (q.d > 0).mean().round(3), "of pairs; the 5 largest losses and gains:"); r = q.sort_values("d")[["mean", "cells", "tau", "om", "range_um", "ess_tau", "ess_lp", "d"]].round(2); print(pd.concat([r.head(5), r.tail(5)]).to_string())
    print(q.groupby(pd.cut(q["mean"], [0, .1, .3, 1, 3, 10, 1e4]), observed=True).agg(pairs=("d", "size"), d=("d", "sum"), better=("d", lambda x: (x > 0).mean())).round(2).to_string()); print("effective draws, median: tau %.0f, distance %.0f, probability %.0f; share of pairs below 10: %.2f" % (q.ess_tau.median(), q.ess_L.median(), q.ess_lp.median(), (q[["ess_tau", "ess_L", "ess_lp"]].min(axis=1) < 10).mean())); print("minutes per pair, median / max", (q.seconds.median() / 60).round(1), (q.seconds.max() / 60).round(1))
