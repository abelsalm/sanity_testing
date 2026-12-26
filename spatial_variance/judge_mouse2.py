"""Mouse 2: the rules of PREREGISTRATION.md ("Mouse 2, the final test"), applied once. Written before any mouse 2 score was read.
 usage: judge_mouse2.py <FB scores> <LOC scores> <M1 scores> <mouse 1 FB> <mouse 1 LOC> <mouse 1 M1>
 Score = sum over hidden cells of log p(hidden count). Intervals: slices drawn again with replacement (2000 times)."""
import sys, glob, numpy as np, pandas as pd; from scipy.stats import spearmanr; pd.set_option("display.width", 220); k = ["type", "gene"]
get = lambda f, t: pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(f"{f}/{t}_*.parquet"))], ignore_index=True)
def load(fb, loc, m1, task):
    F = get(fb, "slices_" + task); assert not F.duplicated(k).any(); L, M = get(loc, "slices_" + task), get(m1, "slices_" + task); b = [c for c in F if c[0] == "b" and c[1:].isdigit()]
    S = {"FB": F.set_index(k)[b], "LOC": L[L.model == "LOC"].drop_duplicates(k).set_index(k)[b], "M1": M[M.model == "M1"].drop_duplicates(k).set_index(k)[b]}
    idx = S["FB"].index.intersection(S["LOC"].index).intersection(S["M1"].index); s = get(fb, task).drop_duplicates(k).set_index(k); return {m: S[m].loc[idx].to_numpy(float) for m in S}, s, idx
out = {}
for task in ("cells", "patch"):
    A, s, idx = load(*sys.argv[1:4], task); n = A["FB"].shape[1]; w = np.random.default_rng(0).multinomial(n, np.ones(n) / n, 2000); q = s.loc[idx]
    def ci(x): v = x.sum(0); r = np.quantile(w @ v, [.025, .975]); return v.sum(), *r
    print(f"\n== {task}: {n} slices, {len(s)} pairs run, failed {int(s.failed.notna().sum()) if 'failed' in s else 0}, scored by all three models {len(idx)}")
    for a, c in (("LOC", "M1"), ("FB", "M1"), ("FB", "LOC")): print(f"{a} - {c}: %.0f [%.0f, %.0f]" % ci(A[a] - A[c]))
    lo1, g, lo2 = ci(A["FB"] - A["M1"])[1], (A["LOC"] - A["M1"]).sum(), ci(A["FB"] - A["LOC"])[1]; print("RULE 1", task, "PASS" if lo1 > 0 else "FAIL"); print(f"RULE 2 {task}: lower end {lo2:.0f}, limit {-.001 * g:.0f}:", "PASS" if lo2 > -.001 * g else "FAIL")
    if "in90" in q:
        h = q["mean"] >= 1; v = q.in90[h].mean(); print(f"counts inside the central 90% of the predictions: {v:.4f} over {h.sum()} pairs with mean >= 1 (below {q.below[h].mean():.3f}, above {q.above[h].mean():.3f}); rare genes {q.in90[~h].mean():.4f} over {(~h).sum()}")
        if task == "cells": print("RULE 3", "PASS" if .88 <= v <= .92 else "FAIL")
    e = q[["ess_tau", "ess_L", "ess_lp"]].min(axis=1); print(f"pairs with fewer than 10 effective draws: {(e < 10).mean():.2f}")
    d = pd.DataFrame({m: A[m].sum(1) for m in A}, index=idx); d["ntest"] = q.ntest; out[task] = d; o, s1, i1 = load(*sys.argv[4:7], task); o = pd.DataFrame({m: o[m].sum(1) for m in o}, index=i1); o["ntest"] = s1.ntest.loc[i1]
    print("gain FB - M1 per hidden cell: mouse 2 %.4f, mouse 1 %.4f" % tuple((y.FB - y.M1).sum() / y.ntest.sum() for y in (d, o))); c = d.index.intersection(o.index); a, b = ((y.FB - y.M1).loc[c] / y.ntest.loc[c] for y in (d, o)); r = spearmanr(a, b)
    print(f"pairs scored in both mice: {len(c)}; do the same pairs gain? rank correlation {r.statistic:.2f} (p {r.pvalue:.1e})"); z = pd.DataFrame(dict(mouse2=a, mouse1=b)).sort_values("mouse2").round(3); print(pd.concat([z.head(3), z.tail(6)]).to_string())
