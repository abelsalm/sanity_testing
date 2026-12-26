"""Q4 of PREREGISTRATION.md: hidden cells of mouse 1, fast engine against frozen engine, same pairs. Rule: lower end of the 95% interval of fast - frozen above -0.1% of the gain LOC - M1.
 usage: judge_fast.py <fast> <frozen> <LOC> <M1> [<frozen, longer final version>]"""
import sys, glob, numpy as np, pandas as pd; pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); k = ["type", "gene"]
get = lambda f, t: pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(f"{f}/{t}_*.parquet"))], ignore_index=True)
def sl(f, model=None):
    d = get(f, "slices_cells"); d = d[d.model == model] if model else d; b = [c for c in d if c[0] == "b" and c[1:].isdigit()]; return d.drop_duplicates(k).set_index(k)[b].astype(float)
A, Z, L, M = sl(sys.argv[1]), sl(sys.argv[2]), sl(sys.argv[3], "LOC"), sl(sys.argv[4], "M1"); sa, sz = (get(f, "cells").drop_duplicates(k).set_index(k) for f in sys.argv[1:3])
print("pairs: fast", len(A), "frozen", len(Z)); print("columns", list(sa.columns)); n = A.shape[1]; w = np.random.default_rng(0).multinomial(n, np.ones(n) / n, 2000)
def ci(D): v = D.to_numpy().sum(0); return (v.sum(), *np.quantile(w @ v, [.025, .975]))
i = A.index.intersection(Z.index).intersection(L.index).intersection(M.index); g = (L.loc[i] - M.loc[i]).to_numpy().sum(); r = ci(A.loc[i] - Z.loc[i])
print(f"scored by all: {len(i)}; LOC - M1 {g:.0f}; frozen - M1 %.0f [%.0f, %.0f]; fast - M1 %.0f [%.0f, %.0f]" % (*ci(Z.loc[i] - M.loc[i]), *ci(A.loc[i] - M.loc[i])))
print("RULE Q4: fast - frozen %.1f [%.1f, %.1f], limit %.1f:" % (*r, -.001 * g), "PASS" if r[1] > -.001 * g else "FAIL")
if len(sys.argv) > 5: F = sl(sys.argv[5]); j = i.intersection(F.index); print(f"on the {len(j)} pairs of the longer frozen version: fast - longer frozen %.1f [%.1f, %.1f]" % ci(A.loc[j] - F.loc[j]), "; short frozen - longer frozen %.1f [%.1f, %.1f]" % ci(Z.loc[j] - F.loc[j]))
q = sa.join(sz, lsuffix="", rsuffix="_z"); q["d"] = (A - Z).sum(axis=1); E = ["ess_tau", "ess_L", "ess_lp"]; q["ess"] = q[E].min(axis=1); q["ess_z"] = q[[e + "_z" for e in E]].min(axis=1)
print("pairs with <10 effective draws: fast %.3f, frozen %.3f" % ((q.ess < 10).mean(), (q.ess_z < 10).mean())); t = "seconds" if "seconds" in sa else None
if t:
    nc = next(c for c in ("n", "cells", "ntrain") if c in sa); q["size"] = pd.cut(q[nc], [0, 1000, 3000, 10000, 30000, 1e9]); x = q.groupby("size", observed=True).agg(pairs=("d", "size"), fast_s=(t, "median"), frozen_s=(t + "_z", "median"), fast_h=(t, lambda v: v.sum() / 3600), frozen_h=(t + "_z", lambda v: v.sum() / 3600), ess=("ess", "median"), ess_z=("ess_z", "median"))
    x["times"] = x.frozen_h / x.fast_h; q["r"] = (q[t + "_z"] / q.ess_z) / (q[t] / q.ess); x["times_per_draw"] = q.groupby("size", observed=True).r.median(); print(x.round(1).to_string()); print("total hours: fast %.0f, frozen %.0f" % (q[t].sum() / 3600, q[t + "_z"].sum() / 3600)); print(q.sort_values(t)[[nc, t, t + "_z", "ess", "ess_z"]].tail(8).round(0).to_string())
c = [c for c in ("mean", "ntest", "tau", "L", "lp") if c in sa]; o = q.sort_values("d")[[*c, *[a + "_z" for a in c if a + "_z" in q], "d", "ess", "ess_z"]]; print("largest disagreements"); print(pd.concat([o.head(10), o.tail(10)]).round(3).to_string())
print("sum of d without the 10 largest |d|: %.1f" % q.d[q.d.abs().rank(ascending=False) > 10].sum(), "; pairs with |d|>5:", int((q.d.abs() > 5).sum()))
