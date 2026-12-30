"""Both mice together: is any gene below Poisson twice? Is the variability of a gene repeatable? And the floor of perfectly regular transcription. usage: fano_both.py <folder>"""
import sys, numpy as np, pandas as pd; from scipy.stats import spearmanr
O = sys.argv[1]; k = ["type", "gene"]; a, b = (pd.read_parquet(f"{O}/fano_mouse{m}.parquet").set_index(k) for m in (1, 2)); j = a.join(b, lsuffix="1", rsuffix="2", how="inner"); print(len(a) + len(b), "measures;", len(j), "pairs in both mice")
for d, n in ((a, "mouse 1"), (b, "mouse 2")): print(n, "F < 1 at all:", int((d.F < 1).sum()), "| F + 2 se < 1:", int((d.F + 2 * d.F_se < 1).sum()), "| with mean > 1: lowest F", round(d.F[d["mean"] > 1].min(), 3), "of", int((d["mean"] > 1).sum()), "; share with F > 1.5", round((d.F[d["mean"] > 1] > 1.5).mean(), 3), "| control sub seen below 1 (4 se), mean > .1:", round(((d["sub"] + 4 * d.sub_se < 1)[d["mean"] > .1]).mean(), 3))
for f in ("F", "F_like", "F0"): print(f, "below 1 by 2 se in both mice:", int(((j[f + "1"] + 2 * j[f + "_se1"] < 1) & (j[f + "2"] + 2 * j[f + "_se2"] < 1)).sum()))
print("null_F0 the same way:", int(((j.null_F01 + 2 * j.null_F0_se1 < 1) & (j.null_F02 + 2 * j.null_F0_se2 < 1)).sum()))
h = j[(j.mean1 > 1) & (j.mean2 > 1)]
for f in ("F", "F0", "C"): print("mean > 1,", len(h), "pairs: rank correlation between mice of", f, round(spearmanr(h[f + "1"], h[f + "2"])[0], 3))
e1, e2 = (h.F1 - 1) / h.mean1, (h.F2 - 1) / h.mean2; print("relative variance (F-1)/mean between mice", round(spearmanr(e1, e2)[0], 3), "| against the mean, slope in logs", round(np.polyfit(np.log(h.mean1), np.log(np.maximum(e1, 1e-3)), 1)[0], 3))
w = h.reset_index(); print("within a gene, across types: slope", round(np.polyfit((np.log(w.mean1) - np.log(w.mean1).groupby(w.gene).transform("mean")), np.log(np.maximum(e1.values, 1e-3)) - pd.Series(np.log(np.maximum(e1.values, 1e-3))).groupby(w.gene).transform("mean"), 1)[0], 3))
print("F0 median, mean > 1:", h.F01.median().round(3), h.F02.median().round(3), "control", h.null_F01.median().round(3), h.null_F02.median().round(3))
rng = np.random.default_rng(0)
for steps in (1, 2, 4, 1000):      # initiation needs `steps` steps in a row; each molecule then decays at a constant rate; 50 molecules on average
    T = 400000; g = rng.gamma(steps, 1 / (50 * steps), T); t = np.cumsum(g); L = rng.exponential(1, T); q = np.arange(20, t[-1] - 1, .5); m = np.searchsorted(t, q) - np.searchsorted(np.sort(t + L), q); print(f"{steps} steps: Fano {m.var() / m.mean():.3f} (formula {(1 + 1 / steps) / 2:.3f}), seen when 50% / 30% of molecules are captured: {1 - .5 * (1 - (1 + 1 / steps) / 2):.3f} / {1 - .3 * (1 - (1 + 1 / steps) / 2):.3f}")
