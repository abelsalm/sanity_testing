"""Does the model describe the counts of a gene at all? For each cell, position of its count inside the distribution predicted WITHOUT that cell (randomised PIT).
Right model -> positions evenly spread on 0..1. ks = largest gap to 'evenly spread' (0 = perfect). It is a warning on the gene, not part of the 'v varies' decision."""
import numpy as np
from scipy.special import pdtr
from scipy.stats import kstest
_x, _w = np.polynomial.hermite_e.hermegauss(40); _w = _w / _w.sum(); _a, _b = np.polynomial.hermite_e.hermegauss(5); _b = _b / _b.sum()
def pit(n, N, r, seed=0):
    z = np.zeros(len(n)); m, S = r["fs"].without_self() if r["fs"] else (z, z); h, H = r["fh"].without_self() if r["fh"] else (z, z); lo, hi = z.copy(), z.copy()
    for a, b in zip(_a, _b):
        sd = np.sqrt(np.exp(np.clip(r["lv"] + h + np.sqrt(H) * a, -9, 5)) + S)
        for x, w in zip(_x, _w): lam = N * np.exp(r["mu"] + m + sd * x); hi += b * w * pdtr(n, lam); lo += b * w * np.where(n > 0, pdtr(np.maximum(n - 1, 0), lam), 0)
    return lo + np.random.default_rng(seed).random(len(n)) * (hi - lo)
def misfit(n, N, r): k = kstest(pit(n, N, r), "uniform"); return float(k.statistic), float(k.pvalue)
