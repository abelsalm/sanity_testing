"""Do the two engines give the same posterior on the toy? Error = spread between independent walks. usage: toy_compare.py <folder> <models...>   (files <model>_gpu.npz and <model>_cpu.npz)"""
import sys, numpy as np; from scipy.stats import ttest_ind
def ess(x):
    x = x - x.mean(); n = len(x); v = x @ x / n
    if v < 1e-14: return float(n)
    r = np.array([x[:n - k] @ x[k:] / n / v for k in range(1, n // 2)]); p = r[:-1:2] + r[1::2]; k = np.argmax(p < 0) if (p < 0).any() else len(p); return float(n / max(1 + 2 * p[:k].sum(), 1 / n))
N = ["log tau", "l0", "log om", "log p", "Ru", "level", "spread"]
for m in sys.argv[2:]:
    a, b = (np.load(f"{sys.argv[1]}/{m}_{e}.npz") for e in ("gpu", "cpu")); A, B = a["trace"].mean(2), b["trace"].mean(2); use = {"nomap": [3, 5, 6], "const1": [0, 1, 3, 5, 6], "const4": [0, 1, 3, 5, 6]}.get(m, range(7)); G, W = A.shape[:2]; print(f"== {m}: {G} genes, {W} walks per engine")
    Q = {N[k]: (A[..., k], B[..., k]) for k in use}
    if m != "nomap": Q["error bar of the map"] = tuple(np.log(x["sd"]).mean(-1) for x in (a, b)); Q["size of the map"] = tuple(np.log(x["m"].std(-1)) for x in (a, b))
    for n, (x, y) in Q.items(): d = x.mean(1) - y.mean(1); se = np.sqrt((x.var(1, ddof=1) + y.var(1, ddof=1)) / W); t = d.mean() / np.sqrt((se**2).sum()) * G; p = ttest_ind(x, y, axis=1, equal_var=False).pvalue; print(f"  {n:22s} GPU - C: mean {d.mean():+.4f} ({t:+.1f} standard errors); genes with p<.05: {(p < .05).sum()} of {G}; per gene", np.round(d, 3))
    if m != "nomap": x, y = a["m"].mean(1), b["m"].mean(1); print("  map, correlation between engines per gene", [round(float(np.corrcoef(u, v)[0, 1]), 4) for u, v in zip(x, y)])
    E = [np.array([[min(ess(t[:, k]) for k in use) for t in g] for g in z["trace"]]) for z in (a, b)]; print("  smallest effective draws per walk, median over walks: GPU", np.median(E[0], 1).round(), "C", np.median(E[1], 1).round())
