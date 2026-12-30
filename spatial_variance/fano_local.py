"""Are there REGIONS where neighbouring cells vary less than Poisson, for instance where the gene is high? No model fitted. usage: fano_local.py <mouse folder> <out.parquet> [n types, smoke]
 Cells of one type in one slice are cut into compact regions of about 60 cells. Each region is split at random in two halves of different cells, A and B. A region is CHOSEN with one half and MEASURED with the other (then the reverse), so choosing cannot create a low value.
 F = observed variance / Poisson variance between neighbours (as in fano_check.py; 1 = floor of a Poisson law). cv2 = biological variance relative to the level squared.
 hi / lo = the 10% of regions with the highest / lowest expression; tight / loose = the 10% with the smallest / largest F in the other half; all = every region.
 Controls: null = Poisson around the local mean; loc = 0.7 x Poisson in the fifth of regions with the highest expression, Poisson + cell differences (sd .4 in log) elsewhere."""
import sys, numpy as np, pandas as pd; from multiprocessing import Pool; from scipy.spatial import cKDTree
src, out = sys.argv[1:3]; genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy").astype(np.int32); NT = C.sum(1).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; lab = meta.cell_class.to_numpy()
def cut(i, P, n=60):
    if len(i) < 2 * n: return [i]
    a = np.ptp(P[i], 0).argmax(); o = i[np.argsort(P[i, a])]; h = len(o) // 2; return cut(o[:h], P, n) + cut(o[h:], P, n)
def one(t):
    c = np.where((lab == t) & (NT > 0))[0]; P = XY[c]; s = sec[c]; rng = np.random.default_rng(1); L = [l for u in np.unique(s) for l in cut(np.where(s == u)[0], P) if len(l) >= 40]; nL = len(L)
    if nL < 20: return []
    I, J, K, H, leaf = [], [], [], [], np.full(len(c), -1)
    for k, l in enumerate(L):
        leaf[l] = k; l = rng.permutation(l)
        for h, a in enumerate((l[:len(l) // 2], l[len(l) // 2:])): nn = cKDTree(P[a]).query(P[a], k=3)[1][:, 1:]; I.append(np.repeat(a, 2)); J.append(a[nn.ravel()]); K.append(np.full(2 * len(a), k)); H.append(np.full(2 * len(a), h))
    I, J, K, H = map(np.concatenate, (I, J, K, H)); idx = K * 2 + H; X = C[c].astype(float); N = NT[c]; ins = leaf >= 0; R = []; n20 = np.full((len(c), 20), -1)
    for u in np.unique(s): a = np.where(s == u)[0]; k = min(21, len(a)); n20[a, :k - 1] = a[cKDTree(P[a]).query(P[a], k=k)[1].reshape(len(a), k)[:, 1:]]
    size = np.median([np.sqrt(np.prod(np.ptp(P[l], 0))) for l in L])
    def tab(n, M):
        q = M[I] / (M[I] + M[J]); h = M[I] * M[J] / (M[I] + M[J]); D = ((1 - q) * n[I] - q * n[J])**2; V = (1 - q)**2 * n[I] + q**2 * n[J]; b = lambda w: np.bincount(idx, w, 2 * nL).reshape(nL, 2); lv = b(n[I]) / b(M[I]); return b(D), b(V), b(h * h) * lv[:, ::-1]**2 * 2, lv, b(n[I]) / b(np.ones(len(I)))      # the level used for cv2 comes from the other half
    def meas(D, V, Q, sel):      # sel[k, h]: region k chosen with half h, so measured with half 1 - h
        m = sel[:, ::-1]; d, v, q = (D * m).sum(1), (V * m).sum(1), (Q * m).sum(1); k = v > 0; d, v, q = d[k], v[k], q[k]; n = len(d)
        if n < 4: return np.nan, np.nan, np.nan
        l = (d.sum() - d) / (v.sum() - v); return d.sum() / v.sum(), np.sqrt((n - 1) / n * ((l - l.mean())**2).sum()), (d.sum() - v.sum()) / q.sum() if q.sum() > 0 else np.nan
    for g in np.where(X[ins].sum(0) >= 200)[0]:
        n = X[:, g]; M = np.maximum(N - n, 1); w = n20 >= 0; mu = M * ((n[n20] * w).sum(1) + 1e-9) / np.maximum((M[n20] * w).sum(1), 1); rl = np.bincount(leaf[ins], mu[ins], nL) / np.bincount(leaf[ins], M[ins], nL); top = np.zeros(len(c), bool); top[ins] = (rl >= np.quantile(rl, .8))[leaf[ins]]
        m = mu / .3; f = np.floor(m); sub = rng.binomial((f + (rng.random(len(m)) < m - f)).astype(int), .3); fake = np.where(top, sub, rng.poisson(mu * np.exp(.4 * rng.standard_normal(len(mu)) - .08))).astype(float); o = dict(type=t, gene=genes[g], mean=n[ins].mean(), regions=nL, size=size)
        for nm, z in (("", n), ("null_", rng.poisson(mu).astype(float)), ("loc_", fake)):
            D, V, Q, lv, mn = tab(z, M); F = np.where(V > 0, D / np.maximum(V, 1e-12), np.nan); kk = max(int(round(.1 * nL)), 4); r = lambda A, sg: np.stack([np.argsort(np.argsort(np.where(np.isnan(A[:, h]), np.inf, sg * A[:, h]))) < kk for h in (0, 1)], 1)
            for q, sel in (("all", np.ones((nL, 2), bool)), ("hi", r(lv, -1)), ("lo", r(lv, 1)), ("tight", r(F, 1)), ("loose", r(F, -1))): o[nm + q], o[nm + q + "_se"], o[nm + q + "_cv2"] = meas(D, V, Q, sel); o[nm + q + "_mean"] = (mn * sel[:, ::-1]).sum() / sel.sum()
        R.append(o)
    return R
if __name__ == "__main__":
    T = pd.Series(lab).value_counts(); T = T[T >= 1200].index.tolist(); T = T[-int(sys.argv[3]):] if len(sys.argv) > 3 else T
    with Pool(16) as p: d = pd.DataFrame(sum(p.map(one, T, 1), []))
    d.to_parquet(out); pd.set_option("display.width", 220); d = d[(d.regions >= 100) | (len(sys.argv) > 3)];      # rare types: regions too wide to be called local
    print(len(d), "pairs,", d.type.nunique(), "types; regions per type", d.groupby("type").regions.first().describe()[["min", "50%", "max"]].tolist(), "; median side of a region", round(d["size"].median()), "um")
    for nm in ("", "null_", "loc_"):
        for q in ("all", "hi", "lo", "tight", "loose"):
            e = d[d[nm + q + "_mean"] > 1]; F, se = e[nm + q], e[nm + q + "_se"]; print(f"{nm + q:11s} regions with mean > 1: {len(e):5d} | median F {F.median():.3f}, 1st pct {F.quantile(.01):.3f} | median cv2 {e[nm + q + '_cv2'].median():.3f} | F < 1: {100 * (F < 1).mean():5.1f}% | clearly below 1 (3 se): {int((F + 3 * se < 1).sum())}")
