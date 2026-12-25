"""Calibration of b (lawcheck.py) on simulated genes: the smooth map is refitted (M2), so its errors are included. usage: lawcal.py <folder with data_*.pkl> <out.csv> <scenarios>
S3, S5a, S5c, S5d, S5f have constant relative variability -> b should be 2."""
import sys, os, glob, pickle, math, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.special import gammaln
from scipy.optimize import minimize
from ladder import *
S = "/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train"; A, out, sc = sys.argv[1:4]; K = {}
for f in glob.glob(A + "/data_*.pkl"): K.update(pickle.load(open(f, "rb")))
K = {k: v for k, v in K.items() if k.split("|")[0] in sc.split(",") and v[0].mean() > 1}
m = pd.read_parquet(f"{S}/input/meta.parquet"); b = pd.factorize(m.cell_section, sort=True)[0]; XY = m[["coord_X", "coord_Y"]].to_numpy(); W = {}
for t in {k.split("|")[1] for k in K}: i = np.where((m.cell_class == t).to_numpy())[0]; W[t] = (Geometry(XY[i], b[i]), m.N.to_numpy()[i].astype(float)); W[t][0].warm()
def nb(n, m, f): r = 1 / f; return gammaln(n + r) - gammaln(r) - gammaln(n + 1) + r * np.log(r / (r + m)) + n * np.log(m / (r + m))
def one(k):
    s, t, _ = k.split("|"); n = K[k][0].astype(float); geo, N = W[t]; r = ladder(n, N, geo, ("M1", "M2"))["M2"]; e = state(r, len(n), True)[0]; L = N * np.exp(e); L *= n.sum() / L.sum(); z = (n - L)**2 - n; phi = max(z.sum() / (L**2).sum(), .01)
    lm = np.log(L / L.mean()) - np.log(N / N.mean()); h = lambda p, q=None: -nb(n, L * np.exp(p[0]), np.exp(np.clip(p[1] + ((p[2] if q is None else q) - 2) * lm, -9, 6))).sum()
    r2 = minimize(h, [0, np.log(phi)], (2.,), method="L-BFGS-B"); rb = minimize(h, [*r2.x, 2.], method="L-BFGS-B", bounds=[(-2, 2), (-8, 5), (-3, 7)]); return dict(sc=s, type=t, mean=n.mean(), fano=((n - L)**2).sum() / L.sum(), sdmap=lm.std(), phi=phi, b=rb.x[2], b_lr=2 * (r2.fun - rb.fun), z=z.sum() / (z.std() * len(n)**.5))
if __name__ == "__main__":
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: d = pd.DataFrame(p.map(one, list(K), 1))
    d.to_csv(out, index=False); d = d[(d.sdmap > .3) & (d.z > 2)]; print(d.groupby("sc").apply(lambda x: pd.Series(dict(n=len(x), b05=x.b.quantile(.05), b25=x.b.quantile(.25), median=x.b.median(), b75=x.b.quantile(.75), b95=x.b.quantile(.95), sig_below=((x.b < 2) & (x.b_lr > 3.84)).mean(), sig_above=((x.b > 2) & (x.b_lr > 3.84)).mean(), b_lt1p5=(x.b < 1.5).mean()))).round(2).to_string())
