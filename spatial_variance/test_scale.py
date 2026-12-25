"""Checks of scale.py: kernel valid, constant range = usual kernel, slope of the evidence against finite differences, behaviour and time on simulated genes."""
import time, sys, math, numpy as np, pandas as pd; from sim_mix import *; from scale import *; from core import corr
m = pd.read_parquet(f"{S}/meta.parquet"); b = pd.factorize(m.cell_section, sort=True)[0]; XY = m[["coord_X", "coord_Y"]].to_numpy(); NT = np.load(f"{S}/counts.npy").sum(1).astype(float); i = np.where((m.cell_class == "Pvalb").to_numpy())[0]; geo = Geometry(XY[i], b[i]); geo.D2 = [cdist(p, p, "sqeuclidean") for p in geo.P]; N = NT[i]; rng = np.random.default_rng(0)
D = geo.D2[5]; c = np.full(len(D), math.log(300.)); print("constant range = Matern:", np.abs(gibbs(D, c, c) - corr(np.sqrt(D), 300., "m32")).max()); u = rng.normal(size=len(D)) + 5.5; K, G = gibbs(D, u, u, True); print("smallest eigenvalue, random ranges:", np.linalg.eigvalsh(K).min()); e = 1e-5; v = u.copy(); v[3] += e; print("kernel slope:", np.abs((gibbs(D, v, u)[3] - K[3]) / e - G[3]).max())
W = dict(P=XY[i], geo=geo, N=N)
s = np.zeros(len(i)); lt = np.where((XY[i] - np.median(XY[i], 0))[:, 0] > 0, math.log(120.), math.log(1200.))
for q in geo.blocks: s[q] = np.linalg.cholesky(gibbs(cdist(XY[i][q], XY[i][q], "sqeuclidean"), lt[q], lt[q]) + 1e-6 * np.eye(len(q))) @ rng.normal(size=len(q)) * .8
x = s + .3 * rng.normal(size=len(i)); x += math.log(8) - math.log((N * np.exp(x)).mean()); n = rng.poisson(N * np.exp(x)); t = time.time(); R, k = full(n, N, geo, ks=()); r = R[k["k"]]; print("usual fit", time.time() - t, r["L"], r["ev"], k["k"])
# slope of the evidence in log L of the cells of one slice half, by refitting
f = Local(geo, .7, 1500., math.log(300.)); f.coef[5][:3] = .4, -.3, .2; kw = dict(iters=200, tol=1e-6, inner=30); c = fit(n, N, geo.blocks, f.build(), r["law"], r["tau2"], r["F"], hold=True, **kw); F = c["F"]; w, Li = F.w[5]; idx = F.blocks[5]; A = F.Us[5] @ Li.T; lam = F.lam[idx]; al = F.b[idx] - lam * F.m[idx]; P = np.diag(lam) - F.size * lam[:, None] * (A @ A.T) * lam; l = f.lr(5); K, G = gibbs(geo.D2[5], l, l, True); G *= F.size; g = al * (G @ al) - (G * P).sum(1); an = f.B[5].T @ g
for p in (0, 1, 4):
    o = []
    for e in (.02, -.02): f.coef[5][p] += e; o.append(fit(n, N, geo.blocks, f.build(), c["law"], c["tau2"], c["F"], hold=True, **kw)["ev"]); f.coef[5][p] -= e
    print("slope of evidence, pattern", p, "formula", an[p].round(4), "finite difference", round((o[0] - o[1]) / .04, 4))
t = time.time(); av = average(n, N, geo, r); print("average", time.time() - t, "s;", [(round(w, 3), f["L"], round(f["tau2"], 2)) for w, f in av])
t = time.time(); lbf, va, c0 = vary(n, N, geo, r); print("vary", time.time() - t, "s; log BF", lbf, "constant", c0["L"], c0["ev"], c0["lap"], [(round(w, 3), f["om"], f["Ru"], round(f["ev"], 1), round(f["lap"], 1), f["steps"]) for w, f in va])
for nm, M in (("best", [(1, r)]), ("average", av), ("local", va)):
    mm, vv, Q = map_of(M); d = mm - mm.mean() - s + s.mean(); fl = lt > 6; print(nm, "rmse map", [np.sqrt((d[k]**2).mean()).round(4) for k in (fl, ~fl)], "cover", [(np.abs(d[k]) < 1.645 * np.sqrt(vv[k])).mean().round(3) for k in (fl, ~fl)], "range flat/fine", [np.median(range_of(M)[k]).round() for k in (fl, ~fl)])
