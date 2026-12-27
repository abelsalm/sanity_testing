"""Sanity (original program), NoVaTeST's map and naive methods on the 84 invented genes (seed 600) already used for our final model.
 usage: compare_sim.py <out.parquet> <work folder>"""
import sys, os, math, time, subprocess, numpy as np, pandas as pd; from multiprocessing import Pool; from scipy.special import digamma, gammainc, ndtr; from scipy.optimize import curve_fit
out, work = sys.argv[1:3]; sys.argv = ["compare.py", "/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train", "x", "cells"]
import compare as K, sim_scale as Q, novatest as nv; from sim_scale import S, TY, Geometry, make; from mixlaw import flat, summary; from scipy.spatial import cKDTree
SEED, REPS, SCN = 600, 4, ["ED", "FL", "G1", "G3", "NS", "ON", "SB"]; BIN = "/data-master/runs/2026-12-23-sanity-merfish-luna/build/bin/Sanity"
m = pd.read_parquet(f"{S}/meta.parquet"); b = pd.factorize(m.cell_section, sort=True)[0]; XY = m[["coord_X", "coord_Y"]].to_numpy(); NT = np.load(f"{S}/counts.npy").sum(1).astype(float)
def sanity(n, N, d):
    """The original program on one gene; a second row holds all other molecules of the cell, so that the cell totals are right."""
    read = lambda: [pd.read_csv(f"{d}/{x}.txt", sep="\t", index_col=0).loc["gene"].to_numpy(float) for x in ("ltqs_posterior", "ltqs_posterior_error_bars")]
    if os.path.exists(d + "/ltqs_posterior_error_bars.txt") and not os.path.exists(d + "/in.tsv"): return read()      # already run
    os.makedirs(d, exist_ok=True); r = np.maximum(N - n, 0).astype(int); c = "\t".join(f"c{k}" for k in range(len(n)))
    with open(d + "/in.tsv", "w") as f: f.write("GeneID\t" + c + "\n" + "\n".join(g + "\t" + "\t".join(map(str, v)) for g, v in (("gene", n), ("rest", r))) + "\n")
    subprocess.run([BIN, "-f", d + "/in.tsv", "-d", d, "-n", "1", "--device", "cpu"], check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, PATH="/data-master/conda/envs/sanity/bin:" + os.environ["PATH"])); os.remove(d + "/in.tsv")
    return read()
def one(z):
    t, part = z      # part: every 7th gene of this type (the maps are fitted on all of them)
    i = np.where((m.cell_class == t).to_numpy())[0]; g = Geometry(XY[i], b[i]); g.D2 = [K.nv.cdist(p, p, "sqeuclidean") for p in g.P]; N = NT[i]; W = dict(P=XY[i], geo=g, N=N); D = [(s, r, *make(s, np.random.default_rng([SEED, Q.SC.index(s), TY.index(t), r]), W)) for s in SCN for r in range(REPS)]; X = np.stack([d[2] for d in D], 1).astype(float); P = XY[i]
    nn = np.zeros((len(i), 20), int) - 1
    for q in g.blocks: k = min(21, len(q)); nn[q, :k - 1] = np.asarray(q)[cKDTree(P[q]).query(P[q], k=k)[1].reshape(len(q), k)[:, 1:]]
    phi = max(curve_fit(lambda a, p: a + p * a * a, X.mean(0), X.var(0))[0][0], 1e-3); A = np.c_[np.ones(len(N)), np.log(N)]; L = np.log(X + 1 / (2 * phi)); Z = L - A @ np.linalg.lstsq(A, L, rcond=None)[0] + L.mean(0); gp = nv.GP(P, g.blocks, K.GRID); par, _ = gp.fit(Z); mp, Sp = gp.posterior(Z, par); ml = K.loo(gp, Z, par); R = []
    for c, (sc, r, n, x, s, *_) in enumerate(D):
        if c % 7 != part: continue
        s0 = s - s.mean(); f = n.sum() / N.sum(); nf = n.astype(float)
        def add(name, xh=None, cx=None, sh=None, cs=None): d = None if sh is None else sh - sh.mean() - s0; R.append(dict(scenario=sc, type=t, rep=r, model=name, realised=n.mean(), size=s.std(), rmse_x=np.nan if xh is None else np.sqrt(((xh - x)**2).mean()), shape_x=np.nan if xh is None else (xh - x).std(), cover_x=np.nan if cx is None else np.mean(cx), rmse_s=np.nan if d is None else np.sqrt((d**2).mean()), cover_s=np.nan if cs is None else np.mean(cs), size_map=np.nan if sh is None else sh.std()))
        def gam(name, rate, shape, sh=None): a, q = shape + nf, shape / rate + N; u = gammainc(a, q * np.exp(x)); add(name, digamma(a) - np.log(q), (u > .05) & (u < .95), sh); add(name + "_lm", np.log(a / q))      # _lm: log of the mean instead of mean of the log
        a = nf + .5; u = gammainc(a, N * np.exp(x)); add("raw", np.log(a / N), (u > .05) & (u < .95)); w = nn >= 0; best = None; gam("NB_own", np.full(len(N), f), K.rfit(nf, N * f), np.zeros(len(N))); add("type", np.full(len(N), math.log(f)), None, np.zeros(len(N)))
        for k0 in (1., 3., 10., 30., 100.):
            rate = ((nf[nn] * w).sum(1) + k0) / ((N[nn] * w).sum(1) + k0 / f); rr = K.rfit(nf, N * rate); l = K.nb(nf, N * rate, rr).sum()
            if best is None or l > best[0]: best = (l, rate, rr)
        add("kNN", np.log(best[1]), None, np.log(best[1])); gam("kNN_own", best[1], best[2], np.log(best[1])); h, rr = K.count_law(nf, N, ml[:, c]); add("NoVaTeST", None, None, mp[:, c], np.abs(mp[:, c] - mp[:, c].mean() - s0) < 1.645 * np.sqrt(Sp[:, c])); gam("NoVa+", h(ml[:, c]), rr, np.log(h(mp[:, c]))); q1, q2 = np.quantile(mp[:, c], [.05, .95]); bb = np.log(h(np.array([q1, q2]))); bb = (bb[1] - bb[0]) / max(q2 - q1, 1e-9); y = np.log(h(mp[:, c])); R[-2]["cover_s"] = np.mean(np.abs(y - y.mean() - s0) < 1.645 * abs(bb) * np.sqrt(Sp[:, c]) + 1e-12)
        e, sd = sanity(n, N, f"{work}/{sc}_{t.replace(' ', '')}_{r}"); add("Sanity", e, np.abs(x - e) < 1.645 * sd); laws, _, k0, _ = flat(n, N); z = np.zeros(len(N))
        for name, law in (("M1", laws[0]), ("M1K", laws[k0 - 1])): p = summary(n, N, z, z, law, x); add(name, p[0], (p[4] > .05) & (p[4] < .95))
    return R
if __name__ == "__main__":
    t0 = time.time()
    with Pool(21) as p: d = pd.DataFrame(sum(p.map(one, [(t, q) for t in TY for q in range(7)], 1), []))
    d.to_parquet(out); F = pd.read_parquet("/data-master/runs/2026-12-25-full-bayes/sim/final2_usual.parquet"); F = F[(F.model == "FB") & (F.scenario != "PR")]; k = ["scenario", "type", "rep"]; j = d[d.model == "raw"].merge(F[k + ["realised", "true_size"]], on=k, suffixes=("", "_fb")); print("same genes as our model:", len(j), "largest difference in mean count", (j.realised - j.realised_fb).abs().max(), "and in map size", (j["size"] - j.true_size).abs().max())
    a = pd.concat([d, F[k + ["model", "rmse_x", "rmse_s", "cover_x", "cover_s"]]]); order = ["raw", "type", "kNN", "kNN_own", "NB_own", "Sanity", "M1", "M1K", "NoVaTeST", "NoVa+", "FB"]
    order += ["kNN_own_lm", "NB_own_lm", "NoVa+_lm"]
    for c in ("rmse_x", "rmse_s"): w = a.pivot_table(index=k, columns="model", values=c).reindex(columns=order); r = np.exp(np.log(w.div(w.FB, axis=0))[w.FB > 0].replace([np.inf, -np.inf], np.nan).groupby("scenario").mean()); print(c, "error / error of our model (geometric mean)\n", r.round(2).to_string(), "\nall but FL", np.exp(np.log(w.div(w.FB, axis=0)).drop("FL").mean()).round(3).to_dict(), "\nFB better in", (w.gt(w.FB, axis=0)).mean().round(2).to_dict())
    w = d.pivot_table(index=k, columns="model", values="shape_x"); print("error once a constant shift is removed, median ratio to Sanity formula (M1)\n", w.div(w.M1, axis=0).groupby("scenario").median().round(2).to_string())
    for c in ("cover_x", "cover_s"): print(c, "\n", a.groupby(["scenario", "model"])[c].mean().unstack().reindex(columns=order).round(3).to_string())
    print(f"done {time.time() - t0:.0f}s")
