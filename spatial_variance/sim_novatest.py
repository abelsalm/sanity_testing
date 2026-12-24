"""NoVaTeST on the simulated genes saved by simulate.py --save. One batch = one scenario x type (the correction for multiple tests is done inside the batch, as an analyst would).
usage: sim_novatest.py <sim folder> <seed> <types>"""
import sys, os, glob, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
import novatest as nv
D, seed, types = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","); S = "/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train"; m = pd.read_parquet(f"{S}/input/meta.parquet"); b = pd.factorize(m.cell_section, sort=True)[0]; XY = m[["coord_X", "coord_Y"]].to_numpy(); data = {}
for f in glob.glob(f"{D}/data_{seed}_*.pkl"): data.update(pickle.load(open(f, "rb")))
sc = sorted({k.split("|")[0] for k in data}); GRID = [100., 200., 400., 800., 1600.]; W = {}
for t in types:
    i = np.where((m.cell_class == t).to_numpy())[0]; W[t] = (XY[i], [np.where(b[i] == u)[0] for u in np.unique(b[i])], m.N.to_numpy()[i].astype(float))
Y = {}
for t in types:
    P, bl, N = W[t]; ks = [k for k in data if k.split("|")[1] == t]; C = np.stack([data[k][0] for k in ks], 1).astype(float); phi = {}
    for s in sc:      # variance stabilisation needs many genes with a common mean-variance curve: fitted inside each scenario
        c = [q for q, k in enumerate(ks) if k.split("|")[0] == s]; X = C[:, c]; o = nv.curve_fit(lambda a, p: a + p * a * a, X.mean(0), X.var(0))[0][0]; L = np.log(X + 1 / (2 * max(o, 1e-3))); A = np.c_[np.ones(len(N)), np.log(N)]; Y[s, t] = ([ks[q] for q in c], L - A @ np.linalg.lstsq(A, L, rcond=None)[0] + L.mean(0))
def f(q): t, r = q; P, bl, _ = W[t]; Z = np.concatenate([Y[s, t][1] for s in sc], 1); return t, r, nv.split_once(Z, P, bl, GRID, np.random.default_rng([seed, r]))
def g(t): P, bl, _ = W[t]; Z = np.concatenate([Y[s, t][1] for s in sc], 1); return t, nv.full_maps(Z, P, bl, GRID)[1]
if __name__ == "__main__":
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: R = p.map(f, [(t, r) for t in types for r in range(10)], 1); V = dict(p.map(g, types, 1))
    out = []
    for t in types:
        H = np.array([x[2][0] for x in R if x[0] == t]); E = np.array([x[2][1] for x in R if x[0] == t]); pv, gain = nv.pvalue(H, E); names = sum([Y[s, t][0] for s in sc], []); o = pd.DataFrame(dict(key=names, p=pv, gain=gain, scenario=[k.split("|")[0] for k in names], type=t, rep=[int(k.split("|")[2]) for k in names]))
        h = [data[k][2] for k in names]; o["corr_h"] = [np.corrcoef(np.log(np.maximum(V[t][:, q], 1e-6)), h[q])[0, 1] if h[q].std() > 0 else np.nan for q in range(len(names))]; o["q"] = o.groupby("scenario").p.transform(lambda x: nv.bh(x.to_numpy())); out.append(o)
    o = pd.concat(out); o["call"] = (o.q < .05) & (o.gain > 0); o.to_parquet(f"{D}/novatest_{seed}.parquet"); print(o.groupby("scenario").agg(n=("p", "size"), called=("call", "mean"), nominal=("p", lambda x: (x < .05).mean()), corr_h=("corr_h", "median")).round(3).to_string())
