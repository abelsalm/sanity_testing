"""Does v vary INSIDE slices? A test that does not trust the log-normal law.
1. fit the model with constant v (M2). 2. score of a cell g = d log p(count | neighbours) / d log v: positive when the cell is further from its prediction than v allows.
3. remove the mean score of each slice, then measure whether cells with high scores are close to each other: Q_L = sum over pairs of cells R_L(distance) g g', for the ranges L of the variance field.
4. compare with the same scores shuffled among the cells of a slice (largest standardised Q over the ranges, so that trying several ranges is paid for).
Outliers, a wrong law and differences between slices are present in the shuffled scores too, so they cannot create a signal by themselves.
p: plain. p_adj: before step 3 the average score at each predicted level (20 bins of N * smooth mean) is removed as well: protects against 'the law is wrong in a way that depends on the level', but also removes real changes of v that follow the mean.
usage: within.py sim <folder with data_*.pkl> <out.csv> | sim7 <reps> <out.csv> | real|shuffle|shuffle_all <src> <out.csv> [n genes]"""
import sys, os, time, glob, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
from ladder import *
import core; from core import _t, _lw
Z1, W1 = np.zeros(1), np.ones(1)
def scores(n, N, r):
    n = n.astype(float); z = np.zeros(len(n)); m, S = r["fs"].without_self(); return core.variance_terms(n, np.log(N), np.array([math.lgamma(a + 1) for a in n]), r["mu"], m, S, r["lv"], z, z, _t, _lw, Z1, W1)[:, 1], np.log(N) + m
def test(g, level, geo, B=999, seed=0):
    out = []
    for adj in (False, True):
        x = g.copy()
        if adj: q = np.minimum((np.argsort(np.argsort(level)) * 20) // len(x), 19); x -= (np.bincount(q, x, 20) / np.maximum(np.bincount(q, minlength=20), 1))[q]
        rng = np.random.default_rng(seed); T = np.zeros((len(LHG), B + 1))
        for b, i in enumerate(geo.blocks):
            if len(i) < 5: continue
            y = x[i] - x[i].mean(); Y = np.empty((B + 1, len(i))); Y[0] = y; Y[1:] = rng.permuted(np.broadcast_to(y, (B, len(i))), axis=1); Y2 = Y * Y
            for k, L in enumerate(LHG): U = geo.R(1, L)[b]; T[k] += ((Y @ U)**2).sum(1) - Y2 @ (U * U).sum(1)
        s = (T - T[:, 1:].mean(1, keepdims=True)) / np.maximum(T[:, 1:].std(1, keepdims=True), 1e-300); m = s.max(0); out += [(1 + (m[1:] >= m[0]).sum()) / (B + 1), m[0], LHG[int(s[:, 0].argmax())]]
    return out
def run(n, N, geo): r = ladder(n, N, geo, ("M1", "M2"))["M2"]; g, l = scores(n, N, r); return dict(zip(("p", "z", "L", "p_adj", "z_adj", "L_adj"), test(g, l, geo)))
if __name__ == "__main__":
    mode, A, OUT = sys.argv[1:4]; SRC = "/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train" if mode.startswith("sim") else A; meta = pd.read_parquet(f"{SRC}/input/meta.parquet"); b = pd.factorize(meta.cell_section, sort=True)[0]; XY = meta[["coord_X", "coord_Y"]].to_numpy(); W = {}; t0 = time.time()
    types = ["Astro", "L5 IT", "Pvalb"] if mode.startswith("sim") else meta.cell_class.value_counts().index.tolist()
    for t in types:
        i = np.where((meta.cell_class == t).to_numpy())[0]; P, c = XY[i], b[i]
        if mode == "shuffle":
            rs = np.random.default_rng(3); P = P.copy()
            for u in np.unique(c): q = np.where(c == u)[0]; P[q] = P[rs.permutation(q)]
        if mode == "shuffle_all": q = np.random.default_rng(4).permutation(len(i)); P, c = P[q], c[q]
        W[t] = dict(i=i, P=P, geo=Geometry(P, c)); W[t]["geo"].warm()
    if mode.startswith("sim"):
        NT = meta.N.to_numpy().astype(float); K = {}; info = None
        if mode == "sim":
            for f in glob.glob(A + "/data_*.pkl"): K.update(pickle.load(open(f, "rb")))
            info = pd.concat([pd.read_parquet(f) for f in glob.glob(A + "/sim_*.parquet")]).set_index(["scenario", "type", "rep"]); Q = [tuple(k.split("|")) for k in K]
        else: Q = [("S7", t, str(r)) for t in types for r in range(int(A))]
        def one(q):
            t = q[1]; w = W[t]; N = NT[w["i"]]
            if q[0] == "S7":        # v constant inside each slice, different between slices; smooth mean
                import simulate as SM; rng = np.random.default_rng([77, types.index(t), int(q[2])]); par = [float(np.exp(rng.uniform(math.log(a), math.log(z)))) for a, z in ((.1, 10), (.1, 2), (.1, 1.5))]; P, bl = w["P"], w["geo"].blocks; s = SM.gp(rng, bl, P, par[1], float(rng.choice([100., 200., 400., 800.])), "m32"); h = np.zeros(len(P)); om = float(rng.choice([.1, .3, 1.]))
                for i in bl: h[i] = rng.normal() * math.sqrt(om)
                x = s + rng.normal(size=len(P)) * np.exp((math.log(par[2]) + h) / 2); x += math.log(par[0]) - math.log((N * np.exp(x)).mean()); n = rng.poisson(N * np.exp(np.minimum(x, 0))).astype(float); e = dict(true_om2=om, lbf=ladder(n, N, w["geo"])["M3"]["lbf"])
            else: n = K["|".join(q)][0].astype(float); j = info.loc[(q[0], t, int(q[2]))]; e = dict(true_om2=j.true_om2, lbf=j.lbf)
            return dict(scenario=q[0], type=t, rep=q[2], mean=n.mean(), **e, **run(n, N, w["geo"]))
    else:
        C = np.load(f"{SRC}/input/counts.npy"); NT = C.sum(1).astype(float); genes = open(f"{SRC}/input/genes.txt").read().split("\n")[:-1]; J = np.unique(np.linspace(0, len(genes) - 1, int(sys.argv[4])).astype(int)) if len(sys.argv) > 4 else range(len(genes)); Q = [(t, j) for t in types for j in J if C[W[t]["i"], j].sum() >= 20]
        def one(q): w = W[q[0]]; n = C[w["i"], q[1]].astype(float); return dict(type=q[0], gene=genes[q[1]], mean=n.mean(), **run(n, NT[w["i"]], w["geo"]))
    with Pool(int(os.environ["SLURM_CPUS_PER_TASK"])) as p: R = pd.DataFrame(p.imap_unordered(one, Q, 1))
    R.to_csv(OUT, index=False); print(f"{mode}: {len(R)} data sets, {time.time()-t0:.0f}s"); f = lambda c: (lambda x: (x < .05).mean()); g = R.groupby("scenario" if "scenario" in R else "type"); T = g.agg(n=("p", "size"), p05=("p", f(0)), p05_adj=("p_adj", f(0)), p01=("p", lambda x: (x < .01).mean()))
    if "lbf" in R: T["old_rule"] = g.lbf.apply(lambda x: (x > 1).mean())
    print(T.round(3).to_string()); print("all: p<.05", round((R.p < .05).mean(), 3), "adjusted", round((R.p_adj < .05).mean(), 3))
