"""Check of the v map WITHOUT the model's likelihood, on cells the model never saw. usage: moment_check.py <src> <folder with cells_0.parquet> [max pairs]
For a Poisson count with mean m: Var(n) = m + m^2 * CV2, so CV2 = sum((n-m)^2 - m) / sum(m^2) measures the biological spread directly.
Hidden cells are split into thirds by the predicted v. If the map is right, CV2 is larger in the top third than in the bottom third, by about the predicted factor."""
import sys, os, time; SRC, F = sys.argv[1:3]; LIM = int(sys.argv[3]) if len(sys.argv) > 3 else 0
import numpy as np, pandas as pd
from multiprocessing import Pool
from ladder import *
genes = open(f"{SRC}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{SRC}/input/meta.parquet"); Cn = np.load(f"{SRC}/input/counts.npy"); NT = Cn.sum(1).astype(float); hidden = np.random.default_rng(11).random(len(meta)) < .1; b = pd.factorize(meta.cell_section, sort=True)[0]; XY = meta[["coord_X", "coord_Y"]].to_numpy()
d = pd.read_parquet(f"{F}/cells_0.parquet"); lb = d[d.model == "M3"].set_index(["type", "gene"]).lbf; rs = np.random.default_rng(0); Q = list(lb.index[lb > 1]); Q = [Q[i] for i in rs.choice(len(Q), LIM, False)] if LIM else Q; size = meta.cell_class.value_counts(); Q.sort(key=lambda q: -size[q[0]]); T = {}
for t in {q[0] for q in Q}: i = np.where((meta.cell_class == t).to_numpy())[0]; h = hidden[i]; T[t] = (i[~h], i[h], Geometry(XY[i[~h]], b[i[~h]], XY[i[h]], b[i[h]])); T[t][2].warm()
def one(q):
    i, j, g = T[q[0]]; k = genes.index(q[1]); r = ladder(Cn[i, k].astype(float), NT[i], g)["M3"]; n = Cn[j, k].astype(float); M = np.zeros(len(j)); M2 = M.copy(); L = M.copy()
    for w, f in r["mixv"]: e, Se, l, Sl = state_new(f, g); v = np.exp(l + Sl / 2); a = NT[j] * np.exp(e + Se / 2 + v / 2); M += w * a; M2 += w * a * a * np.exp(Se + v); L += w * l
    c = np.quantile(L, [1/3, 2/3]); o = dict(type=q[0], gene=q[1], lbf=lb[q], mean=n.mean())
    for nm, z in (("low", L <= c[0]), ("high", L >= c[1])): m = M[z]; o[f"obs_{nm}"] = ((n[z] - m)**2 - m).sum() / (m**2).sum(); o[f"pred_{nm}"] = (M2[z] - m**2).sum() / (m**2).sum(); o[f"bias_{nm}"] = n[z].sum() / m.sum()
    return o
if __name__ == "__main__":
    with Pool(int(os.environ["SLURM_CPUS_PER_TASK"])) as p: R = pd.DataFrame(p.map(one, Q, 1))
    R.to_csv(f"{F}/moment{'_test' if LIM else ''}.csv", index=False)
    for nm, z in (("all called", R), ("log BF > 10", R[R.lbf > 10]), ("log BF > 10, mean > 1", R[(R.lbf > 10) & (R["mean"] > 1)])):
        ok = z[(z.obs_low > .02) & (z.obs_high > .02)]; lo, lp = np.log(ok.obs_high / ok.obs_low), np.log(ok.pred_high / ok.pred_low); print(f"{nm}: {len(z)} pairs, observed spread larger where v is predicted high: {(z.obs_high > z.obs_low).mean():.2f} | median factor observed {np.exp(lo.median()):.2f} predicted {np.exp(lp.median()):.2f} | correlation of the two factors {np.corrcoef(lo, lp)[0,1]:.2f} | mean level observed/predicted low {z.bias_low.median():.2f} high {z.bias_high.median():.2f}")
