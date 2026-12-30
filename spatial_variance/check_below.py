"""Extra test (added after seeing mouse 1, before mouse 2): zones that LOOK tighter than Poisson in the raw local measurement (map distance x 1, no pull to the trend): are their HIDDEN cells tighter too?
 known = cells whose expected count is well known (its squared error is below half of the Poisson variance): the readable version
 usage: check_below.py <mouse folder> <means folder> <out.parquet>   per pair, version and band of raw phi: sums over hidden cells of r2, mu, er, predicted V by trend, number of cells"""
import sys, os, glob, numpy as np, pandas as pd; from multiprocessing import Pool; import locvar as V
BANDS = [-np.inf, .6, .8, 1., 1.25, 1.6, 2.5, 5., np.inf]
def one(f):
    t, g = os.path.basename(f)[:-4].split("__"); t = names[t]; z = np.load(f); i, h = z["i"], z["hid"]; G = genes.index(g); pos, W = T[t]; n = (z["n"] if "n" in z.files else C[i, G]).astype(float); N = NT[i] - (C[i, G] - n); R = []
    for how, F in (("place", None), ("alike", W[1][W[0][G]][pos[i]])):
        o = V.measure(n, N, z["mu"].astype(float), z["rel"], z["lr"], XY[i], sec[i], F, h, test=False); A, B = o.sums(o.weights(1.)); raw = 1 + A / np.maximum(B, 1e-12) * o.mt
        for lv, sel in (("all", o.mu > 0), ("known", o.er < .5 * o.mu), ("known1", (o.er < .5 * o.mu) & (o.mu >= 1))):
            q = np.digitize(raw, BANDS) - 1
            for b in range(len(BANDS) - 1): k = h & sel & (q == b); R.append(dict(type=t, gene=g, how=how, level=lv, band=b, r2=o.r2[k].sum(), mu=o.mu[k].sum(), er=o.er[k].sum(), v=o.V[k].sum(), n=int(k.sum()), raw=(raw * o.mu)[k].sum(), vis=float((sel & (q == b) & ~h).sum())))
    return R
if __name__ == "__main__":
    src, means, out = sys.argv[1:4]; genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy").astype(np.int32); NT = C.sum(1).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; lab = meta.cell_class.to_numpy(); names = {t.replace("/", "-").replace(" ", "_"): t for t in set(lab)}; FI = sorted((f for f in glob.glob(means + "/*.npz") if ".tmp" not in f), key=lambda f: -os.path.getsize(f)); T = {}
    for t in {names[os.path.basename(f).split("__")[0]] for f in FI}: i = np.where(lab == t)[0]; pos = np.full(len(lab), -1); pos[i] = np.arange(len(i)); T[t] = (pos, V.patterns(C[i], np.maximum(NT[i], 1), sec[i]))
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: d = pd.DataFrame(sum(p.imap_unordered(one, FI, 1), []))
    d.to_parquet(out); r = np.random.default_rng(0)
    for (how, lv), e in d.groupby(["how", "level"]):
        print(how, lv)
        for b, x in e.groupby("band"):
            x = x[x.n > 0]
            if x.n.sum() < 100: continue
            Y = x[["r2", "er", "mu", "v", "raw"]].to_numpy(); f = lambda Y: (Y[:, 0] - Y[:, 1]).sum() / Y[:, 2].sum(); s = [f(Y[r.integers(len(Y), size=len(Y))]) for _ in range(1000)]; print(f"  raw {BANDS[b]:.2f}-{BANDS[b+1]:.2f}: looks {Y[:, 4].sum() / Y[:, 2].sum():.2f}  hidden cells {f(Y):.2f} [{np.quantile(s, .025):.2f}, {np.quantile(s, .975):.2f}]  trend says {(Y[:, 3] - Y[:, 1]).sum() / Y[:, 2].sum():.2f}  cells {x.n.sum()} pairs {len(x)}")
