"""Hidden cells only, no trend used for the measurement: inside each pair the cells are cut in thirds of EXPECTED level (low, middle, high places); observed ratio to Poisson and real relative difference in each third, next to what each rule predicts.
 usage: levels_locvar.py <mouse folder> <means folder> <locvar folder of the real genes> <out.json>   (twins: also the variance built into them)     (cells with a well known expected count only: squared error below half the Poisson variance)"""
import sys, os, glob, json, numpy as np, pandas as pd; from multiprocessing import Pool; import locvar as V
def one(f):
    t, g = os.path.basename(f)[:-4].split("__"); t = names[t]; z = np.load(f); i, h = z["i"], z["hid"]; G = genes.index(g); pos, W = T[t]; tw = "n" in z.files; n = (z["n"] if tw else C[i, G]).astype(float); N = NT[i] - (C[i, G] - n); R = []; true = np.load(f"{loc}/maps/{os.path.basename(f)}")["place_ct"].astype(float) if tw else None
    for how, F in (("place", None), ("alike", W[1][W[0][G]][pos[i]])):
        o = V.measure(n, N, z["mu"].astype(float), z["rel"], z["lr"], XY[i], sec[i], F, h, test=False); q = np.quantile(o.lev, [1 / 3, 2 / 3]); b = np.digitize(o.lev, q); ok = h & (o.er < .5 * o.mu)
        for k in range(3): s = ok & (b == k); m = o.mu[s]; R.append(dict(type=t, gene=g, how=how, third=k, n=int(s.sum()), A=(o.r2 - o.fl - o.er)[s].sum(), mu=m.sum(), B=(m * m).sum(), tr=(o.ct[s] * m * m).sum(), true=(true[s] * m * m).sum() if tw else np.nan, b=o.tr["b"], c2=o.tr["c2"] * (m * m).sum(), ph=(o.tr["phi"] - 1) * m.sum(), lev=float(np.exp(o.lev[s].mean())) if s.any() else np.nan))
    return R
if __name__ == "__main__":
    src, means, loc, out = sys.argv[1:5]; genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy").astype(np.int32); NT = C.sum(1).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; lab = meta.cell_class.to_numpy(); names = {t.replace("/", "-").replace(" ", "_"): t for t in set(lab)}; FI = sorted((f for f in glob.glob(means + "/*.npz") if ".tmp" not in f), key=lambda f: -os.path.getsize(f)); T = {}
    for t in {names[os.path.basename(f).split("__")[0]] for f in FI}: i = np.where(lab == t)[0]; pos = np.full(len(lab), -1); pos[i] = np.arange(len(i)); T[t] = (pos, V.patterns(C[i], np.maximum(NT[i], 1), sec[i]))
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: d = pd.DataFrame(sum(p.imap_unordered(one, FI, 1), []))
    d.to_parquet(out.replace(".json", ".parquet")); r = np.random.default_rng(0); J = {}
    for how, e in d.groupby("how"):
        w = e.pivot(index=["type", "gene"], columns="third"); ok = (w["n"] >= 50).all(axis=1) & (w["mu"] / w["n"] >= .1).all(axis=1) & (w["lev"][2] / w["lev"][0] >= 2); w = w[ok]; o = dict(pairs=int(len(w)))
        for nm, num, den in (("c2", "A", "B"), ("phi", "A", "mu"), ("c2_trend", "tr", "B"), ("c2_c2", "c2", "B"), ("c2_phi", "ph", "B"), ("c2_true", "true", "B")):
            X = (w[num] / w[den]).to_numpy() + (nm == "phi"); I = r.integers(len(X), size=(2000, len(X))); o[nm] = [[float(np.median(X[:, k])), *map(float, np.quantile(np.median(X[I, k], 1), [.025, .975]))] for k in range(3)]
        X = (w["A"] / w["B"]).to_numpy(); o["share_falls"] = float((X[:, 2] < X[:, 0]).mean()); Y = (w["A"] / w["mu"]).to_numpy(); o["share_phi_rises"] = float((Y[:, 2] > Y[:, 0]).mean()); o["lev"] = [float(w["lev"][k].median()) for k in range(3)]; J[how] = o; print(how, json.dumps(o))
    json.dump(J, open(out, "w"))
