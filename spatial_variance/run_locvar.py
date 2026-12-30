"""Local variance on real tissue, from the expected counts saved by run_mean.py. usage: run_locvar.py <mouse folder> <means folder> <out folder> [twins: <fake counts folder>]
 Per pair and version (place = neighbours only, alike = also similar in the other genes): scores on hidden cells of four variance rules (poisson, phi = constant ratio, c2 = constant relative difference, trend, local), observed against predicted variance in thirds, cells below Poisson. maps/ keeps phi, c2 and errors per cell."""
import sys, os, glob, math, numpy as np, pandas as pd; from multiprocessing import Pool; import locvar as V
def one(f):
    try: return one_(f)
    except Exception as e: print("FAILED", f, repr(e), flush=True); return []
def one_(f):
    t, g = os.path.basename(f)[:-4].split("__"); t = names[t]; z = np.load(f); i, h, mu = z["i"], z["hid"], z["mu"].astype(float); G = genes.index(g); W = T[t]; pos = W["pos"][i]; n = (z["n"] if "n" in z.files else C[i, G]).astype(float); N = NT[i] - (C[i, G] - n if "n" in z.files else 0); s = sec[i]; R = []; keep = dict(i=i, hid=h)
    for nm, F in (("place", None), ("alike", W["F"][1][W["F"][0][G]][pos])):
        o = V.measure(n, N, mu, z["rel"], z["lr"], XY[i], s, F, h if h.any() else None); up, lo = o.p + 1.96 * o.se * o.mt / o.sh, o.p - 1.96 * o.se * o.mt / o.sh; r = dict(type=t, gene=g, how=nm, mean=n.mean(), cells=len(i), c2=o.tr["c2"], phi=o.tr["phi"], b=o.tr["b"], f=o.f, k0=o.k0, gain_loo=o.gain, p=o.pt[0], z=o.pt[1], phi_med=np.median(o.p), phi_lo=np.quantile(o.p, .05), phi_hi=np.quantile(o.p, .95), c2_lo=np.quantile(o.c, .05), c2_hi=np.quantile(o.c, .95), below=(up < 1).mean(), point_below=(o.p < 1).mean(), clear_above=(lo > 1).mean(), se_med=np.median(o.se), neff=np.median(o.neff), a12=o.mix[0], a40=o.mix[1], L=np.exp(np.median(z["lr"])), err=o.er.sum() / (o.mu**2).sum(), corr_level=np.corrcoef(np.log(o.p), o.lev)[0, 1])
        keep.update({nm + "_phi": o.p.astype(np.float32), nm + "_c2": o.c.astype(np.float32), nm + "_se": o.se.astype(np.float32), nm + "_mu": o.mu.astype(np.float32), nm + "_ct": o.ct.astype(np.float32), nm + "_m": o.mt.astype(np.float32)})
        if h.any():
            e = o.fl + o.er; rules = dict(poisson=e, phi=o.fl * o.tr["phi"] + o.er, c2=e + o.tr["c2"] * o.mu**2, trend=o.V, local=o.var(o.c)); b = lambda x: np.bincount(s[h], x[h], minlength=NSEC); r.update({f"s_{k}": V.ds(o.r2, v)[h].sum() for k, v in rules.items()}, hid=int(h.sum())); r["by_slice"] = {k: b(V.ds(o.r2, v)).tolist() for k, v in rules.items()}; r["mean_gain"] = b(((o.n - o.mu_model)**2 - o.r2) / o.V).tolist()
            d = np.log(o.var(o.c) / o.V); 
            if d[h].std() > 1e-9: q = np.argsort(np.argsort(d[h])) * 3 // h.sum()
            else: q = np.full(h.sum(), 1)
            for nmq, sel in [("tight", q == 0), ("middle", q == 1), ("loose", q == 2)]: k = np.where(h)[0][sel]; r[nmq] = [float(o.r2[k].sum()), float(o.fl[k].sum()), float(o.er[k].sum()), float((o.mu[k]**2).sum()), float(o.var(o.c)[k].sum()), float(o.V[k].sum()), int(len(k))]
            q = np.argsort(np.argsort(o.p[h])) * 10 // h.sum()
            for nmq, sel in [("low10", q == 0), ("high10", q == 9), ("sub", up[h] < 1), ("psub", o.p[h] < 1)]: k = np.where(h)[0][sel]; r[nmq] = [float(o.r2[k].sum()), float(o.fl[k].sum()), float(o.er[k].sum()), float((o.mu[k]**2).sum()), float(o.var(o.c)[k].sum()), float(o.V[k].sum()), int(len(k))]
        R.append(r)
    if MAPS: np.savez(f"{out}/maps/{os.path.basename(f)}", **keep)
    return R
if __name__ == "__main__":
    src, means, out = sys.argv[1:4]; MAPS = os.environ.get("MAPS", "1") == "1"; os.makedirs(out + "/maps", exist_ok=True); genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy").astype(np.int32); NT = C.sum(1).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; NSEC = sec.max() + 1; lab = meta.cell_class.to_numpy(); names = {t.replace("/", "-").replace(" ", "_"): t for t in set(lab)}; FI = sorted(f for f in glob.glob(means + "/*.npz") if ".tmp" not in f); T = {}
    def prep(t): i = np.where(lab == t)[0]; return t, i, V.patterns(C[i], np.maximum(NT[i], 1), sec[i])
    for t in {names[os.path.basename(f).split("__")[0]] for f in FI}: t, i, F = prep(t); pos = np.full(len(lab), -1, np.int32); pos[i] = np.arange(len(i)); T[t] = dict(F=F, pos=pos)
    print(len(FI), "pairs", flush=True); FI.sort(key=lambda f: -os.path.getsize(f))
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: d = pd.DataFrame(sum(p.imap_unordered(one, FI, 1), []))
    d.to_parquet(out + "/pairs.parquet"); print("done", len(d))
