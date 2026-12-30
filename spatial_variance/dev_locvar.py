"""Variance step only, on fake genes whose map was already fitted. usage: dev_locvar.py <..._genes folder> <types>"""
import sys, os, glob; import sim_locvar as Q; from sim_locvar import *
def go(f):
    sc, r = os.path.basename(f)[:-4].split("_")[0], int(f[:-4].split("_")[-1]); t = os.path.basename(f)[len(sc) + 1:-4].rsplit("_", 1)[0].replace("_", " "); z = np.load(f); W = T[t]; out = []
    for nm, F in (("place", None), ("alike", W["F"][1][r % 10])):
        o = V.measure(z["n"], z["N"], z["mu"], z["rel"], z["lr"], W["P"], W["sec"], F); sub, c2 = z["sub"], z["c2"]; ct = np.where(sub, -.4 / o.mt, c2); pt = np.where(sub, .6, 1 + c2 * o.mt); d = 1.645 * o.se; up = o.p + 1.96 * o.se * o.mt; cr = lambda a, b: np.corrcoef(a, b)[0, 1] if a.std() > 1e-9 and b.std() > 1e-9 else np.nan
        out.append(dict(scenario=sc, type=t, rep=r, how=nm, m=z["lt"].mean(), cover=((ct > o.c - d) & (ct < o.c + d)).mean(), phi_true=pt.mean(), phi_est=o.p.mean(), corr_phi=cr(np.log(o.p), np.log(pt)), corr_c=cr(o.c, ct), ratio_c=o.c.mean() / ct.mean() if ct.mean() > 0 else np.nan, rmse=np.sqrt(((np.log(o.p) - np.log(pt))**2).mean()), below=(up < 1).mean(), below_in=(up[sub] < 1).mean() if sub.any() else np.nan, below_out=(up[~sub] < 1).mean(), phi_in=np.median(o.p[sub]) if sub.any() else np.nan, p=o.pt[0], local=o.pt[0] < .05, z=o.pt[1], f=o.f, k0=o.k0, chosen=np.isfinite(o.k0), gain=o.gain, b=o.tr["b"], sdc=o.c.std() / abs(o.c.mean()), bar=np.median(o.se) / abs(o.c.mean()), z2=np.mean(((o.r2 - o.fl) / o.er)[o.er > 0]) if sc == "P0" else np.nan))
    return out
if __name__ == "__main__":
    d0, ty = sys.argv[1], sys.argv[2].split("+"); F = [f for f in glob.glob(d0 + "/*.npz") if any("_" + t.replace(" ", "_") + "_" in f for t in ty)]; meta = pd.read_parquet(f"{SRC}/input/meta.parquet"); C = np.load(f"{SRC}/input/counts.npy", mmap_mode="r"); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; Q.T = T = {}
    for t in ty: i = np.where((meta.cell_class == t).to_numpy())[0]; X = C[i]; N = X.sum(1).astype(float); T[t] = dict(i=i, P=XY[i], sec=sec[i], N=N, F=V.patterns(X, N, sec[i]))
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: d = pd.DataFrame(sum(p.imap_unordered(go, F, 1), []))
    d.to_parquet(d0 + "_dev.parquet"); pd.set_option("display.width", 260); print(len(F), "genes"); print(d.groupby(["how", "scenario"])[["cover", "phi_true", "phi_est", "corr_phi", "corr_c", "ratio_c", "rmse", "below_in", "below_out", "phi_in", "local", "z", "chosen", "f", "gain", "b", "bar"]].mean().round(3).to_string())
