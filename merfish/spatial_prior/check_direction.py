"""Is within-type similarity longer along the cortical layers than across them?
Depth direction at each cell = local slope of a layer index (L2/3=1, L4/5=2, L5=3, L6 IT=4, L6 CT=5, L6b=6) over neurons within 250 um.
Pairs of same-type cells are 'across' if within 30 degrees of that direction, 'along' if more than 60 degrees away. Noise-free covariance as in check_spatial.py."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
SRC, OUT = sys.argv[1:3]; m = pd.read_parquet(f"{SRC}/input/meta.parquet"); C = np.load(f"{SRC}/input/counts.npy").astype(float); N = C.sum(1); genes = open(f"{SRC}/input/genes.txt").read().split("\n")[:-1]
XY = m[["coord_X", "coord_Y"]].to_numpy(); IT = ["L2/3 IT", "L4/5 IT", "L5 IT", "L5 ET", "L6 IT", "L6 CT"]; lay = m.cell_class.map({"L2/3 IT": 1, "L4/5 IT": 2, "L5 IT": 3, "L5 ET": 3, "L6 IT": 4, "L6 CT": 5, "L6b": 6}).to_numpy(float); sec = pd.factorize(m.cell_section)[0]
E = np.array([15, 30, 60, 120, 240, 480, 960]); nb = len(E) - 1
R = np.zeros_like(C); V = {}
for t in IT: i = (m.cell_class == t).to_numpy(); mu = C[i].sum(0) / N[i].sum(); R[i] = C[i] - N[i, None] * mu; V[t] = (R[i]**2 - C[i]).sum(0) / (N[i]**2).sum()
def f(s):
    i = np.where(sec == s)[0]; z = i[~np.isnan(lay[i])]; tr = cKDTree(XY[z]); U = np.full((len(m), 2), np.nan)
    for q, nn in zip(z, tr.query_ball_point(XY[z], 250)):
        if len(nn) < 40: continue
        P = XY[z[nn]]; X = np.c_[P - P.mean(0), np.ones(len(nn))]; b, *_ = np.linalg.lstsq(X, lay[z[nn]], rcond=None); g = b[:2]; fit = np.corrcoef(X @ b, lay[z[nn]])[0, 1] if np.ptp(lay[z[nn]]) else 0
        if fit > .6: U[q] = g / np.linalg.norm(g)
    num = np.zeros((len(IT), 2, nb, C.shape[1])); den = np.zeros((len(IT), 2, nb))
    for k, t in enumerate(IT):
        j = i[(m.cell_class.to_numpy()[i] == t) & ~np.isnan(U[i, 0])]
        if len(j) < 2: continue
        D = cdist(XY[j], XY[j]); d = XY[j][None] - XY[j][:, None]; cs = np.abs((d * U[j][:, None]).sum(-1)) / np.maximum(D, 1e-9); b = np.digitize(D, E) - 1
        for o, M in enumerate((cs > np.cos(np.pi / 6), cs < .5)):
            for q in range(nb): W = ((b == q) & M & (D > 0)).astype(float); num[k, o, q] = (R[j] * (W @ R[j])).sum(0); den[k, o, q] = N[j] @ W @ N[j]
    return num, den, (~np.isnan(U[z, 0])).sum(), len(z)
if __name__ == "__main__":
    with Pool(int(os.environ["SLURM_CPUS_PER_TASK"])) as p: r = p.map(f, range(sec.max() + 1), 1)
    num, den = sum(a[0] for a in r), sum(a[1] for a in r); print("neurons with a clear depth direction", sum(a[2] for a in r) / sum(a[3] for a in r))
    c = num / den[..., None]; rows = []
    for k, t in enumerate(IT):
        rho = c[k] / V[t]; sel = (V[t] > 0) & (rho[:, 1].mean(0) > .1)      # genes with some spatial similarity at 30-60 um
        for q in range(nb): rows.append(dict(cell_type=t, from_um=E[q], to_um=E[q+1], genes=int(sel.sum()), across=np.median(rho[0, q, sel]), along=np.median(rho[1, q, sel]), genes_along_higher=float((rho[1, q, sel] > rho[0, q, sel]).mean())))
    d = pd.DataFrame(rows); d.to_csv(f"{OUT}/direction.csv", index=False); print(d.round(3).to_string(index=False))
