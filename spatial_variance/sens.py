"""How much do the hand-made choices matter? Same random gene x type pairs of mouse 1, same hidden cells, one choice changed at a time.
usage: sens.py <Sanity run folder> <out.parquet> <n pairs> <variants separated by commas | all>"""
import sys, os, time, math, numpy as np, pandas as pd
from multiprocessing import Pool
import mixlaw as X; from ladder import Geometry
V = dict(ref={}, kernel_exp=dict(kind="exp"), kernel_rbf=dict(kind="rbf"), ranges_fine=dict(LS=[100 * 2**(k / 2) for k in range(9)]), ranges_wide=dict(LS=[50., 100., 200., 400., 800., 1600., 3200.]), kmax2=dict(kmax=2), kmax6=dict(kmax=6), best_K=dict(best=1), folds_seed=dict(seed=1), pull_weak=dict(pull=.25), pull_strong=dict(pull=4.), basis_fine=dict(tol=.005), no_widening=dict(NEG=0.))
ORIG = X.fit_law
def fit_law(d, m, S, L, iters=60):
    """Copy of mixlaw.fit_law with the strength of the weak pull multiplied by PULL."""
    from scipy.optimize import minimize
    n, lN, lg = d; K = len(L[0]); c0 = math.log(max(n.sum(), .5) / np.exp(lN).sum()); x0 = X.pack(L); x0[:K] -= x0[:K].mean(); bd = [(-7, 7)] * K + [(c0 - 9, c0 + 6)] * K + [(-8, 2.5)] * K
    def f(p):
        w, a, v = X.unpack(p); o, G = X.terms(n, lN, lg, m, S, w, a, v, X._t, X._lw); y = p[2 * K:] - math.log(.3); pen = PULL * (.5 * (y**2).sum() / 4 + .5 * ((a - c0)**2).sum() / 9 - np.log(w).sum()); G = G.copy(); G[:K] += PULL * (1 - K * w); G[K:2 * K] -= PULL * (a - c0) / 9; G[2 * K:] -= PULL * y / 4
        return -o[:, 0].sum() + pen, -G
    r = minimize(f, np.clip(x0, [b[0] for b in bd], [b[1] for b in bd]), jac=True, method="L-BFGS-B", bounds=bd, options=dict(maxiter=iters, ftol=1e-9, gtol=1e-3)); return X.unpack(r.x), float(r.fun)
def one(z):
    global PULL
    t, g, name = z; o = V[name]; W = T[t]; i, j = W["i"], W["j"]; n, y = C[i, g].astype(int), C[j, g].astype(int); t0 = time.time(); X.LS = o.get("LS", LS0); X.NEG = o.get("NEG", .8); PULL = o.get("pull", 1.); X.fit_law = fit_law if "pull" in o else ORIG; ch = X.choose; k = o.get("kmax", 4)
    geo = Geometry(XY[i], sec[i], XY[j], sec[j], kind_s=o.get("kind", "m32"), tol=o.get("tol", .02)); z0 = np.zeros(len(i)); zj = np.zeros(len(j)); laws, _, k0, _ = X.flat(n, N[i], kmax=1); mid = X.LS.index(400.)
    mu, lv = X.moments(n, N[i]); r = X.climb(n, N[i], geo, mid, (np.ones(1), np.r_[mu], np.r_[math.exp(lv) * .7])); d = (n.astype(float), np.log(N[i]), X.LG[n]); L, s, kk, b = X.choose(d, *r["F"].without_self(), r["law"], seed=o.get("seed", 0), kmax=k); kk = b if "best" in o else kk; q = r if kk == 1 else X.climb(n, N[i], geo, X.LS.index(r["L"]), L[kk - 1], r["tau2"], r["F"]); sc = lambda f: X.score_new(y, N[j], *X.new_state(f, geo), f["law"]).sum()
    return dict(type=t, gene=int(g), variant=name, mean=n.mean(), M1=X.score_new(y, N[j], zj, zj, laws[0]).sum(), M2=sc(r), M2K=sc(q), K=kk, L=q["L"], seconds=time.time() - t0)
if __name__ == "__main__":
    src, out, npair, vs = sys.argv[1], sys.argv[2], int(sys.argv[3]), list(V) if sys.argv[4] == "all" else sys.argv[4].split(","); LS0 = X.LS; m = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy"); N = C.sum(1).astype(float); XY = m[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(m.cell_section, sort=True)[0]; hid = np.random.default_rng(11).random(len(N)) < .1; T = {}
    for t in m.cell_class.unique(): k = (m.cell_class == t).to_numpy(); T[t] = dict(i=np.where(k & ~hid)[0], j=np.where(k & hid)[0])
    A = [(t, g) for t in T for g in range(C.shape[1]) if C[T[t]["i"], g].sum() >= 20]; rng = np.random.default_rng(77); A = [A[u] for u in rng.choice(len(A), npair, replace=False)]; J = sorted([(t, g, v) for t, g in A for v in vs], key=lambda z: -len(T[z[0]]["i"])); t0 = time.time()
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: d = pd.DataFrame(p.map(one, J, 1))
    d.to_parquet(out); print(f"done {len(d)} fits {time.time()-t0:.0f}s, longest {d.seconds.max():.0f}s")
