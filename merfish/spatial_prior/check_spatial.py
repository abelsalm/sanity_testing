"""Does space carry information about expression WITHIN a cell type? Premise check + linear prototype of a spatial prior, one mouse at a time.

Model, per gene and per cell type t (rates = share of the cell's molecules):
    rate_c = m_t + s_c + e_c      s = smooth over space, cells of the same type and slice only: cov(d) = P + S*exp(-d/L)
                                  e = own variation of the cell (variance E), counts_c ~ Poisson(N_c * rate_c)
Part 1 (all molecules): noise-free covariance between pairs of cells against distance. For two different cells the counting noise is
    independent, so mean[(n_i-N_i m)(n_j-N_j m)] / mean[N_i N_j] estimates the covariance of the TRUE rates.
Part 2 (count splitting): P,S,L,E are estimated on half A only, rates predicted from half A, scored on the hidden half B.
    Score = mean[((b-N_B p)^2 - b)/N_B]: squared error to the TRUE rate (the counting noise of B is subtracted), weighted by N_B.
"""
import sys, os, json, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
SRC, OUT, NSL = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0
os.makedirs(OUT, exist_ok=True); CPU = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)); K = 20
genes = open(f"{SRC}/input/genes.txt").read().split("\n")[:-1]; G = len(genes)
meta = pd.read_parquet(f"{SRC}/input/meta.parquet"); C = np.load(f"{SRC}/input/counts.npy").astype(np.float64); A = np.load(f"{SRC}/input/half.npy").astype(np.float64)
kept = np.loadtxt(f"{SRC}/sanity_half/cellID.txt", dtype=int); pos_in_sanity = np.full(len(meta), -1); pos_in_sanity[kept] = np.arange(len(kept))
ok = (A.sum(1) > 0) & ((C - A).sum(1) > 0)
if NSL: ok &= meta.cell_section.isin(sorted(meta.cell_section.unique())[:NSL]).to_numpy()
idx = np.where(ok)[0]; meta = meta.iloc[idx].reset_index(drop=True); C, A = C[idx], A[idx]; B = C - A; NC, NA, NB = C.sum(1), A.sum(1), B.sum(1)
XY = meta[["coord_X", "coord_Y"]].to_numpy(); types = meta.cell_class.value_counts().index.tolist(); T = meta.cell_class.map({t: i for i, t in enumerate(types)}).to_numpy()
sec = pd.factorize(meta.cell_section)[0]; nS = sec.max() + 1
rng = np.random.default_rng(1); XYs = XY.copy()          # control: positions shuffled among the cells of one type in one slice
for t in range(len(types)):
    for s in range(nS):
        i = np.where((T == t) & (sec == s))[0]; XYs[i] = XY[rng.permutation(i)]
EDGES = np.array([0, 15, 30, 60, 120, 240, 480, 960, 1920, 3840.]); MID = np.array([10, 22, 45, 90, 180, 360, 720, 1440, 2900.]); nb = len(MID)

def type_means(M, N): return np.stack([M[T == t].sum(0) / N[T == t].sum() for t in range(len(types))])
mC, mA = type_means(C, NC), type_means(A, NA); gC = C.sum(0) / C.sum()
RC, RA = C - NC[:, None] * mC[T], A - NA[:, None] * mA[T]                       # residuals to the type mean
def var_within(M, N, R): return np.stack([(R[T == t]**2 - M[T == t]).sum(0) / (N[T == t]**2).sum() for t in range(len(types))])  # Poisson part removed
VC, VA = var_within(C, NC, RC), var_within(A, NA, RA)

def pairs_same(a):   # sums over same-type pairs of one slice, per distance bin
    which, t, s = a; R, N, P = {"full": (RC, NC, XY), "half": (RA, NA, XY), "shuf": (RA, NA, XYs)}[which]
    i = np.where((T == t) & (sec == s))[0]; num = np.zeros((nb, G)); den = np.zeros(nb)
    if len(i) > 1:
        D = cdist(P[i], P[i]); np.fill_diagonal(D, -1); b = np.digitize(D, EDGES) - 1; r, n = R[i], N[i]
        for k in range(nb):
            W = (b == k).astype(np.float64); num[k] = (r * (W @ r)).sum(0); den[k] = n @ W @ n
    return which, t, num, den
def pairs_cross(s):  # different-type pairs of one slice
    i = np.where(sec == s)[0]; D = cdist(XY[i], XY[i]); b = np.digitize(D, EDGES) - 1; b[T[i][:, None] == T[i][None]] = -1; r, n = RC[i], NC[i]; num = np.zeros((nb, G)); den = np.zeros(nb)
    for k in range(nb):
        W = (b == k).astype(np.float32); num[k] = (r * (W @ r.astype(np.float32))).sum(0); den[k] = n @ (W @ n.astype(np.float32))
    return num, den
def fit_cov(cov, den, var):  # cov(d) = P + S exp(-d/L), both >= 0, weighted by the information in each bin; E = rest of the variance
    best = None; w = np.sqrt(den / max(den.sum(), 1)) if den.sum() else np.zeros(nb); w = np.maximum(w, 0.0)
    w = np.sqrt(w)       # softer weights: far bins hold most pairs, near bins matter most for prediction
    var = max(var, 0.0)
    for L in (30, 60, 120, 240, 480, 960):
        X = np.stack([np.ones(nb), np.exp(-MID / L)], 1) * w[:, None]; c, e = nnls(X, np.nan_to_num(cov) * w)
        if best is None or e < best[0]: best = (e, c[0], c[1], L)
    _, P, S, L = best; tot = P + S
    if tot > var: P, S = (P * var / tot, S * var / tot) if tot > 0 else (0, 0)
    return P, S, L, max(var - P - S, 0.0)

def krige(a):        # best linear prediction of the rate from the K nearest same-type cells of the slice + the cell itself
    t, s = a; i = np.where((T == t) & (sec == s))[0]; n = len(i); out = {k: np.zeros((n, G), np.float32) for k in ("type", "type+cell", "type+space+cell", "shuffled", "space only", "type+space+cell, >20um")}
    if n == 0: return i, out
    m = mA[t]; out["type"][:] = m; out["type+cell"][:] = m + VA[t].clip(0) / (VA[t].clip(0) + m / NA[i][:, None] + 1e-300) * (RA[i] / NA[i][:, None])
    k = min(K + 1, n)
    for name, P, H in (("type+space+cell", XY, HYP["half"]), ("shuffled", XYs, HYP["shuf"]), ("space only", XY, HYP["half"]), ("type+space+cell, >20um", XY, HYP["far"])):
        nn = cKDTree(P[i]).query(P[i], k=k)[1].reshape(n, k); same = nn == np.arange(n)[:, None]
        bad = ~same[:, 0]                       # the cell itself must be first
        for q in np.where(bad)[0]: r_ = [q] + [z for z in nn[q] if z != q]; nn[q] = r_[:k]
        p = P[i][nn]; D = np.sqrt(((p[:, :, None] - p[:, None])**2).sum(-1)); inv = 1 / NA[i][nn]; noise = inv.copy(); eye = np.eye(k)
        if name.endswith("um"): noise[(D[:, 0] < 20) & (nn != np.arange(n)[:, None])] = 1e9   # neighbours that may share molecules get no weight
        for g in range(G):
            Pp, S, L, E = H[t, g]
            if name == "space only": S, E = S + E, 0.0      # all variation forced to be smooth
            if Pp + S + E <= 0 or m[g] <= 0: out[name][:, g] = m[g]; continue
            Q = Pp + S * np.exp(-D / L); c = Q[:, 0].copy(); c[:, 0] += E
            M = Q + eye * E; M[:, np.arange(k), np.arange(k)] += m[g] * noise
            y = RA[i][nn, g] * inv; out[name][:, g] = m[g] + (np.linalg.solve(M, c[..., None])[..., 0] * y).sum(1)
    return i, out

if __name__ == "__main__":
    nT = len(types); tasks = [(w, t, s) for w in ("full", "half", "shuf") for t in range(nT) for s in range(nS)]
    acc = {w: [np.zeros((nT, nb, G)), np.zeros((nT, nb))] for w in ("full", "half", "shuf")}
    with Pool(CPU) as p:
        for w, t, num, den in p.imap_unordered(pairs_same, tasks, 4): acc[w][0][t] += num; acc[w][1][t] += den
    with Pool(min(CPU, 8)) as p: cr = p.map(pairs_cross, range(nS), 1)
    xn, xd = sum(c[0] for c in cr), sum(c[1] for c in cr)
    cov = {w: a[0] / np.maximum(a[1], 1e-9)[:, :, None] for w, a in acc.items()}; print("pairs done", flush=True)
    HYP = {w: np.array([[fit_cov(cov[w][t, :, g], acc[w][1][t], VA[t, g]) for g in range(G)] for t in range(nT)]) for w in ("half", "shuf")}
    dfar = acc["half"][1].copy(); dfar[:, :2] = 0      # same fit without the pairs closer than 30 um
    HYP["far"] = np.array([[fit_cov(cov["half"][t, :, g], dfar[t], VA[t, g]) for g in range(G)] for t in range(nT)])
    print("covariances fitted", flush=True)
    pred = {}
    with Pool(CPU) as p:
        for i, o in p.imap_unordered(krige, [(t, s) for t in range(nT) for s in range(nS)], 1):
            for k, v in o.items(): pred.setdefault(k, np.zeros((len(meta), G), np.float32))[i] = v
    pred["raw"] = (A / NA[:, None]).astype(np.float32)
    x = np.load(f"{SRC}/sanity_half/ltqs_posterior.npy", mmap_mode="r"); q = pos_in_sanity[idx]; assert (q >= 0).all(); pred["Sanity"] = np.exp(np.asarray(x)[:, q].T)
    pred["average"] = np.broadcast_to((A.sum(0) / A.sum()).astype(np.float32), A.shape)
    err = pd.DataFrame({k: (((B - NB[:, None] * v)**2 - B) / NB[:, None]).mean(0) for k, v in pred.items()}, index=genes)
    mg = A.sum(0) / A.sum(); vg = (((A - NA[:, None] * mg)**2 - A).sum(0) / (NA**2).sum()).clip(0); sh = vg / (vg + mg / NA[:, None])
    pred["cell (no type)"] = (mg + sh * (A / NA[:, None] - mg)).astype(np.float32); v = pred["cell (no type)"]; err["cell (no type)"] = (((B - NB[:, None] * v)**2 - B) / NB[:, None]).mean(0)
    floor = 0.05 * mA[T] + 1e-7
    def ll(v): v = np.maximum(v, floor); return (B * np.log(v) - NB[:, None] * v).sum(0)
    lik = pd.DataFrame({k: ll(v) for k, v in pred.items()}, index=genes); err.to_csv(f"{OUT}/heldout_true_error.csv"); lik.to_csv(f"{OUT}/heldout_loglik.csv")
    bytype = [dict(cell_type=types[t], cells=int((T == t).sum()), **{k: float((((((B[T == t] - NB[T == t, None] * v[T == t])**2 - B[T == t]) / NB[T == t, None]).mean(0)) / np.maximum(mA[t], 1e-9)).sum()) for k, v in pred.items()}) for t in range(nT)]
    pd.DataFrame(bytype).to_csv(f"{OUT}/heldout_by_type.csv", index=False)
    # part 1 tables: pooled over types, noise-free
    wT = np.stack([(NC[T == t]**2).sum() for t in range(nT)]); V = (VC * wT[:, None]).sum(0) / wT.sum()
    same = acc["full"][0].sum(0) / acc["full"][1].sum(0)[:, None]; cross = xn / xd[:, None]
    tot = ((C - NC[:, None] * gC)**2 - C).sum(0) / (NC**2).sum()
    gt = pd.DataFrame(dict(gene=genes, mean=gC, var_total=tot, var_within=V, **{f"same_{int(m)}": same[k] for k, m in enumerate(MID)}, **{f"cross_{int(m)}": cross[k] for k, m in enumerate(MID)})); gt.to_csv(f"{OUT}/spatial_covariance.csv", index=False)
    np.savez_compressed(f"{OUT}/per_type.npz", cov=cov["full"], den=acc["full"][1], var=VC, mean=mC, hyp=HYP["half"], hyp_shuf=HYP["shuf"], types=np.array(types), genes=np.array(genes), mid=MID)
    # leakage of molecules between touching cells: a marker of type t*, measured in cells of OTHER types next to / away from a t* cell
    rows = []
    for g in range(G):
        o = np.argsort(-mC[:, g]); t = o[0]
        if mC[t, g] < 5 * np.median(mC[:, g]) or C[:, g].sum() < 5000: continue
        d = np.full(len(T), np.inf)
        for s in range(nS):
            i = np.where(sec == s)[0]; j = i[T[i] == t]
            if len(j): d[i] = cKDTree(XY[j]).query(XY[i])[0]
        far = (T != t) & (d > 40) & (d < 80); row = dict(gene=genes[g], marker_of=types[t])
        for lo, hi in ((0, 10), (10, 15), (15, 20), (20, 30), (30, 40)):
            z = (T != t) & (d >= lo) & (d < hi)       # expected count from the far cells of the same type, so that the type mix does not matter
            base = np.array([C[far & (T == u), g].sum() / max(NC[far & (T == u)].sum(), 1) for u in range(nT)]); row[f"d{lo}_{hi}"] = C[z, g].sum() / max((NC[z] * base[T[z]]).sum(), 1e-9)
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"{OUT}/leakage.csv", index=False)
    # summary
    e = err; print("cells", len(meta), "slices", nS)
    print("share of true variance inside types, median:", np.median(V / tot).round(3)); s2 = V > 0
    print("same-type covariance / within-type variance, median over genes"); print(dict(zip(MID, np.median((same / V)[:, s2], 1).round(3)))); print("different-type:", dict(zip(MID, np.median((cross / V)[:, s2], 1).round(3))))
    print("true error relative to 'type+cell' (median, 10%, 90%)")
    for k in e: r = e[k] / e["type+cell"]; print(f"  {k:16s} {r.median():.3f} {r.quantile(.1):.3f} {r.quantile(.9):.3f}  lower in {(r < 1).sum()}/{G}   loglik higher in {(lik[k] > lik['type+cell']).sum()}")
    if rows: print("leakage, median ratio near/far:", pd.DataFrame(rows).filter(like="d").median(numeric_only=True).round(2).to_dict(), "markers", len(rows))
