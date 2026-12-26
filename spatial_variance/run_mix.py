"""Real data, one mouse. usage: run_mix.py <Sanity run folder> <out> <cells|half|patch|all> <types separated by commas | POOL> [n genes]
 cells: 10% of the cells hidden (same cells as before)   half: half of the molecules hidden   patch: whole discs of tissue hidden (radius 150 um, about 10% of the cells)   all: full data -> maps and expression
Models: M1 = one Gaussian per type, no map | M1K = K chosen, no map | M2 = map + one Gaussian | M2K = map + K chosen | M2_4 = map + 4 | POOL: M0 = Sanity (all cells together, one Gaussian), M0_4 = same with 4 Gaussians."""
import sys, os, time, math, numpy as np, pandas as pd
from multiprocessing import Pool
from ladder import Geometry
from mixlaw import *
def patches(XY, sec, R=150., share=.1, seed=21):
    """Discs centred on random cells of each slice, until `share` of its cells is hidden."""
    rng = np.random.default_rng(seed); h = np.zeros(len(XY), bool)
    for u in np.unique(sec):
        i = np.where(sec == u)[0]
        for c in rng.permutation(i):
            if h[i].mean() >= share: break
            h[i] |= ((XY[i] - XY[c])**2).sum(1) < R * R
    return h
def random_pairs(T, S, genes, n):
    """The random gene x type pairs of run_bayes.py (at least 20 visible molecules), so that every model is run on the same ones. T must hold every type."""
    J = [(t, g) for t in sorted(T) for g in range(len(genes)) if S[T[t]["i"], g].sum() >= 20]; return {J[u] for u in np.random.default_rng(2024).choice(len(J), n, replace=False)}
def one(z):
    t, g = z; W = T[t]; i, j = W["i"], W["j"]; n = SRC[i, g].astype(int); N = NS[i]; t0 = time.time()
    if n.sum() < 20: return [], None, None
    zi = np.zeros(len(i)); base = dict(type=t, gene=genes[g], cells=len(i), mean=n.mean()); R, per = [], {}
    if task in ("cells", "patch"): y, Ny = C[j, g].astype(int), NT[j]; sc = lambda st, L: score_new(y, Ny, *(st or (np.zeros(len(j)), np.zeros(len(j)))), L); bj = sec[j]
    elif task == "half": b = C[i, g].astype(int) - n; NB = NT[i] - N; sc = lambda st, L: score_half(n, b, N, NB, *(st or (zi, zi)), L); bj = sec[i]
    def add(m, L, st, fs, **kw):
        o = dict(base, model=m, K=len(L[0]), w=L[0].tolist(), a=L[1].tolist(), v=L[2].tolist(), **kw)
        if task != "all": s = sc(st, L); o["score"] = s.sum(); o["ntest"] = len(s); per[m] = np.bincount(bj, s, minlength=NSEC)
        if task == "half": p = summary(n, N, *(fs or (zi, zi)), L); o["err"] = float((((b - NB * p[2])**2 - b) / NB).mean())
        R.append(o)
    laws, s, k0, _ = flat(n, N)
    if t == "POOL": add("M0", laws[0], None, None); add("M0_4", laws[3], None, None); return R, per, None
    add("M1", laws[0], None, None); add("M1K", laws[k0 - 1], None, None); M, c = full(n, N, W["geo"]); keep = None
    for m, k in (("M2", 1), ("M2K", c["k"]), ("M2_4", 4)):
        r = M[k]; fs = r["F"].without_self(); st = fs if task in ("half", "all") else new_state(r, W["geo"]); add(m, r["law"], st, fs, best=c["best"], range_um=r["L"], tau2=r["tau2"], ev=r["ev"], conv=r["conv"], cut=r["cut"], cv=(c["cv"] - c["cv"][0]).tolist(), sd_map=float(r["F"].m.std()), seconds=time.time() - t0)
        if task == "all" and m in ("M2", "M2K"): p = summary(n, N, *fs, r["law"]); lo = int(np.argmin(r["law"][1])); q = np.stack([r["F"].m, np.sqrt(r["F"].S), p[0], np.sqrt(p[1]), p[3][:, lo] if k > 1 else zi]).astype(np.float32); keep = q if keep is None else np.concatenate([keep, q])
    return R, per, keep
if __name__ == "__main__":
    src, out, task, types = sys.argv[1:5]; ng = int(sys.argv[5]) if len(sys.argv) > 5 else 0; os.makedirs(out, exist_ok=True); genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy"); NT = np.load(f"{src}/input/N.npy") if os.path.exists(f"{src}/input/N.npy") else C.sum(1).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; NSEC = sec.max() + 1
    SRC = np.load(f"{src}/input/half.npy") if task == "half" else C; NS = SRC.sum(1).astype(float) if task == "half" else NT; ok = (NS > 0) & (NT - NS > 0) if task == "half" else np.ones(len(NT), bool); hid = np.random.default_rng(11).random(len(NT)) < .1 if task == "cells" else patches(XY, sec) if task == "patch" else np.zeros(len(NT), bool); T = {}; t0 = time.time()
    if os.environ.get("DROP"):      # control: remove cells whose counts are better explained by the average profile of another type than by their own label
        TY = meta.cell_class.unique().tolist(); lab = np.array([TY.index(x) for x in meta.cell_class]); pr = np.log(np.stack([(C[lab == u].sum(0) + .5) / (C[lab == u].sum() + .5 * C.shape[1]) for u in range(len(TY))]).T); bad = np.concatenate([(C[u:u + 20000].astype(float) @ pr).argmax(1) for u in range(0, len(C), 20000)]) != lab; ok &= ~bad; print("cells removed", bad.mean().round(3))
    for t in (sorted(meta.cell_class.unique()) if types == "ALL" else types.split(",")):
        k = np.ones(len(NT), bool) if t == "POOL" else (meta.cell_class == t).to_numpy(); i, j = np.where(k & ~hid & ok)[0], np.where(k & hid & ok)[0]; T[t] = dict(i=i, j=j, geo=None)
        if t != "POOL": T[t]["geo"] = Geometry(XY[i], sec[i], *((XY[j], sec[j]) if len(j) else (None, None))); [T[t]["geo"].R(0, L) for L in LS]
    G = np.linspace(0, len(genes) - 1, ng).astype(int) if ng else np.arange(len(genes)); J = sorted([(t, g) for t in T for g in G], key=lambda z: -len(T[z[0]]["i"]) * math.sqrt(SRC[T[z[0]]["i"][:2000], z[1]].mean() + .05)); R, P, maps = [], [], {}
    if os.environ.get("PAIRS"): keep = random_pairs(T, SRC, genes, int(os.environ["PAIRS"])); J = [z for z in J if z in keep]
    print(len(J), "pairs, hidden", hid.mean().round(3), f"ready {time.time()-t0:.0f}s", flush=True)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p:
        for z, (r, per, k) in zip(J, p.imap(one, J, 1)):
            R += r; P += [dict(type=z[0], gene=genes[z[1]], model=m, **{f"b{u}": x for u, x in enumerate(v)}) for m, v in (per or {}).items()]
            if k is not None: maps.setdefault(z[0], {})[genes[z[1]]] = k
    tag = f"{task}_{types.split(',')[0].replace('/', '-').replace(' ', '_')}"; pd.DataFrame(R).to_parquet(f"{out}/{tag}.parquet")
    if P: pd.DataFrame(P).to_parquet(f"{out}/slices_{tag}.parquet")
    for t, v in maps.items(): np.savez(f"{out}/maps_{t.replace('/', '-').replace(' ', '_')}.npz", index=T[t]["i"], **v)
    print(f"done {time.time()-t0:.0f}s")
