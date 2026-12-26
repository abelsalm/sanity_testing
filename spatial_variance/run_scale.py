"""Real data: range of the map chosen (M2K) / averaged (AVG) / varying in space (VAR) / AVG and VAR weighted by evidence (LOC). Same hidden cells or discs as run_mix.py.
usage: run_scale.py <Sanity run folder> <out> <cells|patch|all> <types separated by commas>"""
import sys, os, time, math, numpy as np, pandas as pd
from multiprocessing import Pool
from ladder import Geometry; from run_mix import patches, random_pairs; from scale import *
def one(z):
    t, g = z; W = T[t]; i, j, geo = W["i"], W["j"], W["geo"]; n = C[i, g].astype(int); N = NT[i]; y = C[j, g].astype(int); t0 = time.time(); R, per = [], {}
    if n.sum() < 20: return R, per, None
    base = dict(type=t, gene=genes[g], cells=len(i), mean=n.mean()); M, c = full(n, N, geo, ks=()); f = M[c["k"]]; one_ = [(1., f)]; av = average(n, N, geo, f); lbf, va, c0 = vary(n, N, geo, f); lo = combine(av, va, lbf); keep = None
    for m, mix in (("M2K", one_), ("AVG", av), ("VAR", va), ("LOC", lo)):
        rg = np.log(range_of(mix)); o = dict(base, model=m, K=c["k"], lbf=lbf, parts=len(mix), range_um=math.exp(rg.mean()), spread=rg.std(), om=sum(w * q.get("om", 0) for w, q in mix), seconds=time.time() - t0)
        if task != "all": s = log_mix(mix, lambda q: score_new(y, NT[j], *state(q, geo), q["law"])); o.update(score=s.sum(), ntest=len(s)); per[m] = np.bincount(sec[j], s, minlength=NSEC)
        elif m in ("M2K", "LOC"): a, b, _ = map_of(mix); q = np.stack([a, np.sqrt(b), rg]).astype(np.float32); keep = q if keep is None else np.concatenate([keep, q])
        R.append(o)
    return R, per, keep
if __name__ == "__main__":
    src, out, task, types = sys.argv[1:5]; os.makedirs(out, exist_ok=True); genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy"); NT = np.load(f"{src}/input/N.npy") if os.path.exists(f"{src}/input/N.npy") else C.sum(1).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; NSEC = sec.max() + 1; T = {}; t0 = time.time()
    hid = np.random.default_rng(11).random(len(NT)) < .1 if task == "cells" else patches(XY, sec) if task == "patch" else np.zeros(len(NT), bool)
    for t in (sorted(meta.cell_class.unique()) if types == "ALL" else types.split(",")):
        k = (meta.cell_class == t).to_numpy(); i, j = np.where(k & ~hid)[0], np.where(k & hid)[0]; g = Geometry(XY[i], sec[i], *((XY[j], sec[j]) if len(j) else (None, None))); [g.R(0, L) for L in LS + RUS]; g.D2 = [cdist(p, p, "sqeuclidean") for p in g.P]; T[t] = dict(i=i, j=j, geo=g)
    only = os.environ.get("GENES"); J = sorted([(t, g) for t in T for g in range(len(genes)) if not only or genes[g] in only.split("+")], key=lambda z: -len(T[z[0]]["i"]) * math.sqrt(C[T[z[0]]["i"][:2000], z[1]].mean() + .05)); R, P, maps = [], [], {}
    if os.environ.get("PAIRS"): keep = random_pairs(T, C, genes, int(os.environ["PAIRS"])); J = [z for z in J if z in keep]
    print(len(J), "pairs, hidden", hid.mean().round(3), f"ready {time.time()-t0:.0f}s", flush=True)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p:
        for u, (z, (r, per, k)) in enumerate(zip(J, p.imap(one, J, 1))):
            R += r; P += [dict(type=z[0], gene=genes[z[1]], model=m, **{f"b{u}": x for u, x in enumerate(v)}) for m, v in per.items()]
            if k is not None: maps.setdefault(z[0], {})[genes[z[1]]] = k
            if u % 200 == 0: print(u, f"{time.time()-t0:.0f}s", flush=True)
    tag = f"{task}_{types.split(',')[0].replace('/', '-').replace(' ', '_')}"; pd.DataFrame(R).to_parquet(f"{out}/{tag}.parquet")
    if P: pd.DataFrame(P).to_parquet(f"{out}/slices_{tag}.parquet")
    for t, v in maps.items(): np.savez(f"{out}/maps_{t.replace('/', '-').replace(' ', '_')}.npz", index=T[t]["i"], **v)
    d = pd.DataFrame(R); print(d.groupby("model").score.sum().round(1).to_dict() if "score" in d else "", f"done {time.time()-t0:.0f}s, longest pair {d.seconds.max():.0f}s")
