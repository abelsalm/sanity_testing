"""Do the hand-made choices of the varying range matter? Pairs where the range was found to vary (log BF > 3) in medium-size types; same hidden cells. usage: sens_range.py <Sanity run folder> <folder of run_scale.py cells> <out.parquet>"""
import sys, os, glob, math, time, numpy as np, pandas as pd; from multiprocessing import Pool
import scale as S; from scale import *; from ladder import Geometry
V = dict(ref={}, weaker_variation=dict(OMS=[.2, .4, .8]), stronger_variation=dict(OMS=[.6, 1.2, 2.4]), shorter_scale=dict(RUS=[300., 900.]), longer_scale=dict(RUS=[900., 2700.]), minimum_50um=dict(LMIN=math.log(50.)))
D0 = dict(OMS=S.OMS, RUS=S.RUS, LMIN=S.LMIN)
def one(z):
    t, g, v = z; W = T[t]; i, j, geo = W["i"], W["j"], W["geo"]; n, y = C[i, g].astype(int), C[j, g].astype(int); N = NT[i]; t0 = time.time()
    for k, x in {**D0, **V[v]}.items(): setattr(S, k, x)
    M, c = full(n, N, geo, ks=()); f = M[c["k"]]; av = average(n, N, geo, f); lbf, va, _ = vary(n, N, geo, f); sc = lambda m: log_mix(m, lambda q: score_new(y, NT[j], *state(q, geo), q["law"])).sum(); return dict(type=t, gene=int(g), variant=v, lbf=lbf, M2K=sc([(1., f)]), AVG=sc(av), LOC=sc(combine(av, va, lbf)), seconds=time.time() - t0)
if __name__ == "__main__":
    src, fold, out = sys.argv[1:4]; genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; m = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy"); NT = C.sum(1).astype(float); XY = m[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(m.cell_section, sort=True)[0]; hid = np.random.default_rng(11).random(len(NT)) < .1; q = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{fold}/cells_*.parquet")]); q = q[(q.model == "LOC") & (q.lbf > 3) & q.type.isin(["L5 IT", "L5 ET", "L6 IT", "Astro"])]; T = {}
    for t in q.type.unique(): k = (m.cell_class == t).to_numpy(); i, j = np.where(k & ~hid)[0], np.where(k & hid)[0]; g = Geometry(XY[i], sec[i], XY[j], sec[j]); [g.R(0, L) for L in LS + [300., 500., 900., 1500., 2700.]]; g.D2 = [cdist(p, p, "sqeuclidean") for p in g.P]; T[t] = dict(i=i, j=j, geo=g)
    J = [(a.type, genes.index(a.gene), v) for a in q.itertuples() for v in V]; t0 = time.time()
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: d = pd.DataFrame(p.map(one, J, 1))
    d.to_parquet(out); w = d.assign(gain=d.LOC - d.AVG); print(f"pairs {len(q)}, done {time.time()-t0:.0f}s"); print(w.groupby("variant").agg(gain=("gain", "sum"), LOC=("LOC", "sum"), called=("lbf", lambda s: (s > 3).mean())).round(2).to_string())
