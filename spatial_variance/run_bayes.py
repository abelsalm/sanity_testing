"""Real data with the one-posterior model. usage: run_bayes.py <Sanity run folder> <out> <cells|patch|half|all> <types separated by commas | ALL> [number of random gene x type pairs, 0 = every pair]
 all + env GENES=a+b+c: full data for chosen genes in every type, saved per cell (cells_<type>.npz, rows: x mean, sd inside one draw, sd between draws, map, its sd, log range, low 5% / middle / high 95% of x, one draw of x)"""
import sys, os, time, math, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.special import pdtr; from run_mix import patches; import bayes as B
ENGINE = __import__("fast").Fast if os.environ.get("ENGINE") == "fast" else None      # ENGINE=fast: same model, faster computation (fast.py)
WARM, DRAWS = map(int, os.environ["ROUNDS"].split(",")) if os.environ.get("ROUNDS") else (180, 960) if ENGINE else (60 * int(os.environ.get("LONG", 3)), 160 * int(os.environ.get("LONG", 3)))      # rounds thrown away, rounds used (40 of them kept)
LONG = int(os.environ.get("LONG", 3))      # length of the walk: 180 rounds thrown away, 480 used
REC = []      # what each draw predicts at the hidden cells; only read, it does not change the draws
def recording(new):
    def f(s): m, S = new(s); REC.append((m, S, *s.law())); return m, S
    return f
B.Chain.new = recording(B.Chain.new)
def calibration(y, N, rng, R=20):
    """Is the hidden count where the model expects it? u = P(count < y) + random share of P(count = y): uniform between 0 and 1 if the predictions and their errors are right."""
    lo = np.zeros(len(y)); at = np.zeros(len(y))
    for m, S, w, a, v in REC: k = rng.choice(len(w), (R, len(y)), p=w); r = N * np.exp(np.minimum(a[k] + m + np.sqrt(v[k] + S) * rng.normal(size=k.shape), 5.)); F = np.where(y > 0, pdtr(y - 1, r), 0.); lo += F.mean(0); at += (pdtr(y, r) - F).mean(0)
    return (lo + rng.random(len(y)) * at) / len(REC)
def one(z):
    try: return one_(z)
    except Exception as e: print('FAILED', z, repr(e), flush=True); return dict(type=z[0], gene=genes[z[1]], model='FB', failed=repr(e), seconds=0.), None, None
def one_(z):
    t, g = z; W = T[t]; i, j = W["i"], W["j"]; n = SRC[i, g].astype(int); N = NS[i]; t0 = time.time(); kw = {}; REC.clear()
    if task in ("cells", "patch"): kw["new"] = (C[j, g].astype(int), NT[j])
    elif task == "half": kw["half"] = (C[i, g].astype(int) - n, NT[i] - N)
    f = B.sample(n, N, W["tis"], Engine=ENGINE, seed=g, warm=WARM, draws=DRAWS, thin=DRAWS // 40, quant=6 if task == "all" else 4 if task == "half" else 0, **kw); P = f["trace"]; e = np.exp(P[:, :3]); o = dict(type=t, gene=genes[g], model="FB", cells=len(i), mean=n.mean(), tau=e[:, 0].mean(), tau_sd=e[:, 0].std(), range_um=math.exp(P[:, 1].mean()), om=e[:, 2].mean(), om_sd=e[:, 2].std(), spread=f["lr"].std(), K_used=(P[:, 5:5 + B.KT] > .02).sum(1).mean(), sd_map=f["s"].std(), v_cell=f["v_cell"].mean(), v_model=f["v_model"].mean(), var_x=f["x"].var(), ess_tau=B.ess(P[:, 0]), ess_L=B.ess(P[:, 1]), ess_lp=B.ess(P[:, 3]), seconds=time.time() - t0, **{"acc_" + k: v for k, v in f["acc"].items()}); per = cell = None
    if f["score"] is not None: o.update(score=f["score"].sum(), ntest=len(f["score"])); per = dict(type=t, gene=genes[g], model="FB", **{f"b{u}": x for u, x in enumerate(np.bincount(sec[j if task != "half" else i], f["score"], minlength=NSEC))})
    if task == "half":      # error on the hidden half (counting noise taken off), and where the hidden counts fall in their predicted range
        b, NB = kw["half"]; o["err"] = float((((b - NB * f["rate"])**2 - b) / NB).mean()); r = NB * np.exp(np.minimum(f["xs"], 0.)); lo = np.where(b > 0, pdtr(b - 1, r), 0.).mean(0); u = lo + np.random.default_rng(g).random(len(b)) * (pdtr(b, r).mean(0) - lo); o.update(in90=((u > .05) & (u < .95)).mean(), pit=np.bincount((u * 20).astype(int).clip(0, 19), minlength=20).tolist())
    if REC: y = C[j, g].astype(float); u = calibration(y, NT[j], np.random.default_rng(g)); o.update(in90=((u > .05) & (u < .95)).mean(), below=(u < .05).mean(), above=(u > .95).mean(), pit=np.bincount((u * 20).astype(int).clip(0, 19), minlength=20).tolist())
    if task == "all": q = np.quantile(f["xs"], [.05, .5, .95], 0); cell = np.stack([f["x"], np.sqrt(f["v_cell"]), np.sqrt(f["v_model"]), f["s"], np.sqrt(f["vs_cell"] + f["vs_model"]), f["lr"], *q, f["xs"][-1]]).astype(np.float32); o["law"] = P[::4, 5:].tolist()
    return o, per, cell
if __name__ == "__main__":
    src, out, task, types = sys.argv[1:5]; npair = int(sys.argv[5]) if len(sys.argv) > 5 else 0; os.makedirs(out, exist_ok=True); genes = open(f"{src}/input/genes.txt").read().split("\n")[:-1]; meta = pd.read_parquet(f"{src}/input/meta.parquet"); C = np.load(f"{src}/input/counts.npy"); NT = np.load(f"{src}/input/N.npy") if os.path.exists(f"{src}/input/N.npy") else C.sum(1).astype(float); XY = meta[["coord_X", "coord_Y"]].to_numpy(); sec = pd.factorize(meta.cell_section, sort=True)[0]; NSEC = sec.max() + 1; T = {}; t0 = time.time()
    SRC = np.load(f"{src}/input/half.npy") if task == "half" else C; NS = SRC.sum(1).astype(float) if task == "half" else NT; ok = (NS > 0) & (NT - NS > 0) if task == "half" else np.ones(len(NT), bool); hid = np.random.default_rng(11).random(len(NT)) < .1 if task == "cells" else patches(XY, sec) if task == "patch" else np.zeros(len(NT), bool); TL = sorted(meta.cell_class.unique()) if types == "ALL" else types.split(",")
    for t in TL: k = (meta.cell_class == t).to_numpy() & ok; i, j = np.where(k & ~hid)[0], np.where(k & hid)[0]; T[t] = dict(i=i, j=j)
    only = os.environ.get("GENES"); J = [(t, g) for t in sorted(T) for g in range(len(genes)) if (genes[g] in only.split("+") if only else SRC[T[t]["i"], g].sum() >= 20)]
    if npair: J = [J[u] for u in np.random.default_rng(2024).choice(len(J), npair, replace=False)]
    if os.environ.get("SUB"): J = J[:int(os.environ["SUB"])]      # first pairs of the random list
    part = os.environ.get("PART")      # "k/m": this job takes every m-th pair, starting at k
    J = sorted(J, key=lambda z: -len(T[z[0]]["i"]) * math.sqrt(SRC[T[z[0]]["i"][:2000], z[1]].mean() + .05)); J = J[int(part.split("/")[0])::int(part.split("/")[1])] if part else J
    for t in {t for t, _ in J}: W = T[t]; i, j = W["i"], W["j"]; W["tis"] = B.Tissue(XY[i], sec[i], *((XY[j], sec[j]) if len(j) else (None, None)))
    print(len(J), "pairs, hidden", hid.mean().round(3), f"ready {time.time()-t0:.0f}s", flush=True); R, P, cells = [], [], {}; tag = f"{task}_{part.replace('/', 'of') if part else TL[0].replace('/', '-').replace(' ', '_')}"
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p:
        for u, (r, per, c) in enumerate(p.imap_unordered(one, J, 1)):
            R.append(r); P += [per] if per else []
            if c is not None: cells.setdefault(r["type"], {})[r["gene"]] = c
            if u % 20 == 19: print(u + 1, f"{time.time()-t0:.0f}s", flush=True); pd.DataFrame(R).to_parquet(f"{out}/{tag}.parquet"); P and pd.DataFrame(P).to_parquet(f"{out}/slices_{tag}.parquet")
    pd.DataFrame(R).to_parquet(f"{out}/{tag}.parquet"); P and pd.DataFrame(P).to_parquet(f"{out}/slices_{tag}.parquet"); [np.savez(f"{out}/cells_{part.replace('/', 'of') if part else ''}_{t.replace('/', '-').replace(' ', '_')}.npz", index=T[t]["i"], **v) for t, v in cells.items()]; print(f"done {time.time()-t0:.0f}s, longest pair {max(r['seconds'] for r in R):.0f}s")
