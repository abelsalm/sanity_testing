"""Is the fast engine right? Small tissue (4 slices of Pvalb), genes drawn from the priors.
 usage: test_fast.py prior <chains>            data switched off: every move together must give the priors back (both modes)
        test_fast.py pairs <out> <genes> [frozen,frozen2,map,local]       long walks of the frozen engine, of the fast engine in each mode: same posterior? (difference / its Monte Carlo error should look like a standard normal)
        test_fast.py chains <out> <genes> <walks>    several independent walks per gene and engine; the error is the spread between walks (rounds: env ROUNDS=180,960)
        test_fast.py calib <out> <seed> <genes> <rounds of warm-up> <rounds used> [fast|frozen]    are the settings and the maps inside their bars at the right rate?"""
import sys, os, time, math, numpy as np, pandas as pd; from multiprocessing import Pool; import bayes as B, fast, fastlib as F, calib_bayes as K
KT = B.KT
def tissue(step=1): m = pd.read_parquet(K.S + "/meta.parquet"); b = pd.factorize(m.cell_section, sort=True)[0]; NT = np.load(K.S + "/counts.npy").sum(1).astype(float); k = np.where((m.cell_class == "Pvalb").to_numpy() & np.isin(b, [6, 12, 18, 24]))[0][::step]; return dict(g=B.Tissue(m[["coord_X", "coord_Y"]].to_numpy()[k], b[k]), N=NT[k])
def stats(P):      # per round: log tau, l0, log om, log p, level of the law, spread of the law, number of Gaussians in use
    w, a, v = P[:, 5:5 + KT], P[:, 5 + KT:5 + 2 * KT], P[:, 5 + 2 * KT:]; m = (w * a).sum(1); return np.c_[P[:, :4], m, .5 * np.log((w * (v + (a - m[:, None])**2)).sum(1)), (w > .02).sum(1), P[:, 4] == 0]
NAMES = ["log_tau", "l0", "log_om", "lp", "level", "spread", "K", "Ru0"]
def prior(z):
    seed, mode = z; T = W; g = T["g"]; rng = np.random.default_rng(seed); F.quick = lambda *a: 0.; F.L = None
    fast.F.cells = lambda n, lN, lg, m, S, w, a, v, t, lw, grad=False, skip=0.: (np.zeros((len(n), 3)), np.zeros(3 * KT)) if grad else np.zeros((len(n), 3)); fast.F.ep32 = lambda d, X, Y, l, z, law, lam, b, t, lw, **k: dict(ev=0., lam=lam, b=b, m=0 * b, S=0 * b + z, mc=0 * b, Sc=0 * b + z, it=1, ok=True)
    s = fast.Fast(np.ones(g.n, int), np.full(g.n, 200.), g, seed, c0=-5.); s.force = mode == "local"; s.warm(120); P = []; X2 = []
    for t in range(1500): s.sweep(); P.append(np.r_[s.phi, 0., s.ru, *s.law()]); X2.append(np.mean([float(x @ x) / len(x) for x in s.xi]))
    X = stats(np.array(P)); a = np.array(P); return dict(mode=mode, tau=np.exp(X[:, 0]).mean(), tau2=np.exp(2 * X[:, 0]).mean(), l=(X[:, 1].mean() - g.l_mean) / g.l_sd, l2=((X[:, 1] - g.l_mean)**2).mean() / g.l_sd**2, om=np.exp(X[:, 2]).mean(), ru0=X[:, 7].mean(), xi=np.mean(X2), centre=(a[:, 5 + KT:5 + 2 * KT].mean() + 5) / 3, centre2=((a[:, 5 + KT:5 + 2 * KT] + 5)**2).mean() / 9, sd=np.sqrt(a[:, 5 + 2 * KT:]).mean(), wmax=a[:, 5:5 + KT].max(1).mean())
def pairs(z):
    r, how = z; g, N = W["g"], W["N"]; n, x, s, q = K.gene(np.random.default_rng([99, r]), g, N); t0 = time.time()
    if how != "frozen": fast.Fast.force = how == "local"
    try: f = B.sample(n, N, g, seed=r + (1000 if how == "frozen2" else 0), warm=200, draws=2500, thin=50, c0=q["c0"], Engine=None if how.startswith("frozen") else fast.Fast)
    except Exception as e: print("FAILED", z, repr(e), flush=True); return None
    X = stats(f["trace"]); o = dict(rep=r, how=how, realised=n.mean(), seconds=time.time() - t0, **{"acc_" + k: v for k, v in f["acc"].items()})
    for j, k in enumerate(NAMES): e = max(B.ess(X[:, j]), 2.); o.update({k: X[:, j].mean(), k + "_se": X[:, j].std() / e**.5 + 1e-9, k + "_ess": e})
    return o
def calib(z):
    seed, r, wm, dr, eng = z; g, N = W["g"], W["N"]; n, x, s, q = K.gene(np.random.default_rng([seed, r]), g, N); t0 = time.time()
    try: f = B.sample(n, N, g, seed=r, truth=x, true_s=s - s.mean(), c0=q["c0"], warm=wm, draws=dr, thin=dr // 40, Engine=fast.Fast if eng == "fast" else None)
    except Exception as e: print("FAILED", z, repr(e), flush=True); return None
    P = f["trace"]; return dict(rep=r, mode=eng, realised=n.mean(), tau=math.exp(q["phi"][0]), L=math.exp(q["phi"][1]), om=math.exp(q["phi"][2]), **{"pit_" + k: float((P[:, j] < q["phi"][j]).mean()) for j, k in enumerate(("tau", "L", "om"))}, cover_s=((f["us"] > .05) & (f["us"] < .95)).mean(), cover_x=((f["u"] > .05) & (f["u"] < .95)).mean(), ess_tau=B.ess(P[:, 0]), ess_lp=B.ess(P[:, 3]), lp=P[:, 3].mean(), seconds=time.time() - t0)
def chains(z):
    r, how, c = z; g, N = W["g"], W["N"]; n, x, s, q = K.gene(np.random.default_rng([77, r]), g, N); t0 = time.time()
    try: f = B.sample(n, N, g, seed=1000 * r + c + (500 if how == "frozen" else 0), warm=ROUNDS[0], draws=ROUNDS[1], thin=ROUNDS[1] // 40, c0=q["c0"], Engine=None if how == "frozen" else fast.Fast)
    except Exception as e: print("FAILED", z, repr(e), flush=True); return None
    X = stats(f["trace"]); return dict(rep=r, how=how, chain=c, realised=n.mean(), seconds=time.time() - t0, **{k: X[:, j].mean() for j, k in enumerate(NAMES)}, map_mean_sd=f["s"].std(), map_error=np.sqrt(f["vs_cell"] + f["vs_model"]).mean(), x_error=np.sqrt(f["v_cell"] + f["v_model"]).mean())
def judge_chains(d):
    """Engines compared with the spread between independent walks as the only measure of error."""
    from scipy.stats import t as T, binomtest; Q = NAMES[:6] + ["Ru0", "map_mean_sd", "map_error", "x_error"]; R = []
    for k in Q:
        g = d.groupby(["how", "rep"])[k].agg(["mean", "var", "size"]); a, b = g.loc["fast"], g.loc["frozen"]; i = a.index[(a["size"] >= 4)].intersection(b.index[b["size"] >= 4]); a, b = a.loc[i], b.loc[i]; D = a["mean"] - b["mean"]; va, vb = a["var"] / a["size"], b["var"] / b["size"]; df = (va + vb)**2 / (va**2 / (a["size"] - 1) + vb**2 / (b["size"] - 1) + 1e-300); p = 2 * T.sf(np.abs(D) / np.sqrt(va + vb + 1e-300), np.maximum(df, 1)); u = int((p < .05).sum())
        R.append(dict(what=k, genes=len(i), mean_diff=D.mean(), se=D.std() / len(i)**.5, z=D.mean() / (D.std() / len(i)**.5), genes_p05=u, chance=binomtest(u, len(i), .05, alternative="greater").pvalue, spread_ratio=np.exp(.5 * np.log((a["var"] + 1e-12) / (b["var"] + 1e-12)).median())))
    print(d.groupby("how").agg(walks=("rep", "size"), seconds=("seconds", "mean")).round(1).to_string()); print(pd.DataFrame(R).round(4).to_string(index=False)); print("RULE: |z| < 3 and chance > .01 for every line")
if __name__ == "__main__":
    what = sys.argv[1]; W = tissue(4 if what == "prior" else 1); ROUNDS = tuple(map(int, os.environ.get("ROUNDS", "180,960").split(","))); pd.set_option("display.width", 220)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p:
        if what == "prior": d = pd.DataFrame(p.map(prior, [(i, md) for md in ("map", "local") for i in range(int(sys.argv[2]))], 1)); g = d.groupby("mode"); print("expected: tau 1, tau2 2, l 0, l2 1, om .994, ru0 .333, xi 1, centre 0, centre2 1, sd .994, wmax: %.3f" % np.mean([np.random.default_rng(i).dirichlet(np.full(KT, 1 / KT)).max() for i in range(20000)])); print(g.mean().round(3).to_string()); print("standard error"); print(g.sem().round(3).to_string())
        elif what == "chains": d = pd.DataFrame([x for x in p.imap_unordered(chains, [(r, h, c) for h in ("frozen", "fast") for c in range(int(sys.argv[4])) for r in range(int(sys.argv[3]))], 1) if x]); d.to_parquet(sys.argv[2]); judge_chains(d)
        else:
            f, J = (pairs, [(r, h) for h in (sys.argv[4].split(",") if len(sys.argv) > 4 else ("frozen", "frozen2", "map", "local")) for r in range(int(sys.argv[3]))]) if what == "pairs" else (calib, [(int(sys.argv[3]), r, int(sys.argv[5]), int(sys.argv[6]), sys.argv[7] if len(sys.argv) > 7 else "fast") for r in range(int(sys.argv[4]))]); d = pd.DataFrame([x for x in p.imap_unordered(f, J, 1) if x]); d.to_parquet(sys.argv[2]); print("done", len(d))
