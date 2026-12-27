"""Tests of gpu.py on the toy. usage: test_gpu.py values <toy> <cpu values>  |  matrix  |  time <toy> <model> <genes,genes,...>  |  chains <toy> <out> <model> <genes> <warm> <draws> <walks>"""
import sys, time, math, numpy as np, torch, gpu; mode = sys.argv[1]; dev = "cuda" if torch.cuda.is_available() else "cpu"; print(torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"); sync = torch.cuda.synchronize if dev == "cuda" else lambda: None; torch.set_grad_enabled(False)
def timed(f, k=3): f(); sync(); t = time.perf_counter(); [f() for _ in range(k)]; sync(); return (time.perf_counter() - t) / k
if mode == "values":
    z, c = np.load(sys.argv[2]), np.load(sys.argv[3]); G = len(c["ev"]); s = gpu.GPU(gpu.Toy(z, np.arange(G), dev)); T = lambda x: torch.as_tensor(x, device=dev); s.phi, s.ru, s.q = T(c["phi"]), T(c["ru"]), T(c["q"]); s.xi = T(c["xi"]); s.l = s.field_l(s.phi, s.ru, s.xi); s.R = s.inverse(s.l); E = s.run(E=dict(lam=s.zero + 1e-4, b=s.zero)); ev = E["ev"].reshape(G, -1).cpu().numpy(); d = ev - c["ev"]; good = c["ok"] & np.isfinite(ev)
    print("slices settled: C %d, GPU %d of %d; log p difference: largest %.4f, sd %.5f" % (c["ok"].sum(), np.isfinite(ev).sum(), ev.size, np.abs(d[good]).max(), d[good].std())); m = np.zeros((G, len(z["N"]))); ix = z["ix"]; mm = E["m"].reshape(G, *ix.shape).cpu().numpy()
    for i in range(len(ix)): j = ix[i][ix[i] >= 0]; m[:, j] = mm[:, i, :len(j)]
    print("map: largest difference in one cell %.5f (genes where all slices settled)" % np.abs(m - c["m"])[good.all(1)].max())
elif mode == "matrix":
    for dt in (torch.float32, torch.float64):
        for n, N in ((600, 64), (600, 256), (1200, 64)):
            A = torch.randn(N, n, n, dtype=dt, device=dev); A = A @ A.mT / n + torch.eye(n, dtype=dt, device=dev); L = torch.linalg.cholesky(A); I = torch.eye(n, dtype=dt, device=dev).expand(N, n, n); o = {"library Cholesky": timed(lambda: torch.linalg.cholesky_ex(A)), "library Cholesky+inverse": timed(lambda: torch.linalg.solve_triangular(torch.linalg.cholesky_ex(A)[0], I, upper=False))}
            for b in (32, 64, 128): gpu.BASE = b; o[f"halves {b}: Cholesky+inverse"] = timed(lambda: gpu.chol_inv(A.clone()))
            print(str(dt)[6:], n, "x", N, {k: f"{1e3 * v / N:.3f} ms each" for k, v in o.items()}, "| useful Tflop/s, best: %.2f" % (2 / 3 * n**3 * N / min(list(o.values())[1:]) / 1e12), "error %.1e" % float((gpu.chol_inv(A.clone())[0] @ L - I).abs().max()), flush=True)
elif mode == "time":
    z = np.load(sys.argv[2]); model = sys.argv[3]
    for G in map(int, sys.argv[4].split(",")):
        torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter(); s = gpu.GPU(gpu.Toy(z, np.arange(G), dev), model); s.warm(16); sync(); t1 = time.perf_counter(); [s.sweep() for _ in range(10)]; sync(); t = (time.perf_counter() - t1) / 10; print(f"{model} {G} genes: warm {(t1 - t0) / 16:.2f} s/round, then {t:.3f} s/round, {1e3 * t / G:.1f} ms per gene and round | seconds", {k: round(v / 10, 3) for k, v in s.clock.items()}, "| matrices", {k: v // 10 for k, v in s.count.items()}, "| accepted", {k: round(float(torch.stack(v).mean()), 2) for k, v in s.acc.items()}, "| memory %.1f GB" % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
else:
    z = np.load(sys.argv[2]); out, model = sys.argv[3:5]; G, warm, draws, W = map(int, sys.argv[5:9]); g = np.repeat(np.arange(G), W); r = gpu.sample(gpu.Toy(z, g, dev), model, warm, draws); ix = z["ix"]; f = lambda a: (lambda o: ([o.__setitem__((slice(None), ix[i][ix[i] >= 0]), a[:, i, :(ix[i] >= 0).sum()]) for i in range(len(ix))], o)[1])(np.zeros((len(a), len(z["N"])))); np.savez(out, trace=r["trace"].reshape(G, W, draws, -1), m=f(r["m"]).reshape(G, W, -1), sd=f(r["sd"]).reshape(G, W, -1), warm_s=r["warm_s"], draw_s=r["draw_s"])
    print(f"{model} {G} genes x {W} walks, {warm}+{draws} rounds: {r['warm_s'] + r['draw_s']:.0f} s in all, {(r['warm_s'] + r['draw_s']) / G / W:.2f} s per walk; {1e3 * r['draw_s'] / draws:.0f} ms per round | s/round", {k: round(v, 3) for k, v in r["clock"].items()}, {k: round(v) for k, v in r["count"].items()}, {k: round(float(v.mean()), 2) for k, v in r["acc"].items()})
