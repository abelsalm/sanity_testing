"""Compiles fast_loops.c and fast_ep.c (once per version of the files) and makes them callable from Python."""
import ctypes, hashlib, os, subprocess, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); LIB = os.path.join(sys.prefix, "lib"); FLAGS = "-mavx2 -mfma -fPIC -fopenmp-simd -ftree-vectorize".split()
def build():
    src = [os.path.join(H, f) for f in ("fast_loops.c", "fast_ep.c")]; tag = hashlib.md5(b"".join(open(f, "rb").read() for f in src) + LIB.encode()).hexdigest()[:10]; out = os.path.join(os.environ.get("FASTLIB_DIR", H), f"_fast_{tag}.so")
    if os.path.exists(out): return out
    t = f"{out}.{os.uname().nodename}.{os.getpid()}"
    subprocess.run(["gcc", "-Ofast", *FLAGS, "-c", src[0], "-o", t + "1.o"], check=True); subprocess.run(["gcc", "-O2", *FLAGS, "-c", src[1], "-o", t + "2.o"], check=True); subprocess.run(["gcc", "-shared", "-o", t, t + "1.o", t + "2.o", f"-L{LIB}", "-l:libopenblas.so.0", f"-Wl,-rpath,{LIB}", "-lmvec", "-lm"], check=True); [os.remove(t + x) for x in ("1.o", "2.o")]; os.replace(t, out); return out
L = ctypes.CDLL(build()); L.openblas_set_num_threads(1); D, I, V = ctypes.c_double, ctypes.c_int, ctypes.c_void_p; p = lambda a: a.ctypes.data
L.quick.restype = L.ep.restype = L.ep32.restype = D; L.ep32.argtypes = [I, V, V, V, D, V, V, V, I, V, V, V, I, V, V, I, D, D, D] + [V] * 12; L.quick.argtypes = [I, I, V, V, V, V, V, D, V, V]; L.inverse.argtypes = [I, V, V, V, D, V, V]; L.cells.restype = None; L.cells.argtypes = [I] + [V] * 5 + [I] + [V] * 3 + [I, V, V, D, V, V]; L.ep.argtypes = [I, V, D, D, V, V, V, I, V, V, V, I, V, V, I, D, D, D] + [V] * 10
W32, WU, P64 = {}, {}, {}      # work arrays, one per size
f64 = lambda x: np.ascontiguousarray(x, np.float64)
def cells(n, lN, lg, m, S, w, a, v, t, lw, grad=False, skip=0.):
    C, K = len(n), len(w); o = np.empty((C, 3)); G = np.empty(3 * K); n, lN, lg, m, S, w, a, v = map(f64, (n, lN, lg, m, S, w, a, v)); L.cells(C, p(n), p(lN), p(lg), p(m), p(S), K, p(w), p(a), p(v), len(t), p(t), p(lw), skip, p(o), p(G) if grad else None); return (o, G) if grad else o
def quick(X, Y, l, y, c, k, z):
    """X, Y, l, y, c in single precision; the first k cells have a positive precision, the others a negative one."""
    n = len(X)
    if n not in W32: W32[n] = np.empty((n, n), np.float32); WU[n] = np.empty(n, np.float32)
    return L.quick(n, k, p(X), p(Y), p(l), p(y), p(c), z, p(W32[n]), p(WU[n]))
NUG = 1e-6      # added to the diagonal of the correlation matrix (a map strength of a millionth, for numerical safety)
def inverse(X, Y, l):
    n = len(X); M = np.empty((n, n)); h = D(); bad = L.inverse(n, p(X), p(Y), p(f64(l)), NUG, p(M), ctypes.addressof(h))
    if bad: raise FloatingPointError("correlation matrix")
    return M, h.value
def ep(d, inv, z, law, lam, b, t, lw, iters=25, tol=.01, factor=False, neg=.8, rho=.7):
    """neg: a negative precision may cancel at most this share of what the neighbours know (0 = never negative). rho: how far each round moves (1 = fully). ok: did it really settle?"""
    n = len(lam); lam, b = lam.copy(), b.copy(); m, S, mc, Sc, o, it = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty((n, 3)), I(); M, h = inv; ok = I()
    if n not in P64: P64[n] = np.empty((n, n))
    P = P64[n]; w, a, v = law; ev = L.ep(n, p(M), h, z, p(d[0]), p(d[1]), p(d[2]), len(w), p(w), p(a), p(v), len(t), p(t), p(lw), iters, tol, neg, rho, ctypes.addressof(ok), p(lam), p(b), p(m), p(S), p(mc), p(Sc), p(o), p(P), ctypes.addressof(it))
    return dict(ev=ev, lam=lam, b=b, m=m, S=S, mc=mc, Sc=Sc, it=it.value, ok=bool(ok.value), A=np.tril(P).T.copy(order="F") / np.sqrt(z) if factor else None)      # P in row order: row j = column j of V, entries 0..j
def ep32(d, X, Y, l, z, law, lam, b, t, lw, iters=25, tol=.01, neg=.8, rho=.7):
    """The same in single precision, without the inverse of the correlation matrix. X, Y, l in single precision."""
    n = len(lam); lam, b = lam.copy(), b.copy(); r = np.empty((4, n)); o = np.empty((n, 3)); it, ok = I(), I(); ix = np.empty(n, np.int32); wk = np.empty(7 * n, np.float32)
    if n not in W32: W32[n] = np.empty((n, n), np.float32); WU[n] = np.empty(n, np.float32)
    w, a, v = law; ev = L.ep32(n, p(X), p(Y), p(l), z, p(d[0]), p(d[1]), p(d[2]), len(w), p(w), p(a), p(v), len(t), p(t), p(lw), iters, tol, neg, rho, ctypes.addressof(ok), p(lam), p(b), p(r), p(r) + 8 * n, p(r) + 16 * n, p(r) + 24 * n, p(o), p(W32[n]), p(wk), p(ix), ctypes.addressof(it))
    return dict(ev=ev, lam=lam, b=b, m=r[0], S=r[1], mc=r[2], Sc=r[3], it=it.value, ok=bool(ok.value))
