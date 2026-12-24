"""Counting noise + cell type + smooth mean + smooth variance, for ONE gene in ONE cell type.

    n_c ~ Poisson(N_c exp(mu + s_c + e_c))      counts of cell c, N_c = its total number of molecules
    s   ~ GP(0, tau2 * R(L_s))                  smooth part of the log expression; blocks (slices) are independent
    e_c ~ Normal(0, exp(lv + h_c))              the cell's own deviation, variance v_c = exp(lv + h_c)
    h   ~ GP(0, om2 * R(L_h))                   smooth change of log v over space

How it is solved
  * e_c is integrated out numerically (cell_terms). Its derivatives are exact identities on the posterior moments of e_c.
  * q(s) q(h): Gaussian variational approximation ("chained GP", Saul et al. 2016), natural-gradient updates (Khan & Lin 2017):
    a Newton iteration whose gradient and curvature are averaged over the current uncertainty. So the uncertainty on the mean enters the variance.
  * mu, lv: generalised least squares; tau2, om2: MacKay fixed point; both increase the evidence bound (ELBO). Ranges L: grid.
Models: M1 = no field, M2 = s only, M3 = s and h. M0 (Sanity's prior) = M1 with all cells in one type.
"""
import numpy as np, math
from numba import njit
from scipy.linalg import cholesky, solve_triangular
from numpy.polynomial.hermite import hermgauss
_t, _w = hermgauss(20); _lw = np.log(_w) + _t**2
_tq, _wq = hermgauss(5); ZQ, WQ = _tq * math.sqrt(2), _wq / math.sqrt(math.pi)      # nodes for averages over q(s) and q(h)

@njit(cache=True, fastmath=False)
def _cell(n, lam, v, lg, t, lw):
    """log of  int Poisson(n | lam e^x) Normal(x | 0, v) dx  and derivatives in eta (=log lam) and in log v. Adaptive Gauss-Hermite, 20 nodes."""
    x = 0.0
    if n > lam: x = min(math.log(n / lam), 50.0)     # start at or right of the mode: Newton is then monotone
    for _ in range(60):
        r = lam * math.exp(x); g = n - r - x / v; d = g / (r + 1 / v); x += d
        if abs(d) < 1e-9: break
    sd = 1.0 / math.sqrt(lam * math.exp(x) + 1 / v); K = len(t); m = -1e300
    a = np.empty(K); xs = np.empty(K)
    for k in range(K):
        y = x + 1.4142135623730951 * sd * t[k]; xs[k] = y
        a[k] = n * y - lam * math.exp(y) - 0.5 * y * y / v + lw[k]
        if a[k] > m: m = a[k]
    s0 = s1 = s2 = s3 = s4 = 0.0
    for k in range(K):
        p = math.exp(a[k] - m); y = xs[k]; s0 += p; q = p * y; s1 += q; q *= y; s2 += q; q *= y; s3 += q; s4 += q * y
    m1 = s1 / s0; m2 = s2 / s0; m4 = s4 / s0
    l = m + math.log(s0) + math.log(sd) - 0.5 * math.log(v) - 0.5723649429247001 + n * math.log(lam) - lg   # 0.572..=log(sqrt(pi))
    g1 = m1 / v; h1 = (m2 - m1 * m1) / (v * v) - 1 / v; g2 = 0.5 * (m2 / v - 1); h2 = (m4 - m2 * m2) / (4 * v * v) - m2 / (2 * v)
    return l, g1, h1, g2, h2, m1, m2

@njit(cache=True)
def expected_terms(n, lN, lg, mu, ms, Ss, lv, mh, Sh, field_h, t, lw, zq, wq):
    """Averages of the log-likelihood and its derivatives over q(s_c) q(h_c), for every cell."""
    C = len(n); out = np.zeros((C, 7))
    for c in range(C):
        for i in range(len(zq)):
            lam = math.exp(lN[c] + mu + ms[c] + math.sqrt(Ss[c]) * zq[i]) if Ss[c] > 0 else math.exp(lN[c] + mu + ms[c])
            for j in range(len(zq) if field_h else 1):
                v = math.exp(min(max(lv + (mh[c] + math.sqrt(Sh[c]) * zq[j] if field_h else 0.0), -9.0), 5.0)); w = wq[i] * (wq[j] if field_h else 1.0)
                r = _cell(n[c], lam, v, lg[c], t, lw)
                for k in range(7): out[c, k] += w * r[k]
            if Ss[c] <= 0:
                for k in range(7): out[c, k] /= wq[i]
                break
    return out

@njit(cache=True)
def log_predictive(n, lN, lg, eta, Se, lv, Sh, t, lw, zq, wq):
    """log p(n) for a cell with log mean eta +- sqrt(Se) and log variance lv +- sqrt(Sh), everything integrated."""
    C = len(n); out = np.empty(C); a = np.empty(len(zq)**2)
    for c in range(C):
        m = -1e300; k = 0
        for i in range(len(zq)):
            for j in range(len(zq)):
                r = _cell(n[c], math.exp(lN[c] + eta[c] + math.sqrt(max(Se[c], 0)) * zq[i]), math.exp(min(max(lv[c] + math.sqrt(max(Sh[c], 0)) * zq[j], -9.0), 5.0)), lg[c], t, lw)[0] + math.log(wq[i] * wq[j])
                a[k] = r; k += 1
                if r > m: m = r
        out[c] = m + math.log(np.exp(a - m).sum())
    return out

def corr(D, L, kind="exp"):
    if kind == "exp": return np.exp(-D / L)
    if kind == "m32": z = math.sqrt(3) * D / L; return (1 + z) * np.exp(-z)
    if kind == "rbf": return np.exp(-0.5 * (D / L)**2) + 1e-6 * (D == 0)
    raise ValueError(kind)

class Field:
    """Gaussian field over independent blocks with q = N(m, S), S = (K^-1 + diag(lam))^-1, m = S b."""
    def __init__(s, blocks, Rs, size, n): s.blocks, s.Rs, s.size = blocks, Rs, size; s.m = np.zeros(n); s.S = np.full(n, size); s.lam = np.full(n, 1e-8); s.b = np.zeros(n); s.kl = 0.0; s.df = 0.0; s.quad = 0.0
    def sites(s, g, neg_h, rho=1.0):
        ln = np.maximum(neg_h, 1e-8); s.b = (1 - rho) * s.b + rho * (ln * s.m + g); s.lam = (1 - rho) * s.lam + rho * ln
    def solve(s, shift=True):
        """Posterior for the current sites. Returns the GLS correction of the constant that multiplies this field (0 if shift is False)."""
        num = den = ld = 0.0; keep = []
        for i, R in zip(s.blocks, s.Rs):
            l = np.sqrt(s.lam[i]); K = s.size * R; B = l[:, None] * K * l[None]; B[np.diag_indices(len(i))] += 1; L = cholesky(B, lower=True, overwrite_a=True, check_finite=False)
            V = solve_triangular(L, l[:, None] * K, lower=True, check_finite=False); u1 = solve_triangular(L, l, lower=True, check_finite=False); uy = solve_triangular(L, s.b[i] / l, lower=True, check_finite=False)
            num += u1 @ uy; den += u1 @ u1; ld += 2 * np.log(np.diag(L)).sum(); keep.append((i, L, V, u1, uy))
        d = num / den if shift else 0.0
        for i, L, V, u1, uy in keep:
            s.S[i] = np.maximum(s.size * 1.0 - (V * V).sum(0), 1e-12); s.m[i] = V.T @ (uy - d * u1)
        s.b = s.b - d * s.lam
        s.df = float(s.lam @ s.S); s.quad = float(s.m @ (s.b - s.lam * s.m)); s.kl = 0.5 * (ld - s.df + s.quad); s.keep = keep
        return d
    def predict(s, Rx):     # Rx: list of correlation matrices (new cells x cells of the block)
        out = []; g = s.b - s.lam * s.m
        for (i, L, V, u1, uy), R in zip(s.keep, Rx):
            k = s.size * R; A = solve_triangular(L, (np.sqrt(s.lam[i])[None] * k).T, lower=True, check_finite=False); out.append((k @ g[i], np.maximum(s.size - (A * A).sum(0), 1e-12)))
        return out

def moments(n, N):
    r = n.sum() / N.sum(); v = max(((n - N * r)**2 - n).sum() / max(((N * r)**2).sum(), 1e-12), 0.02); v = min(math.log1p(v), 3.0); return math.log(max(r, 1e-9)) - v / 2, math.log(v)

def fit(n, N, blocks=None, Rs=None, Rh=None, init=None, iters=60, tol=1e-3, tau2=None, om2=None, fixed=False, hold_om2=False):
    """Rs / Rh: lists of correlation matrices per block (None = field absent). fixed=True keeps mu, lv, tau2, om2 at their initial values."""
    n = n.astype(float); lN = np.log(N); lg = np.array([math.lgamma(a + 1) for a in n]); C = len(n); z = np.zeros(C)
    mu, lv = moments(n, N) if init is None else (init["mu"], init["lv"])
    fs = fh = None
    if Rs is not None:
        fs = Field(blocks, Rs, tau2 or (init or {}).get("tau2") or 0.3 * math.exp(lv), C)
        if init is not None and init.get("fs") is not None: o = init["fs"]; fs.m, fs.S, fs.lam, fs.b = o.m.copy(), o.S.copy(), o.lam.copy(), o.b.copy()
        elif init is None: lv += math.log(0.7)
    if Rh is not None:
        fh = Field(blocks, Rh, om2 or (init or {}).get("om2") or 0.2, C)
        if init is not None and init.get("fh") is not None: o = init["fh"]; fh.m, fh.S, fh.lam, fh.b = o.m.copy(), o.S.copy(), o.lam.copy(), o.b.copy()
    last, trace, conv = -np.inf, [], False
    for it in range(iters):
        T = expected_terms(n, lN, lg, mu, fs.m if fs else z, fs.S if fs else z, lv, fh.m if fh else z, fh.S if fh else z, fh is not None, _t, _lw, ZQ, WQ)
        elbo = T[:, 0].sum() - (fs.kl if fs else 0) - (fh.kl if fh else 0) if it else -np.inf; trace.append(elbo)
        if it > 3 and abs(elbo - last) < tol and abs(elbo - trace[-3]) < 2 * tol: conv = True; break
        last = elbo; rho = 1.0 if it < 15 else 0.6
        if fs is None and not fixed:
            mu += np.clip(T[:, 1].sum() / max(-T[:, 2].sum(), 1e-6), -1, 1)
        if fs:
            fs.sites(T[:, 1], -T[:, 2], rho); mu += np.clip(fs.solve(not fixed), -2, 2)
            if not fixed and it > 1: fs.size = float(np.clip(fs.size * np.clip((fs.quad + 1e-9) / max(fs.df, 1e-9), .2, 5), 1e-6, 20))
        if fh:
            fh.sites(T[:, 3], -T[:, 4], min(rho, .7)); lv += np.clip(fh.solve(not fixed), -1, 1)
            if not fixed and not hold_om2 and it > 1: fh.size = float(np.clip(fh.size * np.clip((fh.quad + 1e-9) / max(fh.df, 1e-9), .2, 5), 1e-6, 20))
        elif not fixed:
            H = -T[:, 4].sum(); G = T[:, 3].sum(); lv = float(np.clip(lv + np.clip(G / H if H > 1e-6 else np.sign(G) * .5, -1, 1), -9, 4))
    return dict(mu=mu, lv=lv, tau2=fs.size if fs else 0.0, om2=fh.size if fh else 0.0, elbo=elbo, fs=fs, fh=fh, it=it, conv=conv, T=T, trace=trace)

def posterior_x(r):
    """Posterior mean of the LTQ x_c = mu + s_c + e_c, and of e_c."""
    e = r["T"][:, 5]; return r["mu"] + (r["fs"].m if r["fs"] else 0) + e, e
