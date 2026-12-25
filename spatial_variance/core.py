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
from scipy.linalg.lapack import dpotrf, dtrtri
from scipy.linalg.blas import dsyrk
from numpy.polynomial.hermite import hermgauss
_t, _w = hermgauss(20); _lw = np.log(_w) + _t**2
_tq, _wq = hermgauss(3); ZQ, WQ = _tq * math.sqrt(2), _wq / math.sqrt(math.pi)      # nodes for averages over q(s) and q(h)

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
def variance_terms(n, lN, lg, mu, mc, Sc, lv, mh, Sh, t, lw, zq, wq):
    """What each cell says about the log-variance h, judging the cell against the prediction of its NEIGHBOURS only: smooth mean mc +- sqrt(Sc) without the cell itself.
    s and e are both Gaussian, so given h the count is Poisson-log-normal with variance V = v_c + Sc. Average over q(h) of the log-likelihood, and derivatives in h."""
    C = len(n); out = np.zeros((C, 3))
    for c in range(C):
        lam = math.exp(lN[c] + mu + mc[c])
        for j in range(len(zq)):
            v = math.exp(min(max(lv + mh[c] + math.sqrt(Sh[c]) * zq[j], -9.0), 5.0)); V = v + Sc[c]; f = v / V; r = _cell(n[c], lam, V, lg[c], t, lw)
            out[c, 0] += wq[j] * r[0]; out[c, 1] += wq[j] * r[3] * f; out[c, 2] += wq[j] * (r[4] * f * f + r[3] * f * (1 - f))
    return out

@njit(cache=True)
def cavity_evidence(n, lN, lg, mu, mc, Sc, lv, mh, Sh, t, lw, zq, wq):
    """Sum over cells of log p(n_c | neighbours): both the mean (mc, Sc) and the log-variance (mh, Sh) are predicted without the cell itself."""
    o = 0.0
    for c in range(len(n)):
        lam = math.exp(lN[c] + mu + mc[c]); p = np.zeros(len(zq))
        for j in range(len(zq)): p[j] = math.log(wq[j]) + _cell(n[c], lam, math.exp(min(max(lv + mh[c] + math.sqrt(Sh[c]) * zq[j], -9.0), 5.0)) + Sc[c], lg[c], t, lw)[0]
        m = p.max(); o += m + math.log(np.exp(p - m).sum())
    return o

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

def basis(R, tol=0.02):
    """Main spatial patterns of a correlation matrix: R ~ U U', keeping 1 - tol of the variance. Returns U and what links new cells to the patterns."""
    e, V = np.linalg.eigh(R); e, V = e[::-1], V[:, ::-1]; k = int(np.searchsorted(np.cumsum(e), (1 - tol) * e.sum()) + 1); k = min(k, len(e)); e, V = np.maximum(e[:k], 1e-10), V[:, :k]
    return np.asfortranarray(V * np.sqrt(e)), V / np.sqrt(e)

class Field:
    """Gaussian field f = U w over independent blocks, w ~ Normal(0, size). Sites: each cell brings a precision lam and a linear term b (its Gaussian summary).
    Posterior of w: covariance size * B^-1 with B = I + size U' diag(lam) U. The variance left out by the basis is added back to the uncertainty."""
    def __init__(s, blocks, Us, size, n):
        s.blocks, s.Us, s.size = blocks, Us, size; s.m = np.zeros(n); s.S = np.full(n, size); s.lam = np.full(n, 1e-8); s.b = np.zeros(n); s.kl = s.df = s.quad = 0.0; s.Sb = np.full(n, 0.0); s.res = np.full(n, size)
    def copy_state(s, o): s.m, s.S, s.lam, s.b, s.Sb, s.res = o.m.copy(), o.S.copy(), o.lam.copy(), o.b.copy(), o.Sb.copy(), o.res.copy()
    def sites(s, g, neg_h, rho=1.0):
        ln = np.maximum(neg_h, 1e-8); s.b = (1 - rho) * s.b + rho * (ln * s.m + g); s.lam = (1 - rho) * s.lam + rho * ln
    def solve(s, shift=True):
        """Posterior for the current sites. Returns the generalised-least-squares correction of the constant this field is added to."""
        num = den = ld = tr = quad = 0.0; M = 0; keep = []; z = s.size
        for i, U in zip(s.blocks, s.Us):
            l = s.lam[i]; cross = lambda q, r: dsyrk(z, U[q] * np.sqrt(np.abs(r[q]))[:, None], trans=1, lower=1) if q.any() else np.zeros((U.shape[1],) * 2)
            while True:
                p = l > 0; B = cross(p, l)
                if not p.all(): B = B - cross(~p, l)      # a cell hesitating between two Gaussians widens the uncertainty: negative precision
                B[np.diag_indices(len(B))] += 1; L, bad = dpotrf(B, lower=1, clean=1)
                if not bad: break
                if not np.isfinite(l).all(): raise FloatingPointError("cell precisions are not finite")
                l = np.where(p, l, l / 2); l = np.where(np.abs(l) < 1e-9, 1e-8, l); s.lam[i] = l
            Li, _ = dtrtri(L, lower=1)
            a = Li @ (U.T @ l); y = Li @ (U.T @ s.b[i]); num += s.b[i].sum() - z * a @ y; den += l.sum() - z * a @ a; ld += 2 * np.log(np.diag(L)).sum(); tr += (Li * Li).sum(); M += len(L); keep.append((i, Li, U, a, y))
        d = num / den if shift else 0.0; s.w = []
        for i, Li, U, a, y in keep:
            w = z * (Li.T @ (y - d * a)); s.w.append((w, Li)); s.m[i] = U @ w; quad += w @ w / z; A = U @ Li.T; s.Sb[i] = z * (A * A).sum(1); s.res[i] = z * np.maximum(1 - (U * U).sum(1), 0); s.S[i] = s.Sb[i] + s.res[i]
        s.b = s.b - d * s.lam; s.df = M - tr; s.quad = float(quad); s.kl = 0.5 * (ld - s.df + s.quad); s.ld = ld
        return d
    def without_self(s):
        """Mean and variance of the field at each cell when the cell's own count is taken out."""
        q = np.maximum(1 - s.lam * s.Sb, 1e-3); return (s.m - s.Sb * s.b) / q, s.Sb / q + s.res
    def joint_correction(s):
        """Turns the sum of 'each cell given its neighbours' into the evidence of all cells together (expectation-propagation evidence):
        log of the Gaussian normaliser of the whole field, minus the same quantity counted cell by cell."""
        q = np.maximum(1 - s.lam * s.Sb, 1e-3); S = np.maximum(s.Sb / q, 1e-12); m = (s.m - s.Sb * s.b) / q; g = -.5 * np.log1p(s.lam * S) + .5 * (s.b + m / S)**2 / (s.lam + 1 / S) - .5 * m * m / S
        return .5 * float(s.b @ s.m) - .5 * s.ld - float(g.sum())
    def predict(s, Ux): return [(U @ w, s.size * np.maximum(1 - (U * U).sum(1), 0) + s.size * ((U @ Li.T)**2).sum(1)) for (w, Li), U in zip(s.w, Ux)]

def moments(n, N):
    r = n.sum() / N.sum(); v = max(((n - N * r)**2 - n).sum() / max(((N * r)**2).sum(), 1e-12), 0.02); v = min(math.log1p(v), 3.0); return math.log(max(r, 1e-9)) - v / 2, math.log(v)

def fit(n, N, blocks=None, Rs=None, Rh=None, init=None, iters=60, tol=1e-3, tau2=None, om2=None, fixed=False, hold_om2=False, cavity=True):
    """Rs / Rh: spatial patterns per block, from basis() (None = field absent). fixed=True keeps mu, lv, tau2, om2 at their initial values."""
    n = n.astype(float); lN = np.log(N); lg = np.array([math.lgamma(a + 1) for a in n]); C = len(n); z = np.zeros(C)
    mu, lv = moments(n, N) if init is None else (init["mu"], init["lv"])
    fs = fh = None
    if Rs is not None:
        fs = Field(blocks, Rs, tau2 or (init or {}).get("tau2") or 0.3 * math.exp(lv), C)
        if init is not None and init.get("fs") is not None: fs.copy_state(init["fs"])
        elif init is None: lv += math.log(0.7)
    if Rh is not None:
        fh = Field(blocks, Rh, om2 or (init or {}).get("om2") or 0.2, C)
        if init is not None and init.get("fh") is not None: fh.copy_state(init["fh"])
    last, trace, conv = -np.inf, [], False
    for it in range(iters):
        T = expected_terms(n, lN, lg, mu, fs.m if fs else z, fs.S if fs else z, lv, fh.m if fh else z, fh.S if fh else z, fh is not None, _t, _lw, ZQ, WQ)
        if fh and cavity:
            H3 = variance_terms(n, lN, lg, mu, *(fs.without_self() if fs else (z, z)), lv, fh.m, fh.S, _t, _lw, ZQ, WQ); gh, hh = H3[:, 1], H3[:, 2]; elbo = H3[:, 0].sum() - fh.kl + (fs.joint_correction() if fs else 0) if it else -np.inf
        else: gh, hh = T[:, 3], T[:, 4]; elbo = T[:, 0].sum() - (fs.kl if fs else 0) - (fh.kl if fh else 0) if it else -np.inf
        trace.append(elbo)
        if it > 3 and abs(elbo - last) < tol and abs(elbo - trace[-3]) < 2 * tol: conv = True; break
        last = elbo; rho = 1.0 if it < 15 else 0.6
        if fs is None and not fixed:
            mu += np.clip(T[:, 1].sum() / max(-T[:, 2].sum(), 1e-6), -1, 1)
        if fs:
            fs.sites(T[:, 1], -T[:, 2], rho); mu += np.clip(fs.solve(not fixed), -2, 2)
            if not fixed and it > 1: fs.size = float(np.clip(fs.size * np.clip((fs.quad + 1e-9) / max(fs.df, 1e-9), .2, 5), 1e-6, 20))
        if fh:
            fh.sites(gh, -hh, min(rho, .7)); lv += np.clip(fh.solve(not fixed), -1, 1)
            if not fixed and not hold_om2 and it > 1: fh.size = float(np.clip(fh.size * np.clip((fh.quad + 1e-9) / max(fh.df, 1e-9), .2, 5), 1e-6, 20))
        elif not fixed:
            H = -T[:, 4].sum(); G = T[:, 3].sum(); lv = float(np.clip(lv + np.clip(G / H if H > 1e-6 else np.sign(G) * .5, -1, 1), -9, 4))
    return dict(mu=mu, lv=lv, tau2=fs.size if fs else 0.0, om2=fh.size if fh else 0.0, elbo=elbo, fs=fs, fh=fh, it=it, conv=conv, T=T, trace=trace)

_z9, _w9 = np.polynomial.hermite_e.hermegauss(9); _w9 = _w9 / _w9.sum()
def evidence(n, N, r):
    """Expectation-propagation evidence of a fitted model with both fields: same formula for the mean and for the variance (no lower bound left)."""
    n = n.astype(float); lg = np.array([math.lgamma(a + 1) for a in n]); z = np.zeros(len(n)); fs, fh = r["fs"], r["fh"]
    return cavity_evidence(n, np.log(N), lg, r["mu"], *(fs.without_self() if fs else (z, z)), r["lv"], *fh.without_self(), _t, _lw, _z9, _w9) + (fs.joint_correction() if fs else 0) + fh.joint_correction()

def posterior_x(r):
    """Posterior mean of the LTQ x_c = mu + s_c + e_c, and of e_c."""
    e = r["T"][:, 5]; return r["mu"] + (r["fs"].m if r["fs"] else 0) + e, e
