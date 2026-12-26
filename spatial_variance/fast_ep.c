/* Logic of the fast engine: one slice of tissue at a time. Same steps as bayes.solve and bayes.ep_, but with the direct formula  posterior covariance = (K^-1 + diag(lam))^-1. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
void test_matrix(int, const float *, const float *, const float *, const float *, float, float *); void kernel(int, const double *, const double *, const double *, double, double *);
void cells(int, const double *, const double *, const double *, const double *, const double *, int, const double *, const double *, const double *, int, const double *, const double *, double, double *, double *);
void spotrf_(const char *, const int *, float *, const int *, int *); void strsv_(const char *, const char *, const char *, const int *, const float *, const int *, float *, const int *);
void strsm_(const char *, const char *, const char *, const char *, const int *, const int *, const float *, const float *, const int *, float *, const int *); void ssyrk_(const char *, const char *, const int *, const int *, const float *, const float *, const int *, const float *, float *, const int *); void sgemv_(const char *, const int *, const int *, const float *, const float *, const int *, const float *, const int *, const float *, float *, const int *);
void strtri_(const char *, const char *, const int *, float *, const int *, int *); void strmv_(const char *, const char *, const char *, const int *, const float *, const int *, float *, const int *);
void dpotrf_(const char *, const int *, double *, const int *, int *); void dpotri_(const char *, const int *, double *, const int *, int *); void dpotrs_(const char *, const int *, const int *, const double *, const int *, double *, const int *, int *); void dtrtri_(const char *, const char *, const int *, double *, const int *, int *);
/* J + G = U' D U with U upper (column order), D = diag(+1 x k, -1 x (n-k)). Returns 0 if possible. */
static int factor(int n, int k, const float *X, const float *Y, const float *l, const float *y, double z, float *B) {
    int bad, q = n - k; float p1 = 1, m1 = -1; test_matrix(n, X, Y, l, y, (float)z, B); spotrf_("U", &k, B, &n, &bad); if (bad) return 1;
    if (q) { float *R = B + (long)k * n, *N = R + k; if (k) { strsm_("L", "U", "T", "N", &k, &q, &p1, B, &n, R, &n); ssyrk_("U", "T", &q, &k, &p1, R, &n, &m1, N, &n); }      /* N = R'R - N0,  N0 = 1 + G_nn; the wanted block is -(J + G)_schur = 2 + R'R - N0 */
        else for (int j = 0; j < q; j++) for (int i = 0; i <= j; i++) N[(long)j * n + i] = -N[(long)j * n + i];
        for (int j = 0; j < q; j++) N[(long)j * n + j] += 2; spotrf_("U", &q, N, &n, &bad); if (bad) return 1; }
    return 0;
}
/* Quick test value of a slice: log density of the cells' Gaussian summaries (precision J y^2, linear term y c) when only the map settings change.
   Cells 0..k-1 have J = +1, cells k..n-1 have J = -1 (a cell between two Gaussians of the law can widen the answer). Value: .5 (c'Jc - (Jc)'(J + G)^-1 (Jc)) - .5 log|det(J + G)|,  G = y K y,
   with J + G = L D L', D = diag(+1.., -1..). -inf if the summaries are impossible for this map. */
double quick(int n, int k, const float *X, const float *Y, const float *l, const float *y, const float *c, double z, float *B, float *u) {
    int one = 1, q = n - k; float p1 = 1, m1 = -1; if (factor(n, k, X, Y, l, y, z, B)) return -INFINITY;
    double s = 0; for (int i = 0; i < k; i++) { u[i] = c[i]; s += .5 * (double)c[i] * c[i]; } for (int i = k; i < n; i++) { u[i] = -c[i]; s -= .5 * (double)c[i] * c[i]; }
    if (k) strsv_("U", "T", "N", &k, B, &n, u, &one); if (q) { if (k) sgemv_("T", &k, &q, &m1, B + (long)k * n, &n, u, &one, &p1, u + k, &one); strsv_("U", "T", "N", &q, B + (long)k * n + k, &n, u + k, &one); }
    for (int i = 0; i < k; i++) s -= .5 * (double)u[i] * u[i]; for (int i = k; i < n; i++) s += .5 * (double)u[i] * u[i]; for (int i = 0; i < n; i++) s -= log(B[(long)i * n + i]); return s;
}
/* Inverse of the correlation matrix (upper triangle in column order) and its log determinant */
int inverse(int n, const double *X, const double *Y, const double *l, double nug, double *M, double *ld) {
    int bad; kernel(n, X, Y, l, nug, M); dpotrf_("U", &n, M, &n, &bad); if (bad) return bad; double s = 0; for (int i = 0; i < n; i++) s += 2 * log(M[(long)i * n + i]); *ld = s; dpotri_("U", &n, M, &n, &bad); return bad;
}
/* How much the map moved since the previous round (sum over cells of the KL distance between the two bell curves). EP is finished when this AND the change of log p are small:
   log p alone can stand still by chance while the map still moves. */
static double settled(int n, int it, const double *m, const double *S, double *om, double *oS) {
    double k = 0; if (!it) k = INFINITY; else for (int i = 0; i < n; i++) { double e = m[i] - om[i], q = S[i] / oS[i] - 1; k += .5 * e * e / S[i] + .25 * q * q; }
    memcpy(om, m, n * sizeof(double)); memcpy(oS, S, n * sizeof(double)); return k;
}
/* Expectation propagation on a slice. lam, b: summaries, updated. P: work n x n, on exit the inverse factor V with (K^-1 + diag(lam))^-1 = V V'. Returns log p(counts), -inf if impossible. */
double ep(int n, const double *M, double ldR, double z, const double *cn, const double *lN, const double *lg, int K, const double *w, const double *a, const double *v, int Q, const double *t, const double *lw, int iters, double tol, double neg, double rho0, int *ok, double *lam, double *b, double *m, double *S, double *mc, double *Sc, double *o, double *P, int *it_) {
    double last = -INFINITY, ev = -INFINITY, iz = 1 / z, om[n], oS[n]; int bad, one = 1, it; *ok = 0;
    for (it = 0; it < iters; it++) {
        double ld = ldR + n * log(z), bm = 0, top = 0, far = 0, sum = 0;
        for (int tries = 0;; tries++) {
            for (int j = 0; j < n; j++) { double *p = P + (long)j * n; const double *q = M + (long)j * n; for (int i = 0; i <= j; i++) p[i] = q[i] * iz; p[j] += lam[j]; }
            dpotrf_("U", &n, P, &n, &bad); if (!bad) break; if (tries > 60) return -INFINITY;
            for (int i = 0; i < n; i++) if (lam[i] <= 0) lam[i] = lam[i] < -1e-9 ? lam[i] / 2 : 1e-8; }
        for (int i = 0; i < n; i++) ld += 2 * log(P[(long)i * n + i]);
        memcpy(m, b, n * sizeof(double)); dpotrs_("U", &n, &one, P, &n, m, &n, &bad); dtrtri_("U", "N", &n, P, &n, &bad); if (bad) return -INFINITY;
        memset(S, 0, n * sizeof(double)); for (int j = 0; j < n; j++) { const double *p = P + (long)j * n; for (int i = 0; i <= j; i++) S[i] += p[i] * p[i]; }
        for (int i = 0; i < n; i++) { double q = 1 - lam[i] * S[i]; q = q > 1e-3 ? q : 1e-3; mc[i] = (m[i] - S[i] * b[i]) / q; Sc[i] = S[i] / q; if (Sc[i] < 1e-12) Sc[i] = 1e-12; if (Sc[i] > top) top = Sc[i]; if (!(fabs(mc[i]) < 30)) far = 1; bm += b[i] * m[i]; }
        if (neg > 0 && top > 1.5 * z + 1e-9) { neg = 0; for (int i = 0; i < n; i++) { double l = lam[i] > 1e-8 ? lam[i] : 1e-8; b[i] += (l - lam[i]) * m[i]; lam[i] = l; } continue; }
        if (far) return -INFINITY;
        cells(n, cn, lN, lg, mc, Sc, K, w, a, v, Q, t, lw, 1e-7, o, 0);
        for (int i = 0; i < n; i++) { double u = 1 + lam[i] * Sc[i], y = b[i] + mc[i] / Sc[i]; u = u > 1e-12 ? u : 1e-12; sum += o[3L * i] + .5 * log(u) - .5 * y * y / (lam[i] + 1 / Sc[i]) + .5 * mc[i] * mc[i] / Sc[i]; }
        ev = sum + .5 * bm - .5 * ld; if (!isfinite(ev)) return -INFINITY; if (settled(n, it, m, S, om, oS) < 2 * tol && fabs(ev - last) < tol) { *ok = 1; break; }
        last = ev; double rho = it < 2 && rho0 >= .7 ? 1. : rho0;
        for (int i = 0; i < n; i++) { double g = o[3L * i + 1], h = o[3L * i + 2], k = 1 + Sc[i] * h, l, lo = neg > 0 ? -neg / (Sc[i] > 1e-6 ? Sc[i] : 1e-6) : 1e-8; k = k > .05 ? k : .05; l = -h / k; if (l < lo) l = lo; lam[i] = (1 - rho) * lam[i] + rho * l; b[i] = (1 - rho) * b[i] + rho * (g + l * (mc[i] + Sc[i] * g)); }
    }
    *it_ = it; return ev;
}

/* Same as ep, in single precision and without K^-1: with y = sqrt|lam|, J = sign(lam), A = J + y K y:  posterior variance = (J - diag A^-1) / y^2,  mean = J (c - A^-1 J c) / y,  c = b / y.
   w (work, 7 n floats), B (work, n x n floats). Everything per cell (integrals, summaries) stays in double precision. */
double ep32(int n, const float *X, const float *Y, const float *l, double z, const double *cn, const double *lN, const double *lg, int K, const double *w, const double *a, const double *v, int Q, const double *t, const double *lw, int iters, double tol, double neg, double rho0, int *ok, double *lam, double *b, double *m, double *S, double *mc, double *Sc, double *o, float *B, float *wk, int *ix, int *it_) {
    double last = -INFINITY, ev = -INFINITY, om[n], oS[n]; int bad, it; *ok = 0; float *Xp = wk, *Yp = wk + n, *lp = wk + 2 * n, *y = wk + 3 * n, *c = wk + 4 * n, *u = wk + 5 * n, *d = wk + 6 * n; const double tiny = 1e-4;
    for (it = 0; it < iters; it++) {
        double ld = 0, bm = 0, top = 0, sum = 0; int far = 0, k;
        for (int tries = 0;; tries++) {
            for (int i = 0; i < n; i++) if (fabs(lam[i]) < tiny) lam[i] = tiny;
            k = 0; for (int i = 0; i < n; i++) if (lam[i] > 0) ix[k++] = i; for (int i = 0, r = k; i < n; i++) if (!(lam[i] > 0)) ix[r++] = i;
            for (int r = 0; r < n; r++) { int i = ix[r]; double q = sqrt(fabs(lam[i])); Xp[r] = X[i]; Yp[r] = Y[i]; lp[r] = l[i]; y[r] = q; c[r] = b[i] / q; }
            if (!factor(n, k, Xp, Yp, lp, y, z, B)) break; if (tries > 60) return -INFINITY;
            for (int i = 0; i < n; i++) if (lam[i] <= 0) lam[i] = lam[i] / 2; }
        for (int r = 0; r < n; r++) ld += 2 * log(B[(long)r * n + r]);
        strtri_("U", "N", &n, B, &n, &bad); if (bad) return -INFINITY; int one = 1;
        for (int r = 0; r < n; r++) { u[r] = r < k ? c[r] : -c[r]; d[r] = 0; }
        strmv_("U", "T", "N", &n, B, &n, u, &one); for (int r = k; r < n; r++) u[r] = -u[r]; strmv_("U", "N", "N", &n, B, &n, u, &one);      /* u = A^-1 J c */
        for (int j = 0; j < n; j++) { const float *p = B + (long)j * n; float g = j < k ? 1.f : -1.f; for (int i = 0; i <= j; i++) d[i] += g * p[i] * p[i]; }      /* diagonal of A^-1 */
        for (int r = 0; r < n; r++) { int i = ix[r]; double J = r < k ? 1 : -1, q = y[r]; S[i] = (J - (double)d[r]) / fabs(lam[i]); m[i] = J * ((double)c[r] - (double)u[r]) / q; if (!(S[i] > 1e-9)) S[i] = 1e-9; }
        for (int i = 0; i < n; i++) { double q = 1 - lam[i] * S[i]; q = q > 1e-3 ? q : 1e-3; mc[i] = (m[i] - S[i] * b[i]) / q; Sc[i] = S[i] / q; if (Sc[i] < 1e-12) Sc[i] = 1e-12; if (Sc[i] > top) top = Sc[i]; if (!(fabs(mc[i]) < 30)) far = 1; bm += b[i] * m[i]; }
        if (neg > 0 && top > 1.5 * z + 1e-4) { neg = 0; for (int i = 0; i < n; i++) { double g = lam[i] > tiny ? lam[i] : tiny; b[i] += (g - lam[i]) * m[i]; lam[i] = g; } continue; }
        if (far) return -INFINITY;
        cells(n, cn, lN, lg, mc, Sc, K, w, a, v, Q, t, lw, 1e-7, o, 0);
        for (int i = 0; i < n; i++) { double g = 1 + lam[i] * Sc[i], h = b[i] + mc[i] / Sc[i]; g = g > 1e-12 ? g : 1e-12; sum += o[3L * i] + .5 * log(g) - .5 * h * h / (lam[i] + 1 / Sc[i]) + .5 * mc[i] * mc[i] / Sc[i]; }
        ev = sum + .5 * bm - .5 * ld; if (!isfinite(ev)) return -INFINITY; if (settled(n, it, m, S, om, oS) < 2 * tol && fabs(ev - last) < tol) { *ok = 1; break; }
        last = ev; double rho = it < 2 && rho0 >= .7 ? 1. : rho0;
        for (int i = 0; i < n; i++) { double g = o[3L * i + 1], h = o[3L * i + 2], e = 1 + Sc[i] * h, r, lo = neg > 0 ? -neg / (Sc[i] > 1e-6 ? Sc[i] : 1e-6) : tiny; e = e > .05 ? e : .05; r = -h / e; if (r < lo) r = lo; lam[i] = (1 - rho) * lam[i] + rho * r; b[i] = (1 - rho) * b[i] + rho * (g + r * (mc[i] + Sc[i] * g)); }
    }
    *it_ = it; return ev;
}
