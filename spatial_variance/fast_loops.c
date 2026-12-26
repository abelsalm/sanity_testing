/* Vectorised loops of the fast engine (compiled with -Ofast; no logic on infinities here). */
#include <math.h>
#define SQ3 1.7320508075688772
/* I + diag(y) K diag(y), K = Gibbs-Matern 3/2 of strength z; single precision, one triangle (row i, columns 0..i) */
void test_matrix(int n, const float *X, const float *Y, const float *l, const float *y, float z, float *B) {
    float r[n], e[n]; for (int i = 0; i < n; i++) { r[i] = expf(l[i]); e[i] = r[i] * r[i]; }
    for (int i = 0; i < n; i++) { float *b = B + (long)i * n, xi = X[i], yi = Y[i], ei = e[i], f = z * r[i] * y[i];
        #pragma omp simd
        for (int j = 0; j <= i; j++) { float A = .5f * (ei + e[j]), dx = xi - X[j], dy = yi - Y[j], d = sqrtf(3.f * (dx * dx + dy * dy) / A); b[j] = f * r[j] * y[j] / A * (1.f + d) * expf(-d); }
        b[i] += 1.f; }
}
/* correlation matrix R in double precision, one triangle, `nug` added on the diagonal */
void kernel(int n, const double *X, const double *Y, const double *l, double nug, double *R) {
    double r[n], e[n]; for (int i = 0; i < n; i++) { r[i] = exp(l[i]); e[i] = r[i] * r[i]; }
    for (int i = 0; i < n; i++) { double *b = R + (long)i * n, xi = X[i], yi = Y[i], ei = e[i], f = r[i];
        #pragma omp simd
        for (int j = 0; j <= i; j++) { double A = .5 * (ei + e[j]), dx = xi - X[j], dy = yi - Y[j], d = sqrt(3. * (dx * dx + dy * dy) / A); b[j] = f * r[j] / A * (1. + d) * exp(-d); }
        b[i] += nug; }
}
/* Per cell: log of  sum_k w_k int Poisson(n | N e^x) Normal(x | a_k + m, v_k + S) dx, slope and curvature in m. If G is given: slopes in the logits of w, in a, in log v (summed over cells).
   Same formulas as bayes.cells and mixlaw.terms; cells are treated CH at a time so that the processor works on several at once. */
#define CH 64
void cells(int C, const double *n, const double *lN, const double *lg, const double *m, const double *S, int K, const double *w, const double *a, const double *v, int Q, const double *t, const double *lw, double skip, double *o, double *G) {
    double l[K][CH], g[K][CH], h[K][CH], q[K][CH], y[Q][CH], f[Q][CH], x[CH], lam[CH], iv[CH], sd[CH], M[CH], s0[CH], s1[CH], s2[CH], top[CH], z[CH], A[CH], B[CH];
    if (G) for (int k = 0; k < 3 * K; k++) G[k] = 0;
    for (int c0 = 0; c0 < C; c0 += CH) { int c1 = C - c0 < CH ? C - c0 : CH; const double *nn = n + c0, *mm = m + c0, *SS = S + c0, *lN_ = lN + c0, *lg_ = lg + c0;
        for (int i = 0; i < CH; i++) top[i] = -1e300;
        for (int k = 0; k < K; k++) {
            if (w[k] < skip) { for (int i = 0; i < CH; i++) { l[k][i] = -1e300; g[k][i] = h[k][i] = q[k][i] = 0; } continue; }
            double ak = a[k], vk = v[k], lwk = log(w[k]);
            #pragma omp simd
            for (int i = 0; i < c1; i++) { iv[i] = 1 / (vk + SS[i]); lam[i] = exp(lN_[i] + mm[i] + ak); double u = log((nn[i] + 1e-300) / lam[i]); u = u > 50 ? 50 : u; x[i] = u > 0 ? u : 0; }
            for (int it = 0; it < 60; it++) { double big = 0;
                #pragma omp simd reduction(max:big)
                for (int i = 0; i < c1; i++) { double r = lam[i] * exp(x[i]), d = (nn[i] - r - x[i] * iv[i]) / (r + iv[i]); x[i] += d; d = fabs(d); big = d > big ? d : big; }
                if (big < 1e-7) break; }
            #pragma omp simd
            for (int i = 0; i < c1; i++) { sd[i] = 1 / sqrt(lam[i] * exp(x[i]) + iv[i]); M[i] = -1e300; s0[i] = s1[i] = s2[i] = 0; }
            for (int j = 0; j < Q; j++) { double tj = 1.4142135623730951 * t[j], lj = lw[j];
                #pragma omp simd
                for (int i = 0; i < c1; i++) { double u = x[i] + sd[i] * tj, e = nn[i] * u - lam[i] * exp(u) - .5 * u * u * iv[i] + lj; y[j][i] = u; f[j][i] = e; M[i] = e > M[i] ? e : M[i]; } }
            for (int j = 0; j < Q; j++)
                #pragma omp simd
                for (int i = 0; i < c1; i++) { double p = exp(f[j][i] - M[i]), u = y[j][i]; s0[i] += p; s1[i] += p * u; s2[i] += p * u * u; }
            #pragma omp simd
            for (int i = 0; i < c1; i++) { double m1 = s1[i] / s0[i], m2 = s2[i] / s0[i]; l[k][i] = M[i] + log(s0[i] * sd[i]) + .5 * log(iv[i]) - .5723649429247001 + nn[i] * (lN_[i] + mm[i] + ak) - lg_[i] + lwk; g[k][i] = m1 * iv[i]; h[k][i] = (m2 - m1 * m1) * iv[i] * iv[i] - iv[i]; q[k][i] = .5 * (m2 * iv[i] - 1) * vk * iv[i]; top[i] = l[k][i] > top[i] ? l[k][i] : top[i]; }
        }
        for (int i = 0; i < c1; i++) z[i] = A[i] = B[i] = 0;
        for (int k = 0; k < K; k++) { if (w[k] < skip) continue;
            #pragma omp simd
            for (int i = 0; i < c1; i++) { double p = exp(l[k][i] - top[i]); l[k][i] = p; z[i] += p; A[i] += p * g[k][i]; B[i] += p * (h[k][i] + g[k][i] * g[k][i]); } }
        for (int i = 0; i < c1; i++) { double *r = o + 3L * (c0 + i), u = A[i] / z[i]; r[0] = top[i] + log(z[i]); r[1] = u; r[2] = B[i] / z[i] - u * u; }
        if (G) for (int k = 0; k < K; k++) { double p0 = 0, p1 = 0, p2 = 0; if (w[k] >= skip) for (int i = 0; i < c1; i++) { double p = l[k][i] / z[i]; p0 += p; p1 += p * g[k][i]; p2 += p * q[k][i]; } G[k] += p0 - c1 * w[k]; G[K + k] += p1; G[2 * K + k] += p2; }
    }
}
