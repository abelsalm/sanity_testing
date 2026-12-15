"""Check Sanity's output against an independent NumPy implementation of its fit.

"SI" is the Supplementary Information of Breda, Zavolan & van Nimwegen, Nat. Biotechnol. 2021.

The notation is that of the comments in src/gene_fit.cpp: n_gc and N_g the counts of the gene in cell c and in total,
x*_gc the posterior LTQ and x_bar*_g its mean over the cells, v_g the gene variance, f*_gc the expected fraction of the
counts, q_g = -bar(log(f*_gc/N_c)), epsilon_gc^2 and epsilon_xbar_g^2 the posterior variances of x_gc and of the mean LTQ,
epsilon_gc|mu^2 the posterior variance of x_gc with the prior mean fixed, x^m_gc and sigma_gc^2 the measured LTQ and its
variance, s_gc = x_gc - x_bar_g the signal and epsilon_s_gc^2 its posterior variance, v_k and p_gk the grid and its posterior.

For every gene of a small count matrix this script solves q_g at every grid point by bisection (with its own Lambert W
iteration), computes the log likelihood log P(n_g|N; v_g) with the actual mean x_bar*_g, the estimates at the selected gene
variance (the posterior LTQs, their variances, the mean LTQ and its variance, the measured LTQs and their variances) and
the MARG averages over the grid, and compares them with the -e 1 -npy output of the Sanity binary for all four variance
methods. It also checks the identities the fit relies on: sum_c f*_gc = 1, x_bar*_g = log(N_g) - q_g, the closed-form
posterior variances against the diagonal of the numerically inverted precision matrix M_g, the closed-form covariance and
the variance of the mean LTQ against the full inverse, the variance of the signal s_gc = x_gc - x_bar_g (the noise of the
signal-to-noise) against the same inverse with the mean projected out, and that log P(n_g|N; v_g) equals the SI's L(v_g) up
to a constant over the grid.

Usage: python3 compare_numpy_fit.py [--sanity ../bin/Sanity] [--counts matrix.tsv] [--keep]
Without --counts a synthetic matrix of 24 genes x 60 cells is generated (deterministically). The script needs NumPy.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


# ----------------------------------------------------------------------------------------------------------------------
# The fit in NumPy
# ----------------------------------------------------------------------------------------------------------------------

def lambert_w_of_exp(s):
    """W(exp(s)) for the principal branch, by Newton's method on w + log(w) = s."""
    s = np.asarray(s, dtype=float)
    w = np.where(s > 1.0, s - np.log(np.maximum(s, 1.0)), np.exp(np.minimum(s, 1.0)))
    for _ in range(100):
        residual = w + np.log(w) - s
        step = residual * w / (w + 1.0)
        w = w - step
        if np.all(np.abs(step) <= 1e-15 * np.maximum(np.abs(w), 1e-300)):
            break
    return w


def fractions_at(q, counts, N_g, v, log_N):
    """The fractions f_gc(q_g) at the posterior optimum for a given q_g, with q_g = -bar(log(f*_gc/N_c)) enforced by the caller through sum_c f_gc(q_g) = 1."""
    return lambert_w_of_exp(np.log(N_g * v) + counts * v + log_N - q) / (N_g * v)


def solve_q(counts, N_g, v, log_N, sum_N):
    """q_g at one v_g by bisection on R(q_g) = 1 - sum_c f_gc(q_g), which increases with q_g."""
    residual = lambda q: 1.0 - fractions_at(q, counts, N_g, v, log_N).sum()
    lo = hi = np.log(sum_N) + 0.5 * v
    step = max(0.5 * v, 1.0)
    while residual(lo) > 0:
        lo -= step
        step *= 2
    step = max(0.5 * v, 1.0)
    while residual(hi) < 0:
        hi += step
        step *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def log_likelihood(counts, N_g, v, log_N, f):
    """log P(n_g|N; v_g): the log posterior L(x*_g|v_g) at the optimum x*_gc minus half the log determinant of its precision matrix M_g."""
    C = counts.size
    x = np.log(f) + np.log(N_g) - log_N                             # x*_gc, the posterior LTQ
    deviation = x - x.mean()
    log_posterior = (-0.5 * (C - 1) * np.log(v) + (counts * x).sum() - (N_g * f).sum()
                     - (deviation ** 2).sum() / (2 * v))             # L(x*_g|v_g), with the actual mean x_bar*_g
    nfv = N_g * f * v
    log_det = -C * np.log(v) + np.log1p(nfv).sum() + np.log((nfv / (nfv + 1)).mean())  # log det(M_g)
    return log_posterior - 0.5 * log_det                            # log P(n_g|N; v_g)


def log_likelihood_si(counts, N_g, v, log_N, f, q):
    """The log likelihood L(v_g) of the SI (Eqs. 20, 32, 33 without the C log(n_g) constant), for the equivalence check."""
    C = counts.size
    delta = np.log(f) - log_N + q
    L = -0.5 * C * np.log(v) + (counts * delta - delta ** 2 / (2 * v)).sum() - N_g * q
    a = f + 1 / (N_g * v)
    log_det = np.log(a).sum() + np.log(1 - (f ** 2 / a).sum())
    return L - 0.5 * log_det


def estimates_at(counts, N_g, v, log_N, f):
    """Everything the fit reports at one v_g: x*_gc, epsilon_gc^2, x^m_gc, sigma_gc^2, x_bar*_g and epsilon_xbar_g^2."""
    C = counts.size
    x = np.log(f) + np.log(N_g) - log_N                # x*_gc, the posterior LTQ
    x_bar = x.mean()                                   # x_bar*_g, the mean LTQ
    eps_sq_given_mu = v / (N_g * f * v + 1)            # epsilon_gc|mu^2, the posterior variance with the prior mean fixed
    mean_eps_sq_given_mu = eps_sq_given_mu.mean()      # bar(epsilon_gc|mu^2)
    # epsilon_gc^2, the posterior variance, uncertainty of the mean included.
    eps_sq = eps_sq_given_mu + eps_sq_given_mu ** 2 / (C * (v - mean_eps_sq_given_mu))
    eps_xbar_sq = (mean_eps_sq_given_mu / C) / (1 - mean_eps_sq_given_mu / v)  # epsilon_xbar_g^2, the variance of the mean LTQ
    x_m = x + (x - x_bar) / (N_g * f * v)              # x^m_gc, the measured LTQ: the prior divided out
    sigma_sq = 1 / (N_g * f)                           # sigma_gc^2, its variance
    # The noise of the signal-to-noise: epsilon_s_gc^2, the posterior variance of the signal s_gc = x_gc - x_bar_g, from its
    # three terms <(x_gc - x*_gc)^2> + <(x_bar_g - x_bar*_g)^2> - 2 <(x_gc - x*_gc)(x_bar_g - x_bar*_g)>, with the last expectation
    # the mean of a row of the covariance matrix K_g. Sanity uses a closed form in epsilon_gc|mu^2 / v_g instead.
    cov_with_mean = eps_sq_given_mu * v / (C * (v - mean_eps_sq_given_mu))
    eps_s_sq = eps_sq + eps_xbar_sq - 2 * cov_with_mean
    signal = x - x_bar                                 # s*_gc, the estimated signal
    return dict(x=x, eps_sq=eps_sq, x_m=x_m, sigma_sq=sigma_sq, x_bar=x_bar, eps_xbar_sq=eps_xbar_sq, eps_sq_given_mu=eps_sq_given_mu,
                signal=signal, eps_s_sq=eps_s_sq, snr=signal_to_noise(signal, eps_s_sq))


def signal_to_noise(signal, eps_s_sq):
    """SNR_g: the root mean square over the cells of the signal s*_gc (the deviation from the mean LTQ) in units of its posterior error bar epsilon_s_gc."""
    return np.sqrt(np.mean(signal ** 2 / eps_s_sq))


def precision_matrix(N_g, v, f):
    """M_g, the precision matrix of the posterior over the cells."""
    C = f.size
    return np.diag(N_g * f + 1 / v) - 1 / (C * v)


def fit_gene(counts, log_N, sum_N, grid, method):
    """The fit of one gene as Sanity does it, with the reference formulas; returns a dict of the reported quantities."""
    C = counts.size
    N_g = counts.sum()
    num_bins = grid.size
    q_k = np.empty(num_bins)
    log_lik_k = np.empty(num_bins)
    for k, v in enumerate(grid):
        q_k[k] = solve_q(counts, N_g, v, log_N, sum_N)
        f = fractions_at(q_k[k], counts, N_g, v, log_N)
        log_lik_k[k] = log_likelihood(counts, N_g, v, log_N, f)
    p_k = np.exp(log_lik_k - log_lik_k.max())
    p_k /= p_k.sum()
    if method == "MARG":
        # The averages over the grid, with the posterior variances of every grid point.
        x = np.zeros(C); eps_sq = np.zeros(C); x_m = np.zeros(C); sigma_sq = np.zeros(C)
        x_bar_k = np.empty(num_bins); eps_xbar_sq_k = np.empty(num_bins)
        per_bin = []
        for k, v in enumerate(grid):
            f = fractions_at(q_k[k], counts, N_g, v, log_N)
            est = estimates_at(counts, N_g, v, log_N, f)
            per_bin.append(est)
            x_bar_k[k], eps_xbar_sq_k[k] = est["x_bar"], est["eps_xbar_sq"]
        x = sum(p * e["x"] for p, e in zip(p_k, per_bin))
        eps_sq = sum(p * (e["eps_sq"] + (e["x"] - x) ** 2) for p, e in zip(p_k, per_bin))
        x_m = sum(p * e["x_m"] for p, e in zip(p_k, per_bin))
        sigma_sq = sum(p * (e["sigma_sq"] + (e["x_m"] - x_m) ** 2) for p, e in zip(p_k, per_bin))
        x_bar = (p_k * x_bar_k).sum()
        eps_xbar_sq = (p_k * (eps_xbar_sq_k + (x_bar_k - x_bar) ** 2)).sum()
        v_report = (p_k * grid).sum()
        # The signal and its variance are averaged over the grid like x and eps_sq.
        signal = sum(p * e["signal"] for p, e in zip(p_k, per_bin))
        eps_s_sq = sum(p * (e["eps_s_sq"] + (e["signal"] - signal) ** 2) for p, e in zip(p_k, per_bin))
        return dict(x=x, eps_sq=eps_sq, x_m=x_m, sigma_sq=sigma_sq, x_bar=x_bar, eps_xbar_sq=eps_xbar_sq,
                    snr=signal_to_noise(signal, eps_s_sq), v=v_report, p=p_k, q_k=q_k, log_lik_k=log_lik_k)
    if method == "MLE":
        k = int(np.argmax(log_lik_k))
    elif method == "MAP":
        k = int(np.argmax(p_k / grid))
    elif method == "EAP":
        # v*_g = <v_g> = sum_k p_gk v_k lies between two grid points, so q_g is solved once more, at v*_g.
        v = (p_k * grid).sum()
        f = fractions_at(solve_q(counts, N_g, v, log_N, sum_N), counts, N_g, v, log_N)
        est = estimates_at(counts, N_g, v, log_N, f)
        est.update(v=v, p=p_k, q_k=q_k, log_lik_k=log_lik_k, f=f)
        return est
    else:
        raise ValueError(method)
    v = grid[k]
    f = fractions_at(q_k[k], counts, N_g, v, log_N)
    est = estimates_at(counts, N_g, v, log_N, f)
    est.update(v=v, p=p_k, q_k=q_k, log_lik_k=log_lik_k, k=k, f=f)
    return est


# ----------------------------------------------------------------------------------------------------------------------
# Identity checks at one grid point
# ----------------------------------------------------------------------------------------------------------------------

def check_identities(counts, log_N, sum_N, grid, report):
    """The identities of the fit at the MAP grid point of one gene, and the equivalence with the SI's L(v_g) over the grid."""
    N_g = counts.sum()
    C = counts.size
    est = fit_gene(counts, log_N, sum_N, grid, "MAP")
    v, f, q = est["v"], est["f"], est["q_k"][est["k"]]
    report("sum_c f*_c - 1", abs(f.sum() - 1), 1e-12)
    report("x_bar* - (log N_g - q)", abs(est["x_bar"] - (np.log(N_g) - q)), 1e-12)
    # The condition for the optimum: x*_gc - x_bar*_g = v_g (n_gc - N_g f*_gc).
    report("optimum condition residual", np.abs((est["x"] - est["x_bar"]) - v * (counts - N_g * f)).max(), 1e-9)
    # The closed-form covariance K_g, posterior variances epsilon_gc^2 and variance of the mean epsilon_xbar_g^2 against the inverse of M_g; the tolerance allows for the conditioning of a C x C inverse.
    cov = np.linalg.inv(precision_matrix(N_g, v, f))
    eps_sq_given_mu = est["eps_sq_given_mu"]
    cov_closed = np.diag(eps_sq_given_mu) + np.outer(eps_sq_given_mu, eps_sq_given_mu) / (C * (v - eps_sq_given_mu.mean()))
    report("covariance vs inv(M), max abs", np.abs(cov - cov_closed).max(), 1e-8 * np.abs(cov).max())
    report("posterior variance vs diag inv(M), rel", (np.abs(np.diag(cov) - est["eps_sq"]) / np.diag(cov)).max(), 1e-8)
    report("variance of mean vs mean of inv(M), rel", abs(cov.sum() / C ** 2 - est["eps_xbar_sq"]) / est["eps_xbar_sq"], 1e-8)
    # epsilon_s_gc^2, the variance of the signal s_gc = x_gc - x_bar_g: the diagonal of the covariance matrix with the mean over the cells projected out.
    centring = np.eye(C) - 1.0 / C
    signal_cov = centring @ cov @ centring
    report("signal variance vs centred inv(M), rel", (np.abs(np.diag(signal_cov) - est["eps_s_sq"]) / np.diag(signal_cov)).max(), 1e-8)
    # The same variance in the shrinkage 1 - epsilon_gc|mu^2 / v_g, the form Sanity computes.
    shrinkage = 1 - eps_sq_given_mu / v
    eps_s_sq_shrinkage = v * (1 - shrinkage) - (v / C) * (1 - shrinkage ** 2 / shrinkage.mean())
    report("signal variance, shrinkage form, rel", (np.abs(eps_s_sq_shrinkage - est["eps_s_sq"]) / est["eps_s_sq"]).max(), 1e-8)
    # The variance of the signal is positive and below v_g (1 - 1/C) for every cell.
    report("signal variance outside (0, v)", float(np.sum((est["eps_s_sq"] <= 0) | (est["eps_s_sq"] >= v))), 0.0)
    # log P(n_g|N; v_k) minus the SI's L(v_k) is constant over the grid.
    diff = []
    for k, vk in enumerate(grid):
        fk = fractions_at(est["q_k"][k], counts, N_g, vk, log_N)
        diff.append(est["log_lik_k"][k] - log_likelihood_si(counts, N_g, vk, log_N, fk, est["q_k"][k]))
    diff = np.array(diff)
    predicted = N_g * np.log(N_g) - N_g - 0.5 * (C + 1) * np.log(N_g) + 0.5 * np.log(C)
    report("L_new - L_old spread over grid", np.ptp(diff), 1e-8 * max(1.0, abs(predicted)))
    report("L_new - L_old vs predicted constant", abs(diff.mean() - predicted), 1e-8 * max(1.0, abs(predicted)))


# ----------------------------------------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------------------------------------

def synthetic_counts():
    """24 genes x 60 cells: expression levels from very low to high, a few special rows, fractional counts allowed."""
    rng = np.random.default_rng(2024)
    C = 60
    library = rng.lognormal(np.log(2000), 0.5, C)
    means = np.geomspace(0.02, 200, 20)
    counts = np.empty((24, C))
    for g, mean in enumerate(means):
        ltq = rng.normal(np.log(mean / library.mean()), rng.uniform(0.1, 1.5))
        counts[g] = rng.poisson(library * np.exp(ltq + rng.normal(0, 0.6, C)))
    counts[20] = 0; counts[20, 7] = 1                      # a single count
    counts[21] = 1                                         # one count everywhere
    counts[22] = rng.poisson(50, C) * 0.25                 # fractional counts
    counts[23] = np.round(rng.poisson(5000, C) * rng.uniform(0.5, 1.5, C))  # high counts
    return counts


def read_tsv(path):
    rows = [line.rstrip("\n").split("\t") for line in open(path)]
    header = rows[0]
    data = rows[1:]
    names = [r[0] for r in data]
    counts = np.array([[float(x) for x in r[1:]] for r in data])
    cells = header[1:] if len(header) == counts.shape[1] + 1 else header
    return names, cells, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sanity", type=Path, default=Path(__file__).resolve().parents[1] / "bin/Sanity")
    parser.add_argument("--counts", type=Path, help="A TSV count matrix instead of the synthetic one")
    parser.add_argument("--keep", action="store_true", help="Keep the temporary directory")
    parser.add_argument("--nbin", type=int, default=40)
    args = parser.parse_args()

    if args.counts:
        names, cells, counts = read_tsv(args.counts)
    else:
        counts = synthetic_counts()
        names = [f"gene_{g}" for g in range(counts.shape[0])]
        cells = [f"cell_{c}" for c in range(counts.shape[1])]
    counts = counts[counts.sum(1) > 0]
    N = counts.sum(0)
    log_N = np.log(N)
    sum_N = N.sum()
    vmin, vmax, nbin = 0.001, 50.0, args.nbin
    grid = vmin * np.exp(np.log(vmax / vmin) / (nbin - 1) * np.arange(nbin))

    failures = []

    def report(label, value, tolerance, gene=None):
        ok = value <= tolerance
        print(f"  {'ok  ' if ok else 'FAIL'} {label:42s} {value:.3e} (tolerance {tolerance:.1e})")
        if not ok:
            failures.append((gene, label, value))

    temporary = tempfile.mkdtemp(prefix="sanity-numpy-fit-")
    directory = Path(temporary)
    matrix = directory / "counts.tsv"
    with matrix.open("w") as stream:
        stream.write("GeneID\t" + "\t".join(cells) + "\n")
        for name, row in zip(names, counts):
            stream.write(name + "\t" + "\t".join(f"{x:.17g}" for x in row) + "\n")

    print("Identity checks at the MAP grid point (a few genes)")
    for g in range(min(counts.shape[0], 6)):
        print(f" gene {names[g]} (N_g = {counts[g].sum():g}, zeros = {(counts[g] == 0).sum()} of {counts.shape[1]})")
        check_identities(counts[g], log_N, sum_N, grid, lambda l, v, t: report(l, v, t, names[g]))

    quantities = {  # Sanity file -> (reference key, kind)
        "ltqs_posterior": ("x", "value"),
        "ltqs_posterior_error_bars": ("eps_sq", "sqrt"),
        "ltqs_measurement_approx": ("x_m", "value"),
        "ltqs_measurement_approx_error_bars": ("sigma_sq", "sqrt"),
        "gene_means": ("x_bar", "value"),
        "gene_means_error_bars": ("eps_xbar_sq", "sqrt"),
        "gene_variances": ("v", "value"),
        "gene_signal_to_noise": ("snr", "value"),
        "gene_variances_likelihood": ("p", "value"),
    }
    for method in ["MAP", "MLE", "EAP", "MARG"]:
        out = directory / f"out_{method}"
        command = [str(args.sanity), "-f", str(matrix), "-d", str(out), "-v_m", method, "-e", "1", "-npy",
                   "-n", "2", "-nbin", str(nbin), "-vmin", str(vmin), "-vmax", str(vmax)]
        process = subprocess.run(command, capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError(process.stdout + process.stderr)
        keys = sorted({key for key, _ in quantities.values()})
        reference = {key: [] for key in keys}
        for g in range(counts.shape[0]):
            est = fit_gene(counts[g], log_N, sum_N, grid, method)
            for key in keys:
                reference[key].append(est[key])
        print(f"Method {method}: Sanity versus the reference ({counts.shape[0]} genes)")
        for file_name, (key, kind) in quantities.items():
            path = out / f"{file_name}.npy"
            if not path.exists():
                print(f"  (no {file_name}.npy)")
                continue
            sanity = np.load(path)
            expected = np.array(reference[key])
            if kind == "sqrt":
                expected = np.sqrt(expected)
            expected = expected.reshape(sanity.shape)
            # x^m divides by N_g f* v_g, which amplifies the difference between the two solvers of q_g; measure it relative.
            # The per-cell matrices and the likelihood table are float32 on disk, the per-gene vectors float64.
            scale = 1.0 + np.abs(expected)
            tolerance = 1e-6 if sanity.dtype == np.float32 else 1e-7
            report(file_name + " max |diff|/(1+|ref|)", (np.abs(sanity.astype(float) - expected) / scale).max(), tolerance, method)

    if failures:
        print(f"FAILED: {len(failures)} checks:")
        for gene, label, value in failures:
            print(f"  {gene}: {label} = {value:.3e}")
    else:
        print("PASSED: Sanity matches the NumPy reference for MAP, MLE, EAP and MARG, and the identities hold.")
    if args.keep:
        print("Outputs kept in", directory)
    else:
        shutil.rmtree(directory)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
