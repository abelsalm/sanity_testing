#ifndef SANITY_FIT_FORMULAE_HPP
#define SANITY_FIT_FORMULAE_HPP

#include <cmath>

// The formulae of the fit of one gene, and of its signal-to-noise, that the CPU (fit_frac.cpp, gene_fit.cpp) and the GPU (gpu/batch_fit.cu) share.
// nvcc compiles each function twice, once for the CPU and once for the GPU; g++ sees ordinary inline functions.
// A change here therefore changes both versions of Sanity.
//
// Only the loops over cells stay separate: the CPU adds the cells one after another, the GPU splits them over the
// threads of a block and adds the partial sums.
// Three parts of the fit are not shared, and must be kept in line by hand:
//   - The Lambert W function: the CPU uses Fukushima's method and an asymptotic series, the GPU Newton's method.
//   - The search for q_g (fit_fractions): the CPU starts each grid point from the previous one, the GPU from scratch.
//   - The residual of that search (residual_and_step), whose sum over cells is ordered differently on the two.
//
// The notation of the comments is listed at the top of gene_fit.cpp.
// "SI" in the comments is the Supplementary Information of Breda, Zavolan & van Nimwegen, Nat. Biotechnol. 2021.
// n_gc = umi_count, N_g = gene_total, N_c = cell total, v_g = gene_variance (or v_k = bin_variance at one grid point).

#ifdef __CUDACC__
#define SANITY_HOST_DEVICE __host__ __device__
#else
#define SANITY_HOST_DEVICE
#endif

// n_gc v_g + log(N_c) + log(N_g v_g), the log of the argument of W of a cell before q_g is subtracted (SI Eq. 24).
// log_total_times_variance = log(N_g v_g).
SANITY_HOST_DEVICE inline double lambert_log_arg_base(double log_cell_total, double umi_count, double gene_variance,
                                                      double log_total_times_variance)
{
    return log_cell_total + umi_count * gene_variance + log_total_times_variance;
}

// x*_gc = log(f*_gc) + log(N_g) - log(N_c), the LTQ of a cell from its fraction f*_gc.
SANITY_HOST_DEVICE inline double ltq_from_fraction(double fraction, double log_gene_total, double log_cell_total)
{
    return std::log(fraction) + log_gene_total - log_cell_total;
}

// The sums over cells at one v_g that the likelihood and the error bars need.
// The curvature v_g / epsilon_gc|mu^2 = N_g f*_gc v_g + 1 = v_g / sigma_gc^2 + 1 is v_g times the diagonal element of M_g
// without its -1/(C v_g). The two sums of its inverse give the average of epsilon_gc|mu^2 without cancellation:
//   bar(epsilon_gc|mu^2) = v_g sum_inverse_curvature / C   and   v_g - bar(epsilon_gc|mu^2) = v_g sum_shrinkage / C.
// No default values, so that the GPU can keep arrays of it in shared memory; `CellSums sums{}` starts it at zero.
struct CellSums
{
    double sum_ltq;                // sum_c x*_gc
    double sum_shrinkage;          // sum_c (1 - epsilon_gc|mu^2 / v_g) = sum_c N_g f*_gc v_g / (N_g f*_gc v_g + 1)
    double sum_inverse_curvature;  // sum_c epsilon_gc|mu^2 / v_g = sum_c 1 / (N_g f*_gc v_g + 1)

    // Adds the sums of other cells, as the GPU does when it combines the sums of its threads.
    SANITY_HOST_DEVICE void add(const CellSums &other)
    {
        sum_ltq += other.sum_ltq;
        sum_shrinkage += other.sum_shrinkage;
        sum_inverse_curvature += other.sum_inverse_curvature;
    }
};

// Adds one cell to the sums of CellSums. total_times_variance = N_g v_g.
SANITY_HOST_DEVICE inline void add_cell_to_cell_sums(CellSums &sums, double ltq, double fraction, double total_times_variance)
{
    sums.sum_ltq += ltq;
    const double scaled_expected_count = total_times_variance * fraction; // N_g f*_gc v_g = v_g / sigma_gc^2
    const double curvature = scaled_expected_count + 1.0;                  // v_g / epsilon_gc|mu^2
    sums.sum_shrinkage += scaled_expected_count / curvature;               // C (1 - bar(epsilon_gc|mu^2) / v_g), the last term of the log determinant
    sums.sum_inverse_curvature += 1.0 / curvature;
}

// epsilon_xbar_g^2 at one v_g: bar(epsilon_gc|mu^2) / (C (1 - bar(epsilon_gc|mu^2) / v_g)), written with the sums of CellSums.
SANITY_HOST_DEVICE inline double mean_ltq_error_sq_from_sums(const CellSums &sums, double gene_variance, int num_cells)
{
    return gene_variance * sums.sum_inverse_curvature / (num_cells * sums.sum_shrinkage);
}

// The sums over cells of the log likelihood at one grid point, besides those of CellSums.
struct LikelihoodSums
{
    CellSums cell;
    double sum_counts_times_ltq; // sum_c n_gc x*_gc, the data term of L(x*_g|v_k)
    double sum_fractions;        // sum_c f*_gc, which is one up to the Newton tolerance
    double sum_centred_ltq_sq;   // sum_c (x*_gc - centre)^2
    double sum_log_curvature;    // sum_c log(N_g f*_gc v_k + 1), the per-cell part of the log determinant

    SANITY_HOST_DEVICE void add(const LikelihoodSums &other)
    {
        cell.add(other.cell);
        sum_counts_times_ltq += other.sum_counts_times_ltq;
        sum_fractions += other.sum_fractions;
        sum_centred_ltq_sq += other.sum_centred_ltq_sq;
        sum_log_curvature += other.sum_log_curvature;
    }
};

// Adds one cell to the sums of the log likelihood. centre = log(N_g) - q_g, total_times_variance = N_g v_k.
// log1p is used for log(N_g f*_gc v_k + 1) because N_g f*_gc v_k is often much smaller than one.
SANITY_HOST_DEVICE inline void add_cell_to_likelihood_sums(LikelihoodSums &sums, double umi_count, double fraction,
                                                           double ltq, double centre, double total_times_variance)
{
    sums.sum_counts_times_ltq += umi_count * ltq;
    sums.sum_fractions += fraction;
    const double deviation = ltq - centre;
    sums.sum_centred_ltq_sq += deviation * deviation;
    sums.sum_log_curvature += std::log1p(total_times_variance * fraction);
    add_cell_to_cell_sums(sums.cell, ltq, fraction, total_times_variance);
}

// What one grid point contributes to stage 1 besides q_g.
struct BinSummary
{
    double log_likelihood;     // log P(n_g|N; v_k)
    double mean_ltq;           // x_bar*_g(v_k)
    double mean_ltq_error_sq;  // epsilon_xbar_g^2(v_k)
};

// log P(n_g|N; v_k), the log likelihood of the gene variance at one grid point, with the mean LTQ and its variance
// at that point, from the sums over cells. centre = log(N_g) - q_g.
// It is the unnormalised log posterior at the optimum, L(x*_g|v_k), with x*_gc = log(f*_gc) + log(N_g) - log(N_c),
// minus half the log determinant of the precision matrix M_g.
// The quadratic term of L(x*_g|v_k) is summed around log(N_g) - q_g, which is x_bar*_g at the exact optimum, and
// then moved to the actual mean x_bar*_g: sum_c (x_gc - x_bar_g)^2 = sum_c (x_gc - m)^2 - C (x_bar_g - m)^2 for any m.
// log det(M_g) = -sum_c log(epsilon_gc|mu^2) + log(1 - bar(epsilon_gc|mu^2) / v_k), with
// -log(epsilon_gc|mu^2) = -log(v_k) + log(N_g f*_gc v_k + 1).
// This log likelihood equals L(v_g) of the SI (Eqs. 20, 32, 33) up to a constant that does not depend on v_k, so
// the posterior over the grid and the selected v*_g are unchanged.
SANITY_HOST_DEVICE inline BinSummary bin_summary_from_sums(const LikelihoodSums &sums, int num_cells, double gene_total,
                                                           double bin_variance, double centre)
{
    BinSummary summary;
    summary.mean_ltq = sums.cell.sum_ltq / num_cells; // x_bar*_g
    summary.mean_ltq_error_sq = mean_ltq_error_sq_from_sums(sums.cell, bin_variance, num_cells);
    const double mean_offset = summary.mean_ltq - centre; // x_bar*_g - centre
    const double sum_ltq_deviation_sq = sums.sum_centred_ltq_sq - num_cells * mean_offset * mean_offset; // sum_c (x*_gc - x_bar*_g)^2
    // L(x*_g|v_k), the unnormalised log posterior at the optimum.
    const double log_posterior = -0.5 * (num_cells - 1) * std::log(bin_variance)
                                 + sums.sum_counts_times_ltq - gene_total * sums.sum_fractions
                                 - sum_ltq_deviation_sq / (2.0 * bin_variance);
    // log det(M_g), the log determinant of the precision matrix.
    const double log_det_precision = -num_cells * std::log(bin_variance) + sums.sum_log_curvature
                                     + std::log(sums.cell.sum_shrinkage / num_cells);
    summary.log_likelihood = log_posterior - 0.5 * log_det_precision; // log P(n_g|N; v_k)
    return summary;
}

// The estimates of one cell at one v_g besides x*_gc.
struct CellErrorBars
{
    double ltq_error_sq;          // epsilon_gc^2, the posterior variance of x_gc
    double measured_ltq;          // x^m_gc, the measured LTQ
    double measured_ltq_error_sq; // sigma_gc^2 = 1 / (N_g f*_gc), its measurement variance
    double signal_error_sq;       // epsilon_s_gc^2, the posterior variance of the signal s_gc = x_gc - x_bar_g
};

// The error bars and the measured LTQ of one cell at one v_g, from its fraction f*_gc, its x*_gc, the mean
// x_bar*_g and the sums over the num_cells = C cells of the gene. expected_count = N_g f*_gc = 1 / sigma_gc^2,
// gene_variance = v_g.
// The signal of a cell is the deviation of its LTQ from the mean LTQ of the gene, s_gc = x_gc - x_bar_g, and its
// posterior variance is the noise of the signal-to-noise:
//   epsilon_s_gc^2 = epsilon_gc|mu^2 - (v_g/C) (1 - (1 - epsilon_gc|mu^2 / v_g)^2 / (1 - bar(epsilon_gc|mu^2) / v_g)).
// It differs from epsilon_gc^2 because the uncertainty on the mean shifts every x_gc together and leaves the
// deviations from the mean as they are, while no deviation from the mean can be known better than the mean itself.
// With e_gc = epsilon_gc|mu^2 / v_g it is written below as v_g [e_gc + (bar(e_g) - e_gc (2 - e_gc)) / (C (1 - bar(e_g)))],
// which has no cancellation when e_gc is close to zero.
SANITY_HOST_DEVICE inline CellErrorBars cell_error_bars(double expected_count, double ltq, double mean_ltq,
                                                        double gene_variance, const CellSums &sums, int num_cells)
{
    const double scaled_expected_count = expected_count * gene_variance;                  // N_g f*_gc v_g = v_g / sigma_gc^2
    const double ltq_error_sq_given_mean = gene_variance / (scaled_expected_count + 1.0); // epsilon_gc|mu^2, the posterior variance of x_gc with mu_g fixed
    CellErrorBars bars;
    // epsilon_gc^2 = epsilon_gc|mu^2 + (1/C) epsilon_gc|mu^4 / (v_g - bar(epsilon_gc|mu^2)), with
    // C (v_g - bar(epsilon_gc|mu^2)) = v_g sum_shrinkage.
    bars.ltq_error_sq = ltq_error_sq_given_mean + ltq_error_sq_given_mean * ltq_error_sq_given_mean / (gene_variance * sums.sum_shrinkage);
    // x^m_gc = x*_gc + sigma_gc^2 (n_gc - N_g f*_gc), with n_gc - N_g f*_gc = (x*_gc - x_bar*_g) / v_g at the optimum.
    bars.measured_ltq = ltq + (ltq - mean_ltq) / scaled_expected_count;
    bars.measured_ltq_error_sq = 1.0 / expected_count;                    // sigma_gc^2
    const double inverse_curvature = 1.0 / (scaled_expected_count + 1.0); // epsilon_gc|mu^2 / v_g
    const double shrinkage = scaled_expected_count * inverse_curvature;   // 1 - epsilon_gc|mu^2 / v_g
    bars.signal_error_sq = gene_variance * (inverse_curvature
        + (sums.sum_inverse_curvature / num_cells - inverse_curvature * (1.0 + shrinkage)) / sums.sum_shrinkage);
    return bars;
}

// One cell's term of the signal-to-noise of a gene: (s*_gc / epsilon_s_gc)^2, the squared signal s*_gc = x*_gc - x_bar*_g
// in units of its posterior error bar. signal_error_sq = epsilon_s_gc^2.
SANITY_HOST_DEVICE inline double squared_signal_in_error_bars(double ltq, double mean_ltq, double signal_error_sq)
{
    const double signal = ltq - mean_ltq; // s*_gc
    return signal * signal / signal_error_sq;
}

// SNR_g, the signal-to-noise of a gene: the root mean square over the cells of s*_gc / epsilon_s_gc, from the sum over
// the cells of squared_signal_in_error_bars.
SANITY_HOST_DEVICE inline double signal_to_noise_from_sum(double sum_squared_ratio, int num_cells)
{
    return std::sqrt(sum_squared_ratio / num_cells);
}

#endif
