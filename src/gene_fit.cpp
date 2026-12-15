#include "gene_fit.hpp"
#include "fit_frac.hpp"

#include <algorithm>
#include <optional>
#include <cmath>
#include <stdexcept>
#include <vector>

// Notation of the comments in the fit (this file, gene_fit.hpp, fit_frac.cpp and fit_frac.hpp). The fit treats one
// gene g at a time, and every quantity that belongs to that gene carries the index g.
//   n_gc                the UMI count of gene g in cell c
//   N_c, N_g            the total UMI count of cell c, and of gene g
//   C                   the number of cells
//   x_gc                the log transcription quotient (LTQ) of gene g in cell c
//   x_bar_g             sum_c x_gc / C, the mean LTQ of the gene; bar(.) is the average of any quantity over the cells
//   <.>                 an expectation over the posterior
//   mu_g, v_g           the mean and the variance of the Gaussian prior over the x_gc; v_g is the gene variance
//   *                   an estimate: x*_gc is the maximum posterior LTQ, x_bar*_g its mean, v*_g the reported gene variance
//   f_gc                N_c e^(x_gc) / N_g, the fraction of the counts of the gene expected in cell c; sum_c f*_gc = 1
//   q_g, q*_g           the constant that fixes all f_gc(q_g) at one v_g, and its solution q*_g = -bar(log(f*_gc/N_c)), at
//                       which the f*_gc = f_gc(q*_g) sum to one; the variables named q hold q*_g once the fit has converged
//   W                   the Lambert W function
//   L(x_g|v_g)          the unnormalised log posterior of the LTQs of the gene at one v_g
//   M_g, K_g            the precision matrix of the Gaussian approximation of the posterior, and its inverse
//   sigma_gc^2          1 / (N_g f*_gc), the measurement variance of cell c
//   epsilon_gc|mu^2     v_g sigma_gc^2 / (v_g + sigma_gc^2), the posterior variance x_gc would have if mu_g were fixed
//   epsilon_gc^2        <(x_gc - x*_gc)^2>, the posterior variance of x_gc
//   epsilon_xbar_g^2    <(x_bar_g - x_bar*_g)^2>, the posterior variance of the mean LTQ x_bar_g (not of the prior mean mu_g)
//   s_gc                x_gc - x_bar_g, the signal of cell c, with estimate s*_gc = x*_gc - x_bar*_g
//   epsilon_s_gc^2      <(s_gc - s*_gc)^2>, the posterior variance of the signal
//   SNR_g               the signal-to-noise of the gene
//   x^m_gc              the measured LTQ of cell c: the Gaussian approximation of the likelihood has mean x^m_gc and
//                       variance sigma_gc^2
//   v_k, p_gk           the grid of candidate gene variances, shared by all genes, and the posterior probability of v_g
//                       at each grid point
//   ^marg               an estimate averaged over the grid, e.g. x^marg_gc
//
// "SI" is the Supplementary Information of Breda, Zavolan & van Nimwegen, Nat. Biotechnol. 2021, which fits the
// log fold changes delta_gc where this fit estimates the LTQs directly.
// Where the SI has n_g + 1 (Eqs. 16, 19, 26, 31, 44, 46) this code uses N_g.
// This is intentional: the prior over the mean differs from the one in the SI.
// Index letters at the end of a name give what an array runs over: c = cells, k = grid points of the gene variance.
//
// get_gene_expression_level (at the end of this file) has two stages:
//   1. One pass over the grid v_k. At each grid point fit_fractions solves for q_g and the fractions f*_gc, from
//      which the log likelihood log P(n_g|N; v_k), the mean LTQ x_bar*_g(v_k) and its variance epsilon_xbar_g^2(v_k)
//      follow. Only q_g, the log likelihood, x_bar*_g and epsilon_xbar_g^2 are kept per grid point.
//   2. Either one gene variance is selected and the cell estimates are made there, or a second pass over the grid
//      makes the cell estimates at every grid point and averages them with the weights p_gk (MARG). MLE and MAP
//      select a grid point. EAP selects <v_g> = sum_k p_gk v_k, which lies between two grid points, so q_g is solved
//      once more at that variance.
// Both branches make the cell estimates with the same functions: reconstruct_fractions (fit_frac.cpp), which gives
// f*_gc back from q_g, compute_ltqs, which turns f*_gc into x*_gc and the sums over cells that the error bars need,
// and cell_error_bars, which gives the error bars, the measured LTQ and the noise on the signal of one cell.
// The variances epsilon_gc|mu^2 are never stored: they are computed in the first pass for their average and again
// in the second.
// MARG averages the cell estimates over the grid as it goes, so no estimates are stored per grid point.

GeneWorkspace::GeneWorkspace(int num_cells, int num_bins, VarianceMethod variance_method)
    : lambert_log_arg_base_c(num_cells), fractions_c(num_cells),
      q_k(num_bins), log_likelihood_k(num_bins), mean_ltq_k(num_bins), mean_ltq_error_sq_k(num_bins)
{
    if (variance_method == VarianceMethod::MARG)
    {
        bin_ltq_c.resize(num_cells);
        ltq_spread_c.resize(num_cells);
        measured_ltq_spread_c.resize(num_cells);
        signal_c.resize(num_cells);
        signal_spread_c.resize(num_cells);
        signal_error_sq_c.resize(num_cells);
    }
}

// The sums over cells at one v_g that the likelihood and the error bars need.
// The curvature v_g / epsilon_gc|mu^2 = N_g f*_gc v_g + 1 = v_g / sigma_gc^2 + 1 is v_g times the diagonal element of M_g
// without its -1/(C v_g). The two sums of its inverse give the average of epsilon_gc|mu^2 without cancellation:
//   bar(epsilon_gc|mu^2) = v_g sum_inverse_curvature / C   and   v_g - bar(epsilon_gc|mu^2) = v_g sum_shrinkage / C.
struct CellSums
{
    double sum_ltq;                // sum_c x*_gc
    double sum_shrinkage;          // sum_c (1 - epsilon_gc|mu^2 / v_g) = sum_c N_g f*_gc v_g / (N_g f*_gc v_g + 1)
    double sum_inverse_curvature;  // sum_c epsilon_gc|mu^2 / v_g = sum_c 1 / (N_g f*_gc v_g + 1)
    int num_cells;                 // C, the number of cells the sums run over
};

// x*_gc = log(f*_gc) + log(N_g) - log(N_c) of every cell at one v_g, written to ltq_c, and the sums over cells of CellSums.
// log_gene_total = log(N_g), total_times_variance = N_g v_g.
static CellSums compute_ltqs(const std::vector<double>& fractions_c, double log_gene_total, double total_times_variance,
                             const std::vector<double>& log_cell_totals_c, double* ltq_c)
{
    const int num_cells = static_cast<int>(fractions_c.size());
    CellSums sums{0.0, 0.0, 0.0, num_cells};
    for (int c = 0; c < num_cells; ++c)
    {
        ltq_c[c] = std::log(fractions_c[c]) + log_gene_total - log_cell_totals_c[c]; // x*_gc
        sums.sum_ltq += ltq_c[c];
        const double scaled_expected_count = total_times_variance * fractions_c[c]; // N_g f*_gc v_g = v_g / sigma_gc^2
        const double curvature = scaled_expected_count + 1.0;                        // v_g / epsilon_gc|mu^2
        sums.sum_shrinkage += scaled_expected_count / curvature;
        sums.sum_inverse_curvature += 1.0 / curvature;
    }
    return sums;
}

// epsilon_xbar_g^2 at one v_g: bar(epsilon_gc|mu^2) / (C (1 - bar(epsilon_gc|mu^2) / v_g)), written with the sums of CellSums.
static inline double mean_ltq_error_sq_from_sums(const CellSums& sums, double gene_variance, int num_cells)
{
    return gene_variance * sums.sum_inverse_curvature / (num_cells * sums.sum_shrinkage);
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
// x_bar*_g and the sums of the first pass. expected_count = N_g f*_gc = 1 / sigma_gc^2, gene_variance = v_g.
// The signal of a cell is the deviation of its LTQ from the mean LTQ of the gene, s_gc = x_gc - x_bar_g, and its
// posterior variance is the noise of the signal-to-noise:
//   epsilon_s_gc^2 = epsilon_gc|mu^2 - (v_g/C) (1 - (1 - epsilon_gc|mu^2 / v_g)^2 / (1 - bar(epsilon_gc|mu^2) / v_g)).
// It differs from epsilon_gc^2 because the uncertainty on the mean shifts every x_gc together and leaves the
// deviations from the mean as they are, while no deviation from the mean can be known better than the mean itself.
// With e_gc = epsilon_gc|mu^2 / v_g it is written below as v_g [e_gc + (bar(e_g) - e_gc (2 - e_gc)) / (C (1 - bar(e_g)))],
// which has no cancellation when e_gc is close to zero.
static inline CellErrorBars cell_error_bars(double expected_count, double ltq, double mean_ltq, double gene_variance,
                                            const CellSums& sums)
{
    const double scaled_expected_count = expected_count * gene_variance;                   // N_g f*_gc v_g = v_g / sigma_gc^2
    const double ltq_error_sq_given_mean = gene_variance / (scaled_expected_count + 1.0);    // epsilon_gc|mu^2, the posterior variance of x_gc with mu_g fixed
    CellErrorBars bars;
    // epsilon_gc^2 = epsilon_gc|mu^2 + (1/C) epsilon_gc|mu^4 / (v_g - bar(epsilon_gc|mu^2)), with
    // C (v_g - bar(epsilon_gc|mu^2)) = v_g sum_shrinkage.
    bars.ltq_error_sq = ltq_error_sq_given_mean + ltq_error_sq_given_mean * ltq_error_sq_given_mean / (gene_variance * sums.sum_shrinkage);
    // x^m_gc = x*_gc + sigma_gc^2 (n_gc - N_g f*_gc), with n_gc - N_g f*_gc = (x*_gc - x_bar*_g) / v_g at the optimum.
    bars.measured_ltq = ltq + (ltq - mean_ltq) / scaled_expected_count;
    bars.measured_ltq_error_sq = 1.0 / expected_count;                   // sigma_gc^2
    const double inverse_curvature = 1.0 / (scaled_expected_count + 1.0);  // epsilon_gc|mu^2 / v_g
    const double shrinkage = scaled_expected_count * inverse_curvature;    // 1 - epsilon_gc|mu^2 / v_g
    bars.signal_error_sq = gene_variance * (inverse_curvature
        + (sums.sum_inverse_curvature / sums.num_cells - inverse_curvature * (1.0 + shrinkage)) / sums.sum_shrinkage);
    return bars;
}

// What one grid point contributes to stage 1 besides q_g.
struct BinSummary
{
    double log_likelihood;     // log P(n_g|N; v_k)
    double mean_ltq;           // x_bar*_g(v_k)
    double mean_ltq_error_sq;  // epsilon_xbar_g^2(v_k)
};

// log P(n_g|N; v_k), the log likelihood of the gene variance at one grid point, from f*_gc and q_g at that point, with
// the mean LTQ and its variance at that point, which come from the same sums over cells.
// It is the unnormalised log posterior at the optimum, L(x*_g|v_k), with x*_gc = log(f*_gc) + log(N_g) - log(N_c),
// minus half the log determinant of the precision matrix M_g.
// The quadratic term of L(x*_g|v_k) is summed around log(N_g) - q_g, which is x_bar*_g at the exact optimum, and
// then moved to the actual mean x_bar*_g: sum_c (x_gc - x_bar_g)^2 = sum_c (x_gc - m)^2 - C (x_bar_g - m)^2 for any m.
// log det(M_g) = -sum_c log(epsilon_gc|mu^2) + log(1 - bar(epsilon_gc|mu^2) / v_k), with
// -log(epsilon_gc|mu^2) = -log(v_k) + log(N_g f*_gc v_k + 1).
// log1p is used for log(N_g f*_gc v_k + 1) because N_g f*_gc v_k is often much smaller than one.
// This log likelihood equals L(v_g) of the SI (Eqs. 20, 32, 33) up to a constant that does not depend on v_k, so
// the posterior over the grid and the selected v*_g are unchanged.
static BinSummary bin_log_likelihood(const std::vector<double>& umi_counts_c, const std::vector<double>& fractions_c,
                                     const std::vector<double>& log_cell_totals_c, double gene_total, double log_gene_total,
                                     double bin_variance, double q)
{
    const int num_cells = static_cast<int>(umi_counts_c.size());
    const double total_times_variance = gene_total * bin_variance; // N_g v_k
    const double centre = log_gene_total - q;     // log(N_g) - q_g, the mean x_bar*_g up to the Newton tolerance.
    CellSums sums{0.0, 0.0, 0.0, num_cells};
    double sum_counts_times_ltq = 0.0;   // sum_c n_gc x*_gc, the data term of L(x*_g|v_k)
    double sum_fractions = 0.0;          // sum_c f*_gc, which is one up to the Newton tolerance
    double sum_centred_ltq_sq = 0.0;     // sum_c (x*_gc - centre)^2
    double sum_log_curvature = 0.0;      // sum_c log(N_g f*_gc v_k + 1), the per-cell part of the log determinant
    for (int c = 0; c < num_cells; ++c)
    {
        const double ltq = std::log(fractions_c[c]) + log_gene_total - log_cell_totals_c[c]; // x*_gc
        sums.sum_ltq += ltq;
        sum_counts_times_ltq += umi_counts_c[c] * ltq;
        sum_fractions += fractions_c[c];
        const double deviation = ltq - centre;
        sum_centred_ltq_sq += deviation * deviation;
        const double scaled_expected_count = total_times_variance * fractions_c[c]; // N_g f*_gc v_k = v_k / sigma_gc^2
        const double curvature = scaled_expected_count + 1.0;                        // v_k / epsilon_gc|mu^2
        sum_log_curvature += std::log1p(scaled_expected_count);
        sums.sum_shrinkage += scaled_expected_count / curvature;                     // C (1 - bar(epsilon_gc|mu^2) / v_k), the last term of the log determinant
        sums.sum_inverse_curvature += 1.0 / curvature;
    }
    BinSummary summary;
    summary.mean_ltq = sums.sum_ltq / num_cells; // x_bar*_g
    summary.mean_ltq_error_sq = mean_ltq_error_sq_from_sums(sums, bin_variance, num_cells);
    const double mean_offset = summary.mean_ltq - centre; // x_bar*_g - centre
    const double sum_ltq_deviation_sq = sum_centred_ltq_sq - num_cells * mean_offset * mean_offset; // sum_c (x*_gc - x_bar*_g)^2
    // L(x*_g|v_k), the unnormalised log posterior at the optimum.
    const double log_posterior = -0.5 * (num_cells - 1) * std::log(bin_variance)
                                 + sum_counts_times_ltq - gene_total * sum_fractions
                                 - sum_ltq_deviation_sq / (2.0 * bin_variance);
    // log det(M_g), the log determinant of the precision matrix.
    const double log_det_precision = -num_cells * std::log(bin_variance) + sum_log_curvature
                                     + std::log(sums.sum_shrinkage / num_cells);
    summary.log_likelihood = log_posterior - 0.5 * log_det_precision; // log P(n_g|N; v_k)
    return summary;
}

// p_gk, the normalised posterior over the grid (SI Eq. 34), from log P(n_g|N; v_k) and its maximum over the grid.
static void normalise_posterior(const std::vector<double>& log_likelihood_k, double max_log_likelihood,
                                std::vector<double>& variance_likelihood_k)
{
    const int num_bins = static_cast<int>(log_likelihood_k.size());
    double likelihood_sum = 0.0; // The normalisation, sum_k P(n_g|N; v_k), relative to the maximum.
    for (int k = 0; k < num_bins; k++)
    {
        variance_likelihood_k[k] = log_likelihood_k[k] - max_log_likelihood;
        variance_likelihood_k[k] = std::exp(variance_likelihood_k[k]);
        likelihood_sum += variance_likelihood_k[k];
    }
    for (int k = 0; k < num_bins; k++)
    {
        variance_likelihood_k[k] /= likelihood_sum;
    }
}

// The grid point whose v_k is reported as v*_g by the MLE and MAP methods.
static int select_variance_bin(VarianceMethod variance_method, const std::vector<double>& variance_likelihood_k,
                               const std::vector<double>& variance_grid_k, int max_likelihood_bin)
{
    const int num_bins = static_cast<int>(variance_grid_k.size());
    int selected_bin = 0;
    if (variance_method == VarianceMethod::MLE)
    {
        selected_bin = max_likelihood_bin;
    }
    else if (variance_method == VarianceMethod::MAP)
    {
        // The maximum of the posterior density in v_g under the scale prior P(v_g) = 1/v_g: the posterior mass p_gk
        // of a grid point divided by its width. The grid is equally spaced in log(v_g), so the width of a grid
        // point is proportional to v_k, and EAP and MARG, which weigh the grid points by their mass, assume the same prior.
        double max_posterior = -1e+100;
        for (int k = 0; k < num_bins; k++)
        {
            const double posterior = variance_likelihood_k[k] / variance_grid_k[k];
            if (posterior > max_posterior)
            {
                max_posterior = posterior;
                selected_bin = k;
            }
        }
    }
    else
    {
        throw std::logic_error("select_variance_bin: only the MLE and MAP methods select a grid point");
    }
    return selected_bin;
}

// <v_g> = sum_k p_gk v_k, the expected a posteriori gene variance: the v*_g of the EAP and MARG methods.
static double posterior_mean_variance(const std::vector<double>& variance_likelihood_k, const std::vector<double>& variance_grid_k)
{
    const int num_bins = static_cast<int>(variance_grid_k.size());
    double mean_variance = 0.0;
    for (int k = 0; k < num_bins; ++k)
    {
        mean_variance += variance_grid_k[k] * variance_likelihood_k[k];
    }
    return mean_variance;
}

// The grid point whose v_k is closest to gene_variance. Its q_g is the starting guess for the fit at gene_variance.
static int closest_variance_bin(const std::vector<double>& variance_grid_k, double gene_variance)
{
    const int num_bins = static_cast<int>(variance_grid_k.size());
    int closest_bin = 0;
    double min_distance = 1e+100;
    for (int k = 0; k < num_bins; k++)
    {
        const double distance = std::fabs(variance_grid_k[k] - gene_variance);
        if (distance < min_distance)
        {
            min_distance = distance;
            closest_bin = k;
        }
    }
    return closest_bin;
}

// MLE, MAP and EAP: report v*_g = gene_variance, and every estimate at that variance. q is q*_g at gene_variance.
// Two passes over the cells: x*_gc and the sums (compute_ltqs), then the error bars and x^m_gc.
static void estimate_at_variance(double gene_variance, double q, const std::vector<double>& umi_counts_c, double gene_total, double log_gene_total,
                                 const std::vector<double>& log_cell_totals_c, GeneWorkspace& workspace, RowComputation& result)
{
    const int num_cells = static_cast<int>(umi_counts_c.size());
    const std::vector<double>& fractions_c = workspace.fractions_c;
    result.gene_variance = gene_variance;
    reconstruct_fractions(workspace.fractions_c.data(), umi_counts_c, gene_total, gene_variance, num_cells, q, log_cell_totals_c.data());
    const CellSums sums = compute_ltqs(fractions_c, log_gene_total, gene_total * gene_variance, log_cell_totals_c, result.ltq_c.data());
    result.mean_ltq = sums.sum_ltq / num_cells; // x_bar*_g
    result.mean_ltq_error_sq = mean_ltq_error_sq_from_sums(sums, gene_variance, num_cells); // epsilon_xbar_g^2
    double sum_squared_ratio = 0.0; // sum_c (s*_gc / epsilon_s_gc)^2, summed over the cells in order.
    for (int c = 0; c < num_cells; ++c)
    {
        const CellErrorBars bars = cell_error_bars(gene_total * fractions_c[c], result.ltq_c[c], result.mean_ltq, gene_variance, sums);
        result.ltq_error_sq_c[c] = bars.ltq_error_sq;
        result.measured_ltq_c[c] = bars.measured_ltq;
        result.measured_ltq_error_sq_c[c] = bars.measured_ltq_error_sq;
        const double signal = result.ltq_c[c] - result.mean_ltq; // s*_gc
        sum_squared_ratio += signal * signal / bars.signal_error_sq;
    }
    result.signal_to_noise = std::sqrt(sum_squared_ratio / num_cells); // SNR_g
}

// MARG: make the cell estimates at every grid point and average everything with the weights p_gk.
// The reported v*_g is the posterior mean of the variance, sum_k p_gk v_k.
// The averages over the grid are accumulated one grid point at a time with West's weighted update of the mean and
// the spread, so only the x*_gc of the current grid point are held. x^m_gc and its variance are averaged in the
// same way as x*_gc, with sigma_gc^2(v_k) as the variance at each grid point, and so are the signal
// s*_gc(v_k) = x*_gc(v_k) - x_bar*_g(v_k) and its variance epsilon_s_gc^2(v_k), for the signal-to-noise.
static void marginalise_over_variance(const std::vector<double>& umi_counts_c, double gene_total, double log_gene_total,
                                      const std::vector<double>& variance_grid_k, const std::vector<double>& log_cell_totals_c,
                                      GeneWorkspace& workspace, RowComputation& result)
{
    const int num_cells = static_cast<int>(umi_counts_c.size());
    const int num_bins = static_cast<int>(variance_grid_k.size());
    const std::vector<double>& variance_likelihood_k = result.variance_likelihood_k;
    const std::vector<double>& fractions_c = workspace.fractions_c;
    double* bin_ltq_c = workspace.bin_ltq_c.data();
    // sum_k p_gk (x*_gc(v_k) - x^marg_gc)^2 so far, in West's update, and the same for x^m_gc.
    std::vector<double>& ltq_spread_c = workspace.ltq_spread_c;
    std::vector<double>& measured_ltq_spread_c = workspace.measured_ltq_spread_c;
    std::vector<double>& ltq_c = result.ltq_c;                                       // x^marg_gc = sum_k p_gk x*_gc(v_k)
    std::vector<double>& ltq_error_sq_c = result.ltq_error_sq_c;                     // (epsilon^marg_gc)^2: epsilon_gc^2(v_k) averaged over the grid, plus the spread of x*_gc(v_k) over it
    std::vector<double>& measured_ltq_c = result.measured_ltq_c;                     // sum_k p_gk x^m_gc(v_k)
    std::vector<double>& measured_ltq_error_sq_c = result.measured_ltq_error_sq_c;   // sigma_gc^2(v_k) averaged over the grid, plus the spread of x^m_gc(v_k) over it
    std::fill(ltq_c.begin(), ltq_c.end(), 0.0);
    std::fill(ltq_spread_c.begin(), ltq_spread_c.end(), 0.0);
    std::fill(ltq_error_sq_c.begin(), ltq_error_sq_c.end(), 0.0);
    std::fill(measured_ltq_c.begin(), measured_ltq_c.end(), 0.0);
    std::fill(measured_ltq_spread_c.begin(), measured_ltq_spread_c.end(), 0.0);
    std::fill(measured_ltq_error_sq_c.begin(), measured_ltq_error_sq_c.end(), 0.0);
    std::vector<double>& signal_c = workspace.signal_c;                   // sum_k p_gk s*_gc(v_k)
    std::vector<double>& signal_spread_c = workspace.signal_spread_c;     // The spread of s*_gc(v_k) over the grid.
    std::vector<double>& signal_error_sq_c = workspace.signal_error_sq_c; // sum_k p_gk epsilon_s_gc^2(v_k)
    std::fill(signal_c.begin(), signal_c.end(), 0.0);
    std::fill(signal_spread_c.begin(), signal_spread_c.end(), 0.0);
    std::fill(signal_error_sq_c.begin(), signal_error_sq_c.end(), 0.0);

    // Second pass over the grid: the cell estimates at every grid point with nonzero weight.
    double weight_so_far = 0.0; // sum of p_gk over the grid points seen so far.
    for (int k = 0; k < num_bins; ++k)
    {
        const double weight = variance_likelihood_k[k];
        if (weight == 0.0) continue;
        weight_so_far += weight;
        const double bin_variance = variance_grid_k[k];
        reconstruct_fractions(workspace.fractions_c.data(), umi_counts_c, gene_total, bin_variance, num_cells, workspace.q_k[k], log_cell_totals_c.data());
        const CellSums sums = compute_ltqs(fractions_c, log_gene_total, gene_total * bin_variance, log_cell_totals_c, bin_ltq_c);
        const double bin_mean_ltq = sums.sum_ltq / num_cells; // x_bar*_g(v_k)
        for (int c = 0; c < num_cells; ++c)
        {
            const CellErrorBars bars = cell_error_bars(gene_total * fractions_c[c], bin_ltq_c[c], bin_mean_ltq, bin_variance, sums);
            const double deviation = bin_ltq_c[c] - ltq_c[c];
            ltq_c[c] += (weight / weight_so_far) * deviation;
            ltq_spread_c[c] += weight * deviation * (bin_ltq_c[c] - ltq_c[c]);
            ltq_error_sq_c[c] += weight * bars.ltq_error_sq;
            const double measured_deviation = bars.measured_ltq - measured_ltq_c[c];
            measured_ltq_c[c] += (weight / weight_so_far) * measured_deviation;
            measured_ltq_spread_c[c] += weight * measured_deviation * (bars.measured_ltq - measured_ltq_c[c]);
            measured_ltq_error_sq_c[c] += weight * bars.measured_ltq_error_sq;
            const double bin_signal = bin_ltq_c[c] - bin_mean_ltq; // s*_gc(v_k)
            const double signal_deviation = bin_signal - signal_c[c];
            signal_c[c] += (weight / weight_so_far) * signal_deviation;
            signal_spread_c[c] += weight * signal_deviation * (bin_signal - signal_c[c]);
            signal_error_sq_c[c] += weight * bars.signal_error_sq;
        }
    }
    // (epsilon^marg_gc)^2 = sum_k p_gk [epsilon_gc^2(v_k) + (x*_gc(v_k) - x^marg_gc)^2]; the p_gk sum to one.
    for (int c = 0; c < num_cells; ++c)
    {
        ltq_error_sq_c[c] += ltq_spread_c[c];
        measured_ltq_error_sq_c[c] += measured_ltq_spread_c[c];
    }
    // The signal-to-noise from the averaged signal and its variance, which has the same two parts.
    double sum_squared_ratio = 0.0;
    for (int c = 0; c < num_cells; ++c)
    {
        sum_squared_ratio += signal_c[c] * signal_c[c] / (signal_error_sq_c[c] + signal_spread_c[c]);
    }
    result.signal_to_noise = std::sqrt(sum_squared_ratio / num_cells); // SNR_g

    // x_bar^marg_g = sum_k p_gk x_bar*_g(v_k), and its variance
    // (epsilon^marg_xbar_g)^2 = sum_k p_gk [epsilon_xbar_g^2(v_k) + (x_bar*_g(v_k) - x_bar^marg_g)^2], with the values of stage 1.
    double mean_ltq = 0.0;
    for (int k = 0; k < num_bins; k++)
    {
        mean_ltq += variance_likelihood_k[k] * workspace.mean_ltq_k[k];
    }
    double mean_ltq_error_sq = 0.0;
    for (int k = 0; k < num_bins; k++)
    {
        const double deviation = workspace.mean_ltq_k[k] - mean_ltq;
        mean_ltq_error_sq += variance_likelihood_k[k] * (workspace.mean_ltq_error_sq_k[k] + deviation * deviation);
    }
    result.mean_ltq = mean_ltq;
    result.mean_ltq_error_sq = mean_ltq_error_sq;

    // The reported v*_g is the posterior mean of the variance, sum_k p_gk v_k.
    result.gene_variance = posterior_mean_variance(variance_likelihood_k, variance_grid_k);
}

RowComputation get_gene_expression_level(const std::vector<double> &umi_counts_c, double gene_total, const std::vector<double> &variance_grid_k,
                                         VarianceMethod variance_method, const std::vector<double>& log_cell_totals_c,
                                         double sum_cell_totals, GeneWorkspace& workspace)
{
    const int num_cells = static_cast<int>(umi_counts_c.size());
    const int num_bins = static_cast<int>(variance_grid_k.size());
    const double log_gene_total = std::log(gene_total); // log(N_g).

    // Stage 1: fit every grid point, keeping q_g, log P(n_g|N; v_k), x_bar*_g(v_k) and epsilon_xbar_g^2(v_k).
    std::optional<double> previous_q; // q_g of the previous grid point, the starting guess for the next fit.
    double max_log_likelihood = -1e+100; // Maximum of log P(n_g|N; v_k) over the grid.
    int max_likelihood_bin = 0; // Grid point at which log P(n_g|N; v_k) is maximal (the MLE).
    for (int k = 0; k < num_bins; ++k)
    {
        const double bin_variance = variance_grid_k[k];
        // We fit q_g at v_k (SI Eq. 22); fit_fractions also fills fractions_c with f*_gc.
        const double q = fit_fractions(workspace.fractions_c.data(), umi_counts_c, gene_total, bin_variance, num_cells, previous_q, log_cell_totals_c.data(), sum_cell_totals, workspace.lambert_log_arg_base_c.data());

        previous_q = q;
        workspace.q_k[k] = q;

        // The log likelihood log P(n_g|N; v_k) at this grid point, stored per grid point, while tracking the maximum for the MLE.
        const BinSummary summary = bin_log_likelihood(umi_counts_c, workspace.fractions_c, log_cell_totals_c, gene_total, log_gene_total, bin_variance, q);
        workspace.log_likelihood_k[k] = summary.log_likelihood;
        workspace.mean_ltq_k[k] = summary.mean_ltq;
        workspace.mean_ltq_error_sq_k[k] = summary.mean_ltq_error_sq;
        if (summary.log_likelihood > max_log_likelihood)
        {
            max_log_likelihood = summary.log_likelihood;
            max_likelihood_bin = k;
        }
    }

    RowComputation result;
    result.variance_likelihood_k.resize(num_bins);
    result.ltq_c.resize(num_cells);
    result.ltq_error_sq_c.resize(num_cells);
    result.measured_ltq_c.resize(num_cells);
    result.measured_ltq_error_sq_c.resize(num_cells);
    normalise_posterior(workspace.log_likelihood_k, max_log_likelihood, result.variance_likelihood_k);

    // Stage 2: the reported estimates, either at one gene variance or averaged over the grid.
    if (variance_method == VarianceMethod::MARG)
    {
        marginalise_over_variance(umi_counts_c, gene_total, log_gene_total, variance_grid_k, log_cell_totals_c, workspace, result);
    }
    else if (variance_method == VarianceMethod::EAP)
    {
        // v*_g = <v_g> = sum_k p_gk v_k lies between two grid points, so q_g is solved once more, at v*_g, starting from q_g of
        // the closest grid point.
        const double gene_variance = posterior_mean_variance(result.variance_likelihood_k, variance_grid_k);
        const int closest_bin = closest_variance_bin(variance_grid_k, gene_variance);
        const double q = fit_fractions(workspace.fractions_c.data(), umi_counts_c, gene_total, gene_variance, num_cells, workspace.q_k[closest_bin], log_cell_totals_c.data(), sum_cell_totals, workspace.lambert_log_arg_base_c.data());
        estimate_at_variance(gene_variance, q, umi_counts_c, gene_total, log_gene_total, log_cell_totals_c, workspace, result);
    }
    else
    {
        // v*_g is a grid point: the maximum of the likelihood (MLE) or of the posterior (MAP). q_g was solved there in stage 1.
        const int selected_bin = select_variance_bin(variance_method, result.variance_likelihood_k, variance_grid_k, max_likelihood_bin);
        estimate_at_variance(variance_grid_k[selected_bin], workspace.q_k[selected_bin], umi_counts_c, gene_total, log_gene_total, log_cell_totals_c, workspace, result);
    }
    return result;
}
