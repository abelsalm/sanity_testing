#ifndef SANITY_GENE_FIT_HPP
#define SANITY_GENE_FIT_HPP

#include <vector>

// The notation of the comments is listed at the top of gene_fit.cpp: the fit treats one gene at a time, so the gene
// index g is dropped everywhere except in N_g.
// "SI" in the comments is the Supplementary Information of Breda, Zavolan & van Nimwegen, Nat. Biotechnol. 2021.
// Index letters at the end of a name give what an array runs over: g = genes, c = cells, k = grid points of the gene variance v.

// How the gene variance v* is estimated. The values index the names returned by variance_method_name (sanity_options.hpp).
enum class VarianceMethod
{
    MARG = 0, // Average every estimate over the posterior of v.
    MLE = 1,  // Use the v that maximises the likelihood.
    MAP = 2,  // Use the v that maximises the posterior under the scale prior 1/v.
    EAP = 3   // Use the grid point closest to the posterior mean of v (the default).
};

// The results of the fit of one gene: the log transcription quotients (LTQs) x_c of the gene in every cell.
struct RowComputation
{
    std::vector<double> ltq_c;                   // x*_c, the maximum posterior LTQ of each cell (MARG: x^marg_c, averaged over the grid).
    std::vector<double> ltq_error_sq_c;          // epsilon_c^2, the posterior variance of x_c, the uncertainty of the mean included (MARG: averaged, plus the spread over the grid).
    std::vector<double> measured_ltq_c;          // x^m_c, the measured LTQ: the mean of the Gaussian approximation of the likelihood.
    std::vector<double> measured_ltq_error_sq_c; // sigma_c^2 = 1 / (N_g f*_c), the measurement variance of x^m_c.
    double mean_ltq;                             // x_bar*, the mean of x*_c over the cells (MARG: averaged over the grid).
    double mean_ltq_error_sq;                    // epsilon_xbar^2, the posterior variance of the mean LTQ (MARG: averaged, plus the spread over the grid).
    double gene_variance;                        // v*, the variance of the prior over the LTQs of the cells.
    double signal_to_noise;                      // SNR, the root mean square over the cells of s*_c / epsilon_s_c, with the signal s*_c = x*_c - x_bar* and epsilon_s_c^2 the posterior variance of s_c = x_c - x_bar (MARG: both averaged over the grid, the variance with the spread).
    std::vector<double> variance_likelihood_k;   // p_k, the posterior probability of v at every grid point v_k (SI Eq. 34).
};

// Scratch space of one thread, allocated once and reused for every gene the thread fits.
struct GeneWorkspace
{
    GeneWorkspace(int num_cells, int num_bins, VarianceMethod variance_method);

    std::vector<double> lambert_log_arg_base_c;  // n_c v + log(N_c) + log(N_g v), the log of the argument of W before q is subtracted (SI Eq. 24), used by fit_fractions.
    std::vector<double> fractions_c;             // f*_c, the fraction of the counts of the gene expected in each cell.
    std::vector<double> q_k;                     // q at every grid point (SI Eq. 22).
    std::vector<double> log_likelihood_k;        // log P(n|N; v_k), the log likelihood of the gene variance at every grid point.
    std::vector<double> mean_ltq_k;              // x_bar*(v_k) at every grid point.
    std::vector<double> mean_ltq_error_sq_k;     // epsilon_xbar^2(v_k) at every grid point.
    std::vector<double> bin_ltq_c;               // x*_c at the current grid point; MARG only.
    std::vector<double> ltq_spread_c;            // The spread of x*_c(v_k) over the grid seen so far, in West's update; MARG only.
    std::vector<double> measured_ltq_spread_c;   // The same spread of x^m_c(v_k); MARG only.
    std::vector<double> signal_c;                // The signal s*_c(v_k) = x*_c(v_k) - x_bar*(v_k) averaged over the grid seen so far; MARG only.
    std::vector<double> signal_spread_c;         // The spread of s*_c(v_k) over the grid seen so far; MARG only.
    std::vector<double> signal_error_sq_c;       // epsilon_s_c^2(v_k) averaged over the grid seen so far; MARG only.
};

// Fits one gene: the LTQ of every cell with its error bar, the measured LTQs, the mean LTQ, the gene variance and the signal-to-noise.
// umi_counts_c = n_c, the counts of this gene in each cell (SI Eq. 13); gene_total = N_g, their sum (SI Eq. 15).
// log_cell_totals_c = log(N_c), the log of the total counts of each cell (SI Eq. 9); sum_cell_totals = sum_c N_c.
// variance_grid_k = v_k, the candidate values of the gene variance (SI Section S1.1.4).
RowComputation get_gene_expression_level(const std::vector<double> &umi_counts_c, double gene_total, const std::vector<double> &variance_grid_k,
                                         VarianceMethod variance_method, const std::vector<double>& log_cell_totals_c,
                                         double sum_cell_totals, GeneWorkspace& workspace);

#endif
