#ifndef SANITY_GENE_FIT_HPP
#define SANITY_GENE_FIT_HPP

#include <vector>

// The notation of the comments is listed at the top of gene_fit.cpp: the fit treats one gene g at a time, and every
// quantity that belongs to that gene carries the index g.
// "SI" in the comments is the Supplementary Information of Breda, Zavolan & van Nimwegen, Nat. Biotechnol. 2021.
// Index letters at the end of a name give what an array runs over: g = genes, c = cells, k = grid points of the gene variance v_g.

// How the gene variance v*_g is estimated. The values index the names returned by variance_method_name (sanity_options.hpp).
enum class VarianceMethod
{
    MARG = 0, // Average every estimate over the posterior of v_g.
    MLE = 1,  // Use the v_g that maximises the likelihood.
    MAP = 2,  // Use the v_g that maximises the posterior under the scale prior 1/v_g.
    EAP = 3   // Use the posterior mean of v_g, sum_k p_gk v_k (the default).
};

// The results of the fit of one gene: the log transcription quotients (LTQs) x_gc of the gene in every cell.
struct RowComputation
{
    std::vector<double> ltq_c;                   // x*_gc, the maximum posterior LTQ of each cell (MARG: x^marg_gc, averaged over the grid).
    std::vector<double> ltq_error_sq_c;          // epsilon_gc^2, the posterior variance of x_gc, the uncertainty of the mean included (MARG: averaged, plus the spread over the grid).
    std::vector<double> measured_ltq_c;          // x^m_gc, the measured LTQ: the mean of the Gaussian approximation of the likelihood.
    std::vector<double> measured_ltq_error_sq_c; // sigma_gc^2 = 1 / (N_g f*_gc), the measurement variance of x^m_gc.
    double mean_ltq;                             // x_bar*_g, the mean of x*_gc over the cells (MARG: averaged over the grid).
    double mean_ltq_error_sq;                    // epsilon_xbar_g^2, the posterior variance of the mean LTQ (MARG: averaged, plus the spread over the grid).
    double gene_variance;                        // v*_g, the variance of the prior over the LTQs of the cells.
    double signal_to_noise;                      // SNR_g, the root mean square over the cells of s*_gc / epsilon_s_gc, with the signal s*_gc = x*_gc - x_bar*_g and epsilon_s_gc^2 the posterior variance of s_gc = x_gc - x_bar_g (MARG: both averaged over the grid, the variance with the spread).
    std::vector<double> variance_likelihood_k;   // p_gk, the posterior probability of v_g at every grid point v_k (SI Eq. 34).
};

// Scratch space of one thread, allocated once and reused for every gene the thread fits.
struct GeneWorkspace
{
    GeneWorkspace(int num_cells, int num_bins, VarianceMethod variance_method);

    std::vector<double> lambert_log_arg_base_c;  // n_gc v_g + log(N_c) + log(N_g v_g), the log of the argument of W before q_g is subtracted (SI Eq. 24), used by fit_fractions.
    std::vector<double> fractions_c;             // f*_gc, the fraction of the counts of the gene expected in each cell.
    std::vector<double> q_k;                     // q_g at every grid point (SI Eq. 22).
    std::vector<double> log_likelihood_k;        // log P(n_g|N; v_k), the log likelihood of the gene variance at every grid point.
    std::vector<double> mean_ltq_k;              // x_bar*_g(v_k) at every grid point.
    std::vector<double> mean_ltq_error_sq_k;     // epsilon_xbar_g^2(v_k) at every grid point.
    std::vector<double> bin_ltq_c;               // x*_gc at the current grid point; MARG only.
    std::vector<double> ltq_spread_c;            // The spread of x*_gc(v_k) over the grid seen so far, in West's update; MARG only.
    std::vector<double> measured_ltq_spread_c;   // The same spread of x^m_gc(v_k); MARG only.
    std::vector<double> signal_c;                // The signal s*_gc(v_k) = x*_gc(v_k) - x_bar*_g(v_k) averaged over the grid seen so far; MARG only.
    std::vector<double> signal_spread_c;         // The spread of s*_gc(v_k) over the grid seen so far; MARG only.
    std::vector<double> signal_error_sq_c;       // epsilon_s_gc^2(v_k) averaged over the grid seen so far; MARG only.
};

// Fits one gene: the LTQ of every cell with its error bar, the measured LTQs, the mean LTQ, the gene variance and the signal-to-noise.
// umi_counts_c = n_gc, the counts of this gene in each cell (SI Eq. 13); gene_total = N_g, their sum (SI Eq. 15).
// log_cell_totals_c = log(N_c), the log of the total counts of each cell (SI Eq. 9); sum_cell_totals = sum_c N_c.
// variance_grid_k = v_k, the candidate values of the gene variance (SI Section S1.1.4).
RowComputation get_gene_expression_level(const std::vector<double> &umi_counts_c, double gene_total, const std::vector<double> &variance_grid_k,
                                         VarianceMethod variance_method, const std::vector<double>& log_cell_totals_c,
                                         double sum_cell_totals, GeneWorkspace& workspace);

// The steps between the two stages of the fit, which the GPU version (sanity_gpu.cpp) makes on the host.

// p_gk, the normalised posterior over the grid (SI Eq. 34), from log P(n_g|N; v_k) and its maximum over the grid.
void normalise_posterior(const std::vector<double>& log_likelihood_k, double max_log_likelihood,
                         std::vector<double>& variance_likelihood_k);

// The grid point whose v_k is reported as v*_g by the MLE and MAP methods; max_likelihood_bin is the first grid
// point with the largest log P(n_g|N; v_k). Throws for EAP and MARG, which do not select a grid point.
int select_variance_bin(VarianceMethod variance_method, const std::vector<double>& variance_likelihood_k,
                        const std::vector<double>& variance_grid_k, int max_likelihood_bin);

// <v_g> = sum_k p_gk v_k, the expected a posteriori gene variance: the v*_g of the EAP and MARG methods.
double posterior_mean_variance(const std::vector<double>& variance_likelihood_k, const std::vector<double>& variance_grid_k);

// The grid point closest to gene_variance on the log scale of the grid: q_g at that point is where the search for
// q_g at gene_variance starts.
int closest_variance_bin(const std::vector<double>& variance_grid_k, double gene_variance);

#endif
