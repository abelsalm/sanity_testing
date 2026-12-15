#ifndef SANITY_FIT_FRAC_HPP
#define SANITY_FIT_FRAC_HPP

#include <optional>
#include <vector>

// The notation of the comments is listed at the top of gene_fit.cpp.
// Index letters at the end of a name give what an array runs over: c = cells.
// umi_counts_c = n_gc, gene_total = N_g, gene_variance = v_g, log_cell_totals_c = log(N_c), sum_cell_totals = sum_c N_c.

// Solves for q_g at one v_g and fills fractions_c with f*_gc = f_gc(q_g). previous_q is q_g of the previous grid point,
// the preferred starting guess (none for the first grid point); workspace_c is scratch space of num_cells doubles.
double fit_fractions(double *fractions_c, const std::vector<double>& umi_counts_c, double gene_total, double gene_variance, int num_cells,
                     std::optional<double> previous_q, const double* log_cell_totals_c, double sum_cell_totals, double* workspace_c);
// Fills fractions_c with f*_gc = f_gc(q_g) at a known q_g, without repeating the root search.
void reconstruct_fractions(double *fractions_c, const std::vector<double>& umi_counts_c, double gene_total, double gene_variance, int num_cells, double q, const double* log_cell_totals_c);
double lambert_w0_of_exp_asymptotic(const double& log_arg);
#endif
