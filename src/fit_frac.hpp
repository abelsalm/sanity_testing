#ifndef SANITY_FIT_FRAC_HPP
#define SANITY_FIT_FRAC_HPP

#include <optional>
#include <vector>

// The notation of the comments is listed at the top of gene_fit.cpp.
// Index letters at the end of a name give what an array runs over: c = cells.
// umi_counts_c = n_c, gene_total = N_g, gene_variance = v, log_cell_totals_c = log(N_c), sum_cell_totals = sum_c N_c.

// Solves for q at one v and fills fractions_c with f*_c = f_c(q). previous_q is q of the previous grid point,
// the preferred starting guess (none for the first grid point); workspace_c is scratch space of num_cells doubles.
double fit_fractions(double *fractions_c, const std::vector<double>& umi_counts_c, double gene_total, double gene_variance, int num_cells,
                     std::optional<double> previous_q, const double* log_cell_totals_c, double sum_cell_totals, double* workspace_c);
// Fills fractions_c with f*_c = f_c(q) at a known q, without repeating the root search.
void reconstruct_fractions(double *fractions_c, const std::vector<double>& umi_counts_c, double gene_total, double gene_variance, int num_cells, double q, const double* log_cell_totals_c);
double lambert_w0_of_exp_asymptotic(const double& log_arg);
#endif
