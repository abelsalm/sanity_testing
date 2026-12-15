#include "fit_frac.hpp"
#include "helpers/math/FukushimaLambertW.h"
#include <iostream>
#include <iomanip> // Required for setprecision
#include <cmath>
#include <optional>
#include <stdexcept>

// The notation of the comments is listed at the top of gene_fit.cpp.
// "SI" in the comments is the Supplementary Information of Breda, Zavolan & van Nimwegen, Nat. Biotechnol. 2021.
// Index letters at the end of a name give what an array runs over: c = cells.
//
// At one v_g the optimal fractions depend on the cells only through the constant q_g = -bar(log(f*_gc/N_c)):
//   f_gc(q_g) = W[N_g v_g e^(n_gc v_g + log(N_c) - q_g)] / (N_g v_g),
// and q_g is the one value at which these fractions sum to one.

// W_0(exp(log_arg)), the principal branch of the Lambert W function of exp(log_arg).
// At large arguments the LambertW routine breaks, so the asymptotic series is used instead.
static inline double lambert_w0_of_exp(double log_arg)
{
    if (log_arg > 50.0)
    {
        return lambert_w0_of_exp_asymptotic(log_arg);
    }
    else
    {
        return Fukushima::LambertW(0, std::exp(log_arg));
    }
}

// The residual N_g v_g (1 - sum_c f_gc(q_g)) = N_g v_g - sum_c W[N_g v_g e^(n_gc v_g + log(N_c) - q_g)] of the normalisation
// sum_c f_gc(q_g) = 1 (SI Eq. 27), which is zero at the solution and increases with q_g, and the Newton step
// residual/derivative at the same q_g. Both come from one evaluation of W per cell.
struct ResidualAndStep
{
    double residual;
    double newton_step;
};

static ResidualAndStep residual_and_step(const double *lambert_log_arg_base_c, int num_cells, double total_times_variance, double q)
{
    double residual = total_times_variance;
    double derivative = 0; // The derivative of the residual with respect to q_g: sum_c W / (1 + W).
    for (int c = 0; c < num_cells; ++c)
    {
        const double lambert_log_arg = lambert_log_arg_base_c[c] - q;
        if (std::isnan(lambert_log_arg))
        {
            throw std::runtime_error("Error: the Lambert W argument is NaN in fit_fractions.");
        }
        const double lambert_w = lambert_w0_of_exp(lambert_log_arg);
        residual -= lambert_w;
        derivative += lambert_w / (1.0 + lambert_w);
    }
    return {residual, residual / derivative};
}

// Finds the maximum of the log posterior L(x_g|v_g) of one gene at one value of its variance v_g (SI Eqs. 21-28).
// Fills fractions_c with f*_gc = f_gc(q_g) (SI Eq. 23) and returns q_g (SI Eq. 22).
double fit_fractions(double *fractions_c, const std::vector<double>& umi_counts_c, double gene_total, double gene_variance, int num_cells,
                     std::optional<double> previous_q, const double* log_cell_totals_c, double sum_cell_totals, double* workspace_c)
{
    // n_gc v_g + log(N_c) + log(N_g v_g), the log of the argument of W before q_g is subtracted (SI Eq. 24).
    double *lambert_log_arg_base_c = workspace_c;
    // N_g v_g; the SI has v_g (n_g + 1) here (Eq. 26), because the prior over the mean differs.
    const double total_times_variance = gene_total * gene_variance;
    const double inv_total_times_variance = 1.0 / total_times_variance;
    const double log_total_times_variance = std::log(total_times_variance);
    for (int c = 0; c < num_cells; ++c)
    {
        lambert_log_arg_base_c[c] = log_cell_totals_c[c] + umi_counts_c[c] * gene_variance + log_total_times_variance;
    }

    // Newton's method on the residual converges if it starts where the residual is negative: the residual is a strictly
    // increasing and concave function of q_g, so each linear guess lies above the curve and zero is approached from below.
    // The fit of the previous grid point is the preferred start, after at most one Newton step to make the residual
    // negative. Otherwise start from log(sum_c N_c) + v_g/2: at the optimum q_g = log(N_g) - x_bar*_g = log[sum_c N_c e^(s*_gc)]
    // (SI Eq. 22), and the expectation of e^(s_gc) under the prior is e^(v_g/2).
    double q = 0.0;
    ResidualAndStep at_q{0.0, 0.0};
    bool started = false;
    if (previous_q)
    {
        q = *previous_q;
        at_q = residual_and_step(lambert_log_arg_base_c, num_cells, total_times_variance, q);
        if (at_q.residual > 0)
        {
            q -= at_q.newton_step;
            at_q = residual_and_step(lambert_log_arg_base_c, num_cells, total_times_variance, q);
        }
        started = at_q.residual <= 0;
    }
    if (!started)
    {
        q = std::log(sum_cell_totals) + 0.5 * gene_variance;
        at_q = residual_and_step(lambert_log_arg_base_c, num_cells, total_times_variance, q);
        while (at_q.residual > 0)
        {
            q -= 0.5 * gene_variance; // A rough step size: v_g/2, the log of the expectation of e^(s_gc) under the prior.
            at_q = residual_and_step(lambert_log_arg_base_c, num_cells, total_times_variance, q);
        }
    }

    const double newton_tolerance = 1e-7;
    double step = at_q.newton_step;
    q -= step;
    while (std::fabs(step) > newton_tolerance && step < 0)
    {
        step = residual_and_step(lambert_log_arg_base_c, num_cells, total_times_variance, q).newton_step;
        q -= step;
    }

    double residual = total_times_variance;
    for (int c = 0; c < num_cells; ++c)
    {
        const double lambert_w = lambert_w0_of_exp(lambert_log_arg_base_c[c] - q);
        fractions_c[c] = lambert_w * inv_total_times_variance; // f_gc(q_g) = W / (N_g v_g)
        residual -= lambert_w;
    }
    if (std::fabs(step / q) > 1e-6)
    {
        std::cerr << std::fixed << std::setprecision(12);
        std::cerr << "fitfrac: WARNING: dq = " << step << " is not close to zero at final q = " << q
            << " funcq = " << residual << std::endl;
    }
    return q;
}

// Asymptotic series for W_0(exp(log_arg)), used at large log_arg where the Lambert W routine breaks down.
// L2 is ln(ln(z)) for z = exp(log_arg), the standard variable of the series.
double lambert_w0_of_exp_asymptotic(const double& log_arg) {
    double L2 = std::log(log_arg);
    double log_arg_sq = log_arg*log_arg;
    double L2sq = L2*L2;
    double L2cub = L2sq*L2;
    double lambert_w = log_arg - L2 + L2/log_arg +
        L2*(L2 - 2.0)/(2.0*log_arg_sq) +
        L2*(6.0 - 9.0*L2 + 2.0*L2sq)/(6.0*log_arg_sq*log_arg) +
        L2*(-12.0 + 36.0*L2 - 22.0*L2sq + 3.0*L2cub)/(12.0*log_arg_sq*log_arg_sq);

    return lambert_w;
}

// Fills fractions_c with f*_gc = f_gc(q_g) at the saved q_g of a grid point, without repeating the root search.
void reconstruct_fractions(double *fractions_c, const std::vector<double>& umi_counts_c, double gene_total, double gene_variance, int num_cells, double q, const double* log_cell_totals_c) {
    const double total_times_variance = gene_total * gene_variance;
    const double inv_total_times_variance = 1.0 / total_times_variance;
    const double log_total_times_variance = std::log(total_times_variance);
    for (int c = 0; c < num_cells; ++c) {
        const double lambert_log_arg_base = log_cell_totals_c[c] + umi_counts_c[c] * gene_variance + log_total_times_variance;
        const double lambert_log_arg = lambert_log_arg_base - q;
        const double lambert_w = lambert_w0_of_exp(lambert_log_arg);
        fractions_c[c] = lambert_w * inv_total_times_variance;
    }
}
