#ifndef SANITY_GPU_BATCH_FIT_HPP
#define SANITY_GPU_BATCH_FIT_HPP

#include <memory>
#include <string>
#include <vector>

#include "gene_fit.hpp"

// The fit of gene_fit.cpp for a batch of genes on one CUDA device, for the MLE, MAP and EAP methods.
// This header has no CUDA dependency: batch_fit.cu implements it, and batch_fit_stub.cpp stands in when Sanity is
// built without CUDA, so that the rest of Sanity compiles the same either way.
//
// The notation of the comments is listed at the top of gene_fit.cpp.
// "SI" in the comments is the Supplementary Information of Breda, Zavolan & van Nimwegen, Nat. Biotechnol. 2021.
// Index letters at the end of a name give what an array runs over: g = genes, c = cells, k = grid points of the gene variance v_g.
// Arrays over two indices are row-major, e.g. umi_counts_gc holds the counts of the first gene in every cell, then of the second gene.

namespace sanity::gpu
{

// One CUDA device visible to this process: a GPU, or a MIG slice of one.
struct DeviceInfo
{
    int index = 0;                      // The CUDA device number.
    std::string name;                   // As CUDA reports it, e.g. "NVIDIA B200 MIG 1g.23gb".
    int multiprocessors = 0;            // The number of streaming multiprocessors, which sets the device's speed.
    double memory_gb = 0.0;             // Total device memory.
    bool build_supports_device = false; // This build of Sanity contains GPU code that the device can run.
};

// The devices visible to this process. Empty if there are none, if the driver cannot be used, or if Sanity was built
// without GPU support; `reason` then says which.
std::vector<DeviceInfo> list_devices(std::string &reason);

// Fits batches of genes on one device. Each object belongs to one host thread.
class BatchFitter
{
public:
    // Makes device `device` current for the calling thread and allocates the memory for up to `max_genes_per_fit`
    // genes at a time. log_cell_totals_c = log(N_c) (SI Eq. 9), sum_cell_totals = sum_c N_c, variance_grid_k = v_k.
    // `want_posterior_ltqs` and `want_measured_ltqs` say which per-cell estimates estimate_at_selected_variance must
    // provide.
    BatchFitter(int device, const std::vector<double> &log_cell_totals_c, double sum_cell_totals,
                const std::vector<double> &variance_grid_k, int max_genes_per_fit, bool want_posterior_ltqs,
                bool want_measured_ltqs);
    ~BatchFitter();
    BatchFitter(const BatchFitter &) = delete;
    BatchFitter &operator=(const BatchFitter &) = delete;

    // The largest number of genes that fit in the free memory of `device` at once, at most `requested_genes`.
    static int genes_that_fit_in_memory(int device, int num_cells, int num_bins, bool want_posterior_ltqs,
                                        bool want_measured_ltqs, int requested_genes);

    // Stage 1 of get_gene_expression_level for `num_genes` genes: q_g (SI Eq. 22) and log P(n_g|N; v_k) at every grid point v_k.
    // umi_counts_gc = n_gc (SI Eq. 13), gene_totals_g = N_g (SI Eq. 15); the outputs are num_genes x num_bins.
    // The counts stay on the device for fit_at_gene_variance and estimate_at_selected_variance.
    void fit_variance_grid(const double *umi_counts_gc, const double *gene_totals_g, int num_genes,
                           double *q_gk, double *log_likelihood_gk);

    // fit_fractions for the genes of the last fit_variance_grid call, each at gene_variance_g[g], which need not be a
    // grid point: q_g[g] is q*_g there. The search starts from start_q_g[g], q_g at a grid point close to that variance.
    // EAP needs this, because <v_g> lies between two grid points. q_g may be the same vector as start_q_g.
    void fit_at_gene_variance(const std::vector<double> &gene_variance_g, const std::vector<double> &start_q_g,
                              std::vector<double> &q_g);

    // Stage 2 for the genes of the last fit_variance_grid call, each at its selected variance gene_variance_g[g] = v*_g, with q_g[g] = q*_g at that variance.
    // It fills mean_ltq_g = x_bar*_g, mean_ltq_error_sq_g = epsilon_xbar_g^2 and signal_to_noise_g = SNR_g, and computes the per-cell estimates, which stay on the device until copy_cell_estimates_from_gpu.
    void estimate_at_selected_variance(const std::vector<double> &gene_variance_g,
                                       const std::vector<double> &q_g,
                                       std::vector<double> &mean_ltq_g, std::vector<double> &mean_ltq_error_sq_g,
                                       std::vector<double> &signal_to_noise_g);

    // Copies the per-cell estimates of genes [first_gene, first_gene + num_genes) of the last
    // estimate_at_selected_variance call into results[0..num_genes): ltq_c and ltq_error_sq_c if the fitter was made
    // with `want_posterior_ltqs`, measured_ltq_c and measured_ltq_error_sq_c if with `want_measured_ltqs`.
    // The other vectors are left as they are.
    void copy_cell_estimates_from_gpu(int first_gene, int num_genes, RowComputation *results);

private:
    // Everything the fitter keeps between calls: the sizes, a few host copies, and the device memory.
    // It is defined in batch_fit.cu, so that this header needs no CUDA types.
    struct FitterState;
    std::unique_ptr<FitterState> state_;
};

} // namespace sanity::gpu

#endif
