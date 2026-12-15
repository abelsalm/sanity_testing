#include "gpu/batch_fit.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "fit_formulae.hpp"

// The notation of the comments is listed at the top of gene_fit.cpp.
// "SI" in the comments is the Supplementary Information of Breda, Zavolan & van Nimwegen, Nat. Biotechnol. 2021.
// Index letters at the end of a name give what an array runs over: g = genes, c = cells, k = grid points of the gene
// variance v_g, t = blocks of kCellsPerBlock cells.
//
// Each kernel does what a function of fit_frac.cpp or gene_fit.cpp does, named in its comment, and variables keep the
// names of those functions.
// The formulae for one cell and for the results of the sums over cells come from fit_formulae.hpp, which the CPU code
// uses too; the Makefile turns off fused multiply-adds, so that the GPU rounds them as written.
// The results still differ from the CPU's by rounding, for four reasons:
//   - Sums over cells are added up as a tree over the threads of a block, not in cell order.
//   - g++ fuses some multiply-adds in the CPU build (with -march=native), which round once instead of twice.
//   - lambert_w0_of_exp solves for W directly instead of using Fukushima's approximation and an asymptotic series.
//   - Every grid point is fitted from the same starting q_g, where the CPU starts from the fit of the previous grid
//     point. Newton's method converges to the same root either way.

namespace sanity::gpu
{
namespace
{

constexpr int kThreadsPerGeneBlock = 128;   // Threads of a block that handles one gene (at one grid point, in the fit).
constexpr int kCellsPerBlock = 256;         // Cells, and threads, of a block that handles some of the cells of one gene.
constexpr double kNewtonTolerance = 1e-7;   // As in fit_fractions.
constexpr int kStepsBeforeDoubling = 128;   // Steps of v_g/2 when lowering the start of q_g, after which the step doubles.
constexpr int kMaxLoweringSteps = kStepsBeforeDoubling + 64;
constexpr int kMaxNewtonSteps = 100;
constexpr double kUsableShareOfFreeMemory = 0.9; // The share of the free device memory that the batches may use.

void check_cuda(cudaError_t status, const char *action)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("GPU error while trying to ") + action + ": " + cudaGetErrorString(status));
}

// W_0(exp(log_arg)), the principal branch of the Lambert W function of exp(log_arg), as lambert_w0_of_exp in
// fit_frac.cpp. Newton's method on w + log(w) = log_arg never forms exp(log_arg).
// Its relative error is below 2e-16 for log_arg > -3 and below 2e-14 elsewhere, where the stopping test is absolute.
// Above log_arg = 50, where the CPU uses an asymptotic series, the two differ by up to 2e-9 relative.
__device__ double lambert_w0_of_exp(double log_arg)
{
    double w = log_arg > 1.0 ? log_arg - log(log_arg) : exp(log_arg);
    w = fmax(w, 1e-300);
    for (int iteration = 0; iteration < 12; ++iteration)
    {
        const double step = (w + log(w) - log_arg) / (1.0 + 1.0 / w);
        w = fmax(w - step, 1e-300);
        if (fabs(step) < 2e-14 * (1.0 + w))
            break;
    }
    return w;
}

// Replaces `sums` in every thread of the block by its total over the NumThreads threads. Every thread must call it.
// Sums is a struct of sums with an add() method, such as CellSums (fit_formulae.hpp); shared_workspace is shared
// memory for NumThreads of them.
template <int NumThreads, class Sums>
__device__ void sum_over_threads(Sums &sums, Sums *shared_workspace)
{
    shared_workspace[threadIdx.x] = sums;
    __syncthreads();
    // Halve the number of threads that add each time, until thread 0 holds the total.
    for (int stride = NumThreads / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            shared_workspace[threadIdx.x].add(shared_workspace[threadIdx.x + stride]);
        __syncthreads();
    }
    sums = shared_workspace[0];
    __syncthreads();
}

// The sums over cells of residual_and_step: sum_c W, and minus the derivative of the residual, sum_c W / (1 + W).
struct ResidualSums
{
    double sum_w;
    double sum_w_over_one_plus_w;

    __device__ void add(const ResidualSums &other)
    {
        sum_w += other.sum_w;
        sum_w_over_one_plus_w += other.sum_w_over_one_plus_w;
    }
};

struct ResidualAndStep
{
    double residual;
    double newton_step;
};

// residual_and_step (fit_frac.cpp): the residual N_g v_g - sum_c W of the equation sum_c f_gc(q_g) = 1 for q_g
// (SI Eq. 27), with W = N_g v_g f_gc(q_g), and the Newton step, from the cells of one gene.
// Every thread of the block gets the same result.
__device__ ResidualAndStep residual_and_step(const double *umi_counts_c, const double *log_cell_totals_c, int num_cells,
                                             double gene_variance, double total_times_variance,
                                             double log_total_times_variance, double q,
                                             ResidualSums *shared_workspace)
{
    ResidualSums sums{};
    for (int c = threadIdx.x; c < num_cells; c += kThreadsPerGeneBlock)
    {
        const double lambert_log_arg = lambert_log_arg_base(log_cell_totals_c[c], umi_counts_c[c], gene_variance,
                                                            log_total_times_variance) - q;
        const double lambert_w = lambert_w0_of_exp(lambert_log_arg);
        sums.sum_w += lambert_w;
        sums.sum_w_over_one_plus_w += lambert_w / (1.0 + lambert_w);
    }
    sum_over_threads<kThreadsPerGeneBlock>(sums, shared_workspace);
    const double residual = total_times_variance - sums.sum_w;
    return {residual, residual / sums.sum_w_over_one_plus_w};
}

// The search for q_g of fit_fractions (fit_frac.cpp) for one gene at one v_g: Newton's method on the residual, from
// a start at which the residual is negative. Returns false if it does not converge. Every thread of the block must
// call it, and every thread gets the same q.
// With a start_q the search starts there, after at most one Newton step to make the residual negative, as
// fit_fractions does from the fit of the previous grid point. Otherwise, or if that start fails, it starts from
// log(sum_c N_c) + v_g/2, lowered until the residual is negative. fit_fractions keeps lowering q_g by v_g/2;
// doubling the step after a while bounds the number of steps.
__device__ bool solve_q(const double *umi_counts_c, const double *log_cell_totals_c, int num_cells, double gene_variance,
                        double total_times_variance, double log_total_times_variance, double log_sum_cell_totals,
                        bool has_start_q, double start_q, ResidualSums *shared_workspace, double &q)
{
    ResidualAndStep at_q{0.0, 0.0};
    bool started = false;
    if (has_start_q)
    {
        q = start_q;
        at_q = residual_and_step(umi_counts_c, log_cell_totals_c, num_cells, gene_variance, total_times_variance,
                                 log_total_times_variance, q, shared_workspace);
        if (at_q.residual > 0)
        {
            q -= at_q.newton_step;
            at_q = residual_and_step(umi_counts_c, log_cell_totals_c, num_cells, gene_variance, total_times_variance,
                                     log_total_times_variance, q, shared_workspace);
        }
        started = at_q.residual <= 0;
    }
    if (!started)
    {
        q = log_sum_cell_totals + 0.5 * gene_variance;
        at_q = residual_and_step(umi_counts_c, log_cell_totals_c, num_cells, gene_variance, total_times_variance,
                                 log_total_times_variance, q, shared_workspace);
        double lowering_step = 0.5 * gene_variance;
        for (int steps = 0; at_q.residual > 0; ++steps)
        {
            if (steps == kMaxLoweringSteps)
                return false;
            if (steps >= kStepsBeforeDoubling)
                lowering_step *= 2.0;
            q -= lowering_step;
            at_q = residual_and_step(umi_counts_c, log_cell_totals_c, num_cells, gene_variance, total_times_variance,
                                     log_total_times_variance, q, shared_workspace);
        }
    }

    // Newton's method from below the root, as in fit_fractions.
    double step = at_q.newton_step;
    q -= step;
    for (int steps = 0; fabs(step) > kNewtonTolerance && step < 0; ++steps)
    {
        if (steps == kMaxNewtonSteps)
            return false;
        step = residual_and_step(umi_counts_c, log_cell_totals_c, num_cells, gene_variance, total_times_variance,
                                 log_total_times_variance, q, shared_workspace).newton_step;
        q -= step;
    }
    return true;
}

// fit_fractions (fit_frac.cpp) and bin_log_likelihood (gene_fit.cpp) for one gene at one grid point: q_g at v_k and
// log P(n_g|N; v_k). One block per pair; block i fits gene i / num_bins at grid point i % num_bins.
// A pair that does not converge, or whose result is not finite, is counted in `failures`.
__global__ void fit_variance_grid_kernel(const double *umi_counts_gc, const double *log_cell_totals_c,
                                         double log_sum_cell_totals, const double *gene_totals_g,
                                         const double *log_gene_totals_g, const double *variance_grid_k, int num_cells,
                                         int num_bins, double *q_gk, double *log_likelihood_gk,
                                         int *failures)
{
    __shared__ ResidualSums residual_workspace[kThreadsPerGeneBlock];
    __shared__ LikelihoodSums likelihood_workspace[kThreadsPerGeneBlock];
    const int gene = blockIdx.x / num_bins;
    const int bin = blockIdx.x % num_bins;
    const double *umi_counts_c = umi_counts_gc + static_cast<std::size_t>(gene) * num_cells;
    const double gene_total = gene_totals_g[gene];
    const double gene_variance = variance_grid_k[bin];
    const double total_times_variance = gene_total * gene_variance; // N_g v_k
    const double inv_total_times_variance = 1.0 / total_times_variance;
    const double log_total_times_variance = log(total_times_variance);

    double q = 0.0;
    if (!solve_q(umi_counts_c, log_cell_totals_c, num_cells, gene_variance, total_times_variance, log_total_times_variance,
                 log_sum_cell_totals, false, 0.0, residual_workspace, q))
    {
        if (threadIdx.x == 0)
            atomicAdd(failures, 1);
        return;
    }

    // The sums over cells of bin_log_likelihood, from the fractions f*_gc of the final q_g.
    const double log_gene_total = log_gene_totals_g[gene];
    const double centre = log_gene_total - q; // log(N_g) - q_g
    LikelihoodSums sums{};
    for (int c = threadIdx.x; c < num_cells; c += kThreadsPerGeneBlock)
    {
        const double lambert_log_arg = lambert_log_arg_base(log_cell_totals_c[c], umi_counts_c[c], gene_variance,
                                                            log_total_times_variance) - q;
        const double fraction = lambert_w0_of_exp(lambert_log_arg) * inv_total_times_variance; // f*_gc
        const double ltq = ltq_from_fraction(fraction, log_gene_total, log_cell_totals_c[c]);   // x*_gc
        add_cell_to_likelihood_sums(sums, umi_counts_c[c], fraction, ltq, centre, total_times_variance);
    }
    sum_over_threads<kThreadsPerGeneBlock>(sums, likelihood_workspace);
    if (threadIdx.x != 0)
        return;
    const double log_likelihood = bin_summary_from_sums(sums, num_cells, gene_total, gene_variance, centre).log_likelihood; // log P(n_g|N; v_k)
    if (!isfinite(log_likelihood) || !isfinite(q))
        atomicAdd(failures, 1);
    q_gk[blockIdx.x] = q;
    log_likelihood_gk[blockIdx.x] = log_likelihood;
}

// fit_fractions (fit_frac.cpp) for each gene at a variance of its own, gene_variance_g, which need not be a grid
// point: q_g there, searched from start_q_g. One block per gene. A gene that does not converge, or whose q_g is not
// finite, is counted in `failures`.
__global__ void fit_at_gene_variance_kernel(const double *umi_counts_gc, const double *log_cell_totals_c,
                                            double log_sum_cell_totals, const double *gene_totals_g,
                                            const double *gene_variance_g, const double *start_q_g, int num_cells,
                                            double *q_g, int *failures)
{
    __shared__ ResidualSums residual_workspace[kThreadsPerGeneBlock];
    const int gene = blockIdx.x;
    const double *umi_counts_c = umi_counts_gc + static_cast<std::size_t>(gene) * num_cells;
    const double gene_variance = gene_variance_g[gene];
    const double total_times_variance = gene_totals_g[gene] * gene_variance; // N_g v_g
    double q = 0.0;
    const bool converged = solve_q(umi_counts_c, log_cell_totals_c, num_cells, gene_variance, total_times_variance,
                                   log(total_times_variance), log_sum_cell_totals, true, start_q_g[gene],
                                   residual_workspace, q);
    if (threadIdx.x != 0)
        return;
    if (!converged || !isfinite(q))
        atomicAdd(failures, 1);
    q_g[gene] = q;
}

// reconstruct_fractions (fit_frac.cpp) and compute_ltqs (gene_fit.cpp) at the selected variance v*_g of each gene:
// f*_gc and x*_gc of every cell, and for each block of cells its part of the sums of CellSums.
// Grid: blocks of kCellsPerBlock cells along x, genes along y.
__global__ void ltqs_at_selected_variance_kernel(const double *umi_counts_gc, const double *log_cell_totals_c,
                                                 const double *gene_totals_g, const double *log_gene_totals_g,
                                                 const double *gene_variance_g, const double *q_g,
                                                 int num_cells, double *fractions_gc, double *ltq_gc,
                                                 CellSums *cell_block_sums_gt)
{
    __shared__ CellSums shared_workspace[kCellsPerBlock];
    const int gene = blockIdx.y;
    const int c = blockIdx.x * kCellsPerBlock + threadIdx.x;
    CellSums sums{};
    if (c < num_cells)
    {
        const std::size_t index_gc = static_cast<std::size_t>(gene) * num_cells + c;
        const double gene_variance = gene_variance_g[gene];
        const double total_times_variance = gene_totals_g[gene] * gene_variance;
        const double lambert_log_arg = lambert_log_arg_base(log_cell_totals_c[c], umi_counts_gc[index_gc], gene_variance,
                                                            log(total_times_variance)) - q_g[gene];
        const double fraction = lambert_w0_of_exp(lambert_log_arg) * (1.0 / total_times_variance); // f*_gc
        const double ltq = ltq_from_fraction(fraction, log_gene_totals_g[gene], log_cell_totals_c[c]); // x*_gc
        add_cell_to_cell_sums(sums, ltq, fraction, total_times_variance);
        fractions_gc[index_gc] = fraction;
        ltq_gc[index_gc] = ltq;
    }
    sum_over_threads<kCellsPerBlock>(sums, shared_workspace);
    if (threadIdx.x == 0)
        cell_block_sums_gt[static_cast<std::size_t>(gene) * gridDim.x + blockIdx.x] = sums;
}

// The sums of CellSums over all cells of a gene, from the parts of ltqs_at_selected_variance_kernel, and from them
// x_bar*_g and epsilon_xbar_g^2 (estimate_at_variance in gene_fit.cpp). One block per gene.
__global__ void means_at_selected_variance_kernel(const CellSums *cell_block_sums_gt, int num_cell_blocks, int num_cells,
                                                  const double *gene_variance_g, double *mean_ltq_g,
                                                  double *mean_ltq_error_sq_g, CellSums *cell_sums_g)
{
    __shared__ CellSums shared_workspace[kThreadsPerGeneBlock];
    const int gene = blockIdx.x;
    CellSums sums{};
    for (int cell_block = threadIdx.x; cell_block < num_cell_blocks; cell_block += kThreadsPerGeneBlock)
        sums.add(cell_block_sums_gt[static_cast<std::size_t>(gene) * num_cell_blocks + cell_block]);
    sum_over_threads<kThreadsPerGeneBlock>(sums, shared_workspace);
    if (threadIdx.x == 0)
    {
        mean_ltq_g[gene] = sums.sum_ltq / num_cells;
        mean_ltq_error_sq_g[gene] = mean_ltq_error_sq_from_sums(sums, gene_variance_g[gene], num_cells);
        cell_sums_g[gene] = sums;
    }
}

// The sum over cells of squared_signal_in_error_bars (fit_formulae.hpp), for the signal-to-noise.
struct SignalToNoiseSums
{
    double sum_squared_ratio;

    __device__ void add(const SignalToNoiseSums &other)
    {
        sum_squared_ratio += other.sum_squared_ratio;
    }
};

// cell_error_bars (fit_formulae.hpp) for every cell at the selected variance v*_g: epsilon_gc^2 into ltq_error_sq_gc,
// and x^m_gc into measured_ltq_gc with its variance sigma_gc^2 = 1/(N_g f*_gc) in place of f*_gc. A null output is skipped.
// For each block of cells, its part of the sum over cells of (s*_gc / epsilon_s_gc)^2 of the signal-to-noise
// (estimate_at_variance in gene_fit.cpp).
// Grid: as ltqs_at_selected_variance_kernel.
__global__ void error_bars_at_selected_variance_kernel(const double *gene_totals_g, const double *gene_variance_g,
                                                       const double *mean_ltq_g, const CellSums *cell_sums_g,
                                                       const double *ltq_gc, int num_cells, double *fractions_gc,
                                                       double *ltq_error_sq_gc, double *measured_ltq_gc,
                                                       SignalToNoiseSums *signal_to_noise_block_sums_gt)
{
    __shared__ SignalToNoiseSums shared_workspace[kCellsPerBlock];
    const int gene = blockIdx.y;
    const int c = blockIdx.x * kCellsPerBlock + threadIdx.x;
    SignalToNoiseSums sums{};
    if (c < num_cells)
    {
        const std::size_t index_gc = static_cast<std::size_t>(gene) * num_cells + c;
        const CellErrorBars bars = cell_error_bars(gene_totals_g[gene] * fractions_gc[index_gc], ltq_gc[index_gc],
                                                   mean_ltq_g[gene], gene_variance_g[gene], cell_sums_g[gene], num_cells);
        sums.sum_squared_ratio = squared_signal_in_error_bars(ltq_gc[index_gc], mean_ltq_g[gene], bars.signal_error_sq);
        if (ltq_error_sq_gc)
            ltq_error_sq_gc[index_gc] = bars.ltq_error_sq;
        if (measured_ltq_gc)
        {
            measured_ltq_gc[index_gc] = bars.measured_ltq;
            fractions_gc[index_gc] = bars.measured_ltq_error_sq;
        }
    }
    sum_over_threads<kCellsPerBlock>(sums, shared_workspace);
    if (threadIdx.x == 0)
        signal_to_noise_block_sums_gt[static_cast<std::size_t>(gene) * gridDim.x + blockIdx.x] = sums;
}

// SNR_g, the signal-to-noise of each gene (estimate_at_variance in gene_fit.cpp), from the parts of error_bars_at_selected_variance_kernel.
// One block per gene.
__global__ void signal_to_noise_kernel(const SignalToNoiseSums *signal_to_noise_block_sums_gt, int num_cell_blocks,
                                       int num_cells, double *signal_to_noise_g)
{
    __shared__ SignalToNoiseSums shared_workspace[kThreadsPerGeneBlock];
    const int gene = blockIdx.x;
    SignalToNoiseSums sums{};
    for (int cell_block = threadIdx.x; cell_block < num_cell_blocks; cell_block += kThreadsPerGeneBlock)
        sums.add(signal_to_noise_block_sums_gt[static_cast<std::size_t>(gene) * num_cell_blocks + cell_block]);
    sum_over_threads<kThreadsPerGeneBlock>(sums, shared_workspace);
    if (threadIdx.x == 0)
        signal_to_noise_g[gene] = signal_to_noise_from_sum(sums.sum_squared_ratio, num_cells);
}

// The number of genes x cells arrays a batch keeps on the device: the counts, f*_gc and x*_gc, and epsilon_gc^2 and
// x^m_gc when they are wanted (sigma_gc^2 = 1/(N_g f*_gc) takes the place of f*_gc).
int gene_by_cell_arrays(bool want_posterior_ltqs, bool want_measured_ltqs)
{
    return 3 + (want_posterior_ltqs ? 1 : 0) + (want_measured_ltqs ? 1 : 0);
}

} // namespace

std::vector<DeviceInfo> list_devices(std::string &reason)
{
    std::vector<DeviceInfo> devices;
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess)
    {
        cudaGetLastError(); // Clears the error, so that it does not resurface in a later call.
        reason = std::string("no GPU can be used (") + cudaGetErrorString(status) + ")";
        return devices;
    }
    if (count == 0)
    {
        reason = "no GPU is visible to this process";
        return devices;
    }
    for (int d = 0; d < count; ++d)
    {
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, d), "read the device properties");
        DeviceInfo info;
        info.index = d;
        info.name = properties.name;
        info.multiprocessors = properties.multiProcessorCount;
        info.memory_gb = properties.totalGlobalMem / 1e9;
        // CUDA can only give the attributes of a kernel if this build contains code that runs on the device.
        cudaFuncAttributes attributes{};
        check_cuda(cudaSetDevice(d), "select a device");
        info.build_supports_device = cudaFuncGetAttributes(&attributes, fit_variance_grid_kernel) == cudaSuccess;
        cudaGetLastError();
        devices.push_back(info);
    }
    return devices;
}

struct BatchFitter::FitterState
{
    int device = 0;
    int num_cells = 0;
    int num_bins = 0;
    int num_cell_blocks = 0;   // Blocks of kCellsPerBlock cells.
    int max_genes_per_fit = 0;
    int num_genes = 0;         // Genes of the last fit_variance_grid call.
    double log_sum_cell_totals = 0.0;
    std::vector<double> host_log_gene_totals_g; // Filled by fit_variance_grid.

    // Device memory, freed by the destructor.
    std::vector<void *> allocations;
    double *log_cell_totals_c = nullptr;
    double *variance_grid_k = nullptr;
    double *umi_counts_gc = nullptr;
    double *gene_totals_g = nullptr;
    double *log_gene_totals_g = nullptr;
    double *q_gk = nullptr;
    double *log_likelihood_gk = nullptr;
    double *gene_variance_g = nullptr;
    double *start_q_g = nullptr;     // Where the search for q_g at gene_variance_g starts; fit_at_gene_variance only.
    double *selected_q_g = nullptr;  // q*_g at gene_variance_g.
    double *mean_ltq_g = nullptr;
    double *mean_ltq_error_sq_g = nullptr;
    CellSums *cell_sums_g = nullptr;
    double *signal_to_noise_g = nullptr;
    CellSums *cell_block_sums_gt = nullptr;
    SignalToNoiseSums *signal_to_noise_block_sums_gt = nullptr;
    double *fractions_gc = nullptr;     // f*_gc, then sigma_gc^2 = 1/(N_g f*_gc) if the measured LTQs are wanted.
    double *ltq_gc = nullptr;
    double *ltq_error_sq_gc = nullptr;  // Only if the posterior LTQs are wanted.
    double *measured_ltq_gc = nullptr;  // Only if the measured LTQs are wanted.
    int *failures = nullptr;

    template <class T = double>
    T *allocate(std::size_t count)
    {
        void *pointer = nullptr;
        check_cuda(cudaMalloc(&pointer, count * sizeof(T)), "allocate device memory");
        allocations.push_back(pointer);
        return static_cast<T *>(pointer);
    }

    ~FitterState()
    {
        cudaSetDevice(device);
        for (void *pointer : allocations)
            cudaFree(pointer);
    }
};

int BatchFitter::genes_that_fit_in_memory(int device, int num_cells, int num_bins, bool want_posterior_ltqs,
                                          bool want_measured_ltqs, int requested_genes)
{
    check_cuda(cudaSetDevice(device), "select a device");
    std::size_t free_bytes = 0, total_bytes = 0;
    check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "read the free device memory");
    const std::size_t num_cell_blocks = (static_cast<std::size_t>(num_cells) + kCellsPerBlock - 1) / kCellsPerBlock;
    const std::size_t bytes_per_gene = sizeof(double) * (static_cast<std::size_t>(num_cells) * gene_by_cell_arrays(want_posterior_ltqs, want_measured_ltqs)
                                                         + 2 * static_cast<std::size_t>(num_bins) + 8)
                                       + sizeof(CellSums) + (sizeof(CellSums) + sizeof(SignalToNoiseSums)) * num_cell_blocks;
    const std::size_t bytes_for_all_genes = sizeof(double) * (static_cast<std::size_t>(num_cells) + num_bins);
    const double usable_bytes = kUsableShareOfFreeMemory * static_cast<double>(free_bytes) - static_cast<double>(bytes_for_all_genes);
    const double genes_that_fit = usable_bytes / static_cast<double>(bytes_per_gene);
    if (genes_that_fit < 1.0)
        throw std::runtime_error("GPU " + std::to_string(device) + " has " + std::to_string(free_bytes / 1000000)
                                 + " MB free, too little for even one gene of " + std::to_string(num_cells) + " cells");
    return static_cast<int>(std::min<double>(requested_genes, genes_that_fit));
}

BatchFitter::BatchFitter(int device, const std::vector<double> &log_cell_totals_c, double sum_cell_totals,
                         const std::vector<double> &variance_grid_k, int max_genes_per_fit, bool want_posterior_ltqs,
                         bool want_measured_ltqs)
    : state_(new FitterState)
{
    FitterState &state = *state_;
    state.device = device;
    state.num_cells = static_cast<int>(log_cell_totals_c.size());
    state.num_bins = static_cast<int>(variance_grid_k.size());
    state.num_cell_blocks = (state.num_cells + kCellsPerBlock - 1) / kCellsPerBlock;
    state.max_genes_per_fit = max_genes_per_fit;
    state.log_sum_cell_totals = std::log(sum_cell_totals);
    check_cuda(cudaSetDevice(device), "select a device");

    const std::size_t cells = state.num_cells;
    const std::size_t genes = max_genes_per_fit;
    const std::size_t num_gene_cell_values = genes * cells;
    state.log_cell_totals_c = state.allocate(cells);
    state.variance_grid_k = state.allocate(state.num_bins);
    state.umi_counts_gc = state.allocate(num_gene_cell_values);
    state.gene_totals_g = state.allocate(genes);
    state.log_gene_totals_g = state.allocate(genes);
    state.q_gk = state.allocate(genes * state.num_bins);
    state.log_likelihood_gk = state.allocate(genes * state.num_bins);
    state.gene_variance_g = state.allocate(genes);
    state.start_q_g = state.allocate(genes);
    state.selected_q_g = state.allocate(genes);
    state.mean_ltq_g = state.allocate(genes);
    state.mean_ltq_error_sq_g = state.allocate(genes);
    state.cell_sums_g = state.allocate<CellSums>(genes);
    state.signal_to_noise_g = state.allocate(genes);
    state.cell_block_sums_gt = state.allocate<CellSums>(genes * state.num_cell_blocks);
    state.signal_to_noise_block_sums_gt = state.allocate<SignalToNoiseSums>(genes * state.num_cell_blocks);
    state.fractions_gc = state.allocate(num_gene_cell_values);
    state.ltq_gc = state.allocate(num_gene_cell_values);
    if (want_posterior_ltqs)
        state.ltq_error_sq_gc = state.allocate(num_gene_cell_values);
    if (want_measured_ltqs)
        state.measured_ltq_gc = state.allocate(num_gene_cell_values);
    state.failures = state.allocate<int>(1);

    check_cuda(cudaMemcpy(state.log_cell_totals_c, log_cell_totals_c.data(), cells * sizeof(double), cudaMemcpyHostToDevice),
               "copy log(N_c) to the device");
    check_cuda(cudaMemcpy(state.variance_grid_k, variance_grid_k.data(), state.num_bins * sizeof(double), cudaMemcpyHostToDevice),
               "copy the variance grid to the device");
}

BatchFitter::~BatchFitter() = default;

void BatchFitter::fit_variance_grid(const double *umi_counts_gc, const double *gene_totals_g, int num_genes,
                                    double *q_gk, double *log_likelihood_gk)
{
    FitterState &state = *state_;
    if (num_genes < 1 || num_genes > state.max_genes_per_fit)
        throw std::logic_error("BatchFitter::fit_variance_grid: number of genes out of range");
    check_cuda(cudaSetDevice(state.device), "select a device");
    state.num_genes = num_genes;
    // log(N_g) is taken on the host, as get_gene_expression_level does.
    state.host_log_gene_totals_g.resize(num_genes);
    for (int g = 0; g < num_genes; ++g)
        state.host_log_gene_totals_g[g] = std::log(gene_totals_g[g]);
    const std::size_t num_gene_cell_values = static_cast<std::size_t>(num_genes) * state.num_cells;
    const std::size_t num_gene_bin_pairs = static_cast<std::size_t>(num_genes) * state.num_bins;
    check_cuda(cudaMemcpy(state.umi_counts_gc, umi_counts_gc, num_gene_cell_values * sizeof(double), cudaMemcpyHostToDevice),
               "copy the counts to the device");
    check_cuda(cudaMemcpy(state.gene_totals_g, gene_totals_g, num_genes * sizeof(double), cudaMemcpyHostToDevice),
               "copy N_g to the device");
    check_cuda(cudaMemcpy(state.log_gene_totals_g, state.host_log_gene_totals_g.data(), num_genes * sizeof(double), cudaMemcpyHostToDevice),
               "copy log(N_g) to the device");
    check_cuda(cudaMemset(state.failures, 0, sizeof(int)), "reset the failure count");
    fit_variance_grid_kernel<<<static_cast<unsigned int>(num_gene_bin_pairs), kThreadsPerGeneBlock>>>(
        state.umi_counts_gc, state.log_cell_totals_c, state.log_sum_cell_totals, state.gene_totals_g,
        state.log_gene_totals_g, state.variance_grid_k, state.num_cells, state.num_bins, state.q_gk,
        state.log_likelihood_gk, state.failures);
    check_cuda(cudaGetLastError(), "start the fit");
    check_cuda(cudaDeviceSynchronize(), "fit the genes");
    int failures = 0;
    check_cuda(cudaMemcpy(&failures, state.failures, sizeof(int), cudaMemcpyDeviceToHost), "copy the failure count from the device");
    if (failures > 0)
        throw std::runtime_error("The GPU fit of q_g did not converge, or gave a non-finite likelihood, for "
                                 + std::to_string(failures) + " gene and variance pairs");
    check_cuda(cudaMemcpy(q_gk, state.q_gk, num_gene_bin_pairs * sizeof(double), cudaMemcpyDeviceToHost),
               "copy q_g from the device");
    check_cuda(cudaMemcpy(log_likelihood_gk, state.log_likelihood_gk, num_gene_bin_pairs * sizeof(double), cudaMemcpyDeviceToHost),
               "copy the log likelihoods from the device");
}

void BatchFitter::fit_at_gene_variance(const std::vector<double> &gene_variance_g, const std::vector<double> &start_q_g,
                                       std::vector<double> &q_g)
{
    FitterState &state = *state_;
    const int num_genes = state.num_genes;
    if (gene_variance_g.size() < static_cast<std::size_t>(num_genes) || start_q_g.size() < static_cast<std::size_t>(num_genes))
        throw std::logic_error("BatchFitter::fit_at_gene_variance: fewer gene variances than genes");
    check_cuda(cudaSetDevice(state.device), "select a device");
    check_cuda(cudaMemcpy(state.gene_variance_g, gene_variance_g.data(), num_genes * sizeof(double), cudaMemcpyHostToDevice),
               "copy the selected v_g to the device");
    check_cuda(cudaMemcpy(state.start_q_g, start_q_g.data(), num_genes * sizeof(double), cudaMemcpyHostToDevice),
               "copy the start of q_g to the device");
    check_cuda(cudaMemset(state.failures, 0, sizeof(int)), "reset the failure count");
    fit_at_gene_variance_kernel<<<num_genes, kThreadsPerGeneBlock>>>(
        state.umi_counts_gc, state.log_cell_totals_c, state.log_sum_cell_totals, state.gene_totals_g,
        state.gene_variance_g, state.start_q_g, state.num_cells, state.selected_q_g, state.failures);
    check_cuda(cudaGetLastError(), "start the fit at the selected variances");
    check_cuda(cudaDeviceSynchronize(), "fit the genes at the selected variances");
    int failures = 0;
    check_cuda(cudaMemcpy(&failures, state.failures, sizeof(int), cudaMemcpyDeviceToHost), "copy the failure count from the device");
    if (failures > 0)
        throw std::runtime_error("The GPU fit of q_g at the selected gene variance did not converge for "
                                 + std::to_string(failures) + " genes");
    q_g.resize(std::max<std::size_t>(q_g.size(), num_genes));
    check_cuda(cudaMemcpy(q_g.data(), state.selected_q_g, num_genes * sizeof(double), cudaMemcpyDeviceToHost),
               "copy q_g from the device");
}

void BatchFitter::estimate_at_selected_variance(const std::vector<double> &gene_variance_g,
                                                const std::vector<double> &q_g,
                                                std::vector<double> &mean_ltq_g, std::vector<double> &mean_ltq_error_sq_g,
                                                std::vector<double> &signal_to_noise_g)
{
    FitterState &state = *state_;
    const int num_genes = state.num_genes;
    if (gene_variance_g.size() < static_cast<std::size_t>(num_genes) || q_g.size() < static_cast<std::size_t>(num_genes))
        throw std::logic_error("BatchFitter::estimate_at_selected_variance: fewer gene variances than genes");
    check_cuda(cudaSetDevice(state.device), "select a device");
    check_cuda(cudaMemcpy(state.gene_variance_g, gene_variance_g.data(), num_genes * sizeof(double), cudaMemcpyHostToDevice),
               "copy the selected v_g to the device");
    check_cuda(cudaMemcpy(state.selected_q_g, q_g.data(), num_genes * sizeof(double), cudaMemcpyHostToDevice),
               "copy the selected q_g to the device");

    const dim3 cell_blocks_by_gene(static_cast<unsigned int>(state.num_cell_blocks), static_cast<unsigned int>(num_genes));
    ltqs_at_selected_variance_kernel<<<cell_blocks_by_gene, kCellsPerBlock>>>(
        state.umi_counts_gc, state.log_cell_totals_c, state.gene_totals_g, state.log_gene_totals_g, state.gene_variance_g,
        state.selected_q_g, state.num_cells, state.fractions_gc, state.ltq_gc, state.cell_block_sums_gt);
    means_at_selected_variance_kernel<<<num_genes, kThreadsPerGeneBlock>>>(
        state.cell_block_sums_gt, state.num_cell_blocks, state.num_cells, state.gene_variance_g, state.mean_ltq_g,
        state.mean_ltq_error_sq_g, state.cell_sums_g);
    error_bars_at_selected_variance_kernel<<<cell_blocks_by_gene, kCellsPerBlock>>>(
        state.gene_totals_g, state.gene_variance_g, state.mean_ltq_g, state.cell_sums_g, state.ltq_gc,
        state.num_cells, state.fractions_gc, state.ltq_error_sq_gc, state.measured_ltq_gc,
        state.signal_to_noise_block_sums_gt);
    signal_to_noise_kernel<<<num_genes, kThreadsPerGeneBlock>>>(
        state.signal_to_noise_block_sums_gt, state.num_cell_blocks, state.num_cells, state.signal_to_noise_g);
    check_cuda(cudaGetLastError(), "start the estimates at the selected variances");
    check_cuda(cudaDeviceSynchronize(), "make the estimates at the selected variances");
    mean_ltq_g.resize(num_genes);
    mean_ltq_error_sq_g.resize(num_genes);
    signal_to_noise_g.resize(num_genes);
    check_cuda(cudaMemcpy(mean_ltq_g.data(), state.mean_ltq_g, num_genes * sizeof(double), cudaMemcpyDeviceToHost),
               "copy the mean LTQs from the device");
    check_cuda(cudaMemcpy(mean_ltq_error_sq_g.data(), state.mean_ltq_error_sq_g, num_genes * sizeof(double), cudaMemcpyDeviceToHost),
               "copy the variances of the mean LTQs from the device");
    check_cuda(cudaMemcpy(signal_to_noise_g.data(), state.signal_to_noise_g, num_genes * sizeof(double), cudaMemcpyDeviceToHost),
               "copy the signal-to-noise from the device");
}

void BatchFitter::copy_cell_estimates_from_gpu(int first_gene, int num_genes, RowComputation *results)
{
    FitterState &state = *state_;
    if (first_gene < 0 || num_genes < 0 || first_gene + num_genes > state.num_genes)
        throw std::logic_error("BatchFitter::copy_cell_estimates_from_gpu: genes out of range");
    check_cuda(cudaSetDevice(state.device), "select a device");
    const std::size_t cells = state.num_cells;
    auto copy_row = [&](std::vector<double> &row_c, const double *values_gc, int gene) {
        row_c.resize(cells);
        check_cuda(cudaMemcpy(row_c.data(), values_gc + static_cast<std::size_t>(gene) * cells, cells * sizeof(double), cudaMemcpyDeviceToHost),
                   "copy the per-cell estimates from the device");
    };
    for (int row = 0; row < num_genes; ++row)
    {
        const int gene = first_gene + row;
        if (state.ltq_error_sq_gc)
        {
            copy_row(results[row].ltq_c, state.ltq_gc, gene);
            copy_row(results[row].ltq_error_sq_c, state.ltq_error_sq_gc, gene);
        }
        if (state.measured_ltq_gc)
        {
            copy_row(results[row].measured_ltq_c, state.measured_ltq_gc, gene);
            copy_row(results[row].measured_ltq_error_sq_c, state.fractions_gc, gene);
        }
    }
}

} // namespace sanity::gpu
