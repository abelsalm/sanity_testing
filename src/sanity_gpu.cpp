#include "sanity_gpu.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gene_fit.hpp"
#include "gpu/batch_fit.hpp"
#include "helpers/io/dense_row_reader.hpp"
#include "logging.hpp"

// The notation of the comments is listed at the top of gene_fit.cpp.
// "SI" in the comments is the Supplementary Information of Breda, Zavolan & van Nimwegen, Nat. Biotechnol. 2021.
// Index letters at the end of a name give what an array runs over: g = genes, c = cells, k = grid points of the gene variance v_g.
//
// Each GPU has a host thread of its own, which claims batches of genes from a shared queue, so a faster GPU fits more
// of them. For each batch the thread reads the counts, fits the grid on the GPU, selects the variance v*_g of each
// gene on the CPU with the functions of gene_fit.cpp, makes the estimates at that variance on the GPU, and prepares
// the output rows. For EAP, whose v*_g lies between two grid points, the GPU first solves q_g at that variance.
// This thread writes the batches in gene order while the GPUs fit the next ones.

namespace
{

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// The number of genes whose estimates are copied from the GPU and prepared for output at a time. This bounds the
// memory held in RowComputations, which are one row per gene and estimate.
constexpr int kGenesPerOutputChunk = 32;

using PreparedBatch = std::vector<SanityOutput::PreparedRow>;

// Runs body(i) for every i in [0, n) on `threads` OpenMP threads, and rethrows the first exception once all are done.
template <class Body>
void parallel_for(int threads, int n, const Body &body)
{
    std::exception_ptr first_error;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < n; ++i)
    {
        try
        {
            body(i);
        }
        catch (...)
        {
            #pragma omp critical(sanity_gpu_parallel_for)
            if (!first_error)
                first_error = std::current_exception();
        }
    }
    if (first_error)
        std::rethrow_exception(first_error);
}

// Hands out batches of genes to the GPU threads and passes the fitted batches to the writer in gene order.
// No batch is claimed more than `max_batches_ahead` batches ahead of the one the writer needs, which bounds the memory
// that fitted batches hold while they wait.
class BatchQueue
{
public:
    BatchQueue(int num_batches, int max_batches_ahead) : num_batches_(num_batches), max_batches_ahead_(max_batches_ahead) {}

    // The next batch to fit, or -1 if none is left or the run has failed.
    int claim_next_batch()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        state_changed_.wait(lock, [&] {
            return first_error_ || next_batch_to_fit_ >= num_batches_
                   || next_batch_to_fit_ < next_batch_to_write_ + max_batches_ahead_;
        });
        if (first_error_ || next_batch_to_fit_ >= num_batches_)
            return -1;
        return next_batch_to_fit_++;
    }

    // Hands the prepared rows of a fitted batch to the writer.
    void store_fitted_batch(int batch, PreparedBatch &&rows)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            fitted_batches_.emplace(batch, std::move(rows));
        }
        state_changed_.notify_all();
    }

    // Waits until `batch` is fitted and moves its rows out; false if the run failed first.
    bool take_fitted_batch(int batch, PreparedBatch &rows)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        state_changed_.wait(lock, [&] { return first_error_ || fitted_batches_.count(batch) > 0; });
        if (first_error_)
            return false;
        rows = std::move(fitted_batches_[batch]);
        fitted_batches_.erase(batch);
        return true;
    }

    // `batch` is written, so the GPU threads may claim further batches.
    void mark_written(int batch)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            next_batch_to_write_ = batch + 1;
        }
        state_changed_.notify_all();
    }

    // Stops the run; the first error is kept.
    void stop_with_error(std::exception_ptr error)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!first_error_)
                first_error_ = error;
        }
        state_changed_.notify_all();
    }

    std::exception_ptr first_error()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return first_error_;
    }

private:
    std::mutex mutex_;
    std::condition_variable state_changed_;
    const int num_batches_;
    const int max_batches_ahead_;
    int next_batch_to_fit_ = 0;
    int next_batch_to_write_ = 0;
    std::map<int, PreparedBatch> fitted_batches_;
    std::exception_ptr first_error_;
};

// The inputs that every GPU thread reads.
struct FitInput
{
    const SanityOptions &options;
    const CountIndex &counts;
    const std::vector<double> &log_cell_totals_c;
    double sum_cell_totals;
    const std::vector<double> &variance_grid_k;
    const SanityOutput &output;
};

// The time one GPU thread spent on each step, for the log.
struct GpuTimes
{
    int batches = 0;
    double reading = 0.0;
    double fitting = 0.0;
    double estimating = 0.0;
    double preparing = 0.0;
};

// Fits the batches it claims from `queue` on GPU `device`, with `cpu_threads` CPU threads, until none are left.
void fit_batches_on_gpu(const FitInput &input, int device, int cpu_threads, BatchQueue &queue, GpuTimes &times)
{
    try
    {
        const int num_cells = input.counts.num_cells;
        const int num_genes = input.counts.num_genes;
        const int num_bins = static_cast<int>(input.variance_grid_k.size());
        const int genes_per_batch = input.options.gpu_genes_per_batch;
        const bool want_posterior_ltqs = input.output.writes(OutputField::Ltq);
        const bool want_measured_ltqs = input.output.writes(OutputField::MeasuredLtq);
        const int max_genes_per_fit = sanity::gpu::BatchFitter::genes_that_fit_in_memory(
            device, num_cells, num_bins, want_posterior_ltqs, want_measured_ltqs, genes_per_batch);
        if (max_genes_per_fit < genes_per_batch)
            logging_debug("GPU " + std::to_string(device) + " has room for " + std::to_string(max_genes_per_fit)
                          + " genes at a time, so each batch is fitted in parts.");
        sanity::gpu::BatchFitter fitter(device, input.log_cell_totals_c, input.sum_cell_totals, input.variance_grid_k,
                                        max_genes_per_fit, want_posterior_ltqs, want_measured_ltqs);

        // One reader per thread.
        // Gzip input is read by one thread, because each seek in it decompresses again from the start.
        // An MTX file that was not sorted by gene is read from its sorted temporary file instead, which every thread can read.
        const std::string &in_file = input.options.in_file;
        const bool reads_gzip = in_file.size() >= 3 && in_file.compare(in_file.size() - 3, 3, ".gz") == 0
                                && !input.counts.sorted_mtx_entries;
        const int reader_threads = reads_gzip ? 1 : cpu_threads;
        std::vector<std::unique_ptr<sanity::DenseRowReader>> readers(reader_threads);

        std::vector<double> umi_counts_gc(static_cast<std::size_t>(max_genes_per_fit) * num_cells); // n_gc
        std::vector<double> q_gk(static_cast<std::size_t>(max_genes_per_fit) * num_bins); // q_g at every grid point v_k
        std::vector<double> log_likelihood_gk(q_gk.size());                                // log P(n_g|N; v_k)
        std::vector<std::vector<double>> variance_likelihood_gk(max_genes_per_fit, std::vector<double>(num_bins)); // p_gk
        std::vector<double> gene_variance_g(max_genes_per_fit); // v*_g
        std::vector<double> selected_q_g(max_genes_per_fit);    // q*_g at v*_g; for EAP first the start of the search for it
        const bool fits_between_grid_points = input.options.variance_method == VarianceMethod::EAP;
        std::vector<double> mean_ltq_g, mean_ltq_error_sq_g, signal_to_noise_g;
        std::vector<RowComputation> chunk_results(kGenesPerOutputChunk);

        for (int batch; (batch = queue.claim_next_batch()) >= 0;)
        {
            const int batch_first_gene = batch * genes_per_batch;
            const int batch_end_gene = std::min(batch_first_gene + genes_per_batch, num_genes);
            PreparedBatch rows(batch_end_gene - batch_first_gene);
            // A batch is fitted in parts when the GPU has too little memory for all of its genes at once.
            for (int part_first_gene = batch_first_gene; part_first_gene < batch_end_gene; part_first_gene += max_genes_per_fit)
            {
                const int part_num_genes = std::min(max_genes_per_fit, batch_end_gene - part_first_gene);
                auto start = Clock::now();
                parallel_for(reader_threads, part_num_genes, [&](int g) {
                    std::unique_ptr<sanity::DenseRowReader> &reader = readers[omp_get_thread_num()];
                    if (!reader)
                        reader = std::make_unique<sanity::DenseRowReader>(in_file, input.options.in_file_extension,
                                                                          input.counts.mtx_rows_g,
                                                                          input.counts.tsv_offsets_g, num_cells,
                                                                          input.counts.sorted_mtx_entries);
                    reader->read_into(part_first_gene + g, umi_counts_gc.data() + static_cast<std::size_t>(g) * num_cells);
                });
                times.reading += seconds_since(start);

                // Stage 1 of get_gene_expression_level.
                start = Clock::now();
                fitter.fit_variance_grid(umi_counts_gc.data(), input.counts.gene_totals_g.data() + part_first_gene,
                                         part_num_genes, q_gk.data(), log_likelihood_gk.data());
                times.fitting += seconds_since(start);

                // Stage 2 for MLE, MAP and EAP: the posterior over the grid and the variance v*_g the method selects, then
                // the estimates at that variance.
                start = Clock::now();
                parallel_for(cpu_threads, part_num_genes, [&](int g) {
                    const double *log_likelihood_k = log_likelihood_gk.data() + static_cast<std::size_t>(g) * num_bins;
                    double max_log_likelihood = -1e+100; // As in get_gene_expression_level.
                    int max_likelihood_bin = 0;
                    for (int k = 0; k < num_bins; ++k)
                    {
                        if (log_likelihood_k[k] > max_log_likelihood)
                        {
                            max_log_likelihood = log_likelihood_k[k];
                            max_likelihood_bin = k;
                        }
                    }
                    normalise_posterior(std::vector<double>(log_likelihood_k, log_likelihood_k + num_bins), max_log_likelihood,
                                        variance_likelihood_gk[g]);
                    // MLE and MAP report a grid point, where q_g is known. EAP reports <v_g> = sum_k p_gk v_k, where
                    // q_g is solved below, starting from q_g at the closest grid point.
                    int bin = 0;
                    if (fits_between_grid_points)
                    {
                        gene_variance_g[g] = posterior_mean_variance(variance_likelihood_gk[g], input.variance_grid_k);
                        bin = closest_variance_bin(input.variance_grid_k, gene_variance_g[g]);
                    }
                    else
                    {
                        bin = select_variance_bin(input.options.variance_method, variance_likelihood_gk[g],
                                                  input.variance_grid_k, max_likelihood_bin);
                        gene_variance_g[g] = input.variance_grid_k[bin];
                    }
                    selected_q_g[g] = q_gk[static_cast<std::size_t>(g) * num_bins + bin];
                });
                if (fits_between_grid_points)
                    fitter.fit_at_gene_variance(gene_variance_g, selected_q_g, selected_q_g);
                fitter.estimate_at_selected_variance(gene_variance_g, selected_q_g, mean_ltq_g,
                                                     mean_ltq_error_sq_g, signal_to_noise_g);
                times.estimating += seconds_since(start);

                start = Clock::now();
                for (int chunk_first = 0; chunk_first < part_num_genes; chunk_first += kGenesPerOutputChunk)
                {
                    const int chunk_num_genes = std::min(kGenesPerOutputChunk, part_num_genes - chunk_first);
                    fitter.copy_cell_estimates_from_gpu(chunk_first, chunk_num_genes, chunk_results.data());
                    parallel_for(cpu_threads, chunk_num_genes, [&](int row) {
                        const int g = chunk_first + row;
                        RowComputation &result = chunk_results[row];
                        result.mean_ltq = mean_ltq_g[g];
                        result.mean_ltq_error_sq = mean_ltq_error_sq_g[g];
                        result.gene_variance = gene_variance_g[g];
                        result.signal_to_noise = signal_to_noise_g[g];
                        result.variance_likelihood_k = variance_likelihood_gk[g];
                        rows[part_first_gene - batch_first_gene + g] =
                            input.output.prepare_row(result, input.counts.gene_names_g[part_first_gene + g]);
                    });
                }
                times.preparing += seconds_since(start);
            }
            ++times.batches;
            queue.store_fitted_batch(batch, std::move(rows));
        }
    }
    catch (...)
    {
        queue.stop_with_error(std::current_exception());
    }
}

// The number of entries of CUDA_VISIBLE_DEVICES, or -1 if it is not set.
int cuda_visible_devices_count()
{
    const char *value = std::getenv("CUDA_VISIBLE_DEVICES");
    if (value == nullptr)
        return -1;
    int entries = 0;
    std::stringstream stream(value);
    std::string entry;
    while (std::getline(stream, entry, ','))
        if (!entry.empty())
            ++entries;
    return entries;
}

// For example "2 GPUs: 2 x NVIDIA B200 MIG 1g.23gb (18 SMs)".
std::string describe_gpus(const std::vector<sanity::gpu::DeviceInfo> &gpus)
{
    std::vector<std::pair<std::string, int>> kinds; // Each kind of GPU, in order of first appearance, with its count.
    for (const sanity::gpu::DeviceInfo &gpu : gpus)
    {
        const std::string kind = gpu.name + " (" + std::to_string(gpu.multiprocessors) + " SMs)";
        auto found = std::find_if(kinds.begin(), kinds.end(), [&](const auto &entry) { return entry.first == kind; });
        if (found == kinds.end())
            kinds.emplace_back(kind, 1);
        else
            ++found->second;
    }
    std::string description = std::to_string(gpus.size()) + (gpus.size() == 1 ? " GPU: " : " GPUs: ");
    for (std::size_t k = 0; k < kinds.size(); ++k)
    {
        if (k > 0)
            description += ", ";
        if (kinds[k].second > 1)
            description += std::to_string(kinds[k].second) + " x ";
        description += kinds[k].first;
    }
    return description;
}

} // namespace

bool plan_devices(const SanityOptions &options, DevicePlan &plan)
{
    plan.gpus.clear();
    plan.description = "CPU";
    if (options.device == DeviceChoice::Cpu)
    {
        logging_debug("Fitting on the CPU (--device cpu).");
        return true;
    }
    if (options.variance_method == VarianceMethod::MARG)
    {
        if (options.device == DeviceChoice::Gpu)
        {
            logging_debug("Error: MARG is not implemented on the GPU; drop --device gpu to fit on the CPU.");
            return false;
        }
        logging_debug("Fitting on the CPU: MARG is not implemented on the GPU.");
        return true;
    }

    std::string reason;
    std::vector<sanity::gpu::DeviceInfo> visible;
    try
    {
        visible = sanity::gpu::list_devices(reason);
    }
    catch (const std::exception &error)
    {
        visible.clear();
        reason = error.what();
    }
    std::vector<sanity::gpu::DeviceInfo> usable;
    for (const sanity::gpu::DeviceInfo &gpu : visible)
    {
        const std::string label = "GPU " + std::to_string(gpu.index) + " (" + gpu.name + ")";
        if (gpu.build_supports_device)
            usable.push_back(gpu);
        else
            logging_debug(label + " cannot be used: this build of Sanity has no code for its architecture."
                          " Rebuild with `make CUDA_ARCH=native` on a machine with this GPU.");
    }
    if (usable.empty())
    {
        if (!visible.empty())
            reason = "none of the visible GPUs can be used";
        if (options.device == DeviceChoice::Gpu)
        {
            logging_debug("Error: --device gpu was given, but " + reason + ".");
            return false;
        }
        logging_debug("Fitting on the CPU: " + reason + ".");
        return true;
    }
    const int entries = cuda_visible_devices_count();
    if (entries > static_cast<int>(visible.size()))
        logging_debug("Warning: CUDA_VISIBLE_DEVICES lists " + std::to_string(entries) + " devices, but this process can use only "
                      + std::to_string(visible.size()) + ". Older NVIDIA drivers show only one MIG slice to each process.");
    for (const sanity::gpu::DeviceInfo &gpu : usable)
        plan.gpus.push_back(gpu.index);
    plan.description = describe_gpus(usable);
    logging_debug("Fitting on " + plan.description + ".");
    return true;
}

void fit_on_gpus(const SanityOptions &options, const DevicePlan &plan, const CountIndex &counts,
                 const std::vector<double> &log_cell_totals_c, double sum_cell_totals,
                 const std::vector<double> &variance_grid_k, SanityOutput &output)
{
    const int num_gpus = static_cast<int>(plan.gpus.size());
    const int num_genes = counts.num_genes;
    const int genes_per_batch = options.gpu_genes_per_batch;
    const int num_batches = (num_genes + genes_per_batch - 1) / genes_per_batch;
    // The CPU threads read the counts and prepare the output rows of their GPU's batches; this thread writes.
    const int cpu_threads_per_gpu = std::max(1, options.num_threads / num_gpus);
    // Each GPU can have one batch being fitted and one waiting to be written.
    BatchQueue queue(num_batches, 2 * num_gpus);
    std::vector<GpuTimes> times(num_gpus);
    const FitInput input{options, counts, log_cell_totals_c, sum_cell_totals, variance_grid_k, output};

    logging_debug("Starting the fitting of gene expression levels on " + std::to_string(num_gpus)
                  + (num_gpus == 1 ? " GPU" : " GPUs") + ", in batches of " + std::to_string(genes_per_batch)
                  + " genes, with " + std::to_string(cpu_threads_per_gpu) + " CPU threads per GPU");
    const auto begin = Clock::now();
    std::vector<std::thread> gpu_threads;
    for (int i = 0; i < num_gpus; ++i)
        gpu_threads.emplace_back(fit_batches_on_gpu, std::cref(input), plan.gpus[i], cpu_threads_per_gpu, std::ref(queue),
                                 std::ref(times[i]));

    double writing_seconds = 0.0;
    try
    {
        int genes_written = 0;
        for (int batch = 0; batch < num_batches; ++batch)
        {
            PreparedBatch rows;
            if (!queue.take_fitted_batch(batch, rows))
                break;
            const auto start = Clock::now();
            for (const SanityOutput::PreparedRow &row : rows)
                output.write_row(row);
            writing_seconds += seconds_since(start);
            queue.mark_written(batch);
            const int written_before = genes_written;
            genes_written += static_cast<int>(rows.size());
            if (batch == 0)
            {
                const double estimated_seconds = seconds_since(begin) * num_batches / std::min(num_gpus, num_batches);
                logging_debug("Estimated running time: " + format_duration(estimated_seconds) + " ");
            }
            if (genes_written / 1000 > written_before / 1000)
                logging_debug("Finished " + std::to_string(genes_written) + " genes out of " + std::to_string(num_genes));
        }
    }
    catch (...)
    {
        queue.stop_with_error(std::current_exception());
    }
    for (std::thread &gpu_thread : gpu_threads)
        gpu_thread.join();
    if (const std::exception_ptr error = queue.first_error())
        std::rethrow_exception(error);

    for (int i = 0; i < num_gpus; ++i)
    {
        std::ostringstream summary;
        summary << std::fixed << std::setprecision(1) << "GPU " << plan.gpus[i] << ": " << times[i].batches
                << " batches; reading counts " << times[i].reading << " s, fitting the grid " << times[i].fitting
                << " s, estimates at the selected variances " << times[i].estimating << " s, preparing output "
                << times[i].preparing << " s";
        logging_debug(summary.str());
    }
    std::ostringstream summary;
    summary << std::fixed << std::setprecision(1) << "Writing output " << writing_seconds << " s, in total "
            << seconds_since(begin) << " s";
    logging_debug(summary.str());
}
