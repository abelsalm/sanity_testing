#ifndef SANITY_GPU_HPP
#define SANITY_GPU_HPP

#include <string>
#include <vector>

#include "sanity_input.hpp"
#include "sanity_options.hpp"
#include "sanity_output.hpp"

// Where the genes are fitted: on the CPU (the loop in sanity_main.cpp), or in batches on the GPUs visible to this
// process (gpu/batch_fit.hpp), with one host thread per GPU. A MIG slice counts as a GPU of its own.

struct DevicePlan
{
    std::vector<int> gpus;   // The CUDA devices to fit on; empty to fit on the CPU.
    std::string description; // What fits the genes, for the log and sanity_command.txt.
};

// Chooses between the CPU and the GPUs from --device, -v_m and the GPUs visible to this process, and logs the choice.
// Returns false, after logging why, if --device gpu was given and no GPU can be used.
bool plan_devices(const SanityOptions &options, DevicePlan &plan);

// Fits every gene on the GPUs of `plan` and writes the rows through `output` in gene order, as the CPU loop in
// sanity_main.cpp does. log_cell_totals_c = log(N_c), sum_cell_totals = sum_c N_c and variance_grid_k = v_k are those
// of sanity_main.cpp.
void fit_on_gpus(const SanityOptions &options, const DevicePlan &plan, const CountIndex &counts,
                 const std::vector<double> &log_cell_totals_c, double sum_cell_totals,
                 const std::vector<double> &variance_grid_k, SanityOutput &output);

#endif
