#include "gpu/batch_fit.hpp"

#include <stdexcept>

// Stands in for batch_fit.cu when Sanity is built without CUDA: no GPU is ever listed, so every fit runs on the CPU.

namespace sanity::gpu
{

std::vector<DeviceInfo> list_devices(std::string &reason)
{
    reason = "this Sanity was built without GPU support (nvcc was not found when it was compiled)";
    return {};
}

struct BatchFitter::FitterState
{
};

BatchFitter::BatchFitter(int, const std::vector<double> &, double, const std::vector<double> &, int, bool, bool)
{
    throw std::logic_error("This Sanity was built without GPU support");
}

BatchFitter::~BatchFitter() = default;

int BatchFitter::genes_that_fit_in_memory(int, int, int, bool, bool, int)
{
    throw std::logic_error("This Sanity was built without GPU support");
}

void BatchFitter::fit_variance_grid(const double *, const double *, int, double *, double *)
{
    throw std::logic_error("This Sanity was built without GPU support");
}

void BatchFitter::fit_at_gene_variance(const std::vector<double> &, const std::vector<double> &, std::vector<double> &)
{
    throw std::logic_error("This Sanity was built without GPU support");
}

void BatchFitter::estimate_at_selected_variance(const std::vector<double> &, const std::vector<double> &,
                                                std::vector<double> &, std::vector<double> &, std::vector<double> &)
{
    throw std::logic_error("This Sanity was built without GPU support");
}

void BatchFitter::copy_cell_estimates_from_gpu(int, int, RowComputation *)
{
    throw std::logic_error("This Sanity was built without GPU support");
}

} // namespace sanity::gpu
