#ifndef SANITY_OPTIONS_HPP
#define SANITY_OPTIONS_HPP

#include <string>

#include "gene_fit.hpp"

// Which LTQ estimates the per-cell output holds (--ltq-estimate); -e 1 always writes both kinds.
enum class LtqEstimate
{
    Posterior = 0, // x*_gc with the posterior error bars epsilon_gc; the default.
    Measured = 1,  // x^m_gc with the measurement error bars sigma_gc = 1/sqrt(N_g f*_gc).
    Both = 2       // Both pairs of files.
};

// Where the genes are fitted (--device).
enum class DeviceChoice
{
    Auto = 0, // The GPUs visible to this process if they can be used, otherwise the CPU; the default.
    Cpu = 1,  // Always the CPU.
    Gpu = 2   // The GPUs visible to this process; an error if none can be used.
};

// Everything the command line of Sanity can set, with its default.
struct SanityOptions
{
    std::string in_file;                    // The count matrix (-f).
    std::string in_file_extension;          // "mtx" or "tsv", derived from in_file.
    std::string gene_name_file = "none";    // Gene names of an MTX input (-mtx_genes).
    std::string cell_name_file = "none";    // Cell names of an MTX input (-mtx_cells).
    std::string out_folder = "./";          // Output folder, always ending in '/' (-d).
    std::string temporary_folder;           // Folder for the temporary file with the sorted entries of an MTX input that
                                            // is not sorted by gene (-tmp); empty means the output folder.
    int num_threads = 4;                    // -n
    bool extended_output = false;           // -e: every output file.
    double variance_min = 0.001;            // v_min, the smallest candidate gene variance (SI Section S1.1.4).
    double variance_max = 50.0;             // v_max, the largest candidate gene variance.
    int num_bins = 160;                     // The number of grid points v_k of the gene variance between v_min and v_max.
    VarianceMethod variance_method = VarianceMethod::EAP; // How to estimate v*_g (see gene_fit.hpp).
    bool gzip_output = false;               // -gz: compress the numerical text files; overridden by -npy.
    bool npy_output = false;                // -npy: write the numerical output files as NPY; overrides -gz.
    bool bonsai_output_mode = false;        // --bonsai-output-mode: the preset -npy -v_m EAP --ltq-estimate measured.
    LtqEstimate ltq_estimate = LtqEstimate::Posterior; // --ltq-estimate: which per-cell matrices are written; Bonsai mode defaults to Measured.
    DeviceChoice device = DeviceChoice::Auto; // --device: fit on the CPU or the GPUs (see sanity_gpu.hpp).
    int gpu_genes_per_batch = 256;          // --batch-genes: the number of genes fitted together on a GPU.
};

enum class ParseResult
{
    Continue,
    VersionRequested,
    HelpRequested,
    Error
};

// Fills `options` from the command line. Errors are logged before Error is returned.
ParseResult parse_options(int argc, char **argv, SanityOptions &options);

void show_usage();

// The name of a variance method as written to sanity_command.txt ("MARG", "MLE", "MAP" or "EAP").
const char *variance_method_name(VarianceMethod variance_method);

// The name of an LTQ estimate as written to sanity_command.txt ("posterior", "measured" or "both").
const char *ltq_estimate_name(LtqEstimate ltq_estimate);

#endif
