#include "sanity_options.hpp"

#include <cctype>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "logging.hpp"

namespace
{

enum class Option
{
    File,
    Destination,
    Threads,
    ExtendedOutput,
    VarianceMin,
    VarianceMax,
    NumBins,
    GeneNameFile,
    CellNameFile,
    TemporaryFolder,
    VarianceMethod,
    GzipOutput,
    NpyOutput,
    BonsaiOutputMode,
    LtqEstimateOption,
    DeviceOption,
    BatchGenes
};

struct OptionSpec
{
    Option option;
    std::vector<std::string> spellings;
    bool takes_value; // Flags take no value; every other option takes exactly one.
};

// Every option the command line accepts. -h/--help and -v/--version are handled before this table is used.
const std::vector<OptionSpec> option_table = {
    {Option::File, {"-f", "--file"}, true},
    {Option::Destination, {"-d", "--destination"}, true},
    {Option::Threads, {"-n", "--n_threads"}, true},
    {Option::ExtendedOutput, {"-e", "--extended_output"}, true},
    {Option::VarianceMin, {"-vmin", "--variance_min"}, true},
    {Option::VarianceMax, {"-vmax", "--variance_max"}, true},
    {Option::NumBins, {"-nbin", "--number_of_variance_bins"}, true},
    {Option::GeneNameFile, {"-mtx_genes", "--mtx_gene_name_file"}, true},
    {Option::CellNameFile, {"-mtx_cells", "--mtx_cell_name_file"}, true},
    {Option::TemporaryFolder, {"-tmp", "--temporary-folder", "--temporary_folder"}, true},
    {Option::VarianceMethod, {"-v_m", "--v_method"}, true},
    // -gz and -npy also accept their older spellings.
    {Option::GzipOutput, {"-gz", "--gzip_output", "--gz", "--gzip-output"}, false},
    {Option::NpyOutput, {"-npy", "--npy_output", "--npy", "--npy-output"}, false},
    {Option::BonsaiOutputMode, {"--bonsai-output-mode"}, false},
    {Option::LtqEstimateOption, {"-ltq", "--ltq-estimate", "--ltq_estimate"}, true},
    {Option::DeviceOption, {"--device"}, true},
    {Option::BatchGenes, {"--batch-genes", "--batch_genes"}, true},
};

// Returns the table entry matched by `arg`, or nullptr if `arg` is not a known option.
const OptionSpec *match_option(const std::string &arg)
{
    for (const OptionSpec &spec : option_table)
        for (const std::string &spelling : spec.spellings)
            if (arg == spelling)
                return &spec;
    return nullptr;
}

bool parse_variance_method(const std::string &name, VarianceMethod &variance_method)
{
    if (name == "MLE" || name == "mle" || name == "MaxLikelihood" || name == "maxlikelihood" || name == "max_likelihood")
    {
        variance_method = VarianceMethod::MLE;
        logging_debug("Outputting results for the prior variance (v_g) that maximizes the likelihood (MLE).");
    }
    else if (name == "MAP" || name == "map" || name == "MaxAPosterior" || name == "maxaposterior" || name == "max_a_posterior")
    {
        variance_method = VarianceMethod::MAP;
        logging_debug("Outputting results for the prior variance (v_g) that maximizes the posterior (MAP).");
    }
    else if (name == "EAP" || name == "eap" || name == "ExpectedAPosterior" || name == "expectedaposterior" || name == "expected_a_posterior")
    {
        variance_method = VarianceMethod::EAP;
        logging_debug("Outputting results for the expected value of the prior variance (v_g) over the posterior (EAP).");
    }
    else if (name == "MARG" || name == "marg" || name == "marginalizing")
    {
        variance_method = VarianceMethod::MARG;
        logging_debug("Outputting results for the prior variance (v_g) marginalizing over v.");
    }
    else
    {
        logging_debug("Invalid method specified for variance estimation.");
        return false;
    }
    return true;
}

bool parse_ltq_estimate(const std::string &name, LtqEstimate &ltq_estimate)
{
    if (name == "posterior")
        ltq_estimate = LtqEstimate::Posterior;
    else if (name == "measured")
        ltq_estimate = LtqEstimate::Measured;
    else if (name == "both")
        ltq_estimate = LtqEstimate::Both;
    else
    {
        logging_debug("Invalid value for --ltq-estimate: '" + name + "' (choice: posterior, measured, both).");
        return false;
    }
    return true;
}

bool parse_device(const std::string &name, DeviceChoice &device)
{
    if (name == "auto")
        device = DeviceChoice::Auto;
    else if (name == "cpu")
        device = DeviceChoice::Cpu;
    else if (name == "gpu")
        device = DeviceChoice::Gpu;
    else
    {
        logging_debug("Invalid value for --device: '" + name + "' (choice: auto, cpu, gpu).");
        return false;
    }
    return true;
}

// "mtx" for .mtx and .mtx.gz files (in any letter case), and "tsv" for everything else.
std::string detect_input_type(const std::string &in_file)
{
    std::string extension = in_file.size() >= 3 ? in_file.substr(in_file.size() - 3) : in_file;
    if (in_file.size() >= 7)
    {
        const std::string last_7 = in_file.substr(in_file.size() - 7);
        if (last_7 == ".mtx.gz")
            return "mtx";
        if (last_7 == ".tsv.gz")
            return "tsv";
    }
    for (char &ch : extension)
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return extension == "mtx" ? "mtx" : "tsv";
}

} // namespace

ParseResult parse_options(int argc, char **argv, SanityOptions &options)
{
    // Running with no arguments at all is a usage error, not a help request: main prints the usage
    // for both, but Error exits 1 whereas an explicit -h/--help still exits 0.
    if (argc < 2)
    {
        logging_debug("Error in argument parsing :\n"
                      "Not enough arguments provided.\n");
        return ParseResult::Error;
    }
    for (int i = 1; i < argc; i++)
    {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help")
            return ParseResult::HelpRequested;
    }
    for (int i = 1; i < argc; i++)
    {
        const std::string arg = argv[i];
        if (arg == "-v" || arg == "--version")
            return ParseResult::VersionRequested;
    }

    bool have_input_file = false;
    std::string extended_output("false");
    std::string variance_method_str; // Empty until given: the default depends on the output mode.
    std::string ltq_estimate_str;    // Likewise.
    for (int i = 1; i < argc; i++)
    {
        // Anything that is not a known option, or the value of one, is rejected. Without this, a
        // typo such as "-e1" or "--bogus 7" is silently ignored and the run quietly produces
        // something other than what was asked for.
        const OptionSpec *spec = match_option(argv[i]);
        if (spec == nullptr)
        {
            logging_debug("Error in argument parsing :\nunrecognised option '" + std::string(argv[i]) + "'\n");
            return ParseResult::Error;
        }
        if (!spec->takes_value)
        {
            if (spec->option == Option::GzipOutput)
                options.gzip_output = true;
            else if (spec->option == Option::NpyOutput)
                options.npy_output = true;
            else if (spec->option == Option::BonsaiOutputMode)
                options.bonsai_output_mode = true;
            continue;
        }
        // The next token is this option's value, whatever it looks like: a value may legitimately
        // begin with '-', and no option here takes a negative number anyway.
        if (i + 1 >= argc)
        {
            logging_debug("Error in argument parsing :\n" + std::string(argv[i]) + " option missing\n");
            return ParseResult::Error;
        }
        const std::string value = argv[++i];
        switch (spec->option)
        {
        case Option::File:
            options.in_file = value;
            have_input_file = true;
            break;
        case Option::Destination:
            // `-d ""` means the current directory; otherwise make sure the folder ends in '/'.
            options.out_folder = value.empty() ? "./" : (value.back() == '/' ? value : value + '/');
            break;
        case Option::Threads:
            options.num_threads = std::atoi(value.c_str());
            break;
        case Option::ExtendedOutput:
            extended_output = value;
            break;
        case Option::VarianceMin:
            options.variance_min = std::atof(value.c_str());
            break;
        case Option::VarianceMax:
            options.variance_max = std::atof(value.c_str());
            break;
        case Option::NumBins:
            options.num_bins = std::atoi(value.c_str());
            break;
        case Option::GeneNameFile:
            options.gene_name_file = value;
            break;
        case Option::CellNameFile:
            options.cell_name_file = value;
            break;
        case Option::TemporaryFolder:
            options.temporary_folder = value;
            break;
        case Option::VarianceMethod:
            variance_method_str = value;
            break;
        case Option::LtqEstimateOption:
            ltq_estimate_str = value;
            break;
        case Option::DeviceOption:
            if (!parse_device(value, options.device))
                return ParseResult::Error;
            break;
        case Option::BatchGenes:
            options.gpu_genes_per_batch = std::atoi(value.c_str());
            if (options.gpu_genes_per_batch < 1)
            {
                logging_debug("Invalid value for --batch-genes: '" + value + "' (a positive number of genes).");
                return ParseResult::Error;
            }
            break;
        default:
            break;
        }
    }
    if (!have_input_file)
    {
        logging_debug("Error in argument parsing :\n"
                      "missing input file name\n");
        return ParseResult::Error;
    }

    options.extended_output = (extended_output == "true" || extended_output == "1");

    // Bonsai output mode is the preset -npy -v_m EAP --ltq-estimate measured: Bonsai reads the NPY
    // measurement files and needs the EAP gene variances. An explicit -v_m that says otherwise is a
    // contradiction, not something to override silently.
    if (options.bonsai_output_mode)
    {
        options.npy_output = true;
        if (variance_method_str.empty())
            variance_method_str = "EAP";
        if (ltq_estimate_str.empty())
            ltq_estimate_str = "measured";
    }
    if (variance_method_str.empty())
        variance_method_str = "EAP";
    if (ltq_estimate_str.empty())
        ltq_estimate_str = "posterior";
    if (!parse_variance_method(variance_method_str, options.variance_method))
        return ParseResult::Error;
    if (!parse_ltq_estimate(ltq_estimate_str, options.ltq_estimate))
        return ParseResult::Error;
    // -e 1 writes both kinds of LTQ whatever --ltq-estimate says, and sanity_command.txt records what was written.
    if (options.extended_output)
        options.ltq_estimate = LtqEstimate::Both;
    if (options.bonsai_output_mode && options.variance_method != VarianceMethod::EAP)
    {
        logging_debug("Bonsai output mode uses EAP; drop -v_m or pass -v_m EAP.");
        return ParseResult::Error;
    }

    // -npy writes no numerical text, so there is nothing left for -gz to compress.
    if (options.npy_output && options.gzip_output)
    {
        logging_debug("-npy overrides -gz: the NPY files are not compressed.");
        options.gzip_output = false;
    }

    options.in_file_extension = detect_input_type(options.in_file);
    logging_debug("File type : " + options.in_file_extension + "\n");
    return ParseResult::Continue;
}

void show_usage()
{
    std::cerr << "Usage: Sanity <option(s)> SOURCES\n"
              << "Options:\n"
              << "\t-h,--help\t\tShow this help message\n"
              << "\t-v,--version\t\tShow the current version\n"
              << "\t-f,--file\t\tSpecify the input transcript count file: tab-separated values (.tsv) or Matrix Market File Format (.mtx)\n"
              << "\t-mtx_genes,--mtx_gene_name_file\tSpecify the gene name text file (only needed if .mtx input file)\n"
              << "\t-mtx_cells,--mtx_cell_name_file\tSpecity the cell name text file (only needed if .mtx input file)\n"
              << "\t-d,--destination\tSpecify the destination path (default: pwd)\n"
              << "\t-tmp,--temporary-folder\tFolder for the temporary file that holds the sorted entries of an .mtx input file that is not sorted by row (gene); it takes up to 16 bytes per entry and is removed when Sanity ends (default: the destination path)\n"
              << "\t-n,--n_threads\t\tSpecify the number of threads to be used (default: 4)\n"
              << "\t-e,--extended_output\tOption to print every output file (default: false, choice: false,0,true,1); overrides --ltq-estimate and the LTQ estimate of --bonsai-output-mode\n"
              << "\t-gz,--gzip_output\tCompress the numerical text output files with gzip (.gz); overridden by -npy\n"
              << "\t-npy,--npy_output\tWrite the numerical output files as NumPy arrays (.npy; float32 matrices, float64 per-gene vectors) instead of text; overrides -gz\n"
              << "\t--bonsai-output-mode\tThe preset for Bonsai: -npy -v_m EAP --ltq-estimate measured\n"
              << "\t-ltq,--ltq-estimate\tWhich per-cell LTQ estimates are written: posterior (x* with posterior error bars, default), measured (x^m with measurement error bars; the default in Bonsai output mode) or both; -e 1 writes both kinds\n"
              << "\t-vmin,--variance_min\tMinimal value of variance in log transcription quotient (default: 0.001)\n"
              << "\t-vmax,--variance_max\tMaximal value of variance in log transcription quotient (default: 50)\n"
              << "\t-nbin,--number_of_variance_bins\tNumber of bins for the variance in log transcription quotient  (default: 160)\n"
              << "\t-v_m,--v_method\t\tOption to specify the method for variance estimation (default: EAP, choice: EAP, MAP, MLE, MARG)\n"
              << "\t--device\t\tWhere to fit the genes: auto (the GPUs given to this process if they can be used, otherwise the CPU; default), cpu, or gpu (stop with an error if no GPU can be used). MARG always runs on the CPU\n"
              << "\t--batch-genes\t\tNumber of genes fitted together on each GPU (default: 256)\n";
}

const char *variance_method_name(VarianceMethod variance_method)
{
    static const char *names[] = {"MARG", "MLE", "MAP", "EAP"};
    return names[static_cast<int>(variance_method)];
}

const char *ltq_estimate_name(LtqEstimate ltq_estimate)
{
    static const char *names[] = {"posterior", "measured", "both"};
    return names[static_cast<int>(ltq_estimate)];
}
