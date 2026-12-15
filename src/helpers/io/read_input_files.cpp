#include "helpers/io/read_input_files.hpp"
#include "helpers/io/fast_mtx_reader.hpp"
#include "helpers/io/parse_double.hpp"
#include "helpers/io/gene_sorted_entries.hpp"
#include <chrono>
#include <omp.h>
#include <atomic>
#include <cctype>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>


/*** FileReader class implementation ***/
FileReader::FileReader() : gz_fp(nullptr), plain_fp(nullptr), is_gzipped(false), is_open_flag(false), max_line_length(0), line_buffer(nullptr) {}

FileReader::FileReader(const std::string &fname) : gz_fp(nullptr), plain_fp(nullptr), is_gzipped(false), is_open_flag(false), max_line_length(0), line_buffer(nullptr)
{
    open(fname);
}

FileReader::~FileReader()
{
    close();
    delete[] line_buffer;
}

bool FileReader::open(const std::string &fname)
{
    close();
    filename = fname;
    // Check if file ends with .gz
    is_gzipped = (fname.size() >= 3 && fname.substr(fname.size() - 3) == ".gz");

    if (is_gzipped)
    {
        gz_fp = gzopen(fname.c_str(), "rb");
        is_open_flag = (gz_fp != nullptr);
    }
    else
    {
        plain_fp = fopen(fname.c_str(), "rb");
        is_open_flag = (plain_fp != nullptr);
        if (is_open_flag)
        {
            // Allocate a reusable buffer to reduce system calls on plain files.
            const std::size_t buf_size = 1u << 20; // 1 MB
            plain_buffer.resize(buf_size);
            if (!plain_buffer.empty())
            {
                setvbuf(plain_fp, plain_buffer.data(), _IOFBF, plain_buffer.size());
            }
        }
    }
    return is_open_flag;
}

bool FileReader::is_open() const
{
    return is_open_flag;
}

char *FileReader::getline()
{
    if (!is_open_flag)
        return nullptr;

    // Once a gzip file has been read to its end, gzgets must not be called again: from zlib 1.3.2 on, a further call
    // after a last line without a final newline sets the error "unexpected end of file", which read_failed would
    // report as a damaged file. A file that was cut off has its error set already while its last line is read.
    if (is_gzipped && gzeof(gz_fp))
        return nullptr;

    if (max_line_length == 0)
    {
        max_line_length = 1024;
        line_buffer = new char[max_line_length];
    }

    std::size_t current_pos = 0;

    while (true)
    {
        char *res = nullptr;
        std::size_t remaining = max_line_length - current_pos;

        if (is_gzipped)
        {
            res = gzgets(gz_fp, line_buffer + current_pos, static_cast<int>(remaining));
        }
        else
        {
            res = fgets(line_buffer + current_pos, static_cast<int>(remaining), plain_fp);
        }

        if (res == nullptr)
        {
            if (current_pos > 0)
            {
                // We have partial data but hit EOF/error.
                line_buffer[current_pos] = '\0';
                break;
            }
            return nullptr;
        }

        std::size_t chunk_len = std::strlen(line_buffer + current_pos);
        if (chunk_len == 0)
        {
            if (current_pos > 0)
            {
                break;
            }
            return nullptr;
        }

        current_pos += chunk_len;
        bool has_newline = (line_buffer[current_pos - 1] == '\n');

        if (has_newline)
        {
            line_buffer[current_pos - 1] = '\0';
            current_pos -= 1;
            break;
        }
        else if (chunk_len == remaining - 1)
        {
            // Buffer is full but no newline yet, need to expand.
            std::size_t new_length = max_line_length * 2;
            char *new_buffer = new char[new_length];
            std::memcpy(new_buffer, line_buffer, current_pos);
            delete[] line_buffer;
            line_buffer = new_buffer;
            max_line_length = new_length;
            continue; // Read more of the line.
        }
        else
        {
            // Read less than buffer size but no newline, must be EOF.
            break;
        }
    }

    // Trim trailing carriage returns if present.
    while (current_pos > 0 && line_buffer[current_pos - 1] == '\r')
    {
        line_buffer[current_pos - 1] = '\0';
        --current_pos;
    }

    return line_buffer;
}

long long FileReader::tellg()
{
    if (!is_open_flag)
        return -1;

    if (is_gzipped)
    {
        return static_cast<long long>(gztell(gz_fp));
    }
    else
    {
        if (plain_fp == nullptr)
        {
            return -1;
        }
#ifdef _WIN32
        return static_cast<long long>(_ftelli64(plain_fp));
#else
        return static_cast<long long>(ftello(plain_fp));
#endif
    }
}

bool FileReader::seekg(long long offset)
{
    if (!is_open_flag)
        return false;

    if (is_gzipped)
    {
        return (gzseek(gz_fp, offset, SEEK_SET) >= 0);
    }
    else
    {
        if (plain_fp == nullptr)
        {
            return false;
        }
#ifdef _WIN32
        return (_fseeki64(plain_fp, offset, SEEK_SET) == 0);
#else
        return (fseeko(plain_fp, offset, SEEK_SET) == 0);
#endif
    }
}

void FileReader::close()
{
    if (is_open_flag)
    {
        if (is_gzipped && gz_fp != nullptr)
        {
            gzclose(gz_fp);
            gz_fp = nullptr;
        }
        else if (!is_gzipped && plain_fp != nullptr)
        {
            fclose(plain_fp);
            plain_fp = nullptr;
        }
        plain_buffer.clear();
        is_open_flag = false;
    }
}

bool FileReader::gzipped() const
{
    return is_gzipped;
}

bool FileReader::read_failed()
{
    if (!is_open_flag)
    {
        return false;
    }
    if (is_gzipped)
    {
        int code = Z_OK;
        gzerror(gz_fp, &code);
        return code != Z_OK && code != Z_STREAM_END;
    }
    return plain_fp != nullptr && ferror(plain_fp) != 0;
}
/*** end of FileReader class implementation ***/


// Removes the spaces around a field, and one leading plus sign, which std::from_chars and parse_double do not take.
static std::string_view number_text(std::string_view field)
{
    while (!field.empty() && (field.front() == ' ' || field.front() == '\t' || field.front() == '\r'))
        field.remove_prefix(1);
    while (!field.empty() && (field.back() == ' ' || field.back() == '\t' || field.back() == '\r' || field.back() == '\n'))
        field.remove_suffix(1);
    if (field.size() > 1 && field.front() == '+' && field[1] != '+' && field[1] != '-')
        field.remove_prefix(1);
    return field;
}

bool parse_count_field(std::string_view field, double &value)
{
    field = number_text(field);
    const char *beginning = field.data();
    const char *ending = beginning + field.size();
    if (beginning == ending)
    {
        return false;
    }
    // Integers up to 2^53 are exact as a double; this is the conversion of dense_row_reader.cpp and
    // gene_sorted_entries.cpp, so that every reader gives the same value for the same text.
    std::uint64_t integer = 0;
    const auto integral = std::from_chars(beginning, ending, integer);
    double parsed_value = 0.0;
    if (integral.ec == std::errc{} && integral.ptr == ending && integer <= (std::uint64_t{1} << 53))
    {
        parsed_value = static_cast<double>(integer);
    }
    else
    {
        if (!sanity::parse_double(beginning, ending, parsed_value))
        {
            return false;
        }
    }
    if (!std::isfinite(parsed_value) || parsed_value < 0)
    {
        return false;
    }
    value = parsed_value;
    return true;
}

bool parse_index_field(std::string_view field, long long &value, long long minimum)
{
    field = number_text(field);
    const char *beginning = field.data();
    const char *ending = beginning + field.size();
    long long parsed_value = 0;
    const auto parsed = std::from_chars(beginning, ending, parsed_value);
    if (beginning == ending || parsed.ec != std::errc{} || parsed.ptr != ending || parsed_value < minimum)
    {
        return false;
    }
    value = parsed_value;
    return true;
}


void index_tsv_counts(std::string in_file,
                            int &num_input_rows,
                            int &num_genes,
                            int &num_cells,
                            std::vector<std::streampos> &tsv_offsets_g,
                            std::vector<double> &cell_totals_c,
                            std::vector<double> &gene_totals_g,
                            std::vector<std::string> &cell_names_c,
                            std::vector<std::string> &gene_names_g,
                            int num_threads)
{

    FileReader reader(in_file);
    if (!reader.is_open())
    {
        fprintf(stderr, "Cannot open input file %s\n", in_file.c_str());
        exit(EXIT_FAILURE);
    }

    // Text input is tab-separated only.
    // Commas and spaces are part of a field, not separators, so that gene and cell
    // names may contain them.
    // Count cell. First line should have the names of the columns (cell names)
    char *line = reader.getline();
    if (line == nullptr)
    {
        fprintf(stderr, "Error: Unable to read header line from %s\n", in_file.c_str());
        exit(EXIT_FAILURE);
    }
    char *saveptr = nullptr;

    char *token = strtok_r(line, "\t\r\n", &saveptr);
    cell_names_c.clear();
    if (token == NULL)
    {
        fprintf(stderr, "Error: header line missing first field in %s\n", in_file.c_str());
        exit(EXIT_FAILURE);
    }
    // Collect every header field.
    // Whether the first one is a cell name or only a label for the gene-ID column
    // is decided below, once the number of fields on a data row is known.
    while (token)
    {
        std::string name(token);
        std::size_t pos = name.find('\r');
        if (pos != std::string::npos)
        {
            name.erase(pos, 1);
        }
        pos = name.find('\n');
        if (pos != std::string::npos)
        {
            name.erase(pos, 1);
        }
        cell_names_c.push_back(name);
        token = strtok_r(NULL, "\t\r\n", &saveptr);
    }

    // PASS 1: Sequential scan to record all line offsets
    std::vector<long long> line_offsets;
    std::vector<long long> line_numbers; // The 1-based line of the file of every data row, for error messages.
    long long line_number = 1;           // The header was line 1.
    int num_fields_first_row = -1;
    num_input_rows = 0;

    while (true)
    {
        long long row_offset = reader.tellg();
        line = reader.getline();
        if (line == nullptr)
        {
            break;
        }
        ++line_number;
        if (!line || line[0] == '\0' || line[0] == '\n')
        {
            continue;
        }
        else
        {
            if (num_fields_first_row < 0)
            {
                // Count the fields the same way the rows are tokenized below.
                std::vector<char> row_copy(line, line + strlen(line) + 1);
                char *count_saveptr = nullptr;
                char *count_token = strtok_r(row_copy.data(), "\t\r\n", &count_saveptr);
                num_fields_first_row = 0;
                while (count_token)
                {
                    ++num_fields_first_row;
                    count_token = strtok_r(NULL, "\t\r\n", &count_saveptr);
                }
            }
            line_offsets.push_back(row_offset);
            line_numbers.push_back(line_number);
            ++num_input_rows;
        }
    }
    // A gzip file that was cut off ends the loop above as the end of a complete file does.
    if (reader.read_failed())
    {
        fprintf(stderr, "Error: reading %s failed after line %lld: the file is damaged or incomplete\n", in_file.c_str(), line_number);
        exit(EXIT_FAILURE);
    }
    reader.close();

    // A data row holds one gene-ID field followed by one value per cell.
    // Headers come in two flavours: with a label for the gene-ID column (as many
    // fields as a data row) or without one (one field fewer, as written by
    // pandas.DataFrame.to_csv).
    // Only in the first case is the leading header field not a cell name.
    if (num_fields_first_row < 0 || static_cast<int>(cell_names_c.size()) == num_fields_first_row)
    {
        cell_names_c.erase(cell_names_c.begin());
    }
    else if (static_cast<int>(cell_names_c.size()) + 1 != num_fields_first_row)
    {
        fprintf(stderr, "Error: header line has %d fields but the first data row has %d in %s\n",
                static_cast<int>(cell_names_c.size()), num_fields_first_row, in_file.c_str());
        exit(EXIT_FAILURE);
    }
    num_cells = static_cast<int>(cell_names_c.size());

    // No cell columns at all means the tab characters are missing, which is what a
    // comma- or space-separated file looks like to this parser.
    if (num_cells == 0)
    {
        fprintf(stderr, "Error: no cell columns found in %s. Sanity only reads tab-separated input; "
                        "convert comma- or space-separated files to TSV first.\n", in_file.c_str());
        exit(EXIT_FAILURE);
    }

    if (num_input_rows == 0)
    {
        num_genes = 0;
        cell_totals_c.assign(static_cast<std::size_t>(num_cells), 0.0);
        gene_totals_g.clear();
        gene_names_g.clear();
        tsv_offsets_g.clear();
        return;
    }

    // PASS 2: Parallel processing of rows
    // The input_* vectors run over all input rows (genes) or cells, before genes without counts are dropped.
    std::vector<std::string> input_gene_names_g(num_input_rows);
    std::vector<double> input_gene_totals_g(num_input_rows, 0.0); // N_g of every input row (SI Eq. 15).
    std::vector<char> is_expressed(num_input_rows, 0);
    std::vector<double> input_cell_totals_c(static_cast<size_t>(num_cells), 0.0); // N_c of every cell (SI Eq. 9).
    std::atomic<bool> parse_error(false);
    std::string parse_error_msg;

    // The cell totals N_c are summed in input-row order, whatever the number of threads. The counts may be
    // non-integer, and floating-point addition is not associative, so summing per-thread partial totals and merging
    // them in thread-arrival order made N_c (and with it every gene's fit) differ in the last bits from run to run.
    // Each thread parses its rows into a buffer in parallel; only the addition into N_c runs in the ordered block.
    #pragma omp parallel num_threads(num_threads)
    {
        std::vector<double> row_values_c(static_cast<size_t>(num_cells), 0.0); // n_gc of the row this thread parsed.

        // Each thread opens its own FileReader instance once and reuses it
        FileReader thread_reader(in_file);
        char *thread_line = nullptr;
        char *thread_line_copy = nullptr;
        char *thread_token = nullptr;
        if (!thread_reader.is_open())
        {
            #pragma omp critical
            {
                fprintf(stderr, "Error: Thread cannot open file %s\n", in_file.c_str());
            }
        }

        // Chunks of one row keep the threads interleaved, so the ordered block below does not serialise the parsing.
        #pragma omp for schedule(static, 1) ordered
        for (int row_idx = 0; row_idx < num_input_rows; ++row_idx)
        {
            // Every iteration reaches the ordered block exactly once; row_parsed says whether to add the row.
            bool row_parsed = false;
            if (!parse_error.load() && thread_reader.is_open())
            {
                char *thread_saveptr = nullptr;
                // Seek to the line offset
                thread_reader.seekg(line_offsets[row_idx]);
                thread_line = thread_reader.getline();
                if (thread_line != nullptr)
                {
                    thread_line_copy = new char[static_cast<std::size_t>(strlen(thread_line) + 1)];
                    std::strncpy(thread_line_copy, thread_line, static_cast<std::size_t>(strlen(thread_line) + 1));
                    thread_line_copy[strlen(thread_line)] = '\0';
                    thread_token = strtok_r(thread_line_copy, "\t\r\n", &thread_saveptr);
                }
                if (thread_line != nullptr && thread_token != NULL)
                {
                    std::string gene_id(thread_token);
                    std::size_t pos = gene_id.find('\r');
                    if (pos != std::string::npos)
                    {
                        gene_id.erase(pos, 1);
                    }
                    pos = gene_id.find('\n');
                    if (pos != std::string::npos)
                    {
                        gene_id.erase(pos, 1);
                    }

                    double row_sum = 0.0;
                    bool row_parse_failed = false;
                    for (int c = 0; c < num_cells; ++c)
                    {
                        thread_token = strtok_r(NULL, "\t\r\n", &thread_saveptr);
                        double value = 0.0;
                        if (thread_token != NULL && parse_count_field(thread_token, value))
                        {
                            row_sum += value; /**total count this gene**/
                            row_values_c[static_cast<std::size_t>(c)] = value;
                        }
                        else
                        {
                            #pragma omp critical
                            {
                                if (!parse_error.load())
                                {
                                    parse_error = true;
                                    const std::string where = "on line " + std::to_string(line_numbers[row_idx]) + " of " + in_file + " (gene " + gene_id + ")";
                                    if (thread_token == NULL)
                                    {
                                        parse_error_msg = "Error: not enough fields " + where + ": " + std::to_string(c) + " counts for " + std::to_string(num_cells) + " cells";
                                    }
                                    else
                                    {
                                        parse_error_msg = "Error: the count " + where + ", column " + std::to_string(c + 2) + " (cell " + cell_names_c[static_cast<std::size_t>(c)] +
                                                          ") is not a finite number of at least 0: '" + std::string(thread_token) + "'";
                                    }
                                }
                            }
                            row_parse_failed = true;
                            break;
                        }
                    }
                    // Mirror of the check above: a row with more values than cells means the
                    // file does not match the header, so do not silently drop the extra ones.
                    if (!row_parse_failed && strtok_r(NULL, "\t\r\n", &thread_saveptr) != NULL)
                    {
                        #pragma omp critical
                        {
                            if (!parse_error.load())
                            {
                                parse_error = true;
                                parse_error_msg = "Error: too many fields on line " + std::to_string(line_numbers[row_idx]) + " of " + in_file + " (gene " + gene_id + "): more than " + std::to_string(num_cells) + " counts";
                            }
                        }
                        row_parse_failed = true;
                    }
                    if (!row_parse_failed)
                    {
                        row_parsed = true;
                        // Record gene if total count is greater than 0
                        if (row_sum > 0.0)
                        {
                            is_expressed[row_idx] = 1;
                            input_gene_totals_g[row_idx] = row_sum;
                            input_gene_names_g[row_idx] = gene_id;
                        }
                    }
                }
                delete[] thread_line_copy;
                thread_line_copy = nullptr;
            }

            #pragma omp ordered
            {
                if (row_parsed)
                {
                    for (std::size_t c = 0; c < static_cast<std::size_t>(num_cells); ++c)
                    {
                        input_cell_totals_c[c] += row_values_c[c];
                    }
                }
            }
        }

        // Close thread's FileReader
        thread_reader.close();
    }

    // PASS 3: Build final results (only expressed genes)
    if (parse_error.load())
    {
        fprintf(stderr, "%s\n", parse_error_msg.c_str());
        exit(EXIT_FAILURE);
    }

    gene_names_g.clear();
    tsv_offsets_g.clear();
    std::vector<double> kept_gene_totals_g; // N_g of the genes with at least one count.
    num_genes = 0;

    for (int row_idx = 0; row_idx < num_input_rows; ++row_idx)
    {
        if (is_expressed[row_idx])
        {
            ++num_genes;
            tsv_offsets_g.push_back(static_cast<std::streampos>(line_offsets[row_idx]));
            kept_gene_totals_g.push_back(input_gene_totals_g[row_idx]);
            gene_names_g.push_back(input_gene_names_g[row_idx]);
        }
    }

    // Assign results to output vectors
    cell_totals_c.assign(input_cell_totals_c.begin(), input_cell_totals_c.end());
    gene_totals_g.assign(kept_gene_totals_g.begin(), kept_gene_totals_g.end());
}

// Stops Sanity with a message that names the file and the line of an invalid MTX input.
[[noreturn]] static void mtx_input_error(const std::string &in_file, long long line_number, const std::string &message)
{
    fprintf(stderr, "Error on line %lld of MTX file %s: %s\n", line_number, in_file.c_str(), message.c_str());
    exit(EXIT_FAILURE);
}

// Checks the first line of an MTX file, the banner "%%MatrixMarket matrix coordinate <integer|real> general"
// (case does not matter). Returns an empty string for a banner of a file that Sanity can read, and what is wrong
// with it otherwise. Sanity reads one count per entry of a full matrix, so "pattern" (no values), "complex" and
// the symmetric forms, of which only one triangle is in the file, are refused instead of misread.
static std::string mtx_banner_error(const char *line)
{
    std::vector<std::string> words;
    std::string word;
    for (const char *cursor = line;; ++cursor)
    {
        if (*cursor == '\0' || *cursor == ' ' || *cursor == '\t' || *cursor == '\r' || *cursor == '\n')
        {
            if (!word.empty())
            {
                words.push_back(word);
                word.clear();
            }
            if (*cursor == '\0')
            {
                break;
            }
        }
        else
        {
            word.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*cursor))));
        }
    }
    const std::string expected = "expected \"%%MatrixMarket matrix coordinate integer general\" (or \"real\" instead of \"integer\")";
    if (words.empty() || words[0] != "%%matrixmarket")
    {
        return "the file does not start with an MTX banner; " + expected;
    }
    if (words.size() != 5)
    {
        return "the MTX banner has " + std::to_string(words.size()) + " words instead of 5; " + expected;
    }
    if (words[1] != "matrix" || words[2] != "coordinate")
    {
        return "only the MTX coordinate format of a matrix is supported, not \"" + words[1] + " " + words[2] + "\"; " + expected;
    }
    if (words[3] != "integer" && words[3] != "real")
    {
        return "the MTX field \"" + words[3] + "\" holds no counts; " + expected;
    }
    if (words[4] != "general")
    {
        return "the MTX symmetry \"" + words[4] + "\" is not supported, since only part of such a matrix is in the file; " + expected;
    }
    return "";
}

// What the serial scan of an MTX file found out about the order of its entries.
struct MtxScan
{
    bool sorted_by_row = true;         // Whether no entry has a lower row than the entry before it.
    int unsorted_row = -1;             // If not: the (0-based) row of the first entry that is out of order,
    int unsorted_previous_row = -1;    // and the row of the entry before it.
    long long first_entry_offset = -1; // Position in the file of the first line after the line with the dimensions.
    long long header_entries = -1;     // The number of entries that the header announces.
    long long num_entries = 0;         // The number of entries that were read.
};

// Scans the MTX file once, in a single thread. If the file is not sorted by row, the offsets in mtx_rows_g are not
// usable: the caller then has to sort the entries, for which mtx_rows_g does hold the number of entries of each gene.
static MtxScan index_mtx_counts_serial(std::string in_file, int &num_input_rows, int &num_genes, int &num_cells, std::map<int, int> &row_to_gene, std::vector<RowBlock> &mtx_rows_g, std::vector<double> &cell_totals_c, std::vector<double> &gene_totals_g)
{
    MtxScan scan;

    FileReader reader(in_file);
    if (!reader.is_open())
    {
        fprintf(stderr, "Cannot open input file %s\n", in_file.c_str());
        exit(EXIT_FAILURE);
    }

    // The first line with text must be the banner, and the first line after it that is not a comment the dimensions.
    char *line_buffer = nullptr;
    char *token = NULL;
    long long line_number = 0; // 1-based line of the file that was read last.

    while (true)
    {
        line_buffer = reader.getline();
        if (line_buffer == nullptr)
        {
            fprintf(stderr, "Error: no MTX banner found in %s: the file is empty or cannot be read\n", in_file.c_str());
            exit(EXIT_FAILURE);
        }
        ++line_number;
        if (line_buffer[0] != '\0')
        {
            break;
        }
    }
    const std::string banner_error = mtx_banner_error(line_buffer);
    if (!banner_error.empty())
    {
        mtx_input_error(in_file, line_number, banner_error);
    }

    // Read header: first non-comment line contains N_rows C and, optionally, the number of entries
    while (true)
    {
        line_buffer = reader.getline();
        if (line_buffer == nullptr)
        {
            fprintf(stderr, "Error: no line with the dimensions found in MTX file %s\n", in_file.c_str());
            exit(EXIT_FAILURE);
        }
        ++line_number;

        if (line_buffer[0] == '\0' || line_buffer[0] == '\n' || line_buffer[0] == '%')
        {
            continue;
        }
        else
        {
            long long rows = 0, columns = 0;
            token = strtok(line_buffer, " \t\r\n");
            // Highest number of genes expressed and not
            if (token == NULL || !parse_index_field(token, rows) || rows > INT_MAX)
            {
                mtx_input_error(in_file, line_number, "the number of rows (genes) on the line with the dimensions is not a positive integer: '" + std::string(token ? token : "") + "'");
            }
            token = strtok(NULL, " \t\r\n");
            // Number of cells
            if (token == NULL || !parse_index_field(token, columns) || columns > INT_MAX)
            {
                mtx_input_error(in_file, line_number, "the number of columns (cells) on the line with the dimensions is missing or not a positive integer: '" + std::string(token ? token : "") + "'");
            }
            num_input_rows = static_cast<int>(rows);
            num_cells = static_cast<int>(columns);
            // Number of entries
            token = strtok(NULL, " \t\r\n");
            if (token == NULL || !parse_index_field(token, scan.header_entries, 0))
            {
                mtx_input_error(in_file, line_number, "the number of entries on the line with the dimensions is missing or not an integer: '" + std::string(token ? token : "") + "'");
            }
            if (strtok(NULL, " \t\r\n") != NULL)
            {
                mtx_input_error(in_file, line_number, "the line with the dimensions has more than three fields");
            }
            scan.first_entry_offset = reader.tellg();
            break;
        }
    }

    // Prepare accumulators
    std::vector<char> expressed_genes(num_input_rows, 0);
    std::vector<RowBlock> row_blocks_tmp(num_input_rows);
    std::vector<double> input_gene_totals_g(num_input_rows, 0.0); // N_g of every input row (SI Eq. 15).
    std::vector<double> input_cell_totals_c(static_cast<std::size_t>(num_cells), 0.0); // N_c of every cell (SI Eq. 9).
    for (int g = 0; g < num_input_rows; ++g)
    {
        row_blocks_tmp[g].offset = -1;
        row_blocks_tmp[g].nnz = 0;
    }

    // Ensure file sorted by row index
    int last_row_index = -1; // zero-based
    num_genes = 0;
    int row_index, cell_index; // 0-based gene (row) and cell (column) of the current MTX entry.
    double count;
    while (true)
    {
        long long offset = reader.tellg();
        line_buffer = reader.getline();
        if (line_buffer == nullptr)
        {
            break;
        }
        ++line_number;
        if (line_buffer[0] == '\0' || line_buffer[0] == '\n' || line_buffer[0] == '%')
        {
            continue;
        }

        // Read values gene idx and add as expressed
        token = strtok(line_buffer, " \t\r\n");
        if (token == NULL)
        {
            continue;
        }
        long long row_number = 0, cell_number = 0; // 1-based, as in the file.
        if (!parse_index_field(token, row_number))
        {
            mtx_input_error(in_file, line_number, "the row (gene) index is not a positive integer: '" + std::string(token) + "'");
        }
        if (row_number > num_input_rows)
        {
            mtx_input_error(in_file, line_number, "the row (gene) index " + std::to_string(row_number) + " is above the " + std::to_string(num_input_rows) + " rows of the dimensions");
        }
        row_index = static_cast<int>(row_number - 1);

        token = strtok(NULL, " \t\r\n");
        if (token == NULL)
        {
            mtx_input_error(in_file, line_number, "the entry has no column (cell) index");
        }
        if (!parse_index_field(token, cell_number))
        {
            mtx_input_error(in_file, line_number, "the column (cell) index is not a positive integer: '" + std::string(token) + "'");
        }
        if (cell_number > num_cells)
        {
            mtx_input_error(in_file, line_number, "the column (cell) index " + std::to_string(cell_number) + " is above the " + std::to_string(num_cells) + " columns of the dimensions");
        }
        cell_index = static_cast<int>(cell_number - 1);

        token = strtok(NULL, " \t\r\n");
        if (token == NULL)
        {
            mtx_input_error(in_file, line_number, "the entry has no count");
        }
        if (!parse_count_field(token, count))
        {
            mtx_input_error(in_file, line_number, "the count is not a finite number of at least 0: '" + std::string(token) + "'");
        }
        if (strtok(NULL, " \t\r\n") != NULL)
        {
            mtx_input_error(in_file, line_number, "the entry has more than three fields");
        }

        // Sorted-by-row check: smaller row index cannot follow larger. The scan goes on if it does, since the
        // caller needs the number of entries of every gene to sort them.
        if (last_row_index > row_index && scan.sorted_by_row)
        {
            scan.sorted_by_row = false;
            scan.unsorted_row = row_index;
            scan.unsorted_previous_row = last_row_index;
        }
        last_row_index = row_index;
        scan.num_entries++;

        if (!expressed_genes[row_index])
        {
            expressed_genes[row_index] = 1;
            num_genes++;
            row_blocks_tmp[row_index].offset = offset;
            row_blocks_tmp[row_index].nnz = 1;
            row_blocks_tmp[row_index].row_index = row_index;
        }
        else
        {
            row_blocks_tmp[row_index].nnz += 1;
        }
        input_gene_totals_g[row_index] += count;
        input_cell_totals_c[static_cast<std::size_t>(cell_index)] += count;
    }
    // A gzip file that was cut off ends the loop above as the end of a complete file does.
    if (reader.read_failed())
    {
        fprintf(stderr, "Error: reading MTX file %s failed after line %lld: the file is damaged or incomplete\n", in_file.c_str(), line_number);
        exit(EXIT_FAILURE);
    }
    reader.close();
    // A file with fewer or more entries than its header announces is incomplete or damaged, whatever its order.
    if (scan.header_entries != scan.num_entries)
    {
        fprintf(stderr, "Error: MTX file %s holds %lld entries, while its header announces %lld\n", in_file.c_str(), scan.num_entries, scan.header_entries);
        exit(EXIT_FAILURE);
    }

    // Build gene_idx map, mtx_rows blocks and totals n (only for non-zero genes)
    mtx_rows_g.clear();
    mtx_rows_g.resize(num_genes);
    gene_totals_g.assign(static_cast<std::size_t>(num_genes), 0.0);
    int next_gene = 0; // Index of the next kept gene.
    for (int g = 0; g < num_input_rows; ++g)
    {
        if (expressed_genes[g])
        {
            row_to_gene[g] = next_gene;
            mtx_rows_g[next_gene] = row_blocks_tmp[g];
            gene_totals_g[static_cast<std::size_t>(next_gene)] = input_gene_totals_g[g];
            next_gene++;
        }
        else
        {
            row_to_gene[g] = -1;
        }
    }
    cell_totals_c.assign(input_cell_totals_c.begin(), input_cell_totals_c.end());
    return scan;
}

void index_mtx_counts(std::string in_file, int &num_input_rows, int &num_genes, int &num_cells, std::map<int, int> &row_to_gene,
                 std::vector<RowBlock> &mtx_rows_g, std::vector<double> &cell_totals_c, std::vector<double> &gene_totals_g,
                 int num_threads, const MtxSortSettings &sort_settings,
                 std::shared_ptr<const sanity::GeneSortedEntries> &sorted_entries)
{
    const auto started = std::chrono::steady_clock::now();
    sorted_entries.reset();
    const bool gzip_input = in_file.size() >= 3 && in_file.substr(in_file.size() - 3) == ".gz";
    bool fast_complete = false;
    std::string fast_failure; // What the parallel reader found wrong with the input, if anything.
    int actual_threads = 1;
    if (!gzip_input)
    {
        fprintf(stdout, "Indexing MTX input with up to %d threads (bounded buffers, no index cache)\n", num_threads);
        fflush(stdout);
        try
        {
            fast_mtx::index(in_file, num_threads, num_input_rows, num_genes, num_cells, row_to_gene, mtx_rows_g, cell_totals_c, gene_totals_g, actual_threads);
            fast_complete = true;
        }
        catch (const fast_mtx::Unsupported &reason)
        {
            fprintf(stdout, "Using existing MTX reader: %s; restarting input scan\n", reason.what());
            fflush(stdout);
        }
        catch (const std::exception &failure)
        {
            // The parallel reader does not know on which line it is. The serial scan below applies the same rules
            // and stops with the line of the first error.
            fast_failure = failure.what();
        }
    }
    else
    {
        fprintf(stdout, "Using existing MTX reader: gzip input\n");
        fflush(stdout);
    }
    if (!fast_complete)
    {
        const MtxScan scan = index_mtx_counts_serial(in_file, num_input_rows, num_genes, num_cells, row_to_gene, mtx_rows_g, cell_totals_c, gene_totals_g);
        if (!fast_failure.empty())
        {
            fprintf(stderr, "Error reading MTX input %s: %s\n", in_file.c_str(), fast_failure.c_str());
            exit(EXIT_FAILURE);
        }
        actual_threads = 1;
        if (!scan.sorted_by_row)
        {
            // Sanity reads the entries of one gene at a time, so they have to be contiguous. Here they are not, so
            // they are first sorted by gene into a temporary file, using a fixed amount of memory.
            const auto sort_started = std::chrono::steady_clock::now();
            // The temporary file takes 16 bytes per entry while it is sorted, and 12 bytes per entry after that.
            const double megabytes_per_byte = static_cast<double>(scan.num_entries) / (1024.0 * 1024.0);
            fprintf(stdout, "MTX input is not sorted by row (gene): row %d appears after row %d. Sorting its %lld entries into a temporary file in %s, which takes %.1f MB while sorting and %.1f MB after that, and is removed when Sanity ends\n",
                    scan.unsorted_row + 1, scan.unsorted_previous_row + 1, scan.num_entries, sort_settings.scratch_folder.c_str(),
                    16 * megabytes_per_byte, sizeof(sanity::SortedEntry) * megabytes_per_byte);
            fflush(stdout);
            try
            {
                sorted_entries = std::make_shared<const sanity::GeneSortedEntries>(in_file, scan.first_entry_offset, num_input_rows, num_cells, sort_settings, mtx_rows_g, cell_totals_c, gene_totals_g);
            }
            catch (const std::exception &failure)
            {
                fprintf(stderr, "Error sorting MTX input %s: %s\n", in_file.c_str(), failure.what());
                exit(EXIT_FAILURE);
            }
            fprintf(stdout, "MTX sorting complete: seconds=%.6f\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - sort_started).count());
            fflush(stdout);
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    fprintf(stdout, "MTX indexing complete: reader=%s threads=%d genes=%d cells=%d seconds=%.6f\n",
            fast_complete ? "fast" : "existing", actual_threads, num_genes, num_cells, seconds);
    fflush(stdout);
}

std::vector<std::string> Read_CellNames(const std::string &filename)
{
    std::vector<std::string> cell_names_c;
    if (filename == "none" || filename.empty())
    {
        return cell_names_c;
    }
    FileReader reader(filename);
    if (!reader.is_open())
    {
        fprintf(stderr, "Cannot open input file %s\n", filename.c_str());
        exit(EXIT_FAILURE);
    }
    char *line = nullptr;
    while ((line = reader.getline()) != nullptr)
    {
        cell_names_c.push_back(std::string(line));
    }
    return cell_names_c;
}

std::vector<std::string> Read_GeneNames(const std::string &filename,
                                        const std::map<int, int> &row_to_gene,
                                        const int num_genes)
{
    std::vector<std::string> gene_names_g;
    if (filename == "none" || filename.empty())
    {
        return gene_names_g;
    }
    FileReader reader(filename);
    if (!reader.is_open())
    {
        fprintf(stderr, "Cannot open input file %s\n", filename.c_str());
        exit(EXIT_FAILURE);
    }
    char *line = nullptr;
    int gene_index = 0;
    while ((line = reader.getline()) != nullptr)
    {
        // Only add gene if its index in gene_idx is not -1
        auto it = row_to_gene.find(gene_index);
        if (it != row_to_gene.end() && it->second != -1)
        {
            gene_names_g.push_back(std::string(line));
        }
        gene_index++;
    }
    // Check that the length of gene_names equals G
    if (static_cast<int>(gene_names_g.size()) != num_genes)
    {
        fprintf(stderr, "Error: Number of gene names (%d) does not match expected G (%d)\n",
                static_cast<int>(gene_names_g.size()), num_genes);
        exit(EXIT_FAILURE);
    }
    return gene_names_g;
}
