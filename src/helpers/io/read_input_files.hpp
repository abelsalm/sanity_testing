#ifndef SANITY_READ_INPUT_FILES_HPP
#define SANITY_READ_INPUT_FILES_HPP

#include <cstddef>
#include <cstdio>
#include <ios>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <zlib.h>


namespace sanity
{
class GeneSortedEntries; // See gene_sorted_entries.hpp.
}

// How index_mtx_counts sorts an MTX file whose entries are not sorted by gene.
struct MtxSortSettings
{
    std::string scratch_folder = ".";            // The folder in which the temporary file with the sorted entries is made.
    std::size_t chunk_entries = 8 * 1024 * 1024; // Entries held in memory at a time while sorting, at 32 bytes each.
};

struct RowBlock
{
    long long offset;
    std::size_t nnz;
    int row_index; // 0-based row index in the mtx file, which differs from the position in
                   // mtx_rows_g because zero-count genes are dropped when that vector is built
    RowBlock() : offset(-1), nnz(0), row_index(-1) {}
};

// Wrapper class for transparent gzip/plain file reading
class FileReader
{
private:
    gzFile gz_fp;
    FILE *plain_fp;
    std::vector<char> plain_buffer;
    bool is_gzipped;
    bool is_open_flag;
    std::string filename;
    std::size_t max_line_length;
    char *line_buffer;

public:
    FileReader();
    explicit FileReader(const std::string &fname);
    ~FileReader();

    bool open(const std::string &fname);
    bool is_open() const;
    char *getline();
    long long tellg();
    bool seekg(long long offset);
    void close();
    bool gzipped() const;
    // Whether reading stopped at an error instead of at the end of the file, as it does in a gzip file that was cut off.
    // getline returns nullptr in both cases.
    bool read_failed();
};

// Strict conversions of one field of an input file. They return false, and leave `value` alone, unless the whole
// field is such a number; spaces around it are ignored. Every reader of indices and counts uses the same rules
// (these functions, or the cursor-based ones of fast_mtx_reader.hpp and gene_sorted_entries.cpp), so that a file is
// accepted or rejected whatever reader it goes through.
// A count: a finite number that is not negative, in decimal or scientific notation. Counts need not be integers.
bool parse_count_field(std::string_view field, double &value);
// A 1-based index of a row or a column, or a dimension: an integer of at least `minimum`.
bool parse_index_field(std::string_view field, long long &value, long long minimum = 1);

// "SI" in the comments is the Supplementary Information of Breda, Zavolan & van Nimwegen, Nat. Biotechnol. 2021.
// Index letters at the end of a name give what an array runs over: g = genes, c = cells.
// Both index functions scan the input once and return:
//   num_input_rows: the number of genes (rows) in the input, including genes without counts.
//   num_genes: G, the number of genes with at least one count; only these are kept.
//   num_cells: C, the number of cells.
//   cell_totals_c: N_c, the total counts of each cell (SI Eq. 9).
//   gene_totals_g: N_g, the total counts of each kept gene (SI Eq. 15).

// For UMI count matrix
// tsv_offsets_g holds the file position of the row of each kept gene.
void index_tsv_counts(std::string in_file,
                      int &num_input_rows,
                      int &num_genes,
                      int &num_cells,
                      std::vector<std::streampos> &tsv_offsets_g,
                      std::vector<double> &cell_totals_c,
                      std::vector<double> &gene_totals_g,
                      std::vector<std::string> &cell_names_c,
                      std::vector<std::string> &gene_names_g,
                      int num_threads);

// For mtx file
// row_to_gene maps each (0-based) MTX row to the index of its gene among the kept genes, or -1 if the row has no counts.
// mtx_rows_g holds the position and size of the entries of each kept gene.
// The entries of a gene must be contiguous for Sanity to read them. If the file is not sorted by gene, its entries are
// sorted into a temporary file (see gene_sorted_entries.hpp): sorted_entries then holds that file and the offsets in
// mtx_rows_g refer to it. For a file that is sorted by gene, sorted_entries is left empty and the offsets refer to
// the MTX file itself.
void index_mtx_counts(std::string in_file,
                      int &num_input_rows,
                      int &num_genes,
                      int &num_cells,
                      std::map<int, int> &row_to_gene,
                      std::vector<RowBlock> &mtx_rows_g,
                      std::vector<double> &cell_totals_c,
                      std::vector<double> &gene_totals_g,
                      int num_threads,
                      const MtxSortSettings &sort_settings,
                      std::shared_ptr<const sanity::GeneSortedEntries> &sorted_entries);

std::vector<std::string> Read_CellNames(const std::string &filename);

std::vector<std::string> Read_GeneNames(const std::string &filename,
                                        const std::map<int, int> &row_to_gene,
                                        const int num_genes);

#endif
