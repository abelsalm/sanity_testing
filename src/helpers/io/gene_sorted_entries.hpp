#ifndef SANITY_GENE_SORTED_ENTRIES_HPP
#define SANITY_GENE_SORTED_ENTRIES_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "helpers/io/read_input_files.hpp"

namespace sanity
{

// One entry of the temporary file: the cell (0-based MTX column) and the count of a gene in that cell.
#pragma pack(push, 1)
struct SortedEntry
{
    std::int32_t cell;
    double count;
};
#pragma pack(pop)
static_assert(sizeof(SortedEntry) == 12, "SortedEntry must be 12 bytes on disk");

// The entries of an MTX file that is not sorted by gene, rewritten into a temporary binary file in which the
// entries of every gene are contiguous. Sanity reads the counts of one gene at a time, so it needs them together.
//
// The input is scanned twice. The first scan, done by the caller, counts the entries of every gene, which fixes
// where each gene's entries go. The genes are then divided into bins of consecutive genes whose entries together
// fit in one chunk of a fixed number of entries, and the file is written in two steps:
//   1. The second scan reads the input a chunk at a time, and writes the entries of each chunk to the bins of
//      their genes.
//   2. Bin by bin, the entries are read back, grouped by gene in memory, and written to their final place.
// So only one chunk is in memory at a time, however large the input is, and the file is written in large pieces
// instead of entry by entry. Within a gene the entries keep the order they have in the input.
//
// The temporary file takes 16 bytes per entry during step 1 and 12 bytes per entry when it is finished. It is
// unlinked as soon as it is created, so that it disappears when Sanity ends, however it ends.
class GeneSortedEntries
{
public:
    // Sorts the entries of `in_file`, which start at `first_entry_offset`, into a temporary file in
    // `settings.scratch_folder`.
    //   blocks_g: for every kept gene its MTX row (row_index) and its number of entries (nnz), as counted in the
    //             first scan. Its offsets are set to where the gene's entries start in the temporary file.
    //   cell_totals_c, gene_totals_g: N_c and N_g, summed over the entries in the order of the temporary file.
    //             They are thus the totals that the same input gives when it is sorted by gene beforehand.
    // Throws std::runtime_error if the input is malformed or the temporary file cannot be written.
    GeneSortedEntries(const std::string &in_file, long long first_entry_offset, int num_input_rows, int num_cells,
                      const MtxSortSettings &settings, std::vector<RowBlock> &blocks_g,
                      std::vector<double> &cell_totals_c, std::vector<double> &gene_totals_g);
    ~GeneSortedEntries();
    GeneSortedEntries(const GeneSortedEntries &) = delete;
    GeneSortedEntries &operator=(const GeneSortedEntries &) = delete;

    // Reads `num_entries` entries that start at byte `offset` of the temporary file, the offset of a RowBlock.
    // Several threads may call this at the same time.
    void read(long long offset, std::size_t num_entries, SortedEntry *destination) const;

    // Size of the temporary file.
    std::uint64_t size_in_bytes() const { return num_bytes; }

private:
    int descriptor = -1;
    std::uint64_t num_bytes = 0;
};

} // namespace sanity

#endif
