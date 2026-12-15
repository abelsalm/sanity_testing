#include "helpers/io/gene_sorted_entries.hpp"
#include "helpers/io/parse_double.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifndef _WIN32
#include <stdlib.h>
#include <unistd.h>
#endif

namespace sanity
{
namespace
{

// One entry of the input with the gene it belongs to, as it is held in memory and as it is in the temporary file
// until the entries are grouped by gene.
struct ParsedEntry
{
    std::int32_t gene; // Index among the kept genes.
    std::int32_t cell;
    double count;
};
static_assert(sizeof(ParsedEntry) == 16, "ParsedEntry must be 16 bytes on disk");

bool is_blank(char value) { return value == ' ' || value == '\t' || value == '\r' || value == '\n'; }

// Returns the next whitespace-separated field of `cursor` as [beginning, ending), and moves `cursor` past it.
void next_field(const char *&cursor, const char *&beginning, const char *&ending)
{
    while (is_blank(*cursor))
        ++cursor;
    beginning = cursor;
    while (*cursor != '\0' && !is_blank(*cursor))
        ++cursor;
    ending = cursor;
    if (beginning == ending)
        throw std::runtime_error("Missing field in MTX entry");
}

// A 1-based MTX row or column, returned 0-based.
long long parse_index(const char *&cursor)
{
    const char *beginning, *ending;
    next_field(cursor, beginning, ending);
    if (*beginning == '+')
        ++beginning;
    long long value = 0;
    const auto parsed = std::from_chars(beginning, ending, value);
    if (parsed.ec != std::errc{} || parsed.ptr != ending || value <= 0)
        throw std::runtime_error("Invalid MTX index");
    return value - 1;
}

// A count; the same conversion as the reader of sorted MTX files uses (see dense_row_reader.cpp).
double parse_count(const char *&cursor)
{
    const char *beginning, *ending;
    next_field(cursor, beginning, ending);
    if (*beginning == '+')
        ++beginning;
    std::uint64_t integer = 0;
    const auto integral = std::from_chars(beginning, ending, integer);
    double value = 0;
    if (integral.ec == std::errc{} && integral.ptr == ending && integer <= (std::uint64_t{1} << 53))
    {
        value = static_cast<double>(integer);
    }
    else
    {
        if (!parse_double(beginning, ending, value))
            throw std::runtime_error("Invalid MTX count");
    }
    if (!std::isfinite(value) || value < 0)
        throw std::runtime_error("MTX counts must be finite and nonnegative");
    return value;
}

#ifndef _WIN32
void write_fully(int descriptor, const void *data, std::size_t num_bytes, long long offset)
{
    const char *cursor = static_cast<const char *>(data);
    while (num_bytes > 0)
    {
        const ssize_t written = pwrite(descriptor, cursor, num_bytes, static_cast<off_t>(offset));
        if (written < 0 && errno == EINTR)
            continue;
        if (written <= 0)
            throw std::runtime_error(std::string("Cannot write the temporary file with the sorted MTX entries: ") +
                                     (written < 0 ? std::strerror(errno) : "no bytes written") +
                                     ". Is there enough free space?");
        cursor += written;
        offset += written;
        num_bytes -= static_cast<std::size_t>(written);
    }
}

void read_fully(int descriptor, void *data, std::size_t num_bytes, long long offset)
{
    char *cursor = static_cast<char *>(data);
    while (num_bytes > 0)
    {
        const ssize_t received = pread(descriptor, cursor, num_bytes, static_cast<off_t>(offset));
        if (received < 0 && errno == EINTR)
            continue;
        if (received <= 0)
            throw std::runtime_error("Cannot read the temporary file with the sorted MTX entries");
        cursor += received;
        offset += received;
        num_bytes -= static_cast<std::size_t>(received);
    }
}
#endif

} // namespace

#ifdef _WIN32

GeneSortedEntries::GeneSortedEntries(const std::string &, long long, int, int, const MtxSortSettings &,
                                     std::vector<RowBlock> &, std::vector<double> &, std::vector<double> &)
{
    throw std::runtime_error("Sorting an MTX file is not supported on Windows; sort it by row first with "
                             "scripts/sort_mtx_by_row.py");
}

GeneSortedEntries::~GeneSortedEntries() = default;

void GeneSortedEntries::read(long long, std::size_t, SortedEntry *) const
{
    throw std::runtime_error("Sorting an MTX file is not supported on Windows");
}

#else

GeneSortedEntries::GeneSortedEntries(const std::string &in_file, long long first_entry_offset, int num_input_rows,
                                     int num_cells, const MtxSortSettings &settings, std::vector<RowBlock> &blocks_g,
                                     std::vector<double> &cell_totals_c, std::vector<double> &gene_totals_g)
{
    if (settings.chunk_entries == 0)
        throw std::runtime_error("The chunk for sorting MTX entries must hold at least one entry");
    const std::size_t num_genes = blocks_g.size();

    // The entries of the genes follow each other in the temporary file, in the order of the genes.
    // first_entry_g[g] is the number of entries before those of gene g.
    std::vector<std::int32_t> gene_of_row(static_cast<std::size_t>(num_input_rows), -1);
    std::vector<std::uint64_t> first_entry_g(num_genes + 1, 0);
    for (std::size_t g = 0; g < num_genes; ++g)
    {
        gene_of_row.at(static_cast<std::size_t>(blocks_g[g].row_index)) = static_cast<std::int32_t>(g);
        blocks_g[g].offset = static_cast<long long>(first_entry_g[g] * sizeof(SortedEntry));
        first_entry_g[g + 1] = first_entry_g[g] + blocks_g[g].nnz;
    }
    const std::uint64_t num_entries = first_entry_g[num_genes];
    num_bytes = num_entries * sizeof(SortedEntry);
    const std::size_t chunk_entries = static_cast<std::size_t>(
        std::min<std::uint64_t>(settings.chunk_entries, std::max<std::uint64_t>(num_entries, 1)));

    // The genes are divided into bins of consecutive genes, with as many genes in a bin as fit in one chunk. A gene
    // with more entries than a chunk holds is a bin on its own. first_gene_b[b] is the first gene of bin b.
    std::vector<std::size_t> first_gene_b{0};
    std::vector<std::int32_t> bin_of_gene(num_genes, 0);
    for (std::size_t g = 0; g < num_genes; ++g)
    {
        const std::uint64_t in_bin = first_entry_g[g] - first_entry_g[first_gene_b.back()];
        if (in_bin > 0 && in_bin + blocks_g[g].nnz > chunk_entries)
            first_gene_b.push_back(g);
        bin_of_gene[g] = static_cast<std::int32_t>(first_gene_b.size() - 1);
    }
    const std::size_t num_bins = first_gene_b.size();
    first_gene_b.push_back(num_genes);

    // Unlinking the file straight away leaves it usable through the descriptor, while it can no longer be left behind.
    std::string path = settings.scratch_folder;
    if (!path.empty() && path.back() != '/')
        path += '/';
    path += "sanity_sorted_mtx_XXXXXX";
    descriptor = mkstemp(path.data());
    if (descriptor < 0)
        throw std::runtime_error("Cannot create a temporary file for the sorted MTX entries in " +
                                 settings.scratch_folder + ": " + std::strerror(errno));
    unlink(path.c_str());

    try
    {
        // Step 1, the second scan of the input: bring the entries of every bin together. The entries are read a chunk
        // at a time. A chunk is grouped by bin in memory and every group is written behind what the file already
        // holds of its bin, so that a chunk is written in a few large pieces. Here an entry takes 16 bytes, since it
        // has to carry its gene: bin b starts at 16 bytes times the number of entries before it.
        {
            std::vector<ParsedEntry> chunk, grouped(chunk_entries);
            chunk.reserve(chunk_entries);
            std::vector<std::uint64_t> written_b(num_bins, 0); // Entries of each bin that are in the file already.
            std::vector<std::size_t> chunk_count_b(num_bins, 0), chunk_position_b(num_bins, 0);
            const auto write_chunk = [&]()
            {
                for (const ParsedEntry &entry : chunk)
                    ++chunk_count_b[static_cast<std::size_t>(bin_of_gene[static_cast<std::size_t>(entry.gene)])];
                std::size_t position = 0;
                for (std::size_t b = 0; b < num_bins; ++b)
                {
                    chunk_position_b[b] = position;
                    position += chunk_count_b[b];
                }
                // Going through the chunk in input order keeps the entries of a bin in that order.
                for (const ParsedEntry &entry : chunk)
                    grouped[chunk_position_b[static_cast<std::size_t>(bin_of_gene[static_cast<std::size_t>(entry.gene)])]++] = entry;
                for (std::size_t b = 0; b < num_bins; ++b)
                {
                    const std::size_t count = chunk_count_b[b];
                    if (count == 0)
                        continue;
                    const std::uint64_t first_entry = first_entry_g[first_gene_b[b]] + written_b[b];
                    write_fully(descriptor, grouped.data() + (chunk_position_b[b] - count), count * sizeof(ParsedEntry),
                                static_cast<long long>(first_entry * sizeof(ParsedEntry)));
                    written_b[b] += count;
                    chunk_count_b[b] = 0;
                }
                chunk.clear();
            };

            FileReader reader(in_file);
            if (!reader.is_open() || !reader.seekg(first_entry_offset))
                throw std::runtime_error("Cannot reopen MTX input " + in_file);
            const std::runtime_error changed("MTX input " + in_file + " changed while it was being sorted");
            std::vector<std::uint64_t> seen_g(num_genes, 0);
            while (const char *line = reader.getline())
            {
                const char *cursor = line;
                while (is_blank(*cursor))
                    ++cursor;
                if (*cursor == '\0' || *cursor == '%')
                    continue;
                const long long row = parse_index(cursor);
                const long long cell = parse_index(cursor);
                const double count = parse_count(cursor);
                while (is_blank(*cursor))
                    ++cursor;
                if (*cursor != '\0')
                    throw std::runtime_error("Unexpected MTX entry fields");
                if (row >= num_input_rows || cell >= num_cells)
                    throw std::runtime_error("MTX index out of range");
                const std::int32_t gene = gene_of_row[static_cast<std::size_t>(row)];
                if (gene < 0 || ++seen_g[static_cast<std::size_t>(gene)] > blocks_g[static_cast<std::size_t>(gene)].nnz)
                    throw changed;
                chunk.push_back(ParsedEntry{gene, static_cast<std::int32_t>(cell), count});
                if (chunk.size() == chunk_entries)
                    write_chunk();
            }
            reader.close();
            write_chunk();
            for (std::size_t g = 0; g < num_genes; ++g)
                if (seen_g[g] != blocks_g[g].nnz)
                    throw changed;
        }

        // Step 2: bin by bin, read the entries of the bin, group them by gene in memory and write them back as the
        // 12 bytes per entry that the file ends up with. This can be done within the one file: the sorted entries of
        // a bin end before the next bin starts, since they take 12 bytes where the unsorted ones took 16.
        // The totals are summed here, over the entries in the order in which they end up in the file. Sums of counts
        // that are not integers depend on the order of the terms in their last bits, and this order is that of an
        // input sorted by gene.
        cell_totals_c.assign(static_cast<std::size_t>(num_cells), 0.0);
        gene_totals_g.assign(num_genes, 0.0);
        std::vector<ParsedEntry> unsorted(chunk_entries);
        std::vector<SortedEntry> sorted(chunk_entries);
        std::vector<std::size_t> position_g;
        for (std::size_t b = 0; b < num_bins; ++b)
        {
            const std::size_t first_gene = first_gene_b[b];
            const std::uint64_t first_entry = first_entry_g[first_gene];
            const std::uint64_t entries_in_bin = first_entry_g[first_gene_b[b + 1]] - first_entry;
            position_g.assign(first_gene_b[b + 1] - first_gene, 0);
            // Only a bin with a single gene can hold more than a chunk; its entries need no grouping, so it is
            // handled a chunk at a time.
            for (std::uint64_t done = 0; done < entries_in_bin; done += chunk_entries)
            {
                const std::size_t count = static_cast<std::size_t>(std::min<std::uint64_t>(chunk_entries, entries_in_bin - done));
                read_fully(descriptor, unsorted.data(), count * sizeof(ParsedEntry),
                           static_cast<long long>((first_entry + done) * sizeof(ParsedEntry)));
                // Where the entries of each gene go within this piece: behind those of the genes before it. (For
                // the later pieces of a bin with a single gene that is the start of the piece.) Going through the
                // piece in the order of the file, which is the order of the input, keeps the entries of a gene in
                // that order.
                for (std::size_t g = first_gene; g < first_gene_b[b + 1]; ++g)
                {
                    const std::uint64_t before_gene = first_entry_g[g] - first_entry;
                    position_g[g - first_gene] = before_gene > done ? static_cast<std::size_t>(before_gene - done) : 0;
                }
                for (std::size_t entry = 0; entry < count; ++entry)
                {
                    const std::size_t g = static_cast<std::size_t>(unsorted[entry].gene);
                    if (g < first_gene || g >= first_gene_b[b + 1] || position_g[g - first_gene] >= count)
                        throw std::runtime_error("The temporary file with the sorted MTX entries is damaged");
                    SortedEntry &target = sorted[position_g[g - first_gene]++];
                    target.cell = unsorted[entry].cell;
                    target.count = unsorted[entry].count;
                }
                std::size_t entry = 0;
                for (std::size_t g = first_gene; g < first_gene_b[b + 1] && entry < count; ++g)
                {
                    const std::uint64_t gene_ending = std::min<std::uint64_t>(first_entry_g[g + 1] - first_entry - done, count);
                    for (; entry < gene_ending; ++entry)
                    {
                        gene_totals_g[g] += sorted[entry].count;
                        cell_totals_c[static_cast<std::size_t>(sorted[entry].cell)] += sorted[entry].count;
                    }
                }
                write_fully(descriptor, sorted.data(), count * sizeof(SortedEntry),
                            static_cast<long long>((first_entry + done) * sizeof(SortedEntry)));
            }
        }
        // Give back the space that the 16 bytes per entry took beyond the 12 that are left.
        if (ftruncate(descriptor, static_cast<off_t>(num_bytes)) != 0)
            throw std::runtime_error(std::string("Cannot resize the temporary file with the sorted MTX entries: ") + std::strerror(errno));
    }
    catch (...)
    {
        close(descriptor);
        descriptor = -1;
        throw;
    }
}

GeneSortedEntries::~GeneSortedEntries()
{
    if (descriptor >= 0)
        close(descriptor);
}

void GeneSortedEntries::read(long long offset, std::size_t num_entries, SortedEntry *destination) const
{
    const std::size_t requested = num_entries * sizeof(SortedEntry);
    if (offset < 0 || static_cast<std::uint64_t>(offset) + requested > num_bytes)
        throw std::runtime_error("Read outside the temporary file with the sorted MTX entries");
    read_fully(descriptor, destination, requested, offset);
}

#endif

} // namespace sanity
