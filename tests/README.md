# Tests

This directory contains a simple test for Sanity.

## Overview

The test runs Sanity once for each `-v_m` method (MAP, EAP, MLE, MARG), each time with `-e 1`, on a small count matrix (`count_table.tsv`). Each run's output is compared against the reference results in the matching `default_output_<METHOD>` folder.

The comparison for each method can come out as:
- Identical results
- Results that differ but are numerically close (checked with `numpy.isclose`, using its default tolerances)
- Results that differ significantly

## Requirements

Python script `compare.py` requires the `numpy` library (`pip3 install numpy` if you don't have it).

## Running the Test

1. **Compile Sanity** in the `src` project directory
2. **Navigate to the tests directory**:
    ```bash
    cd tests
    ```
3. **Run the test script**
    ```bash
    python3 compare.py
    ```
    Details on differences are saved in `compare.log`, which is truncated at the start of each run and covers all four methods. It is not tracked in git.

`compare.py` tests the CPU: it hides any GPU from Sanity with an empty `CUDA_VISIBLE_DEVICES`, because the reference outputs come from the CPU.

Note: `compare.py` exits with code 0 if every method passed, and 1 if any method FAILED, so it can be used in a script or CI. A method whose results differ but are within the `numpy.isclose` tolerances is reported as "PASSED with acceptable differences" and counts as a pass.

## Matrix Market reader

After compiling, run `python3 compare_mtx.py`. It compares the NPY output of
Bonsai output mode and identifier order against TSV input using the default thread setting
and `-n 1`, `-n 2`, and `-n 12`. It covers the parallel integral-count path,
fractional counts, gzip input, and removal of an empty gene. Each of these is
run for a file sorted by gene, sorted by cell and in random order: the last two
are sorted by Sanity into a temporary file, with and without `-tmp`, and must
give the same output and leave no file behind. Temporary inputs
and outputs are removed automatically.

Run `python3 compare_mtx_index.py` to check every index entry and total,
partition/buffer boundaries, the thread limit, reader fallbacks and malformed
input rejection. For input that is not sorted by gene it checks every entry of
the temporary file with the sorted entries, the offsets into it and the totals,
for chunks of one entry, chunks that end inside a gene and the default chunk. It compiles a small test driver using `CXX` (default `g++`),
requires NumPy and removes its temporary files automatically.

## Invalid input

After compiling, run `python3 compare_invalid_input.py`. It gives Sanity MTX and
TSV files that are invalid (banner, dimensions, indices, counts, number of
entries, number of fields) or cut off, as plain text and as gzip and with 1 and
4 threads, and checks that Sanity stops with exit status 1 and a message that
names the file, the line and what is wrong. It also checks that unusual valid
files (banner in another case, CRLF, plus signs, spaces around TSV fields, no
final newline) give the same output as the plain file. It requires NumPy and
removes its temporary files.

## Per-gene input rows

Run `python3 compare_rows.py` to check exact counts for integer/fractional MTX,
scientific notation, large values, duplicates, gzip, TSV, reverse reads and
buffer boundaries, and the same MTX inputs with their entries sorted by cell,
reversed or shuffled. It also checks concurrent reader instances, limited thread
teams, stale row indexes, malformed entries and truncated rows. The script
uses NumPy, compiles a temporary driver with `CXX` (default `g++`), and removes
its temporary files.

## Independent NumPy reference

Run `python3 compare_numpy_fit.py` after compiling. It is an independent NumPy
implementation of the formulas Sanity's fit implements: q_g is solved by
bisection with its own Lambert W iteration, then come the log likelihood L(v),
the estimates at the selected gene variance (the posterior LTQs and their
variances, the gene mean and its variance, the measurement LTQs and their
variances) and the MARG averages over the grid. The script compares the
`-e 1 -npy` output of all four `-v_m` methods with these, on a synthetic
24 x 60 matrix or on a TSV given with `--counts`, and checks the identities
the fit relies on (`sum_c f*_c = 1`, `<x*> = log(n_g) - q_g`, the closed-form
covariance, posterior variances and variance of the gene mean against the
numerically inverted precision matrix of the posterior, the variance of the
deviation from the gene mean (the noise of the signal-to-noise) against the same
inverse with the mean projected out, and the constant
offset between L(v) and the previous likelihood). It exits with 1 if any check fails.

## GPU

On a machine where Sanity can use a GPU, run `python3 compare_gpu.py`.
It runs Sanity with `--device cpu` and with `--device gpu` for MAP, MLE and EAP, on `count_table.tsv` and on the small matrix of `compare_inference.py` (as TSV, as MTX sorted by gene and as MTX sorted by cell, and with a custom variance grid), with `-e 1 -npy`, `-e 1`, `-e 1 -gz` and Bonsai output mode, and compares every output file.
The identifier files must be identical, and so must the gene variances of MAP and MLE, since a different value means that the GPU selected a different grid point for that gene.
The gene variance of EAP is the posterior mean over the grid, not a grid point, so it is compared like the other numbers.
Every other number must agree within a relative or an absolute tolerance of `1e-6` (`--rtol`, `--atol`), and text output may also differ by one in its sixth decimal.
The script prints the largest differences for each file and exits with 1 if any are beyond the tolerance.
Without a usable GPU it exits with 77 (skipped).
`--counts` (with `--mtx-genes` and `--mtx-cells` for MTX input) compares on another count matrix instead, and `--methods` and `--formats` choose the runs.

## Inference changes

Compile the previous version separately, then run:

```bash
python3 compare_inference.py --reference /path/to/previous/bin/Sanity
```

An optional `--candidate` selects a different candidate executable. This checks
all four variance methods on TSV and fractional MTX inputs, a broad count range,
empty genes and a custom variance grid.
Extended text, NPY arrays, Bonsai-mode arrays and identifier order must match
exactly.
Both executables run on the CPU, with an empty `CUDA_VISIBLE_DEVICES`, so the comparison stays exact on a machine with a GPU. Command metadata is excluded because the executable paths differ.
A reference older than 3.0 writes other file names, so the comparison only
works from 3.0 on. The signal-to-noise changed in 3.1, so against a 3.0.0
reference the comparison stops at `gene_signal_to_noise`.
Inputs and outputs are generated in a temporary directory and removed.

The inference comparison also covers cached fitting constants, including
custom variance grids.
