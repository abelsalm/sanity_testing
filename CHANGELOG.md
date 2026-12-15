## [3.2.0] - 2026-12-15
### Added
- GPU fitting for MAP, MLE and EAP (`src/gpu/`, `src/sanity_gpu.cpp`).
  When Sanity is built with CUDA and a GPU is visible, the genes are fitted in batches on every visible GPU, MIG slices included, with one host thread per GPU.
  The estimates are those of the CPU fit and match it to rounding; `tests/compare_gpu.py` compares the two.
  For EAP the GPU fits the cell fractions once more at the posterior mean of the gene variance, as the CPU does.
  MARG runs on the CPU.
- `--device auto|cpu|gpu` chooses where the genes are fitted.
  `auto`, the default, uses the GPUs if any can be used and the CPU otherwise; `gpu` stops with an error instead of falling back to the CPU.
- `--batch-genes` sets the number of genes fitted together on each GPU (default 256).
- `sanity_command.txt` records what fitted the genes on a `# Device:` line.
- A Bioconda recipe (`packaging/bioconda/`), for `conda install -c conda-forge -c bioconda sanity` once Bioconda has accepted it.

### Changed
- `make` builds `Sanity_distance` and `Sanity_gene_correlation` together with `Sanity`, and `make install` copies the three to `$(PREFIX)/bin` (default `/usr/local/bin`).
- The Makefile takes the compiler from `CXX` (`make CC=...` still works) and adds `CPPFLAGS`, `CXXFLAGS` and `LDFLAGS` after its own flags, as packaging tools expect. A `CXX` in the environment is now used; before, Linux builds always used `g++`.
- `make` builds the GPU code when `nvcc` is found, for every major GPU architecture (`CUDA_ARCH=all-major`), with the CUDA runtime linked statically; `make GPU=0` builds for the CPU only.

### Fixed
- With `-e 1`, `sanity_command.txt` recorded the value of `--ltq-estimate` (`posterior` by default) although both
  kinds of LTQ were written, so Bonsai refused the folder. It now records `# LTQ estimate: both`.
- With zlib 1.3.2 or later, a gzip file whose last line has no final newline was refused as damaged or incomplete.
  The reader asked zlib for another line after the end of the file, which zlib 1.3.2 reports as an unexpected end
  of file. A file that was cut off is still refused.

## [3.1.0] - 2026-12-08
### Changed
- `gene_signal_to_noise` divides the signal x*_gc - mu_g by the posterior error bar on that deviation instead of
  the posterior error bar on x_gc. The error bar on x_gc includes the uncertainty on the gene mean, which shifts
  every x_gc together and does not change the deviations from the mean. With rho_gc = n_g f*_gc v_g /
  (n_g f*_gc v_g + 1) and <rho> its mean over the cells, the squared error bar on the deviation is
  v_g (1 - rho_gc) - (v_g / C) (1 - rho_gc^2 / <rho>); MARG averages it over the grid and adds the spread of the
  deviation over the grid. No other output file changes. The value rises for genes with few counts, by a factor
  of about sqrt(1 + 1/(n_g v_g)), and falls for genes in which a few cells have much more precise LTQs than the
  gene mean, because the error bar on their deviation cannot be smaller than that of the mean.
- The default of `-v_m` is EAP instead of MAP: without the option, the gene variance is its expected value over
  the posterior, and every estimate is made there. This is the method `--bonsai-output-mode` already used. Pass
  `-v_m MAP` for the previous default.
- EAP uses the expected value of the gene variance itself, the sum over the grid of the posterior probability times
  the variance, instead of the grid point closest to it. The cell fractions are fitted once more at that value.
  `gene_variances` changes by at most half a grid step (3.5% with the default grid) and every other estimate of an
  EAP run, `--bonsai-output-mode` included, changes with it. `gene_variances_likelihood` is unchanged, and so is
  the output of MAP, MLE and MARG.
- `Sanity_gene_correlation` and `Sanity_distance` read `gene_signal_to_noise.txt` and apply `-s2n` to it instead
  of computing a ratio from the posterior LTQs and their error bars. For `Sanity_distance` this replaces its own
  ratio (the sample variance of the deviations over the mean squared error bar), so both tools now select the
  same genes at the same cut-off. An output folder written by 3.0.0 holds the previous definition of the file.
- Every reader of counts applies the same rules to the text of a number, so that a file is accepted or rejected
  whatever reader it goes through. Before, TSV and gzip input took `4abc` as 4 and `0x10` as 16, and took negative
  counts and `nan` up to the fit, which then aborted. A count must be a finite number of at least 0, in decimal or
  scientific notation; spaces around a field of a TSV file are still ignored.
- An error in the input names the file and the line, and for TSV input the gene and the cell. Before, several of
  them ended Sanity with an uncaught exception (`stoi`, `basic_string: construction from null is not valid`).
- The first line of an MTX file must be the banner `%%MatrixMarket matrix coordinate <integer|real> general`
  (case does not matter). Files with the field `pattern` or `complex` or a symmetry other than `general` are
  refused; a `symmetric` file was read as if it held the full matrix. A file without a banner is refused too.
- The line with the dimensions of an MTX file must hold the numbers of rows, columns and entries, and nothing else.
  Gzip input was accepted without the number of entries, with `3.5` columns, or with further fields.
- The number of entries of an MTX file is compared with the announced one for every file. Before, a gzip file or a
  file with fractional counts that was sorted by gene was accepted with fewer or more entries.
- A gzip file that was cut off is an error, also when the text read so far ends with a complete line.

## [3.0.0] - 2026-11-29
### Changed
- Every output file is named after what it holds, whatever the options of the run: `ltqs_posterior`,
  `ltqs_posterior_error_bars`, `ltqs_measurement_approx`, `ltqs_measurement_approx_error_bars`, `gene_means`,
  `gene_means_error_bars`, `gene_variances`, `gene_variances_likelihood` (and `gene_variances_grid.npy` with
  `-npy -e 1`), replacing `log_transcription_quotients`, `ltq_error_bars`, `measured_ltq`, `measured_ltq_error_bars`,
  `mu`, `d_mu`, `variance`, `likelihood` and `likelihood_grid`. `delta` and `d_delta` are no longer written: they
  were `ltqs_posterior` minus `gene_means` and a copy of `ltqs_posterior_error_bars`. The per-gene vectors,
  `geneID.txt` and `cellID.txt` are always written.
- `-npy` writes the per-cell matrices and the likelihood table as float32, which carries the six decimals of the
  text output, and the per-gene vectors as float64, in every mode.
- The destination folder is made before the input is read instead of after it, so it also exists after a run that
  stopped on an input error.
- `--bonsai-output-mode` is the preset `-npy -v_m EAP --ltq-estimate measured` and nothing else: no fixed file
  set, no override of `-e` or `-gz`, no folder check, and EAP instead of MAP (an explicit other `-v_m` is an
  error). `sanity_command.txt` keeps `# Output mode: bonsai` and `# LTQ estimate:`; the prose `# Output:` line is
  gone, since the file names say what they hold.
- `Sanity_distance` and `Sanity_gene_correlation` read the new file names and take the prior-free values from
  `ltqs_measurement_approx` instead of dividing the prior out themselves (SI Eqs. 62, 63), which was inexact once
  the posterior error bars carried the uncertainty on the gene mean.
- The fit estimates the log transcription quotients x_gc directly instead of the log fold changes.
  The selected gene variance v_g is unchanged, and so is
  delta_gc = x*_gc - mu_g; mu_g is now the mean of x*_gc over the cells (a shift of log(n_g) - psi(n_g)), and the
  error bars on x_gc and mu_g come from the full posterior covariance over the cells.
- The asymmetric error bar for zero-count cells is gone; every cell gets the posterior error bar. MARG is several
  times faster as a result.
- The posterior error bar on x_gc no longer combines the error bars on mu_g and delta_gc of 2.0: it is the
  posterior standard deviation itself, which already includes the uncertainty on mu_g.

### Added
- The measurement LTQs x^m_gc (the posterior with the prior divided out) with error bars
  1/sqrt(n_g f*_gc): `ltqs_measurement_approx` and `ltqs_measurement_approx_error_bars`, written with
  `-e 1`, in Bonsai output mode, or selected with the new `--ltq-estimate` (`-ltq`) option (`posterior`, `measured`
  or `both`); `sanity_command.txt` records `# LTQ estimate:`.
- `gene_signal_to_noise`, always written with the other per-gene vectors: the signal-to-noise of each gene,
  the root mean square over the cells of (x*_gc - mu_g) / epsilon_gc, the deviation of the posterior LTQ from the
  gene mean in units of its error bar. It is the quantity `Sanity_gene_correlation` applies its `-s2n` cut-off to.
- `tests/compare_numpy_fit.py`: an independent NumPy implementation of the fit's equations that the output is
  checked against.
- MTX input no longer has to be sorted by row (gene) indices. Sanity sorts the entries of a file that is not, such
  as `matrix.mtx` by cellranger, by gene into a temporary file before the fit, in chunks of a fixed size (about
  260 MB of memory whatever the size of the input). The temporary file takes 16 bytes per entry while sorting and
  12 bytes after that, is made in the destination folder or in the folder given with the new `-tmp`
  (`--temporary-folder`) option, and is removed when Sanity ends. The output is the same as for a file sorted
  beforehand with `scripts/sort_mtx_by_row.py`, which used to be required.

## [2.0.0] - 2026-07-29
### Added
- New methods for calculating v_g (`-v_m` option):
    - MAP (**default**) maximum a posteriori estimate of v_g
    - EAP expected a posteriori estimate of v_g
    - MLE maximum likelihood estimate of v_g
    - MARG marginal likelihood estimate of v_g
- Lazy reading of the input file, and lazy output writing which significantly reduces memory usage for large datasets.
- Support for gzipped input files (`.gz` extension).
- Timestamped run command is now saved by default in the output directory (`sanity_command.txt`).

### Changed
- By default, *Sanity* will use the MAP method for calculating v_g, if not specified otherwise.
- No `*_vmax` output files. For all methods the output files are named the same.
- Text input is now strictly tab-separated.
Commas and spaces used to be accepted as separators in some parts of the reader but not in others, so a comma- or space-separated file could be read inconsistently.
They are now part of a field everywhere, which also means gene and cell names may contain them.
A file with no tabs at all is rejected with an error instead of being processed as if it had zero cells.
- Fixed a sign error in the trigamma asymptotic series, which slightly affected the error bars on mu (and hence `d_mu.txt` and `ltq_error_bars.txt`) for genes with very low total counts, by under 1e-4 relative.
