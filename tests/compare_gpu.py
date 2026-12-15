"""Compare Sanity's GPU fit with its CPU fit on the same input.

Sanity runs with --device cpu and with --device gpu for MAP, MLE and EAP, with each output format.
The identifier files must be identical, and so must the gene variances of MAP and MLE: they are grid points, so a
different value means that the GPU selected a different grid point for that gene.
The gene variance of EAP is the posterior mean over the grid, which lies between grid points, so it is compared like
the other numbers.
Every other number must agree within a relative tolerance or an absolute one (both 1e-6 by default), and text output
may also differ by one in its sixth decimal.
The script prints the largest differences, exits with 1 if anything differs, and exits with 77 if Sanity cannot use a
GPU here.
"""
import argparse
import gzip
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

SKIPPED = 77
FORMATS = {"npy": ["-e", "1", "-npy"], "text": ["-e", "1"], "gz": ["-e", "1", "-gz"], "bonsai": ["--bonsai-output-mode"]}


class GpuUnavailable(Exception):
    pass


def run(binary, source, names, output, device, method, output_format, extra, threads):
    command = [str(binary), "-f", str(source), "-d", str(output), "-n", str(threads), "--device", device, *output_format, *extra]
    if "--bonsai-output-mode" not in output_format:
        command += ["-v_m", method]
    if names:
        command += ["-mtx_genes", str(names[0]), "-mtx_cells", str(names[1])]
    start = time.monotonic()
    process = subprocess.run(command, capture_output=True, text=True)
    elapsed = time.monotonic() - start
    if process.returncode:
        if device == "gpu" and "--device gpu was given, but" in process.stderr:
            raise GpuUnavailable(process.stderr.strip().splitlines()[-1])
        raise RuntimeError(" ".join(command) + "\n" + process.stdout + process.stderr)
    return elapsed


def read_lines(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt") as stream:
        return stream.read().splitlines()


def text_values(path):
    """The numbers of a text table in file order, and its other tokens (names and headers)."""
    values, labels = [], []
    for line in read_lines(path):
        for token in line.split("\t"):
            try:
                values.append(float(token))
            except ValueError:
                labels.append(token)
    return np.array(values), labels


class Comparison:
    def __init__(self, rtol, atol):
        self.rtol, self.atol, self.failures = rtol, atol, 0

    def fail(self, message):
        self.failures += 1
        print(f"  FAIL {message}")

    def numbers(self, name, chunks, slack=0.0):
        """Compares the CPU and GPU arrays of each pair that `chunks` yields; together they make up one file."""
        largest = relative = 0.0
        beyond = size = 0
        for cpu, gpu in chunks:
            cpu, gpu = np.asarray(cpu, dtype=float).ravel(), np.asarray(gpu, dtype=float).ravel()
            difference = np.abs(cpu - gpu)
            beyond += int(np.count_nonzero(~(difference <= self.atol + self.rtol * np.abs(cpu) + slack)))
            largest = max(largest, float(difference.max(initial=0.0)))
            relative = max(relative, float((difference / np.maximum(np.abs(cpu), 1e-300)).max(initial=0.0)))
            size += cpu.size
        message = f"{name}: max |diff| {largest:.3e}, max relative {relative:.3e}, {beyond} of {size} beyond tolerance"
        if beyond:
            self.fail(message)
        else:
            print(f"  ok   {message}")

    def grid_points(self, name, cpu, gpu):
        different = int(np.count_nonzero(np.asarray(cpu) != np.asarray(gpu)))
        message = f"{name}: {different} of {len(cpu)} genes at a different grid point"
        if different:
            self.fail(message)
        else:
            print(f"  ok   {message}")

    def directories(self, cpu, gpu):
        # MAP and MLE report a grid point as the gene variance; EAP (also the method of Bonsai mode) and MARG do not.
        command_lines = (cpu/"sanity_command.txt").read_text().splitlines()
        on_grid = any(line.strip() in ("# Method: MAP", "# Method: MLE") for line in command_lines)
        names = {p.name for p in cpu.iterdir()} - {"sanity_command.txt"}
        if names != {p.name for p in gpu.iterdir()} - {"sanity_command.txt"}:
            return self.fail(f"different files: CPU {sorted(names)}, GPU {sorted(p.name for p in gpu.iterdir())}")
        for name in sorted(names):
            if name in ("geneID.txt", "cellID.txt") or name == "gene_variances_grid.npy":
                if (cpu/name).read_bytes() != (gpu/name).read_bytes():
                    self.fail(f"{name} differs")
            elif name.endswith(".npy"):
                # Memory-mapped and compared a block of rows at a time, so that large outputs fit in memory.
                a = np.load(cpu/name, mmap_mode="r", allow_pickle=False)
                b = np.load(gpu/name, mmap_mode="r", allow_pickle=False)
                if a.dtype != b.dtype or a.shape != b.shape:
                    self.fail(f"{name}: {a.dtype}{a.shape} on the CPU, {b.dtype}{b.shape} on the GPU")
                elif name == "gene_variances.npy" and on_grid:
                    self.grid_points(name, a.ravel(), b.ravel())
                else:
                    rows = max(1, 2**24 // max(1, a.size // max(1, a.shape[0])))
                    self.numbers(name, ((a[i:i + rows], b[i:i + rows]) for i in range(0, a.shape[0], rows)))
            else:
                (a, a_labels), (b, b_labels) = text_values(cpu/name), text_values(gpu/name)
                if a_labels != b_labels or a.size != b.size:
                    self.fail(f"{name}: names, headers or the number of values differ")
                elif name.startswith("gene_variances.txt") and on_grid:
                    self.grid_points(name, a, b)
                else:
                    self.numbers(name, [(a, b)], slack=1.000001e-6)


def write_synthetic(directory):
    """A small matrix with the awkward rows of compare_inference.py, as TSV, and as MTX with name files sorted by gene and by cell."""
    counts = np.random.default_rng(42).poisson(2, (12, 17)).astype(float)
    counts[0] = 0
    counts[1] = 1
    counts[2] = np.geomspace(0.01, 1e6, 17)
    counts[3] = 0.05
    matrix = directory/"synthetic.tsv"
    with matrix.open("w") as stream:
        stream.write("\t".join(f"cell_{c}" for c in range(17))+"\n")
        for gene, row in enumerate(counts):
            stream.write(f"gene_{gene}\t"+"\t".join(f"{v:.17g}" for v in row)+"\n")
    # Sanity sorts the entries of an MTX file that is not sorted by gene into a temporary file before it reads them.
    entries = list(zip(*np.nonzero(counts)))
    sparse, sparse_by_cell = directory/"synthetic.mtx", directory/"synthetic_by_cell.mtx"
    for path, order in [(sparse, entries), (sparse_by_cell, sorted(entries, key=lambda entry: entry[1]))]:
        with path.open("w") as stream:
            stream.write(f"%%MatrixMarket matrix coordinate real general\n12 17 {len(entries)}\n")
            for row, column in order:
                stream.write(f"{row+1} {column+1} {counts[row, column]:.17g}\n")
    genes, cells = directory/"genes.txt", directory/"cells.txt"
    genes.write_text("".join(f"gene_{g}\n" for g in range(12)))
    cells.write_text("".join(f"cell_{c}\n" for c in range(17)))
    return [(matrix, None, []), (sparse, (genes, cells), []), (sparse_by_cell, (genes, cells), []),
            (matrix, None, ["-nbin", "19", "-vmin", "0.01", "-vmax", "20"])]


def main():
    tests = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sanity", type=Path, default=tests.parent/"bin/Sanity")
    parser.add_argument("--counts", type=Path, help="compare on this count matrix only, instead of the test inputs")
    parser.add_argument("--mtx-genes", type=Path)
    parser.add_argument("--mtx-cells", type=Path)
    parser.add_argument("--methods", nargs="+", default=["MAP", "MLE", "EAP"])
    parser.add_argument("--formats", nargs="+", default=list(FORMATS), choices=list(FORMATS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--keep", type=Path, help="write the outputs here instead of a temporary directory")
    parser.add_argument("--directories", nargs=2, type=Path, metavar=("CPU", "GPU"),
                        help="only compare two existing output folders, e.g. of runs too large to repeat")
    args = parser.parse_args()
    comparison = Comparison(args.rtol, args.atol)
    if args.directories:
        comparison.directories(*args.directories)
        print("FAILED" if comparison.failures else "PASSED")
        return 1 if comparison.failures else 0
    with tempfile.TemporaryDirectory(prefix="sanity-gpu-") as temporary:
        directory = args.keep or Path(temporary)
        directory.mkdir(parents=True, exist_ok=True)
        if args.counts:
            names = (args.mtx_genes, args.mtx_cells) if args.mtx_genes else None
            inputs = [(args.counts.resolve(), names, [])]
        else:
            inputs = [(tests/"count_table.tsv", None, [])] + write_synthetic(directory)
        pair = 0
        try:
            for source, names, extra in inputs:
                for method in args.methods:
                    for label in args.formats:
                        if label == "bonsai" and method != "EAP":
                            continue
                        pair += 1
                        cpu, gpu = directory/f"pair_{pair}"/"cpu", directory/f"pair_{pair}"/"gpu"
                        cpu.parent.mkdir()
                        gpu_seconds = run(args.sanity, source, names, gpu, "gpu", method, FORMATS[label], extra, args.threads)
                        cpu_seconds = run(args.sanity, source, names, cpu, "cpu", method, FORMATS[label], extra, args.threads)
                        print(f"{source.name} {' '.join(extra)} {method} {label}: CPU {cpu_seconds:.1f} s, GPU {gpu_seconds:.1f} s")
                        comparison.directories(cpu, gpu)
        except GpuUnavailable as error:
            print(f"SKIPPED: {error}")
            return SKIPPED
    if comparison.failures:
        print(f"FAILED: {comparison.failures} differences beyond tolerance in {pair} comparisons")
        return 1
    print(f"PASSED: the GPU agrees with the CPU in {pair} comparisons")
    return 0


if __name__ == "__main__":
    sys.exit(main())
