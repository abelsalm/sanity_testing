"""Check that invalid or damaged input stops Sanity with a message that says what is wrong and where.

Every case runs as plain text and as gzip, which go through different readers, and with 1 and 4 threads.
Run after compiling: python3 compare_invalid_input.py
"""
import gzip
from pathlib import Path
import subprocess
import tempfile

import numpy as np

BANNER = "%%MatrixMarket matrix coordinate integer general\n"
# Sorted by gene and sorted by cell: the second is sorted by Sanity into a temporary file.
BODY = {"by_gene": "1 1 2\n1 3 1\n2 2 4\n3 1 1\n3 3 5\n", "by_cell": "1 1 2\n3 1 1\n2 2 4\n1 3 1\n3 3 5\n"}

# name: (file content, text that the error message must hold)
INVALID_MTX = {
    "no_banner": ("3 3 5\n" + BODY["by_gene"], "does not start with an MTX banner"),
    "comment_first": ("% a comment\n" + BANNER + "3 3 5\n" + BODY["by_gene"], "does not start with an MTX banner"),
    "short_banner": ("%%MatrixMarket matrix\n3 3 5\n" + BODY["by_gene"], "2 words instead of 5"),
    "percent_only": ("%\n3 3 5\n" + BODY["by_gene"], "does not start with an MTX banner"),
    "array": ("%%MatrixMarket matrix array integer general\n3 3\n1\n2\n3\n", "only the MTX coordinate format"),
    "pattern": ("%%MatrixMarket matrix coordinate pattern general\n3 3 2\n1 1\n2 2\n", "holds no counts"),
    "complex": ("%%MatrixMarket matrix coordinate complex general\n3 3 1\n1 1 2 0\n", "holds no counts"),
    "symmetric": ("%%MatrixMarket matrix coordinate integer symmetric\n3 3 2\n1 1 2\n3 1 4\n", "symmetry \"symmetric\" is not supported"),
    "one_dimension": (BANNER + "3\n" + BODY["by_gene"], "line 2", "number of columns"),
    "dimension_text": (BANNER + "three 3 5\n" + BODY["by_gene"], "line 2", "number of rows"),
    "dimension_zero": (BANNER + "0 3 0\n", "line 2", "number of rows"),
    "dimension_fraction": (BANNER + "3 3.5 5\n" + BODY["by_gene"], "line 2", "number of columns"),
    "no_entry_count": (BANNER + "3 3\n" + BODY["by_gene"], "line 2", "number of entries"),
    "dimension_fields": (BANNER + "3 3 5 1\n" + BODY["by_gene"], "line 2", "more than three fields"),
    "index_fraction": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("2 2 4", "2.7 2 4"), "line 5", "'2.7'"),
    "index_text": (BANNER + "% note\n3 3 5\n" + BODY["by_gene"].replace("2 2 4", "2 2x 4"), "line 6", "'2x'"),
    "index_zero": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("2 2 4", "2 0 4"), "line 5"),
    "row_range": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("3 3 5", "4 3 5"), "line 7"),
    "column_range": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("3 3 5", "3 4 5"), "line 7"),
    "count_text": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("2 2 4", "2 2 4abc"), "line 5", "'4abc'"),
    "count_hexadecimal": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("2 2 4", "2 2 0x10"), "line 5", "'0x10'"),
    "count_negative": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("2 2 4", "2 2 -4"), "line 5", "'-4'"),
    "count_nan": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("2 2 4", "2 2 nan"), "line 5", "'nan'"),
    "count_infinite": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("2 2 4", "2 2 inf"), "line 5", "'inf'"),
    "count_missing": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("2 2 4", "2 2"), "line 5"),
    "entry_fields": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("2 2 4", "2 2 4 1"), "line 5"),
    "too_few_entries": (BANNER + "3 3 6\n" + BODY["by_gene"], "5 entries", "announces 6"),
    "too_many_entries": (BANNER + "3 3 4\n" + BODY["by_gene"], "5 entries", "announces 4"),
    "too_few_entries_by_cell": (BANNER + "3 3 6\n" + BODY["by_cell"], "5 entries", "announces 6"),
}

HEADER = "GeneID\tc1\tc2\tc3\n"
ROWS = "g1\t2\t0\t1\ng2\t0\t4\t0\ng3\t1\t0\t5\n"
INVALID_TSV = {
    "count_text": (HEADER + ROWS.replace("g2\t0\t4\t0", "g2\t0\t4abc\t0"), "line 3", "gene g2", "cell c2", "'4abc'"),
    "count_word": (HEADER + "\n" + ROWS.replace("g2\t0\t4\t0", "g2\t0\tNA\t0"), "line 4", "gene g2", "cell c2", "'NA'"),
    "count_negative": (HEADER + ROWS.replace("g3\t1\t0\t5", "g3\t1\t0\t-5"), "line 4", "gene g3", "cell c3", "'-5'"),
    "count_nan": (HEADER + ROWS.replace("g1\t2\t0\t1", "g1\tnan\t0\t1"), "line 2", "gene g1", "cell c1", "'nan'"),
    "count_infinite": (HEADER + ROWS.replace("g1\t2\t0\t1", "g1\t2\tinf\t1"), "line 2", "gene g1", "cell c2", "'inf'"),
    "too_few_fields": (HEADER + ROWS.replace("g2\t0\t4\t0", "g2\t0\t4"), "line 3", "gene g2", "not enough fields"),
    "too_many_fields": (HEADER + ROWS.replace("g2\t0\t4\t0", "g2\t0\t4\t0\t7"), "line 3", "gene g2", "too many fields"),
}

# Unusual input that is valid: the output must be that of the plain files above.
VALID_MTX = {
    "banner_case": "%%matrixmarket MATRIX Coordinate Integer General\n3 3 5\n" + BODY["by_gene"],
    "real_field": "%%MatrixMarket matrix coordinate real general\n% note\n\n3 3 5\n" + BODY["by_gene"].replace("2 2 4", "2 2 4.0e0"),
    "empty_first_line": "\n" + BANNER + "3 3 5\n" + BODY["by_gene"],
    "plus_signs_crlf": (BANNER + "3 3 5\n" + BODY["by_gene"].replace("2 2 4", "+2 +2 +4")).replace("\n", "\r\n"),
    "by_cell": BANNER + "3 3 5\n" + BODY["by_cell"],
}
VALID_TSV = {
    "spaces": HEADER + ROWS.replace("g2\t0\t4\t0", "g2\t 0\t4 \t0").replace("g3\t1\t0\t5", "g3\t+1\t0.0\t5e0"),
    "crlf_no_final_newline": (HEADER + ROWS).replace("\n", "\r\n").rstrip("\r\n"),
}


def main():
    binary = Path(__file__).resolve().parents[1] / "bin" / "Sanity"
    checks = 0
    with tempfile.TemporaryDirectory(prefix="sanity-invalid-") as temporary:
        directory = Path(temporary)
        genes = directory / "genes.txt"
        cells = directory / "cells.txt"
        genes.write_text("g1\ng2\ng3\n")
        cells.write_text("c1\nc2\nc3\n")

        def run(name, kind, content, compressed, threads):
            source = directory / f"{name}.{kind}{'.gz' if compressed else ''}"
            data = content if isinstance(content, bytes) else content.encode()
            source.write_bytes(gzip.compress(data) if compressed and not isinstance(content, bytes) else data)
            output = directory / f"out_{kind}_{name}_{compressed}_{threads}"
            command = [str(binary), "-f", str(source), "-d", str(output), "-n", str(threads), "-npy"]
            if kind == "mtx":
                command += ["-mtx_genes", str(genes), "-mtx_cells", str(cells)]
            return subprocess.run(command, capture_output=True, text=True), output

        def load(output):
            return {path.name: np.load(path) for path in sorted(output.glob("*.npy"))}

        for kind, cases in [("mtx", INVALID_MTX), ("tsv", INVALID_TSV)]:
            for name, (content, *fragments) in cases.items():
                for compressed in [False, True]:
                    for threads in [1, 4]:
                        process, _ = run(name, kind, content, compressed, threads)
                        label = f"{kind} {name} gzip={compressed} threads={threads}"
                        assert process.returncode == 1, f"{label}: exit status {process.returncode}\n{process.stderr}"
                        for fragment in fragments:
                            assert fragment in process.stderr, f"{label}: no {fragment!r} in\n{process.stderr}"
                        assert f"{name}.{kind}" in process.stderr, f"{label}: file not named in\n{process.stderr}"
                        checks += 1

        # A gzip file that was cut off, at a point where the text read so far ends with a complete line.
        for kind, content in [("mtx", BANNER + "30 3 90\n" + "".join(f"{g} {c} {g + c}\n" for g in range(1, 31) for c in range(1, 4))),
                              ("tsv", HEADER + "".join(f"g{g}\t{g}\t{g + 1}\t{g + 2}\n" for g in range(1, 400)))]:
            whole = gzip.compress(content.encode())
            for kept in [len(whole) - 8, len(whole) - 20]:
                process, _ = run(f"cut_{kept}", kind, whole[:kept], True, 1)
                assert process.returncode == 1, f"cut {kind} {kept}: exit status {process.returncode}\n{process.stderr}"
                assert "Error" in process.stderr, process.stderr
                checks += 1

        reference_process, reference_output = run("reference", "mtx", BANNER + "3 3 5\n" + BODY["by_gene"], False, 1)
        assert reference_process.returncode == 0, reference_process.stderr
        reference = load(reference_output)
        assert reference, "no reference output"
        for kind, cases in [("mtx", VALID_MTX), ("tsv", VALID_TSV)]:
            for name, content in cases.items():
                for compressed in [False, True]:
                    for threads in [1, 4]:
                        process, output = run(name, kind, content, compressed, threads)
                        label = f"{kind} {name} gzip={compressed} threads={threads}"
                        assert process.returncode == 0, f"{label}:\n{process.stderr}"
                        result = load(output)
                        assert result.keys() == reference.keys(), label
                        for field, values in reference.items():
                            np.testing.assert_array_equal(values, result[field], err_msg=f"{label} {field}")
                        checks += 1
    print(f"PASSED: {checks} checks of invalid, damaged and unusual input")


if __name__ == "__main__":
    main()
