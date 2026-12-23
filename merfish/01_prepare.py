"""Recover raw MERFISH counts from the LUNA csv of ONE mouse and write Sanity inputs.

value(cell, gene) = count(cell, gene) * scale(cell)  -> count = value / scale, with scale = smallest non-zero value of the cell
(divided by 2, 3.. in the rare cells whose smallest count is not 1). The 12 non-count genes (fluorescence intensities) are left out.

Writes under OUT/input:
  real/  counts of the 242 genes
  half/  "count splitting": every molecule is kept with probability 0.5 (the other half is held out for testing)
  null/  simulated cells with the real totals N_c but the SAME expression in every cell: no biology, only counting noise
  meta.parquet (cell annotations, N_c, scale), counts.npy, half.npy (cells x genes, uint16), genes.txt
"""
import argparse, os, numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc
INTENSITY = ["Vip","Calb1","Gad2","Tac2","Lamp5","Cnr1","Pvalb","Sst","Rab3b","Slc17a7","Penk","Gad1"]
META = ["cell_name","coord_X","coord_Y","class","cell_class","mouse","sample_id","cell_section"]
a = argparse.ArgumentParser(); a.add_argument("csv"); a.add_argument("out"); a.add_argument("--cells", type=int, default=0, help="random subset (smoke test)")
a.add_argument("--seed", type=int, default=0); a = a.parse_args()
rng = np.random.default_rng(a.seed)
df = pc.read_csv(a.csv, convert_options=pc.ConvertOptions(column_types={"cell_name": pa.string()})).to_pandas()
if a.cells: df = df.sample(a.cells, random_state=a.seed)
df = df.reset_index(drop=True)
assert df.mouse.nunique() == 1, "one mouse per run"
genes = [g for g in df.columns[1:] if g not in META + INTENSITY]
X = df[genes].to_numpy(np.float64)
Q = np.where(X > 0, X, np.inf).min(1); assert np.isfinite(Q).all(), "cell without counts"
scale = np.full(len(X), np.nan)
for d in range(1, 13):
    todo = np.isnan(scale)
    if not todo.any(): break
    R = X[todo] * d / Q[todo, None]
    good = (np.abs(R - np.round(R)) < 2e-3 + 2e-6 * R).all(1)
    scale[np.where(todo)[0][good]] = Q[todo][good] / d
assert not np.isnan(scale).any(), "cells whose values are not integer multiples of a scale"
C = np.round(X / scale[:, None]).astype(np.uint16)
err = np.abs(C * scale[:, None] - X).max(); print(f"largest |count*scale - value| = {err:.2e}")
meta = df[META].copy(); meta["N"] = C.sum(1); meta["scale"] = scale; meta["n_genes"] = (C > 0).sum(1)
A = rng.binomial(C, 0.5).astype(np.uint16)
f = C.sum(0) / C.sum(); Z = rng.poisson(meta.N.to_numpy()[:, None] * f[None, :]).astype(np.uint16)

def write(M, folder):
    """Matrix Market, genes in rows, sorted by gene. Cells with zero counts cannot be used (log 0) and are dropped."""
    os.makedirs(folder, exist_ok=True); keep = np.where(M.sum(1) > 0)[0]; M = M[keep]
    g, c = np.nonzero(M.T); v = M.T[g, c]
    with open(f"{folder}/counts.mtx", "wb") as fh:
        fh.write(f"%%MatrixMarket matrix coordinate integer general\n{M.shape[1]} {M.shape[0]} {len(v)}\n".encode())
        pc.write_csv(pa.table({"g": g + 1, "c": c + 1, "v": v}), fh, pc.WriteOptions(include_header=False, delimiter=" "))
    open(f"{folder}/genes.txt", "w").write("\n".join(genes) + "\n")
    open(f"{folder}/cells.txt", "w").write("\n".join(map(str, keep)) + "\n")  # cell ID = row of meta.parquet
    print(folder, "cells", M.shape[0], "dropped", len(C) - len(keep), "nonzero", len(v), f"zeros {1 - len(v) / M.size:.1%}")
I = f"{a.out}/input"; os.makedirs(I, exist_ok=True)
for name, M in [("real", C), ("half", A), ("null", Z)]: write(M, f"{I}/{name}")
meta.to_parquet(f"{I}/meta.parquet"); np.save(f"{I}/counts.npy", C); np.save(f"{I}/half.npy", A)
df[INTENSITY].to_parquet(f"{I}/intensity_genes.parquet")
open(f"{I}/genes.txt", "w").write("\n".join(genes) + "\n")
print("cells", len(C), "genes", len(genes), "median N", np.median(meta.N))
