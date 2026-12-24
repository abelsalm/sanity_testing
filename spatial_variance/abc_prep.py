"""Extract cortical cells of consecutive atlas slices (Zhuang-ABCA-1) with raw counts. File values are log2(1 + count * factor of the cell); the factor is recovered as for LUNA.
Writes: counts.npz (cells x genes, sparse), meta.parquet (x, y, z in um, labels, N = total molecules), genes.txt"""
import sys, numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc, scipy.sparse as sp, time
O = sys.argv[1]; F = "/data-master/biodata/MERFISH_ABC/MOUSE_ABC1_complete_cell_gene.csv"; t0 = time.time()
KEEP = ["L2/3 IT CTX Glut", "L4/5 IT CTX Glut", "L5 IT CTX Glut", "L6 IT CTX Glut", "L6 CT CTX Glut", "L5 ET CTX Glut", "Astro-TE NN", "Oligo NN", "Pvalb Gaba", "Sst Gaba", "Vip Gaba", "Endo NN", "Microglia NN"]
m = pd.read_csv(f"{O}/download/cells1.csv", usecols=["cell_label", "brain_section_label", "x", "y", "z", "subclass", "supertype", "cluster", "high_quality_transfer"], dtype={"cell_label": str}); m["sub"] = m.subclass.str.split(" ", n=1).str[1]
q = m.groupby("brain_section_label").agg(z=("z", "first"), n=("x", "size"), ctx=("sub", lambda s: s.isin(KEEP[:6]).sum())).sort_values("z"); pd.set_option("display.width", 200); print(q.iloc[::6].round(3).to_string()); print("spacing of slices (um):", np.round(np.diff(q.z) * 1000).tolist()[:60])
c = q.reset_index(); r = c.ctx.rolling(14).sum(); e = int(r.idxmax()); S = c.brain_section_label[e-13:e+1].tolist(); print("chosen slices", S[0], "to", S[-1], "z", c.z[e-13:e+1].round(2).tolist())
ccf = pd.read_csv(f"{O}/download/ccf1.csv", dtype={"cell_label": str}).rename(columns=dict(x="x_ccf", y="y_ccf", z="z_ccf")); m = m[m.brain_section_label.isin(S) & m["sub"].isin(KEEP) & m.high_quality_transfer].merge(ccf, on="cell_label", how="left").set_index("cell_label"); print("cells wanted", len(m))
want = pa.array(m.index.to_numpy()); rd = pc.open_csv(F, read_options=pc.ReadOptions(block_size=1 << 27), convert_options=pc.ConvertOptions(column_types={"cell_label": pa.string()})); G = None; X, L, bad, n0 = [], [], 0, 0
import pyarrow.compute as cp
for b in rd:
    if G is None: G = [c for c in b.schema.names if c.startswith("ENSMUSG")]
    n0 += len(b); b = b.filter(cp.is_in(b.column("cell_label"), value_set=want))
    if len(b) == 0: continue
    Y = np.stack([b.column(g).to_numpy(zero_copy_only=False) for g in G], 1).astype(float); Y = 2.0**Y - 1; Y[Y < 1e-9] = 0; mn = np.where(Y > 0, Y, np.inf).min(1); sc = np.full(len(Y), np.nan)
    for d in range(1, 13):
        w = np.isnan(sc) & np.isfinite(mn); R = Y[w] * d / mn[w, None]; good = (np.abs(R - np.round(R)) < .01 + 5e-4 * R).all(1); sc[np.where(w)[0][good]] = mn[w][good] / d
    ok = ~np.isnan(sc); bad += (~ok).sum(); X.append(sp.csr_matrix(np.round(Y[ok] / sc[ok, None]).astype(np.int32))); L += list(np.array(b.column("cell_label").to_pylist())[ok])
X = sp.vstack(X).tocsr(); m = m.loc[L]; m["N"] = np.asarray(X.sum(1)).ravel(); print("rows read", n0, "cells kept", len(m), "without integer structure", bad, f"{time.time()-t0:.0f}s")
sy = pd.read_csv(f"{O}/download/gene.csv").set_index("gene_identifier").gene_symbol; open(f"{O}/genes.txt", "w").write("\n".join(sy.reindex(G).fillna(pd.Series(G, G)).tolist())); sp.save_npz(f"{O}/counts.npz", X)
for k in "xyz": m[k] *= 1000
m.reset_index().to_parquet(f"{O}/meta.parquet"); print(m.groupby("sub").agg(n=("N", "size"), N=("N", "median")).to_string()); mu = np.asarray(X.mean(0)).ravel(); print("genes with mean count > .5:", (mu > .5).sum(), "> .2:", (mu > .2).sum()); print("missing CCF", m.x_ccf.isna().mean())
