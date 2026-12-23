"""Is each value = integer count x one scale factor per cell? Tested on every cell and gene (read-only)."""
import sys, numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc
path = sys.argv[1]
META = ["cell_name","coord_X","coord_Y","class","cell_class","mouse","sample_id","cell_section"]
t = pc.read_csv(path, convert_options=pc.ConvertOptions(column_types={"cell_name": pa.string()}))
df = t.to_pandas(); genes = [c for c in df.columns[1:] if c not in META]
X = df[genes].to_numpy(np.float64)
print(path, "cells", len(df), "genes", len(genes), "dup genes", len(genes)-len(set(genes)), "dup cells", df.cell_name.duplicated().sum())
print("NaN", np.isnan(X).sum(), "neg", (X<0).sum(), "NaN meta\n", df[META].isna().sum().to_string())
ref = X[:, :200].copy(); ref[ref<=0] = np.inf
q = ref.min(1); ok = np.isfinite(q); print("cells with no counts in first 200 genes:", (~ok).sum())
def good(R): return np.abs(R-np.round(R)) < 1e-4*np.maximum(R,1)**1.0
R = X[ok]/q[ok,None]; nz = X[ok]>0
isint = good(R)|~nz
fr = np.array([isint[:,j][nz[:,j]].mean() if nz[:,j].any() else np.nan for j in range(len(genes))])
print("genes with <90% integer ratio:"); 
for j in np.where(~(fr>0.9))[0]: print("  ", j, genes[j], "int frac %.3f"%fr[j], "nonzero frac %.3f"%nz[:,j].mean(), "median nz %.3f"%np.median(X[ok][:,j][nz[:,j]]) if nz[:,j].any() else "")
mg = np.where(fr>0.9)[0]
print("count-like genes", len(mg), "min int frac", fr[mg].min())
# smallest nonzero may be 2,3.. counts: try dividing the quantum
Xm = X[ok][:,mg]; Q = Xm.copy(); Q[Q<=0]=np.inf; q = Q.min(1); k = np.zeros(len(q),int)
for d in range(1,13):
    todo = k==0
    if not todo.any(): break
    R = Xm[todo]*d/q[todo,None]; f = (np.abs(R-np.round(R)) < 2e-3+2e-6*R).all(1)
    idx = np.where(todo)[0][f]; k[idx] = d
print("divisor needed (0 = not resolved):", dict(zip(*np.unique(k,return_counts=True))))
C = np.round(Xm*np.maximum(k,1)[:,None]/q[:,None]); s = q/np.maximum(k,1)
N = C.sum(1)
print("recovered total counts/cell quantiles 0,1,5,25,50,75,95,99,100:", np.percentile(N,[0,1,5,25,50,75,95,99,100]))
print("scale factor quantiles:", np.percentile(s,[0,1,5,25,50,75,95,99,100]))
print("scaled total (sum of X) quantiles:", np.percentile(Xm.sum(1),[0,1,25,50,75,99,100]))
print("corr(log scale, log N)=%.3f"%np.corrcoef(np.log(s),np.log(np.maximum(N,1)))[0,1])
for c in ["class","cell_class","mouse","sample_id"]: print(df[c].value_counts().to_string())
sec = df.groupby("cell_section").size(); print("sections", len(sec), sec.describe().to_string()); print(df.groupby("sample_id").cell_section.nunique().to_string())
