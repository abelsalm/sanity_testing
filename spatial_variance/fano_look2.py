"""Relative variance (F-1)/mean with BOTH F and the mean from the measured half (the level of the choosing half is too low in 'lo' regions because it was used to choose them)."""
import numpy as np, pandas as pd; from scipy.stats import spearmanr
O="/data-master/runs/2026-12-30-variance-options/"; k=["type","gene"]; K={}
for m in (1,2):
    d=pd.read_parquet(f"{O}local_mouse{m}.parquet").query("regions>=100").set_index(k)
    for c in ("","loc_"):
        e=d[(d["hi_mean"]>1)&(d["lo_mean"]>.3)&(d["hi_mean"]/d["lo_mean"]>2)]; h,l=((e[c+q]-1)/e[c+q+"_mean"] for q in ("hi","lo")); print("mouse",m,c or "real",len(e),"genes; mean lo/hi",e.lo_mean.median().round(2),e.hi_mean.median().round(2),"| relative variance lo/hi",l.median().round(3),h.median().round(3),"| lower where high",(h<l).mean().round(3),"| typical cell difference lo/hi",np.sqrt(l.clip(lower=0)).median().round(2),np.sqrt(h.clip(lower=0)).median().round(2))
        if not c: x=np.log(e.hi_mean/e.lo_mean); y=np.log(h.clip(lower=1e-3)/l.clip(lower=1e-3)); print("   slope: absolute biological variance ~ mean^",round(2+(y/x).median(),2)); K[m]=y
    e=d[(d.lo_mean>.3)&(d.hi_mean>1)&(d.hi_mean/d.lo_mean>2)]; print("   absolute biological variance larger where high in",((e.hi-1)*e.hi_mean>(e.lo-1)*e.lo_mean).mean().round(3))
j=pd.concat(K,axis=1).dropna(); print("repeats between mice, rank corr",round(spearmanr(j[1],j[2])[0],3),len(j))
