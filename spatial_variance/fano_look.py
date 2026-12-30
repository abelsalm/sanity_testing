import numpy as np, pandas as pd; from scipy.stats import spearmanr
O="/data-master/runs/2026-12-30-variance-options/"; k=["type","gene"]; a,b=(pd.read_parquet(f"{O}local_mouse{m}.parquet").query("regions>=100").set_index(k) for m in (1,2))
for d,n in ((a,"mouse1"),(b,"mouse2")): print(n,"region side um by type",d.groupby("type")["size"].first().round().to_dict())
j=a.join(b,lsuffix="_1",rsuffix="_2",how="inner"); print(len(j),"pairs in both")
for q in ("hi","tight"):
    for c in ("","null_","loc_"):
        e=j[(j[f"{c}{q}_mean_1"]>1)&(j[f"{c}{q}_mean_2"]>1)]; x=(e[f"{c}{q}_1"]+2*e[f"{c}{q}_se_1"]<1)&(e[f"{c}{q}_2"]+2*e[f"{c}{q}_se_2"]<1); print(c+q,"pairs",len(e),"below 1 (2 se) in both mice",int(x.sum()), "| lowest", e[f"{c}{q}_1"].min().round(3), e[f"{c}{q}_2"].min().round(3))
        if x.any() and c=="": print(e[x][[f"{q}_1",f"{q}_se_1",f"{q}_2",f"{q}_se_2",f"{q}_mean_1"]].round(3).to_string())
for d,n in ((a,"mouse1"),(b,"mouse2")):
    for c in ("","null_"):
        e=d[(d[c+"hi_mean"]>1)&(d[c+"lo_mean"]>.3)]; r=e[c+"hi_mean"]/e[c+"lo_mean"]; s=e[r>2]; print(n,c or "real","genes changing > 2x in space",len(s),"| median F low/high regions",s[c+"lo"].median().round(2),s[c+"hi"].median().round(2),"| relative variance low/high",s[c+"lo_cv2"].median().round(3),s[c+"hi_cv2"].median().round(3),"| relative variance lower where high:",(s[c+"hi_cv2"]<s[c+"lo_cv2"]).mean().round(3))
    e=d[(d.tight_mean>1)&(d.loose_mean>1)]; print(n,"variance is local? F tight/all/loose, chosen on other cells",e.tight.median().round(2),e["all"].median().round(2),e.loose.median().round(2),"| relative var",e.tight_cv2.median().round(3),e.loose_cv2.median().round(3),"| loose > tight in",(e.loose>e.tight).mean().round(3),"of",len(e),"| control",(d.null_loose>d.null_tight)[d["mean"]>1].mean().round(3),"| F, similar expression (within 25%)",(lambda z:(len(z),z.tight.median().round(2),z.loose.median().round(2),(z.loose>z.tight).mean().round(3)))(e[(np.log(e.tight_mean/e.loose_mean).abs()<.22)]))
print("local contrast repeats between mice: rank corr of log(hi_cv2/lo_cv2)",(lambda e: spearmanr(np.log(e.hi_cv2_1/e.lo_cv2_1),np.log(e.hi_cv2_2/e.lo_cv2_2))[0].round(3))(j[(j[["hi_cv2_1","lo_cv2_1","hi_cv2_2","lo_cv2_2"]]>0).all(axis=1)&(j.hi_mean_1>1)&(j.hi_mean_2>1)]))
print(a[a.hi_mean>1].sort_values("hi").head(8)[["hi","hi_se","hi_mean","all","lo","lo_mean"]].round(3).to_string())
