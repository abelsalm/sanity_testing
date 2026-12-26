"""Data of the whole-slice page: one JSON per slice, a record per line."""
import sys, glob, json, base64, numpy as np, pandas as pd
R="/data-master/runs/2026-12-25-full-bayes"; S="/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train/input"; G=open(S+"/genes.txt").read().split("\n")[:-1]; m=pd.read_parquet(S+"/meta.parquet"); C=np.load(S+"/counts.npy"); N=C.sum(1); Nm=float(np.median(N)); TY=sorted(m.cell_class.unique()); ty=np.array([TY.index(t) for t in m.cell_class])
Z={}; genes=[]
for f in glob.glob(R+"/slices/cells/cells_*.npz"):
    z=np.load(f); i=z["index"]
    for g in z.files:
        if g!="index": Z.setdefault(g,[]).append((i,z[g]))
order="Cux2 Rorb Fezf2 Foxp2 Slc30a3 Rspo1 Shisa9 Cxcl14 Slc32a1 Opalin Aqp4 Flt1 Vipr2 Prok2".split(); b=lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode(); X0,X1=-16.,0.; q8=lambda x: np.clip(np.round((x-X0)/(X1-X0)*255),0,255).astype(np.uint8); info=[]
A={}
for g in order:
    a=np.full((10,len(m)),np.nan,np.float32)
    for i,v in Z.get(g,[]): a[:,i]=v
    A[g]=a; k=np.isfinite(a[0]); info.append((g,k.mean()))
print(info)
for s in ("mouse1_slice162","mouse1_slice102"):
    k=np.where((m.cell_section==s).to_numpy())[0]; P=m[["coord_X","coord_Y"]].to_numpy()[k]; P=P-P.min(0); rec=[dict(kind="cells",slice=s,n=len(k),x=b(np.round(P[:,0]).astype(np.uint16)),y=b(np.round(P[:,1]).astype(np.uint16)),t=b(ty[k].astype(np.uint8)),N=b(np.minimum(N[k],65535).astype(np.uint16)),types=TY,typical=Nm,x0=X0,x1=X1)]
    for g in order:
        a=A[g][:,k]
        if not np.isfinite(a).all(): print("missing cells",g,s,(~np.isfinite(a[0])).sum()); a=np.nan_to_num(a,nan=-16.)
        tot=a[1]**2+a[2]**2; rec.append(dict(kind="gene",gene=g,mean=round(float(C[k,G.index(g)].mean()),3),count=b(np.minimum(C[k,G.index(g)],65535).astype(np.uint16)),mid=b(q8(a[7])),low=b(q8(a[6])),high=b(q8(a[8])),map=b(q8(a[3])),draw=b(q8(a[9])),between=b(np.round(100*a[2]**2/np.maximum(tot,1e-9)).astype(np.uint8)),dist=b(np.clip(np.round((a[5]-np.log(20))/(np.log(5000)-np.log(20))*255),0,255).astype(np.uint8))))
    open(f"{R}/page_slices/{s}.json","w").write("[\n"+",\n".join(json.dumps(r) for r in rec)+"\n]\n")
# figures quoted in the text: all cells of all slices, the 14 genes
O=[]
for g in order:
    a=A[g]; c=C[:,G.index(g)]; f=np.exp(a[8]-a[6]); w=a[2]**2/(a[1]**2+a[2]**2); O.append(pd.DataFrame(dict(gene=g,c=c,f=f,w=w,ty=ty,hi=np.exp(a[8])*Nm,lo=np.exp(a[6])*Nm,mid=np.exp(a[7])*Nm)))
d=pd.concat(O).dropna(); d["bin"]=pd.cut(d.c,[-1,0,1,2,5,10,20,1e6],labels=["0","1","2","3-5","6-10","11-20",">20"]); print(d.groupby("bin",observed=True).agg(cells=("f","size"),fold=("f","median"),between=("w","median"),between90=("w",lambda x:x.quantile(.9)),lo=("lo","median"),mid=("mid","median"),hi=("hi","median")).round(3).to_string()); print(d.groupby("gene").agg(mean=("c","mean"),fold=("f","median"),between=("w","median"),between90=("w",lambda x:x.quantile(.9))).loc[order].round(3).to_string())
