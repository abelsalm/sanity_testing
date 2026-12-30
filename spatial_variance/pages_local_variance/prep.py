"""Data of the whole-slice page (local variance): one JSON per slice, a record per gene. Version "alike". raw = local measurement alone, map distance x 1, no pull to the general trend."""
import sys, os, glob, json, base64, numpy as np, pandas as pd; sys.path.insert(0,"/data-master/code/sanity_testing/spatial_variance"); from multiprocessing import Pool; import locvar as V
O="/data-master/runs/2026-12-30-local-variance"; S="/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train/input"; G=open(S+"/genes.txt").read().split("\n")[:-1]; meta=pd.read_parquet(S+"/meta.parquet"); C=np.load(S+"/counts.npy").astype(np.int32); NT=C.sum(1).astype(float); XY=meta[["coord_X","coord_Y"]].to_numpy(); sec=pd.factorize(meta.cell_section,sort=True)[0]; lab=meta.cell_class.to_numpy(); names={t.replace("/","-").replace(" ","_"):t for t in set(lab)}; Nm=float(np.median(NT)); TY=sorted(set(lab)); ty=np.array([TY.index(t) for t in lab]); SL=["mouse1_slice162","mouse1_slice102"]; inn=np.isin(meta.cell_section.astype(str).to_numpy(),SL)
F=sorted(glob.glob(O+"/mean_slices/*.npz"),key=lambda f:-os.path.getsize(f)); T={}
for t in TY: i=np.where(lab==t)[0]; pos=np.full(len(lab),-1); pos[i]=np.arange(len(i)); T[t]=(pos,V.patterns(C[i],np.maximum(NT[i],1),sec[i]))
def one(f):
    t,g=os.path.basename(f)[:-4].split("__"); t=names[t]; z=np.load(f); i=z["i"]; k=G.index(g); pos,W=T[t]; o=V.measure(C[i,k],NT[i],z["mu"].astype(float),z["rel"],z["lr"],XY[i],sec[i],W[1][W[0][k]][pos[i]],None,test=False)
    A,B=o.sums(o.weights(1.)); raw=1+A/np.maximum(B,1e-12)*o.mt; h=inn[i]; sc=Nm/o.Nt      # expected count brought to the same typical cell for all types
    return g,i[h],np.stack([o.mu,o.mt*sc,1+o.c*o.mt*sc,o.c,o.se,raw,o.L,(o.sums([np.ones_like(w) for w in o.weights(1.)])[1]>0).astype(float)])[:,h].astype(np.float32),dict(gene=g,type=t,mean=float(C[i,k].mean()),k0=float(o.k0),f=o.f,b=float(o.tr["b"]))
if __name__=="__main__":
    order="Cux2 Rorb Fezf2 Foxp2 Slc30a3 Rspo1 Shisa9 Cxcl14 Slc32a1 Opalin Aqp4 Flt1 Vipr2 Prok2".split(); A={g:np.full((8,len(meta)),np.nan,np.float32) for g in order}; info=[]
    with Pool(int(os.environ["SLURM_CPUS_PER_TASK"])) as p:
        for g,i,a,r in p.imap_unordered(one,F,1): A[g][:,i]=a; info.append(r)
    pd.DataFrame(info).to_csv(O+"/page_slices/info.csv",index=False); b=lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode(); lg=lambda x,lo,hi: np.clip(np.round((np.log(np.maximum(x,1e-12))-np.log(lo))/(np.log(hi)-np.log(lo))*254),0,254).astype(np.uint8)      # 255 = not computed
    for s in SL:
        k=np.where((meta.cell_section==s).to_numpy())[0]; P=XY[k]-XY[k].min(0); rec=[dict(kind="cells",slice=s,n=len(k),x=b(np.round(P[:,0]).astype(np.uint16)),y=b(np.round(P[:,1]).astype(np.uint16)),t=b(ty[k].astype(np.uint8)),N=b(np.minimum(NT[k],65535).astype(np.uint16)),types=TY,typical=Nm)]
        for g in order:
            a=A[g][:,k]; no=~np.isfinite(a[0]); a=np.nan_to_num(a,nan=1.); q=lambda x,lo,hi: b(np.where(no,255,lg(x,lo,hi)).astype(np.uint8))
            rec.append(dict(kind="gene",gene=g,mean=round(float(C[k,G.index(g)].mean()),3),count=b(np.minimum(C[k,G.index(g)],65535).astype(np.uint16)),exp=b(np.where(no,65535,np.clip(np.round((np.log(np.maximum(a[0],1e-12))-np.log(1e-4))/np.log(1e8)*65000),0,65000)).astype(np.uint16)),lev=q(a[1],1e-4,1e4),phi=q(a[2],.1,1000),c=q(np.sqrt(np.maximum(a[3],0)),.01,30),lo=q(np.maximum(a[2]-1.645*a[4]*a[1],.1),.1,1000),hi=q(a[2]+1.645*a[4]*a[1],.1,1000),raw=q(np.maximum(a[5],.1),.1,1000)))
            print(s[-3:],g,"missing",no.sum(),"phi",np.quantile(a[2],[.05,.5,.95]).round(2),"raw",np.quantile(a[5],[.05,.5,.95]).round(2),"c",np.sqrt(np.quantile(np.maximum(a[3],0),[.05,.5,.95])).round(2))
        open(f"{O}/page_slices/{s}.json","w").write("[\n"+",\n".join(json.dumps(r) for r in rec)+"\n]\n")
