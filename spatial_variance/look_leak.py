"""Leak check: patterns of the other genes with the cell total INCLUDING the gene (frozen version) or computed only from the genes kept in the fold. Same pairs, mouse 1."""
import sys, os, glob, numpy as np, pandas as pd; sys.path.insert(0,"/data-master/code/sanity_testing/spatial_variance"); from multiprocessing import Pool; import locvar as V
src="/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train/input/"; O=sys.argv[1]; k,m=map(int,sys.argv[2].split("/"))
genes=open(src+"genes.txt").read().split("\n")[:-1]; C=np.load(src+"counts.npy").astype(np.int32); NT=C.sum(1).astype(float); meta=pd.read_parquet(src+"meta.parquet"); XY=meta[["coord_X","coord_Y"]].to_numpy(); sec=pd.factorize(meta.cell_section,sort=True)[0]; lab=meta.cell_class.to_numpy(); names={t.replace("/","-").replace(" ","_"):t for t in set(lab)}
def clean(X,sec,folds=10,k=10,seed=0):
    fold=np.random.default_rng(seed).permutation(X.shape[1])%folds; s=np.unique(sec,return_inverse=True)[1]; c=np.bincount(s); out=[]
    for u in range(folds):
        a=np.where(fold!=u)[0]; Y=X[:,a]; T=np.maximum(Y.sum(1),1).astype(float); f=Y.sum(0)/T.sum(); e=T[:,None]*f; Z=np.clip((Y-e)/np.sqrt(e+.1*e*e+1e-9),-5,5).astype(np.float32)
        Z-=np.stack([np.bincount(s,Z[:,g])/c for g in range(Z.shape[1])],1)[s].astype(np.float32); w,Q=np.linalg.eigh((Z.T@Z).astype(float)); y=Z@Q[:,-k:]; out.append(np.clip(y/y.std(0),-4,4))
    return fold,out
F=sorted(glob.glob(O+"/mean_mouse1/*.npz"),key=os.path.getsize)[k::m]; T={}
for t in {names[os.path.basename(f).split("__")[0]] for f in F}: i=np.where(lab==t)[0]; pos=np.full(len(lab),-1); pos[i]=np.arange(len(i)); T[t]=(pos,V.patterns(C[i],np.maximum(NT[i],1),sec[i]),clean(C[i],sec[i]))
def one(f):
    t,g=os.path.basename(f)[:-4].split("__"); z=np.load(f); i,h=z["i"],z["hid"]; G=genes.index(g); n=C[i,G].astype(float); pos,A,B=T[names[t]]; r=dict(type=t,gene=g,mean=n.mean(),share=n.sum()/NT[i].sum())
    for nm,W in (("old",A),("clean",B)):
        o=V.measure(n,NT[i],z["mu"].astype(float),z["rel"],z["lr"],XY[i],sec[i],W[1][W[0][G]][pos[i]],h,test=False); q=o.mu_model; r.update({nm+"_c2":o.tr["c2"],nm+"_phi":np.median(o.p),nm+"_mse":(o.r2/o.V)[h].mean(),nm+"_r2":((n-o.mu)**2)[h].sum(),nm+"_n2":((n-q)**2)[h].sum(),nm+"_loc":(V.ds(o.r2,o.var(o.c))-V.ds(o.r2,o.V))[h].sum()})
    return r
with Pool(int(os.environ["SLURM_CPUS_PER_TASK"])) as p: d=pd.DataFrame(p.map(one,F,1))
d.to_parquet(f"{O}/look_leak_{k}.parquet"); print("done",len(d))
