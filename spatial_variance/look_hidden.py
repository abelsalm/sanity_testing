"""Do hidden cells vary less than predicted because of a flaw, or because a few extreme cells carry the variance and a random 10% often misses them? Hidden 10% against 200 random visible 10%."""
import sys, glob, os, numpy as np, pandas as pd
from multiprocessing import Pool
src="/data-master/runs/2026-12-23-sanity-merfish-luna/mouse1_train/input/"; O=sys.argv[1]
genes=open(src+"genes.txt").read().split("\n")[:-1]; C=np.load(src+"counts.npy").astype(np.int32)
def one(f):
    z=np.load(f); t,g=os.path.basename(f)[:-4].split("__"); n=C[z["i"],genes.index(g)].astype(float); h=z["hid"]; R=[]; rng=np.random.default_rng(0)
    for how in ("place","alike"):
        mu=z[how+"_mu"].astype(float); c=z[how+"_ct"].astype(float); r=(n-mu)**2; e=mu+c*mu*mu; v=np.where(~h)[0]; k=h.sum(); q=r/e; rk=lambda a: (r[a].sum()/e[a].sum(), np.minimum(q[a],20).mean(), np.minimum(q[a],5).mean(), n[a].mean()/mu[a].mean())
        H=rk(np.where(h)[0]); V=np.array([rk(rng.choice(v,k,False)) for _ in range(200)]); o=np.sort(r[v])[::-1]
        R.append(dict(type=t,gene=g,how=how,hid=H[0],vis=r[v].sum()/e[v].sum(),vmed=np.median(V[:,0]),pct=(V[:,0]<H[0]).mean(),h20=H[1],v20=V[:,1].mean(),p20=(V[:,1]<H[1]).mean(),h5=H[2],v5=V[:,2].mean(),p5=(V[:,2]<H[2]).mean(),nh=H[3],top=o[:max(len(v)//1000,1)].sum()/o.sum(),k=k))
    return R
with Pool(12) as p: d=pd.DataFrame(sum(p.map(one,sorted(glob.glob(O+"/real_mouse1/maps/*.npz")),8),[]))
d.to_parquet(O+"/look_hidden.parquet"); pd.set_option("display.width",220)
for how,g in d.groupby("how"):
    print(how,"pairs",len(g)); print(" variance hidden/predicted: median",g.hid.median().round(3),"| random visible 10%: median",g.vmed.median().round(3),"| all visible",g.vis.median().round(3))
    for c in ("pct","p20","p5"): print("  rank of hidden among visible draws",c,"mean",round(g[c].mean(),3),"(.5 = same) share <.05:",round((g[c]<.05).mean(),3),"share >.95:",round((g[c]>.95).mean(),3))
    print("  capped at 20: hidden",g.h20.median().round(3),"visible",g.v20.median().round(3),"| capped at 5:",g.h5.median().round(3),g.v5.median().round(3),"| count/expected hidden",g.nh.median().round(3)); print("  share of squared error carried by the 0.1% most extreme visible cells: median",g.top.median().round(3))
