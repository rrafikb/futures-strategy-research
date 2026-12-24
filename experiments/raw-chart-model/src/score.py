"""Scores forecasts saved by run.py. python3 score.py"""
import sys,glob; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pandas as pd,models as m
D="work/pred/"; B=m.blocks()
def combo(tags,M):
    q=[np.load(D+t+".npz") for t in tags]; f=lambda k:np.nanmax(np.stack([x[k] for x in q]),0) if len(q)>1 else q[0][k].copy()
    t,n=f("tree").astype(float),f("net").astype(float); d=M.day.values
    a=np.full(len(M),np.nan)
    # scale each model by its own unseen forecasts of the previous 12 months (first block: its own std, never scored)
    for i,(x,y) in enumerate(B):
        k=(d>=x)&(d<y); h=k if i==0 else (d>=B[max(0,i-2)][0])&(d<x); a[k]=(t[k]/np.nanstd(t[h])+n[k]/np.nanstd(n[h]))/2
    return dict(avg=a,tree=t,net=n)
def fakes(pat):
    r=[]
    for f in sorted(glob.glob(D+pat+"_*.npz")):
        t=f.split("/")[-1][:-4]; M=pd.read_pickle(D+t+".pkl")
        for k,p in combo([t],M).items():
            T=m.trades(p,M,B); r.append(dict(tag=t,model=k,**m.stat(T),net2326=T[T.yr>=2023].net.mean()))
    return pd.DataFrame(r)
