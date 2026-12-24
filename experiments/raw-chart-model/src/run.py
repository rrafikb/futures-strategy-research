"""python3 run.py TAG WINDOW(4|all) SEED(0=real) PLANT BLOCKS(even|odd|all) -> work/pred/TAG.npz (tree and net forecasts per row, nan if not a test row)"""
import sys,os; os.environ["XLA_FLAGS"]="--xla_cpu_multi_thread_eigen=false"; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from rc import *; import models as m
tag,win,seed,plant,part=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),sys.argv[5]
Z=load(); Z=fake(Z,seed,plant) if seed else Z; X,C,M=build(Z); c,d=m.net_prep(X,C); y=M.y.values.astype(np.float32); day=M.day.values
B=m.blocks(); pt=np.full(len(y),np.nan,np.float32); pn=pt.copy()
for i,(a,b) in enumerate(B):
    if (part=="even" and i%2) or (part=="odd" and i%2==0): continue
    te=np.where((day>=a)&(day<b))[0]; tr=np.where((day<a)&(day>=(a-1461 if win=="4" else 0)))[0]
    if len(te)==0: continue
    pt[te]=m.tree_fit(X[tr],y[tr],seed=i).predict(X[te],num_threads=1); pn[te]=m.net_fit_pred(c[tr],d[tr],y[tr],c[te],d[te],seed=i); print(tag,i,len(tr),flush=True)
os.makedirs("work/pred",exist_ok=True)
if seed: M.to_pickle(f"work/pred/{tag}.pkl")
elif part!="odd": M.to_pickle("work/pred/real.pkl")
np.savez(f"work/pred/{tag}.npz",tree=pt,net=pn)
