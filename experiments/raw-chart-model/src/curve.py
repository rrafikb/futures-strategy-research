"""Practice score v unseen score as the trees train longer (4-year window). 4 = 4-year window, all = every past year. python3 curve.py WINDOW PART(0-3)"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pandas as pd; from rc import *; import models as m
seed,part=sys.argv[1],int(sys.argv[2]); Z=load(); X,_,M=build(Z,False); y=M.y.values; day=M.day.values; B=m.blocks()
RD=[10,30,100,150,300,1000]; O={r:np.full(len(y),np.nan) for r in RD}; ins=[]
for i,(a,b) in enumerate(B):
    if i%4!=part: continue
    te=np.where((day>=a)&(day<b))[0]; tr=np.where((day<a)&(day>=(a-1461 if seed=='4' else 0)))[0]; g=m.tree_fit(X[tr],y[tr],seed=i,rounds=1000)
    for r in RD:
        O[r][te]=g.predict(X[te],num_iteration=r,num_threads=1); p=g.predict(X[tr],num_iteration=r,num_threads=1); q=M.iloc[tr].copy(); q["p"]=p; q=q[np.abs(p)>=np.quantile(np.abs(p),.9)].sort_values(["day","mkt","j"]).drop_duplicates(["day","mkt"])
        if i>=2: ins.append((r,i,(np.where(q.p>0,q.rl,q.rs)-q.cost).mean()))
np.savez(f"work/curve_{seed}_{part}.npz",ins=np.array(ins),**{f"r{r}":O[r] for r in RD})
if part==0: M.to_pickle(f"work/curve_{seed}.pkl")
