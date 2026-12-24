"""1-min bars -> 5-min log-increment tensors per trade date (18:00-17:00 ET, 276 bars). python3 prep.py SYM"""
import sys,numpy as np,pandas as pd
s=sys.argv[1]
df=pd.read_csv(f"data/{s}_1m.csv.gz",usecols=["ts_event","instrument_id","open","high","low","close","volume"],engine="pyarrow")
ts=pd.to_datetime(df.ts_event.astype(str).str.slice(0,19)).dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)
assert ts.is_monotonic_increasing, "unsorted"
print(s,len(df),"dup",ts.duplicated().sum(),"min px",df.low.min())
k=(df.low>0).values; df=df[k]; ts=ts[k]
o,h,l,c,v,iid=[df[x].values for x in ["open","high","low","close","volume","instrument_id"]]
pc=np.r_[o[0],c[:-1]]; roll=np.r_[True,iid[1:]!=iid[:-1]]; pc=np.where(roll,o,pc)
g=np.log(o/pc); H=np.log(h/pc); L=np.log(l/pc); Cc=np.log(c/pc)   # all relative to previous close, roll gap removed
lev=np.cumsum(Cc); base=lev-Cc
t6=ts+pd.Timedelta(hours=6); day=t6.dt.normalize().values; m=(t6.dt.hour*60+t6.dt.minute).values//5
kk=m<276; u,r=np.unique(day,return_inverse=True); key=r*288+m
a=pd.DataFrame(dict(key=key,o=base+g,h=base+H,l=base+L,c=lev,v=v,px=c))[kk]
b=a.groupby("key").agg(o=("o","first"),h=("h","max"),l=("l","min"),c=("c","last"),v=("v","sum"),px=("px","last"))
n=len(u); A=np.full((6,n,276),np.nan); q=b.index.values
for i,x in enumerate(["o","h","l","c","v","px"]): A[i,q//288,q%288]=b[x].values
# fraction of 5-min bars present 03:00-15:55 (bars 108..262)
cov=np.isfinite(A[3][:,108:263]).mean(1); wd=pd.DatetimeIndex(u).dayofweek.values
ok=(cov>=.8)&(wd<5)
print(s,"days",n,"kept",ok.sum(),"rolls",roll.sum()-1)
C=A[3].reshape(-1); C=pd.Series(C).ffill().bfill().values.reshape(n,276)
P=np.empty((n,276)); P.flat=np.r_[C.flat[0],C.reshape(-1)[:-1]]
Oo=np.where(np.isnan(A[0]),P,A[0]);Hh=np.where(np.isnan(A[1]),P,A[1]);Ll=np.where(np.isnan(A[2]),P,A[2])
inc=np.stack([Oo-P,Hh-P,Ll-P,C-P]).astype(np.float32)   # open, high, low, close vs previous bar's close
# days dropped: fold their move into the next kept day's first bar as gap
lost=np.where(ok,0,(C-P).sum(1)); cum=0.
for d in range(n):
    if ok[d]:
        inc[:,d,0]+=cum; cum=0.
    else: cum+=lost[d]
px=pd.Series(A[5].reshape(-1)).ffill().bfill().values.reshape(n,276)[:,107]
np.savez(f"work/{s}.npz",inc=inc[:,ok],vol=np.nan_to_num(A[4][ok]).astype(np.float32),days=u[ok],px=px[ok])
