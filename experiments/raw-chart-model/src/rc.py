"""Builds the learning set (real, fake or planted charts) from work/*.npz. See PREREG.md."""
import numpy as np, pandas as pd
from numba import njit
MK=["NQ","ES","RTY","GC","CL","HG"]
TK=dict(NQ=(.25,2,1.24),ES=(.25,5,1.24),RTY=(.1,5,1.24),GC=(.1,10,1.60),CL=(.01,100,1.24),HG=(.0005,2500,1.60))
DB=np.array([108,132,156,180,192,204,216,228,240]); XB=263      # decision bars (03..14 ET), exit = close of bar 262 (15:55)
CAL="data/release_calendar.csv"

@njit(cache=True)
def feats(lev,inc,vol,DB,XB,cost,Xt,Xc,Y,ok):
    """lev[d]=level at start of day d. inc open,high,low,close vs previous bar close."""
    n=lev.shape[0]; B=276; N=n*B
    C=np.empty(N);H=np.empty(N);L=np.empty(N);O=np.empty(N);V=np.zeros(N)
    c=0.
    for d in range(n):
        for i in range(B):
            k=d*B+i; O[k]=c+inc[0,d,i]; H[k]=c+inc[1,d,i]; L[k]=c+inc[2,d,i]; c+=inc[3,d,i]; C[k]=c
    # volume vs mean of same slot (3 bars wide) over the previous 20 days
    for i in range(B):
        a=0.
        for d in range(n):
            if d>=20: V[d*B+i]=np.log((vol[d,i]+5.)/(a/20+5.)); a-=vol[d-20,i]
            a+=vol[d,i]
    hi=np.empty(n);lo=np.empty(n);tr=np.empty(n);cl=np.empty(n)
    for d in range(n):
        hi[d]=H[d*B:(d+1)*B].max(); lo[d]=L[d*B:(d+1)*B].min(); cl[d]=C[(d+1)*B-1]
        p=cl[d-1] if d else O[0]; tr[d]=max(hi[d],p)-min(lo[d],p)
    cv=np.zeros(n)
    for d in range(21,n):
        A=tr[d-14:d].mean(); D=.5*A
        for j in range(len(DB)):
            b=DB[j]; k=d*B+b; p=C[k-1]; ok[d,j]=True; f=0
            for q in range(96):
                m=k-96+q; Xc[d,j,0,q]=(H[m]-p)/A; Xc[d,j,1,q]=(L[m]-p)/A; Xc[d,j,2,q]=(C[m]-p)/A; Xc[d,j,3,q]=V[m]
            for q in range(32):
                m=k-96+3*q
                Xt[d,j,f]=(H[m:m+3].max()-p)/A; Xt[d,j,f+1]=(L[m:m+3].min()-p)/A; Xt[d,j,f+2]=(C[m+2]-p)/A; Xt[d,j,f+3]=V[m:m+3].mean(); f+=4
            for q in range(20):
                e=d-1-q; Xt[d,j,f]=(hi[e]-p)/A; Xt[d,j,f+1]=(lo[e]-p)/A; Xt[d,j,f+2]=(cl[e]-p)/A; f+=3
            Xt[d,j,f]=(H[d*B:k].max()-p)/A; Xt[d,j,f+1]=(L[d*B:k].min()-p)/A; Xt[d,j,f+2]=(p-cl[d-1])/A
            Xt[d,j,f+3]=tr[d-5:d].mean()/tr[d-20:d].mean(); Xt[d,j,f+4]=V[d*B:k].mean()
            Xt[d,j,f+5]=(p-C[k-25])/A; Xt[d,j,f+6]=b
            # trades
            ent=O[k]
            for s in range(2):
                sg=1. if s==0 else -1.; st=ent-sg*D; r=sg*(C[d*B+XB-1]-ent)/D
                for m in range(k,d*B+XB):
                    if m>k and sg*(O[m]-st)<=0: r=sg*(O[m]-ent)/D; break
                    if (sg>0 and L[m]<=st) or (sg<0 and H[m]>=st): r=-1.; break
                Y[d,j,s]=r
            Y[d,j,2]=A
NF=32*4+60+7
def load(): return {s:dict(np.load(f"work/{s}.npz")) for s in MK}
def fake(Z,seed,plant=0.):
    """mirror 5-min bars at random, same flip in all markets at the same bar; drift per era added back; optional planted pattern."""
    rng=np.random.default_rng(seed); days=np.unique(np.concatenate([z["days"] for z in Z.values()])); sg=rng.integers(0,2,(len(days),276))*2-1
    out={}
    for s,z in Z.items():
        i=z["inc"]; g=sg[np.searchsorted(days,z["days"])]; yr=pd.DatetimeIndex(z["days"]).year.values
        J=np.where(g>0,i,np.stack([-i[0],-i[2],-i[1],-i[3]])).astype(np.float64)
        for e in (yr<2023,yr>=2023):
            if e.any(): J[:,e]+=i[3][e].mean(dtype=np.float64)
        if plant:
            # known pattern: move 03:00-10:00 continues 10:00-15:55 by plant x 0.5 ATR
            lv=np.abs(i[1]-i[2]).max(1); tr=np.array([np.ptp(np.cumsum(x)) for x in i[3]]); atr=pd.Series(tr).rolling(14).mean().shift(1).bfill().values
            J[:,:,192:263]+=(np.sign(J[3][:,108:192].sum(1))*plant*.5*atr/71)[None,:,None]
        out[s]=dict(z,inc=J)
    return out
def build(Z,chart=True):
    T=[];CH=[];Ys=[];M=[]
    vix=pd.read_csv("data/vix.csv"); vx=pd.Series(vix.CLOSE.values,index=pd.to_datetime(vix.DATE)); cal=pd.read_csv(CAL,parse_dates=["date"])
    for mi,s in enumerate(MK):
        z=Z[s]; n=len(z["days"]); J=len(DB); Xt=np.full((n,J,NF),np.nan,np.float32); Xc=np.zeros((n,J,4,96),np.float32); Y=np.full((n,J,3),np.nan); ok=np.zeros((n,J),bool)
        feats(np.zeros(n),z["inc"].astype(np.float64),z["vol"].astype(np.float64),DB,XB,0.,Xt,Xc,Y,ok)
        d=pd.DatetimeIndex(z["days"]); tick,pv,cm=TK[s]; c=(4*tick+cm/pv)/(z["px"]*.5*Y[:,0,2]); yr=d.year.values; med=np.nanmedian(c[(yr>=2023)&(yr<=2025)]); c=np.where(yr<2023,med,c)
        v1=vx.shift(0).reindex(vx.index.union(d)).ffill().shift(1).reindex(d).values; v2=vx.pct_change().reindex(vx.index.union(d)).ffill().shift(1).reindex(d).values
        E=[v1,v2,d.dayofweek.values]+[np.isin(d,cal.date[cal.event==e]).astype(float) for e in ("NFP","CPI","GDP","ISM","FOMC")]
        X=np.concatenate([Xt,np.repeat(np.stack(E,1)[:,None],J,1).astype(np.float32),np.full((n,J,1),mi,np.float32)],2)
        di=np.repeat(d.values.astype("datetime64[D]").astype(int)[:,None],J,1)
        k=ok.ravel(); T.append(X.reshape(n*J,-1)[k]); CH.append(Xc.reshape(n*J,4,96)[k]); Ys.append(Y.reshape(n*J,3)[k])
        M.append(pd.DataFrame(dict(mkt=mi,day=di.ravel(),j=np.tile(np.arange(J),n),cost=np.repeat(c,J)))[k])
    X=np.concatenate(T); Y=np.concatenate(Ys); M=pd.concat(M,ignore_index=True)
    # other markets: today's move and last 2h at the same moment
    b=128+60; W=np.full((len(M),12),np.nan,np.float32); key=M.day*16+M.j
    for mi in range(6):
        a=M.mkt.values==mi; q=pd.DataFrame(X[a][:,[b+2,b+5]],index=key[a].values); W[:,2*mi:2*mi+2]=q.reindex(key.values).values
    M["rl"]=Y[:,0]; M["rs"]=Y[:,1]; M["y"]=np.clip((Y[:,0]-Y[:,1])/2,-3,3)
    return np.concatenate([X,W],1),(np.concatenate(CH) if chart else None),M
