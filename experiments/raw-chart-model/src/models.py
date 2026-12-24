import numpy as np, pandas as pd, os
def blocks():  # half-year test blocks 2015H1..2026H2
    r=[(np.datetime64(f"{y}-{a}"),np.datetime64(b if a=="01-01" else f"{y+1}-01-01")) for y in range(2015,2027) for a,b in (("01-01",f"{y}-07-01"),("07-01",""))]
    return [(int(a.astype("datetime64[D]").astype(int)),int(b.astype("datetime64[D]").astype(int))) for a,b in r]
P=dict(objective="regression",learning_rate=.03,num_leaves=15,min_data_in_leaf=500,feature_fraction=.3,bagging_fraction=.7,bagging_freq=1,lambda_l2=10,max_bin=63,verbose=-1,feature_pre_filter=False)
NR=150
def tree_fit(X,y,seed=0,nthreads=1,rounds=NR):
    import lightgbm as lgb
    return lgb.train(dict(P,seed=seed,num_threads=nthreads),lgb.Dataset(X,y,categorical_feature=[X.shape[1]-13]),rounds)
# ---- small convolution net in jax ----
def net_prep(X,Xc):
    D=X[:,128:].copy(); mk=D[:,-13].astype(int); D[:,-13]=0; D=np.nan_to_num(D,nan=0.)
    oh=np.eye(6,dtype=np.float32)[mk]; return Xc,np.c_[D,oh].astype(np.float32)
def _net():
    import jax,jax.numpy as jnp
    def init(k,nd):
        ks=jax.random.split(k,8); g=lambda k,s,f:jax.random.normal(k,s)*np.sqrt(2/f)
        return dict(c1=g(ks[0],(5,4,16),20),b1=jnp.zeros(16),c2=g(ks[1],(5,16,32),80),b2=jnp.zeros(32),c3=g(ks[2],(5,32,32),160),b3=jnp.zeros(32),
          d=g(ks[3],(nd,32),nd),bd=jnp.zeros(32),h=g(ks[4],(12*32+32,48),416),bh=jnp.zeros(48),o=jnp.zeros((48,1)),bo=jnp.zeros(1))
    def fwd(p,c,d,key=None):
        x=jnp.transpose(c,(0,2,1))
        for a,b in (("c1","b1"),("c2","b2"),("c3","b3")):
            # width-5 stride-2 convolution written as one matrix product (faster on cpu)
            n=x.shape[1]; q=jnp.pad(x,((0,0),(1,2),(0,0))); q=jnp.concatenate([q[:,i:i+n-1:2] for i in range(5)],2)
            x=jax.nn.relu(q@p[a].reshape(-1,p[a].shape[2])+p[b])
        z=jnp.concatenate([x.reshape(x.shape[0],-1),jax.nn.relu(d@p["d"]+p["bd"])],1)
        if key is not None:
            z=z*jax.random.bernoulli(key,.7,z.shape)/.7
        return (jax.nn.relu(z@p["h"]+p["bh"])@p["o"]+p["bo"])[:,0]
    def loss(p,c,d,y,key): return jnp.mean((fwd(p,c,d,key)-y)**2)
    def step(s,b):
        p,m,v,t=s; c,d,y,key=b; g=jax.grad(loss)(p,c,d,y,key); t=t+1; tm=jax.tree_util.tree_map
        m=tm(lambda a,b:.9*a+.1*b,m,g); v=tm(lambda a,b:.999*a+.001*b*b,v,g)
        p=tm(lambda w,a,b:w*(1-1e-5)-1e-3*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-8),p,m,v); return (p,m,v,t),0.
    return init,jax.jit(fwd),jax.jit(lambda s,b:jax.lax.scan(step,s,b))
_N=None
def net_fit_pred(c,d,y,ct,dt,seed=0,epochs=4,bs=512,nens=2):
    global _N
    import jax,jax.numpy as jnp
    if _N is None: _N=_net()
    init,fwd,step=_N; mu,sd=d.mean(0),d.std(0)+1e-6; d=np.clip((d-mu)/sd,-5,5); dt=np.clip((dt-mu)/sd,-5,5); out=0
    for e in range(nens):
        k=jax.random.PRNGKey(seed*100+e); p=init(k,d.shape[1]); z=jax.tree_util.tree_map(jnp.zeros_like,p); s=(p,z,z,0.); rng=np.random.default_rng(seed*100+e)
        for ep in range(epochs):
            q=rng.permutation(len(y))
            nb=len(q)//bs; G=16   # 16 minibatches per call
            for i in range(0,nb-G+1,G):
                b=q[i*bs:(i+G)*bs]; k,k2=jax.random.split(k)
                s,_=step(s,(c[b].reshape(G,bs,4,96),d[b].reshape(G,bs,-1),y[b].reshape(G,bs),jax.random.split(k2,G)))
        pr=[]
        n=len(ct); pad=(-n)%2048; C=np.concatenate([ct,np.zeros((pad,4,96),np.float32)]); DD=np.concatenate([dt,np.zeros((pad,d.shape[1]),np.float32)])
        for i in range(0,n+pad,2048): pr.append(np.asarray(fwd(s[0],C[i:i+2048],DD[i:i+2048])))
        out=out+np.concatenate(pr)[:n]
    return out/nens
# ---- turning forecasts into trades ----
def scale(p,M,B):  # divide by std of own forecasts over the previous 2 blocks (unseen forecasts only)
    o=np.full(len(p),np.nan); d=M.day.values
    for i in range(2,len(B)):
        k=(d>=B[i-2][0])&(d<B[i-1][1])&np.isfinite(p); t=(d>=B[i][0])&(d<B[i][1]); o[t]=p[t]/p[k].std()
    return o
def trades(p,M,B,top=.10,first=2):
    """threshold = top share of |p| over the previous two blocks; first signal per market-day."""
    d=M.day.values; pick=[]
    for i in range(first,len(B)):
        k=(d>=B[i-2][0])&(d<B[i-1][1])&np.isfinite(p)
        if not k.any(): continue
        th=np.quantile(np.abs(p[k]),1-top); t=np.where((d>=B[i][0])&(d<B[i][1])&(np.abs(p)>=th))[0]; pick.append(t)
    T=M.iloc[np.concatenate(pick)].copy(); T["p"]=p[T.index]; T=T.sort_values(["day","mkt","j"]).drop_duplicates(["day","mkt"])
    T["side"]=np.sign(T.p); T["gross"]=np.where(T.side>0,T.rl,T.rs); T["net"]=T.gross-T.cost; T["long"]=T.rl-T.cost; T["other"]=np.where(T.side>0,T.rs,T.rl)-T.cost
    T["yr"]=pd.to_datetime(T.day,unit="D").dt.year; return T
def stat(T):
    if len(T)==0: return dict(n=0)
    D=T.groupby("day").net.sum(); n=len(T); r=T.net-T.net.mean(); u=r.groupby(T.day).sum(); se=np.sqrt((u**2).sum())/n
    return dict(n=n,gross=T.gross.mean(),net=T.net.mean(),t=T.net.mean()/se,win=(T.net>0).mean(),sumR=T.net.sum(),no10=np.sort(D.values)[:-10].sum(),long=T["long"].mean(),other=T.other.mean(),share_long=(T.side>0).mean())
