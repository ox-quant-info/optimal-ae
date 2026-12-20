"""Exact midpoint-grid MLE using conservative binomial interval bounds."""
import numpy as np
from .estimators import midpoint_grid_size

def fit(c,s,grid_factor=50.):
    m=np.flatnonzero(c); n=c[m].astype(float); plus=(c[m]+s[m])/2; minus=n-plus
    K=midpoint_grid_size(m,n,grid_factor); step=np.pi/(2*K)
    empirical=plus/n
    def nll(p):
        return -(plus[:,None]*np.log(np.maximum(p,1e-300))+minus[:,None]*np.log(np.maximum(1-p,1e-300))).sum(axis=0)
    def values_at(idx):
        phase=m[:,None]*((idx+.5)*step)
        return (-plus[:,None]*np.log(np.maximum(np.cos(phase)**2,1e-300))
                -minus[:,None]*np.log(np.maximum(np.sin(phase)**2,1e-300))).sum(axis=0)
    # Start with a coarse full-domain scan; this only supplies an incumbent.
    coarse=(np.arange(256)+.5)*np.pi/512
    idx=np.unique(np.clip((coarse/step-.5).astype(np.int64),0,K-1))
    values=values_at(idx)
    win=np.argmin(values);best=float(values[win]);bestidx=int(idx[win])
    left=np.array([0],dtype=np.int64);right=np.array([K-1],dtype=np.int64)
    while len(left):
        keep_l=[];keep_r=[]
        for start in range(0,len(left),2048):
            l=left[start:start+2048];r=right[start:start+2048]
            a=m[:,None]*((l+.5)*step);b=m[:,None]*((r+.5)*step)
            pa=np.cos(a)**2;pb=np.cos(b)**2
            pmin=np.minimum(pa,pb);pmax=np.maximum(pa,pb)
            has_max=np.ceil(a/np.pi-1e-12)<=np.floor(b/np.pi+1e-12)
            has_min=np.ceil(a/np.pi-.5-1e-12)<=np.floor(b/np.pi-.5+1e-12)
            pmax=np.where(has_max,1.,pmax);pmin=np.where(has_min,0.,pmin)
            lower=nll(np.clip(empirical[:,None],pmin,pmax))
            # A positive tolerance retains numerical borderline nodes.
            take=lower<=best+1e-8*max(1.,best)
            l=l[take];r=r[take]
            single=l==r
            if single.any():
                ix=l[single];val=values_at(ix)
                order=np.lexsort((ix,val));j=order[0]
                if val[j]<best or (val[j]==best and ix[j]<bestidx):best=float(val[j]);bestidx=int(ix[j])
            l=l[~single];r=r[~single];mid=(l+r)//2
            keep_l.extend([l,mid+1]);keep_r.extend([mid,r])
        left=np.concatenate(keep_l) if keep_l else np.array([],dtype=np.int64)
        right=np.concatenate(keep_r) if keep_r else np.array([],dtype=np.int64)
    return float((bestidx+.5)*step)
