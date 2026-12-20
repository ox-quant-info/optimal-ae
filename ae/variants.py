"""Appendix variants. The schedule is independent of observed outcomes."""
import math
from decimal import Decimal, localcontext

import numpy as np
from .algorithms import sample_cosine, window, make_design
from .estimators import fit_interval, fit_ls
from .mle import fit

def schedule(D,cfg,v):
    if D==1:return [],(1,1,cfg['budget'])
    with localcontext() as ctx:
        ctx.prec=60;r=Decimal(v['r']);x=Decimal(1);depths=[]
        while x<=D:
            d=int(x)
            if not depths or d!=depths[-1]:depths.append(d)
            x*=r
    lows=[1]+depths[:-1] if v['bands'] else [1]*len(depths)
    # Keep original GAE's normalised shot profile; replace log(2) by log(r).
    w=[math.log(16/cfg['delta'])/math.log(float(v['r']))+len(depths)-1-j for j in range(len(depths))]
    mean2=[a+b for a,b in zip(lows,depths)]
    scale=2*cfg['fraction']*cfg['budget']/math.fsum(x*y for x,y in zip(w,mean2))
    while True:
        n=[math.floor(scale*x) for x in w];cost2=sum(x*y for x,y in zip(n,mean2))
        if cost2<=2*cfg['fraction']*cfg['budget']:break
        scale=math.nextafter(scale,0.)
    lo=max(1,D//2) if v['bands'] else 1
    final=(2*cfg['budget']-cost2)//(lo+D)
    if min(n)<1 or final<1:raise ValueError(f'Infeasible D={D}, variant={v}')
    return list(zip(lows,depths,n)),(lo,D,final)

def trial(rng,D,cfg,v,plan):
    if D==1:
        plus=int(sample_cosine(rng,cfg['angle'],1,cfg['budget']))
        return (float(np.arctan2(np.sqrt(cfg['budget']-plus),np.sqrt(plus))),cfg['budget'],cfg['budget'],1)
    blocks,final=plan
    # Preserve production's random draw order: all depths, then all outcomes.
    counts=[]
    for lo,hi,n in [*blocks,final]:
        p=np.zeros(hi+1);p[lo:]=1/(hi-lo+1)
        if not v['bands']:p=window({'kind':'uniform'},hi)
        counts.append(rng.multinomial(n,p))
    observations=[(c,2*sample_cosine(rng,cfg['angle'],np.arange(len(c)),c)-c) for c in counts]
    cc=np.zeros(D+1,dtype=np.int64);ss=cc.copy();interval=(0.,np.pi/2)
    for j,((lo,hi,n),(c,s)) in enumerate(zip([*blocks,final],observations)):
        cc[:len(c)]+=c;ss[:len(s)]+=s
        fc,fs=(cc,ss) if v['cumulative'] else (c,s)
        scale=hi if j<len(blocks) else np.sqrt(fc@np.arange(len(fc),dtype=float)**2)
        K=math.ceil((interval[1]-interval[0])*cfg['grid_factor']*scale)
        estimate=fit_interval(fc,fs,interval,K,loss=v['loss'],refine=False)
        if j<len(blocks):interval=(max(0.,estimate-1/hi),min(np.pi/2,estimate+1/hi))
    return estimate,int(cc@np.arange(D+1)),int(cc.sum()),int(np.flatnonzero(cc)[-1])


def simulate(method, Q, D, group, seed, size):
    rng = np.random.default_rng(seed)
    errors = np.empty(size)
    queries = np.empty(size, dtype=int)
    if method in ('gae_combined', 'gae_mod'):
        cfg = dict(angle=.5, budget=Q, delta=.05, grid_factor=50.,
                   fraction=.25 if group == 'budget' else .5)
        variant = dict(r='2', loss='mle', cumulative=True, bands=True)
        plan = schedule(D, cfg, variant)
        for i in range(size):
            estimate, queries[i], _, _ = trial(rng, D, cfg, variant, plan)
            errors[i] = abs(estimate - .5)
    else:
        specs = None if method == 'hae_mle' else {
            'tilt': dict(kind='tilted_harmonic', dynamic=True, beta_cap=8., kappa=10., budget=Q)}
        plan = make_design('hae', Q, D, window_specs=specs)
        w = window(plan['window'], D)
        m = np.arange(D+1)
        for i in range(size):
            while True:
                c = rng.multinomial(plan['shots'], w)
                if int(c @ m) <= 2 * plan['shots'] * plan['mean_depth']:
                    break
            s = 2 * sample_cosine(rng, .5, m, c) - c
            estimate = fit_ls(c, s, 50., exact=True) if method == 'tilt_ls' else fit(c, s, 50.)
            errors[i], queries[i] = abs(estimate - .5), c @ m
    return errors, queries
