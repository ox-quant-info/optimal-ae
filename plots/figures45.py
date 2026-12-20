"""Generate the two-panel window and performance figures from saved CSVs."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator


HERE = Path('output')
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
from style import use_prx_style, TEXT_WIDTH, ALGORITHM_COLORS, ALGORITHM_MARKERS
use_prx_style(tex=True)
styles={key:(label, ALGORITHM_COLORS[key], ALGORITHM_MARKERS[key],'-')
        for key,label in [('hae',r'\textbf{HAE}'),('gae',r'\textbf{GAE}'),('powerlaw','Power-law AE')]}
styles.update(hae_mle=('HAE--MLE','#222222','p','--'),
              gae_mod=('Modified GAE','#882255','P','--'),
              tilt_mle=('EAE--MLE','#007558','D','-'),
              tilt_ls=('EAE','#62972C','^','-.'))

def panels():
    fig,axes=plt.subplots(1,2,figsize=(TEXT_WIDTH,2.35))
    fig.subplots_adjust(left=.075,right=.99,bottom=.17,top=.76,wspace=.28)
    return fig,axes

def add_legend(fig,handles,ncol):
    leg=fig.legend(handles=handles,ncol=ncol,loc='upper center',
                   bbox_to_anchor=(.53,.995),fontsize=7.5,handlelength=1.8,
                   columnspacing=1.6,labelspacing=.3,borderpad=0)
    fig.canvas.draw()
    bounds=leg.get_window_extent().transformed(fig.transFigure.inverted())
    fig.subplots_adjust(top=bounds.y0-2/72/fig.get_figheight())

def read(name):
    with (HERE/'data'/name).open(newline='') as f:
        return list(csv.DictReader(f))

def series(group,key):
    return np.array([float(r[key]) for r in group])

def cap(ax):
    ax.set(xscale='log',xlim=(.65,1.55*2**20),xlabel=r'$M$')
    ax.xaxis.set_major_locator(FixedLocator([1,100,10000,1000000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(which='minor',length=2,width=.6)

def curve(ax,alg,x,y):
    name,color,marker,ls=styles[alg]
    return ax.plot(x,y,label=name,color=color,marker=marker,ls=ls,
                   zorder=5 if alg in ('hae','gae','tilt_mle') else 3)[0]

def tilt(D):
    # At t=0 the query cost at depth one is Q/D. Increase t until Q*x_1=10.
    if D in (1,10000):
        return 0.
    def feasible(t):
        return np.exp(t*np.arange(D)/D).sum()<=10000
    if feasible(8.):
        return 8.
    lo,hi=0.,8.
    for _ in range(60):
        mid=(lo+hi)/2
        if feasible(mid):
            lo=mid
        else:
            hi=mid
    return lo

rows=read('depth_variants_p95.csv')

Q=100000
D=2048  # representative cap for panel (a); panel (b) uses min(M, Q/10)
m=np.arange(1,D+1)
M=series(rows,'M')
fixed=read('entropic_fixed_ls.csv')
assert np.array_equal(series(fixed,'M'),M)
assert np.array_equal(series(fixed,'t8'),series(rows,'fixed8_ls'))
fig,(a,b)=panels()
a.set(xlim=(0,1.012),yscale='log',ylim=(.0018,14),xlabel=r'$m/D$',
      ylabel=r'$D x_m$')
a.set_xticks([0,.25,.5,.75,1],['0','0.25','0.5','0.75','1'])
a.set_yticks([.01,.1,1,10])
a.text(.035,.96,'a)',va='top',transform=a.transAxes)
cap(b)
baseline=series(rows,'hae')
relative_label=r'$\epsilon_{95}/\epsilon_{\mathrm{HAE}}$'
intervals=read('ratio_intervals.csv')
def band(axis,key,values,color):
    group=[r for r in intervals if r['method']==key]
    assert np.array_equal(series(group,'M'),M)
    np.testing.assert_allclose(series(group,'ratio'),values,rtol=1e-12)
    if key=='hae':
        return
    lo,hi=series(group,'low'),series(group,'high')
    visible=values<=axis.get_ylim()[1]
    axis.fill_between(M,lo,hi,where=visible,color=color,lw=0,alpha=.17,zorder=1)

b.set(ylim=(.65,1.35),yticks=[.7,.8,.9,1,1.1,1.2,1.3],ylabel=relative_label)
b.yaxis.set_minor_locator(NullLocator())
b.text(.929,.96,'b)',va='top',transform=b.transAxes)
handles=[]
for t,col,mk,ls in [(0,*styles['hae'][1:]),(2,'#0072B2','s','--'),(4,'#882255','^','-.'),(8,'#CC4428','v',':'),(None,*styles['tilt_ls'][1:])]:
    w=np.exp((tilt(D) if t is None else t)*m/D)
    x=w/w.sum()
    if t is None:
        assert np.isclose(Q*x[0],10)
        label=r'$t=t(D,Q)$'
        y=series(rows,'tilt_ls')
    elif t==0:
        label=r'$t=0$ (\textbf{HAE})'
        y=series(rows,'hae')
    else:
        label=rf'$t={t}$'
        y=series(fixed,'t'+str(t))
    if t is not None:
        a.plot(m/D,D*x,color=col,ls=ls,marker=mk,ms=2.8,markevery=(64,160),lw=1.0)
    rel=y/baseline
    band(b,'tilt_ls' if t is None else ('hae' if t==0 else f't{t}'),rel,col)
    off=np.flatnonzero(rel>1.35)
    if len(off):
        j=off[0]
        assert np.all(rel[j:]>1.35)
        # Mark the first out-of-range sampled depth, without inventing a value.
        b.annotate('',xy=(M[j],1.348),xytext=(M[j-1],rel[j-1]),
                    arrowprops=dict(arrowstyle='-|>',lw=1.0,color=col,ls=ls,shrinkA=0,shrinkB=0))
        rel[j:]=np.nan
    handles.append(b.plot(M,rel,color=col,ls=ls,marker=mk,ms=2.8,lw=1.3 if t is None else 1.0,label=label)[0])
add_legend(fig,handles,5)
fig.savefig(FIG/'figure4.pdf',metadata={'CreationDate':None})
plt.close(fig)

fig,(b,ax)=panels()
cap(b)
b.set(ylim=(.58,2.06),yticks=[.6,.8,1,1.2,1.4,1.6,1.8,2],ylabel=relative_label)
b.text(.035,.96,'a)',va='top',transform=b.transAxes)
b.yaxis.set_minor_locator(NullLocator())
M=series(rows,'M')
lines={}
for key in ['hae','hae_mle','tilt_ls','tilt_mle','gae','gae_mod','powerlaw']:
    line=curve(b,key,M,series(rows,key)/baseline)
    line.set(markersize=2.8,linewidth=1.3 if key=='tilt_mle' else 1.0)
    band(b,key,series(rows,key)/baseline,line.get_color())
    lines[key]=line
lines['tilt_mle'].set(zorder=7)
order=['hae','hae_mle','tilt_ls','tilt_mle','gae','gae_mod','powerlaw']
add_legend(fig,[lines[k] for k in order],4)


# At the Heisenberg limit t*=0. The entropic variants coincide with HAE and HAE-MLE.
budget=read('budget_variants.csv')
ax.set(xscale='log',xlim=(800,1350000),xlabel=r'Query budget $Q$',
       ylabel=r'$Q\,\epsilon_{95}$')
for key in ['hae','hae_mle','gae','gae_mod','powerlaw']:
    method='gae_combined' if key=='gae_mod' else key
    group=sorted([r for r in budget if r['algorithm']==method],key=lambda r:int(r['budget']))
    q=series(group,'budget')
    assert np.array_equal(q,2**np.arange(10,21)) and np.all(series(group,'trials')==10000)
    line=lines[key]
    featured=key in ('hae','gae')
    ax.plot(q,q*series(group,'p95'),color=line.get_color(),marker=line.get_marker(),
            ls=line.get_linestyle(),ms=2.8 if featured else 2.1,markeredgewidth=.5,
            lw=1.3 if featured else .65,zorder=4 if featured else 3)
    ax.fill_between(q,q*series(group,'p95_low'),q*series(group,'p95_high'),
                    color=line.get_color(),lw=0,alpha=.15 if featured else .065,zorder=1)
ax.set_ylim(5.25,13.15)
ax.text(.035,.96,'b)',va='top',transform=ax.transAxes)
fig.savefig(FIG/'figure5.pdf',metadata={'CreationDate':None})
