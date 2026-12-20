"""Full-width version of the budget and angle comparison."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
from style import use_prx_style, TEXT_WIDTH, ALGORITHM_COLORS

base = Path('output')
with (base/'data/depth_checks.csv').open() as source:
    rows = list(csv.DictReader(source))
use_prx_style()
fig, (a,b) = plt.subplots(1,2,figsize=(TEXT_WIDTH,2.35))
fig.subplots_adjust(left=.065,right=.99,top=.87,bottom=.17,wspace=.26)
for ax in (a,b):
    ax.set(xscale='log',xlim=(.65,1.55*2**20),xlabel=r'$M$')
    ax.xaxis.set_major_locator(FixedLocator([1,100,10000,1000000]))
    ax.xaxis.set_minor_locator(NullLocator())
a.set(ylim=(-2,16),yticks=[0,5,10,15],ylabel=r'Percentage change in $\epsilon_{95}$')
a.axhline(0,color='.55',lw=.65,ls=':')
b.set(yscale='log',ylim=(4.5e-5,9.5e-3),ylabel=r'Pooled $\epsilon_{95}$')
b.yaxis.set_minor_locator(NullLocator())
styles=[('hae',r'\textbf{HAE}','o'),('gae',r'\textbf{GAE}','s'),
        ('powerlaw','Power-law AE','D'),('uniform','ULSAE','v'),
        ('gaussian','GLSAE','^'),('classical','Classical',None)]
for key,label,marker in styles:
    group=sorted([r for r in rows if r['algorithm']==key],key=lambda r:int(r['M']))
    def values(field):
        return [float(r[field]) for r in group]
    x=values('M')
    color=ALGORITHM_COLORS[key]
    options=dict(color=color,marker=marker,ls='--' if key=='classical' else '-',
                 zorder=5 if key in ('hae','gae') else 3,label=label)
    if key not in ('powerlaw','classical'):
        a.plot(x,values('increase_pct'),**options)
    b.plot(x,values('pooled_p95'),**options)
    b.fill_between(x,values('pooled_lo'),values('pooled_hi'),color=color,lw=0,alpha=.16)
for ax,label in zip((a,b),('a)','b)')):
    ax.text(.035,.96,label,transform=ax.transAxes,ha='left',va='top',fontsize=9,zorder=6)
fig.legend(*b.get_legend_handles_labels(),ncol=6,loc='upper center',
           bbox_to_anchor=(.53,.975),fontsize=7.5,handlelength=1.8,columnspacing=1.6,borderpad=0)
fig.savefig(base/'figures/figure3.pdf',metadata={'CreationDate':None})
