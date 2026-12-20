import csv
from pathlib import Path
from plotting import plot_figure1, COLUMN_WIDTH
from heisenberg_plotting import make_figures

def read(name):
    with Path('output/data', name).open() as f:
        return [dict(angle=.5,algorithm=r['algorithm'], **{k: float(v) for k, v in r.items()
                                                  if k != 'algorithm'}) for r in csv.DictReader(f)]

fig, _ = plot_figure1(read('depth.csv'),
    algorithms=['hae','gae','powerlaw','uniform','gaussian','classical'],
    tex=True, show_cr=False, legend_loc='inside right', shade=True, shade_alpha=.12,
    figsize=(COLUMN_WIDTH,2.0), linewidth=.85, markersize=2.8)
fig.savefig('output/figures/figure1.pdf', metadata={'CreationDate': None})
fig = make_figures(read('budget_variants.csv'), tex=True, p95_break=(13,17))['two_panel']
fig.savefig('output/figures/figure2.pdf', dpi=600, transparent=False, metadata={'CreationDate': None})
