"""Reproduce Fig. 6 on W_M = {1,...,M}. Run with NumPy, Matplotlib and LaTeX."""
from pathlib import Path
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
import numpy as np

M = 1000
m = np.arange(1, M + 1, dtype=float)
x = m / M
windows = [
    ('Gaussian', np.exp(-0.5 * (5*x)**2), '#009E73'),
    ('Kaiser', np.i0(5*np.sqrt(1-x**2)) / np.i0(5), '#0072C6'),
    ('Uniform', np.ones_like(x), '#CC6677'),
    ('Linear', 0.01 + x, '#282828'),
    ('Cubic', 0.01 + x**3, '#6725B6'),
    ('Harmonic', 1/m, '#E69F00'),
]
plt.rcParams.update({
    'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'font.size': 8, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.size': 2.8, 'ytick.major.size': 2.8, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
})
fig, ax = plt.subplots(figsize=(245.0809464508/72, 2))
fig.subplots_adjust(left=.117, bottom=.197, right=.973, top=.959)
for label, raw, colour in windows:
    p = raw / raw.sum()
    assert np.all(p > 0) and np.isclose(p.sum(), 1)
    if label == 'Harmonic':
        assert np.allclose(p, 1/(m * np.sum(1/m)))
    if label == 'Uniform':
        assert np.allclose(M*p, 1.)
    primary = label == 'Harmonic'
    style = {'Kaiser': (0,(4,2)), 'Linear': (0,(2,1.5))}.get(label,'-')
    ax.plot(x, M*p, color=colour, lw=1.55 if primary else 1, label=label,
            alpha=1 if primary else .68, zorder=4 if primary else 2, linestyle=style)
ax.set(xlim=(0, 1), ylim=(0, 5), xticks=np.linspace(0, 1, 6), yticks=range(6),
       xlabel=r'$m/M$', ylabel=r'$M\,p(m)$')
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[-1:]+handles[:-1], labels[-1:]+labels[:-1], loc='upper center', bbox_to_anchor=(0.51, 1.01), frameon=False, handlelength=1.4,
          handletextpad=.45, borderaxespad=.25, labelspacing=.24)
fig.savefig(Path('output/figures/figure6.pdf'))
plt.close(fig)
