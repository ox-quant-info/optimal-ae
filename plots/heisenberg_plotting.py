"""Heisenberg-limit comparison (Figure 2)."""
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np

from style import (ALGORITHM_COLORS, ALGORITHM_MARKERS, COLUMN_WIDTH,
                    TEXT_WIDTH, use_prx_style)

LABELS = dict(hae='HAE', gae='GAE', gaussian='GLSAE', powerlaw='Power-law AE',
              mlae='MLAE', geometric='Geometric ML', chebae='ChebAE',
              miqae='Modified IAE')
DEFAULT_METHODS = list(LABELS)
LABELS.update(uniform="ULSAE", cubic="Cubic WLSAE")


def _draw(ax, rows, methods, metric, percentile, reference, reference_origin, uncertainty, crb_reference=False):
    lows, highs = [], []
    budgets = sorted({r['budget'] for r in rows})
    for name in methods:
        group = sorted((r for r in rows if r['algorithm'] == name), key=lambda r:r['budget'])
        if [r['budget'] for r in group] != budgets:
            raise ValueError(f'Missing or duplicate budget results for {name}')
        x = np.array([r['budget'] for r in group], dtype=float)
        y = x*np.array([r[metric] for r in group])
        lo = x*np.array([r[metric+'_low'] for r in group])
        hi = x*np.array([r[metric+'_high'] for r in group])
        if not np.all(np.isfinite([y, lo, hi])) or np.any(lo > y) or np.any(y > hi):
            raise ValueError('Invalid quantile or interval')
        lows.extend(lo); highs.extend(hi)
        featured = name in ('hae', 'gae')
        color = ALGORITHM_COLORS[name]
        if uncertainty == 'bands':
            ax.fill_between(x, lo, hi, color=color, alpha=.15 if featured else .065,
                            linewidth=0, zorder=1)
        else:
            ax.errorbar(x, y, yerr=[y-lo, hi-y], fmt='none', ecolor=color,
                        alpha=.5 if featured else .3, elinewidth=.5, capsize=0, zorder=1)
        ax.plot(x, y, color=color, marker=ALGORITHM_MARKERS[name], label=LABELS[name],
                linestyle='--' if name in ('chebae', 'miqae') else '-',
                markersize=2.8 if featured else 2.1, markeredgewidth=.5,
                linewidth=1.3 if featured else .65, zorder=4 if featured else 3)
    if reference is not None:
        if reference <= 0 or reference_origin <= 1 or min(budgets) <= 1:
            raise ValueError('The square-root-log guide requires positive amplitude and Q > 1')
        grid = np.geomspace(min(budgets), max(budgets), 250)
        guide = reference*np.sqrt(np.log(grid)/np.log(reference_origin))
        ax.plot(grid, guide, color='#555555', linestyle=':', linewidth=.85,
                label=r'$\propto\sqrt{\log Q}$', zorder=2)
        lows.extend(guide); highs.extend(guide)
    if crb_reference:
        # Local Fisher-information optimum under a HARD total query budget.
        # Gaussian absolute-error quantiles, not universal quantile lower bounds.
        crb = NormalDist().inv_cdf((1 + percentile/100)/2)/2
        ax.axhline(crb, color='black', linestyle='-.', linewidth=.85,
                   label='Ideal CRB (Gaussian)', zorder=2)
        lows.append(crb); highs.append(crb)
    span = max(max(highs)-min(lows), .01*max(highs), 1e-12)
    ax.set_ylim(max(0., min(lows)-.08*span), max(highs)+.08*span)
    ax.set_xscale('log')
    ax.set_xlabel(r'Query budget $Q$')
    ax.set_ylabel(rf'$Q\,\epsilon_{{{percentile}}}$')
    ax.tick_params(labelsize=8)


def _tighten_legend_gap(figure, legend):
    """Keep two points between the measured legend and the plot frames."""
    figure.canvas.draw()
    bounds = legend.get_window_extent().transformed(figure.transFigure.inverted())
    figure.subplots_adjust(top=bounds.y0 - 2 / 72 / figure.get_figheight())


def make_figures(rows, *, angle=.5, methods=None, uncertainty='bands', tex=True,
                 p95_reference=7., median_reference=2.3, reference_origin=2000.,
                 crb_reference=False, p95_break=None):
    """Return main p95 and supplementary two-panel figures from saved summaries.

    Reference amplitudes are display constants, never fitted to these data.
    The guide is A*sqrt(log(Q)/log(reference_origin)), using natural logarithms.
    Set either reference amplitude to None to omit that guide.
    """
    methods = list(DEFAULT_METHODS if methods is None else methods)
    if not methods or len(set(methods)) != len(methods) or set(methods)-set(LABELS):
        raise ValueError('Choose a nonempty, unique subset of the supported algorithms')
    if uncertainty not in ('bands', 'bars'):
        raise ValueError("uncertainty must be 'bands' or 'bars'")
    selected = [r for r in rows if r['angle'] == angle and r['algorithm'] in methods]
    if not selected:
        raise ValueError('No completed results for this angle and these algorithms')
    use_prx_style(tex=tex)
    plt.rcParams['savefig.transparent'] = False

    def bold(legend):
        for label in legend.get_texts():
            if label.get_text() in ('HAE', 'GAE'):
                label.set_fontweight('bold')
                if tex:
                    label.set_text(r'\textbf{' + label.get_text() + '}')
            if tex:
                label.set_text(r'\rmfamily ' + label.get_text())

    main, ax = plt.subplots(figsize=(COLUMN_WIDTH, 3.0))
    main.subplots_adjust(left=.145, right=.985, bottom=.14, top=.735)
    _draw(ax, selected, methods, 'p95', 95, p95_reference, reference_origin, uncertainty, crb_reference)
    legend = main.legend(*ax.get_legend_handles_labels(), ncol=2, loc='upper center',
        bbox_to_anchor=(.55,.995), fontsize=7.5, handlelength=1.8,
        columnspacing=1., labelspacing=.25, borderpad=0)
    bold(legend)
    _tighten_legend_gap(main, legend)

    panels, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.35), sharex=True)
    panels.subplots_adjust(left=.065, right=.99, bottom=.17, top=.76, wspace=.26)
    for current, metric, percentile, ref, title in zip(
            axes, ['median','p95'], [50,95], [median_reference,p95_reference],
            ['a)', 'b)']):
        _draw(current, selected, methods, metric, percentile, ref, reference_origin, uncertainty, crb_reference)
        current.text(.035, .96, title, transform=current.transAxes,
                     ha='left', va='top', fontsize=9, zorder=5)
    legend = panels.legend(*axes[1].get_legend_handles_labels(), ncol=6 if len(methods) > 8 else 5, loc='upper center',
        bbox_to_anchor=(.53,.995), fontsize=7.5, handlelength=1.8,
        columnspacing=1.6, labelspacing=.3, borderpad=0)
    bold(legend)
    _tighten_legend_gap(panels, legend)
    if p95_break is not None:
        cut_low, cut_high = p95_break
        lower = axes[1]
        ymin, ymax = lower.get_ylim()
        if not ymin < cut_low < cut_high < ymax:
            raise ValueError('Axis break must lie strictly inside the p95 limits')
        position = lower.get_position().frozen()
        lower_fraction, gap_fraction = .78, .045
        lower.set_position([position.x0, position.y0, position.width,
                            position.height * lower_fraction])
        upper = panels.add_axes([position.x0,
            position.y0 + position.height * (lower_fraction + gap_fraction),
            position.width, position.height * (1-lower_fraction-gap_fraction)],
            sharex=lower)
        _draw(upper, selected, methods, 'p95', 95, p95_reference,
              reference_origin, uncertainty, crb_reference)
        lower.set_ylim(ymin, cut_low)
        upper.set_ylim(cut_high, ymax)
        upper.set_yticks([18, 22])
        lower.set_yticks([6, 8, 10, 12])
        lower.spines['top'].set_visible(False)
        upper.spines['bottom'].set_visible(False)
        upper.tick_params(axis='x', which='both', bottom=False, top=False,
                          labelbottom=False)
        upper.set_xlabel(''); upper.set_ylabel('')
        lower.yaxis.set_label_coords(-.115, .5/lower_fraction)
        for annotation in list(lower.texts):
            if annotation.get_text() == 'b)': annotation.remove()
        upper.text(position.x0 + .035 * position.width,
                   position.y0 + .96 * position.height, 'b)', transform=panels.transFigure,
                   ha='left', va='top', fontsize=9, zorder=5)
        # Fixed-size diagonal marks at both edges of the omitted interval.
        for current, height in [(lower, 1), (upper, 0)]:
            current.plot([0, 1], [height, height], transform=current.transAxes,
                linestyle='none', marker=[(-1, -.5), (1, .5)], markersize=6,
                color='black', markeredgewidth=.7, clip_on=False, zorder=10)
    return {'p95':main, 'two_panel':panels}
