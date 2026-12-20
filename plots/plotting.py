"""Publication plots from saved summaries; importing this module runs no simulations.

Confidence levels and quantiles are computed when summarising trials, not here.
Changing any option below only changes the appearance of an existing dataset.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

COLUMN_WIDTH = 246 / 72.27
LABELS = dict(hae="HAE", gae="GAE", powerlaw="Power-law AE", uniform="ULSAE",
              gaussian="GLSAE", classical="Classical", linear="Linear WLSAE",
              cubic="Cubic WLSAE", kaiser="Kaiser WLSAE", mlae="MLAE",
              geometric="Geometric ML", chebae="ChebAE", miqae="Modified IAE")
COLORS = dict(hae="#E69F00", gae="#0072B2", powerlaw="#332288", uniform="#CC6677",
              gaussian="#009E73", classical="#555555", linear="#AA4499",
              cubic="#882255", kaiser="#44AA99", mlae="#666666", geometric="#D55E00",
              chebae="#CC79A7", miqae="#56B4E9")
MARKERS = dict(hae="o", gae="s", powerlaw="D", uniform="v", gaussian="^",
               classical=None, linear="X", cubic="P", kaiser="<")


def _style(tex):
    return {"figure.dpi": 180, "savefig.dpi": 300, "font.family": "serif",
            "font.serif": ["Computer Modern Roman" if tex else "DejaVu Serif"],
            "font.size": 9, "axes.labelsize": 8, "xtick.labelsize": 8,
            "ytick.labelsize": 8, "legend.fontsize": 7.2, "axes.linewidth": .6,
            "lines.markeredgewidth": 0, "xtick.direction": "in",
            "ytick.direction": "in", "xtick.major.width": .6,
            "ytick.major.width": .6, "legend.frameon": False,
            "legend.handletextpad": .4, "legend.labelspacing": .25,
            "axes.grid": False, "savefig.transparent": False,
            "savefig.bbox": None, "figure.autolayout": False,
            "figure.constrained_layout.use": False, "pdf.fonttype": 42,
            "text.usetex": bool(tex), "mathtext.fontset": "cm"}


def _groups(rows, algorithms):
    rows = list(rows)
    names = list(dict.fromkeys(r["algorithm"] for r in rows)) if algorithms is None else list(algorithms)
    if not names or len(names) != len(set(names)):
        raise ValueError("Select at least one method, with no duplicates.")
    groups = {}
    for name in names:
        group = sorted((r for r in rows if r["algorithm"] == name), key=lambda r: r["hardware_cap"])
        if not group:
            raise ValueError(f"No saved results for {name!r}.")
        caps = [r["hardware_cap"] for r in group]
        if len(set(caps)) != len(caps):
            raise ValueError("Select one angle and budget before plotting: duplicate method/cap pairs.")
        groups[name] = group
    return groups


def _appearance(names, labels, colors, markers):
    # Unknown user-defined windows receive deterministic Matplotlib cycle colours.
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return ({**{n: n for n in names}, **LABELS, **(labels or {})},
            {**{n: cycle[i % len(cycle)] for i, n in enumerate(names)}, **COLORS, **(colors or {})},
            {**{n: "o" for n in names}, **MARKERS, **(markers or {})})


def cramer_rao_reference(depths, budget, probability=.95):
    """Local normal error reference, NOT a lower bound on the error quantile.

    Uses floor(Q/M) shots all at M; omits M>Q. It assumes an identified local
    branch and regular angles, and the normal approximation needs many shots.
    """
    depths = np.asarray(depths, dtype=float)
    if (depths.ndim != 1 or np.any(~np.isfinite(depths)) or np.any(depths < 1)
            or np.any(depths != np.floor(depths)) or not np.isfinite(budget)
            or budget < 1 or int(budget) != budget or not 0 < probability < 1):
        raise ValueError("Positive integer depths/budget and probability in (0,1) required.")
    shots = int(budget) // depths.astype(np.int64)
    valid = shots >= 1
    return depths[valid], norm.ppf((1 + probability) / 2) / (2 * depths[valid] * np.sqrt(shots[valid]))


def plot_figure1(rows, *, algorithms=None, labels=None, colors=None, markers=None,
                 figsize=(COLUMN_WIDTH, 2.), linewidth=.85, markersize=2.8,
                 shade=True, shade_alpha=.12, probability=.95, tex=False,
                 show_cr=True, legend_loc="upper right", legend_fontsize=6.6,
                 xlim=None, ylim=None, xticks=None, math_fontset=None):
    """Return (figure, axes); the caller displays/exports them.

    ``algorithms`` controls which saved methods/windows appear and their legend
    order. ``probability`` must match the quantile used to construct ``rows``.
    HAE and GAE are drawn in front with the same line width as the other curves.
    Shading uses the saved pointwise Monte Carlo confidence intervals.
    """
    if not 0 < probability < 1 or not 0 <= shade_alpha <= 1:
        raise ValueError("Probability must lie in (0,1), shade_alpha in [0,1].")
    groups = _groups(rows, algorithms)
    labels, colors, markers = _appearance(groups, labels, colors, markers)
    plot_style = _style(tex)
    if math_fontset is not None:
        plot_style["mathtext.fontset"] = math_fontset
    with plt.rc_context(plot_style):
        fig, ax = plt.subplots(figsize=figsize)
        fig.subplots_adjust(left=.145, right=.975, bottom=.18, top=.965)
        for name, group in groups.items():
            x, y, lo, hi = (np.array([r[key] for r in group], dtype=float) for key in
                            ("hardware_cap", "error_quantile", "ci_low", "ci_high"))
            featured = name in ("hae", "gae")
            if shade:
                ax.fill_between(x, lo, hi, color=colors[name], alpha=shade_alpha, linewidth=0, zorder=1)
            ax.plot(x, y, color=colors[name], linestyle="--" if name == "classical" else "-",
                    linewidth=linewidth, label=labels[name], marker=markers[name],
                    markersize=markersize, zorder=4 if featured else 3)
        selected = [r for group in groups.values() for r in group]
        caps = sorted({r["hardware_cap"] for r in selected})
        if show_cr:
            budgets = {r["budget"] for r in selected}
            if len(budgets) != 1:
                raise ValueError("The local CR reference requires one common query allowance.")
            x, y = cramer_rao_reference(caps, budgets.pop(), probability)
            z = norm.ppf((1 + probability) / 2)
            ax.plot(x, y, color="#222222", linestyle=":", linewidth=.9,
                    label=rf"Local CR $\times {z:.2f}$", zorder=2)
        ax.set(xscale="log", yscale="log", xlabel=r"$M$",
               ylabel=rf"$\epsilon_{{{100*probability:g}}}$",
               xlim=xlim or (min(caps) / 1.5, max(caps) * 1.5))
        if ylim is not None:
            ax.set_ylim(ylim)
        if xticks is not None:
            ax.set_xticks(xticks)
        elif min(caps) == 1 and max(caps) >= 1e6:
            ax.set_xticks([1, 100, 10000, 1000000])
        if legend_loc == 'inside right':
            ax.legend(loc='upper right', bbox_to_anchor=(.98, .86),
                      fontsize=7.2, handlelength=1.8, labelspacing=.25,
                      borderaxespad=0)
        elif legend_loc == 'above right':
            # Reserve a separate legend strip without shrinking the data axes.
            old_height = fig.get_figheight()
            position = ax.get_position().frozen()
            new_height = old_height + .36
            fig.set_figheight(new_height)
            ax.set_position([position.x0, position.y0 * old_height / new_height,
                             position.width, position.height * old_height / new_height])
            fig.legend(*ax.get_legend_handles_labels(), loc='upper right',
                       bbox_to_anchor=(position.x1, .99), ncol=3,
                       fontsize=7.2, handlelength=1.8, columnspacing=1.2,
                       labelspacing=.3, borderaxespad=0)
        else:
            ax.legend(loc=legend_loc, fontsize=legend_fontsize, handlelength=1.8, labelspacing=.15)
        if tex:
            legends = list(fig.legends) + ([ax.get_legend()] if ax.get_legend() is not None else [])
            for legend in legends:
                for text in legend.get_texts():
                    text.set_text(r'\rmfamily ' + text.get_text())
    return fig, ax
