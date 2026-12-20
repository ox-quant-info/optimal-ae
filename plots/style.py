"""Publication plotting settings; call use_prx_style explicitly (no import effects)."""
import matplotlib.pyplot as plt

def use_prx_style(tex=True):
    rc = {
        "figure.dpi": 200, "savefig.dpi": 600,
        "font.family": "serif", "font.size": 9,
        "axes.labelsize": 8, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "lines.linewidth": 1.0,
        "lines.markersize": 3.0, "lines.markeredgewidth": 0.0,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": False, "ytick.right": False,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "legend.handletextpad": 0.4, "legend.labelspacing": 0.25,
        "legend.borderaxespad": 0.4, "legend.columnspacing": 0.9,
        "axes.grid": False, "savefig.transparent": True,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    if tex:
        rc.update({"text.usetex": True,
                   "font.serif": ["Computer Modern Roman"],
                   "text.latex.preamble": r"\usepackage{amsmath}"})
    else:                                   # no local TeX: CM-like mathtext
        rc.update({"text.usetex": False, "mathtext.fontset": "cm",
                   "font.serif": ["DejaVu Serif"]})
    plt.rcParams.update(rc)

COLUMN_WIDTH = 246 / 72.27
TEXT_WIDTH = 510 / 72.27
# Fixed algorithm identities, shared by manuscript and exploratory plots.
# Core colours follow Okabe-Ito, with fixed charcoal, window and Power-law
# extensions. GLSAE is teal green; MLAE is charcoal.
ALGORITHM_COLORS = {
    "hae": "#E69F00", "gae": "#0072B2", "gaussian": "#009E73",
    "mlae": "#666666", "geometric": "#D55E00", "chebae": "#CC79A7",
    "miqae": "#56B4E9", "uniform": "#CC6677", "powerlaw": "#332288",
    "cubic": "#882255", "kaiser": "#44AA99", "linear": "#AA4499",
    "classical": "#555555",
}
ALGORITHM_MARKERS = {
    "hae": "o", "gae": "s", "gaussian": "^", "mlae": "v",
    "geometric": "D", "chebae": "+", "miqae": "x", "uniform": "^",
    "powerlaw": "D", "cubic": "P", "kaiser": "v", "linear": "X",
    "classical": "o",
}
# Resource paths and parameter variants use line patterns, never new identities.
VARIANT_LINESTYLES = (
    "-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1)),
    (0, (1, 1, 3, 1)), (0, (7, 2)), (0, (2, 2)), (0, (7, 1, 1, 1)),
    (0, (3, 3, 1, 3)), (0, (1, 3)),
)

# Backward-compatible order for the original seven-method HL plotting routines.
_HL_ORDER = ("hae", "gae", "gaussian", "mlae", "geometric", "chebae", "miqae")
PALETTE = [ALGORITHM_COLORS[name] for name in _HL_ORDER]
MARKERS = [ALGORITHM_MARKERS[name] for name in _HL_ORDER]
