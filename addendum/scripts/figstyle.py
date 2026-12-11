"""Shared figure style: sans-serif, bold values, no grey text or grey lines."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE = "#2A78D6"
LBLUE = "#7FB2EA"
DBLUE = "#174A8B"
ORANGE = "#EB6834"
LORANGE = "#F2A07B"
DORANGE = "#C4461A"
GREEN = "#14A06F"
DGREEN = "#0B7A52"
RED = "#D7263D"
VIOLET = "#6250D6"
LVIOLET = "#CFC8F6"
LYELLOW = "#F8D98A"
INK = "#000000"

# Mark conventions shared by every chart.
LW = 1.0      # data lines stay thin so that overlapping series remain separable
MS = 2.6      # marker size on data lines
MEW = 0.7     # marker edge width
ELW = 0.6     # error-bar line width
BAR = dict(edgecolor=INK, linewidth=0.5)  # every bar and bar segment carries a black frame


def tint(colour, share):
    """Opaque mix of `colour` with white; `share` is the colour's weight (no alpha, so frames stay black)."""
    from matplotlib.colors import to_rgb
    return tuple(1 - share + share * c for c in to_rgb(colour))


# reader key -> (label, colour, linestyle, marker, filled)
READERS = [
    ("H6_global", "Global", DORANGE, "-", "o", True),
    ("N_gate_raw", "Local count", LORANGE, "--", "s", False),
    ("N_all_weighted", "Soft global", DBLUE, "-", "D", True),
    ("H8_top3", "Top-3", BLUE, "--", "^", False),
    ("H7_max", "Max", LBLUE, ":", "v", True),
    ("N_no_memory", "No memory", VIOLET, "-.", "X", True),
]


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 7.6,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.2,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.grid": False,
        "lines.linewidth": LW,
        "lines.markersize": MS,
        "hatch.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
