"""Common style of the figures, as wide as the text of the IEEE two-column format (516 pt)"""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt, numpy as np, glob, os
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap as LSC, to_rgb, to_hex
from matplotlib.patches import FancyBboxPatch, Polygon, PathPatch, Circle, Ellipse, Rectangle
from matplotlib.path import Path
import res

D = os.path.dirname(os.path.abspath(__file__))
for f in glob.glob(D + "/*.ttf"):
    fm.fontManager.addfont(f)
MED, SEMI = "InterFig Medium", "InterFig SemiBold"
W = 516 / 72.27  # inches
INK, SOFT, GRID = "#22303C", "#5B6672", "#E3E1DA"
NAVY, BRICK, OCHRE, TEAL, SAGE, PLUM, COPPER, SLATE = (
    "#24507A",
    "#AE3A30",
    "#B9821B",
    "#23807C",
    "#6A8A48",
    "#7A4A85",
    "#BC6532",
    "#6F7A86",
)
TK, SM, LB = (
    7.8,
    7.6,
    8.2,
)  # point sizes: ticks and legends, small notes, axis labels (Inter at 8 pt is as tall as Times at 10 pt)
mpl.rcParams.update(
    {
        "font.family": "InterFig",
        "font.size": 8.2,
        "axes.titlesize": 7.8,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.8,
        "axes.titlelocation": "left",
        "axes.titlepad": 3.5,
        "axes.titleweight": "normal",
        "axes.labelpad": 1.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8A929B",
        "axes.linewidth": 0.7,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": "#8A929B",
        "ytick.color": "#8A929B",
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.minor.size": 1.2,
        "ytick.minor.size": 1.2,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
        "legend.frameon": False,
        "legend.handlelength": 1.3,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 1.0,
        "legend.borderpad": 0.1,
        "legend.labelspacing": 0.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 400,
        "mathtext.fontset": "custom",
        "mathtext.rm": "InterFig",
        "mathtext.it": "InterFig:italic",
        "mathtext.bf": "InterFig:bold",
        "mathtext.sf": "InterFig",
        "mathtext.cal": "InterFig",
        "axes.unicode_minus": True,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "axes.axisbelow": True,
    }
)


def lab(c):
    c = np.array(to_rgb(c))
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = (
        np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
        @ c
        / np.array([0.9505, 1, 1.089])
    )
    f = np.where(m > 0.008856, np.cbrt(m), 7.787 * m + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def rgb(L):
    fy = (L[..., 0] + 16) / 116
    f = np.stack([fy + L[..., 1] / 500, fy, fy - L[..., 2] / 200], -1)
    x = np.where(f**3 > 0.008856, f**3, (f - 16 / 116) / 7.787) * np.array([0.9505, 1, 1.089])
    c = x @ np.linalg.inv(np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])).T
    c = np.clip(c, 0, 1)
    return np.clip(np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c), 0, 1)


def ramp(name, cols, n=256):
    """color map with evenly changing lightness between the given colors"""
    A = np.array([lab(c) for c in cols])
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
    t /= t[-1]
    u = np.linspace(0, 1, n)
    from_ = np.stack([np.interp(u, t, A[:, i]) for i in range(3)], 1)
    return LSC.from_list(name, rgb(from_), n)


FIELD = ramp("field", ["#F8F1DE", "#E7CF95", "#A9BF94", "#4F9C9A", "#2E6C95", "#2C4A7C"])
EVID = ramp("evid", ["#FCF8EF", "#F2D699", "#DE9A45", "#BF5434", "#8C2B33"])
DIV = ramp("div", ["#2E6C95", "#93B9C6", "#F8F4EA", "#E2AE8B", "#B0382E"])
BLUES = ramp("bl", ["#F7F4EA", "#BFD3CF", "#5FA3A6", "#2E6C95", "#24407A"])


def mix(c, a, b="#FFFFFF"):
    return to_hex(np.array(to_rgb(c)) * a + np.array(to_rgb(b)) * (1 - a))


def letter(ax, s, dx=-22, dy=3.5, **k):
    ax.annotate(
        s,
        (0, 1),
        xycoords="axes fraction",
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=9.6,
        fontweight="bold",
        ha="left",
        va="baseline",
        annotation_clip=False,
        **k,
    )


def dark(c, a=0.72):
    return mix(c, a, "#101820")  # text in the hue of a series, dark enough to read


def _lum(c):
    c = np.array(to_rgb(c))
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c @ [0.2126, 0.7152, 0.0722]


def on(c):
    """white or ink, whichever reads better on the color c"""
    k = "#101A24"
    return "white" if 1.05 / (_lum(c) + 0.05) > (_lum(c) + 0.05) / (_lum(k) + 0.05) else k


def save(fig, name, **k):
    os.makedirs(res.RESULTS / "figures", exist_ok=True)
    fig.savefig(res.RESULTS / f"figures/{name}.pdf", bbox_inches=None, **k)
    print(name, "%.2f x %.2f in, %.2f:1" % (*fig.get_size_inches(), fig.get_figwidth() / fig.get_figheight()))
