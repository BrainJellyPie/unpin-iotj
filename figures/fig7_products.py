"""Figure 7: maps from other software and maps of a weather service"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import res
from scipy.spatial.distance import cdist
from matplotlib.colors import ListedColormap

H = 2.26
fig = plt.figure(figsize=(W, H))
g = res.example("other_software")
z = res.example("weather_service")
h = 0.792
w = h * H / W
y0 = 0.118
CX = (58, 574)
CY = (26, 632)
wc = w * (CX[1] - CX[0]) / (CY[1] - CY[0])
xs = [0.004, 0.004 + w + 0.0085, 0.004 + 2 * (w + 0.0085)]
A = [fig.add_axes([x, y0, v, h]) for x, v in zip(xs, (w, w, wc))]


def frame(q):
    q.set_xticks([])
    q.set_yticks([])
    [s.set(visible=True, color="#9AA2A9", lw=0.4) for s in q.spines.values()]


a, b, c = A
a.imshow(g["shot"], extent=(-0.5, 95.5, 95.5, -0.5), interpolation="bilinear", aspect="auto")
a.set_title("map from GIS software", fontsize=TK, pad=2.8, loc="center")
b.imshow(g["shot"], extent=(-0.5, 95.5, 95.5, -0.5), interpolation="bilinear", alpha=0.30, aspect="auto")
S, P = g["S"], g["P"]
d = cdist(P, S).min(1)
b.plot(*S.T, "o", ms=6.2, mfc="none", mec=NAVY, mew=1.1)
b.plot(*P[d < 1.5].T, "o", ms=2.7, mfc=BRICK, mec="none")
b.plot(*P[d >= 1.5].T, "x", ms=3.6, mec=dark(OCHRE, 0.8), mew=1.3)
b.set_title("sites recovered from 24 maps", fontsize=TK, pad=2.8, loc="center")
b.plot([5, 5 + 5000 / float(g["mx"])], [91] * 2, c=INK, lw=1.8, solid_capstyle="butt")
b.text(5 + 2500 / float(g["mx"]), 88.5, "5 km", ha="center", va="bottom", fontsize=SM)
for q in (a, b):
    q.set_xlim(-0.5, 95.5)
    q.set_ylim(95.5, -0.5)
    frame(q)
K = z["K"].astype(float)
K[K < 0] = np.nan
CF = ListedColormap([FIELD(v) for v in np.linspace(0.04, 0.96, 7)])
CF.set_bad((0, 0, 0, 0))
c.set_facecolor("#F1F4F5")
c.imshow(np.where(z["gray"], 1.0, np.nan), cmap=ListedColormap(["#E4E2DB"]), interpolation="nearest")
c.imshow(K, cmap=CF, vmin=-0.5, vmax=6.5, interpolation="nearest", alpha=0.80)
c.contour(np.isfinite(K).astype(float), [0.5], colors=["#8A929B"], linewidths=0.35)
S, P, d = z["S"], z["P"], z["d"]
c.plot(*S.T, "o", ms=6.2, mfc="none", mec=NAVY, mew=1.1)
c.plot(*P[d < 1.5].T, "o", ms=2.7, mfc=BRICK, mec="none")
c.plot(*P[d >= 1.5].T, "x", ms=3.6, mec=dark(OCHRE, 0.8), mew=1.3)
c.set_xlim(*CX)
c.set_ylim(CY[1], CY[0])
c.set_aspect("auto")
frame(c)
c.set_title("weather service", fontsize=TK, pad=2.8, loc="center")
c.plot([72, 72 + 190.5], [70] * 2, c=INK, lw=1.8, solid_capstyle="butt")
c.text(72 + 95, 64, "100 km", ha="center", va="bottom", fontsize=SM)
for q, t in zip(A, "abc"):
    letter(q, t, dx=0, dy=2.8)
L = [
    plt.Line2D([], [], marker="o", ls="", ms=5, mfc="none", mec=NAVY, mew=1.0),
    plt.Line2D([], [], marker="o", ls="", ms=3, mfc=BRICK, mec="none"),
    plt.Line2D([], [], marker="x", ls="", ms=3.8, mec=dark(OCHRE, 0.8), mew=1.2),
]
fig.legend(
    L,
    ["true site", "recovered", "false site"],
    loc="lower center",
    ncols=3,
    bbox_to_anchor=((xs[0] + xs[2] + wc) / 2, -0.018),
    columnspacing=1.6,
    handletextpad=0.25,
    handlelength=1.0,
)
x1 = xs[2] + wc + 0.062
e = fig.add_axes([x1, 0.175, 0.985 - x1, 0.735])
u = np.linspace(0, 20, 400)
Q = [
    ("UNPIN", "UNPIN", BRICK, "-", 1.9, "o"),
    ("proposals", "proposals", COPPER, (0, (4, 1.5)), 1.2, "p"),
    ("UTAE", "U-TAE", NAVY, (0, (5, 1.6)), 1.2, "^"),
    ("CenterNet", "CenterNet", TEAL, (0, (2, 1.2)), 1.2, "s"),
    ("HRNet", "HRNet", OCHRE, (0, (1.2, 1.1)), 1.3, "v"),
]
for k, n, cc, ls, lw, mk in Q[::-1]:
    v = np.sort(z["c_" + k])
    e.plot(
        u,
        [(v <= q).mean() for q in u],
        c=cc,
        ls=ls,
        lw=lw,
        label=n,
        zorder=5 if k == "UNPIN" else 3,
        marker=mk,
        markevery=(30, 75),
        ms=3.6,
        mec="white",
        mew=0.4,
    )
v = np.sort(z["chance"])
e.fill_between(u, 0, [(v <= q).mean() for q in u], color="#D9D6CC", lw=0, zorder=1)
e.text(16.9, 0.13, "chance", fontsize=SM, color=SOFT, ha="center", va="center")
e.set_xlim(0, 20)
e.set_ylim(0, 1.33)
e.set_xticks([0, 5, 10, 15, 20])
e.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
e.set_xlabel("distance (km)")
e.set_ylabel("share of stations")
e.grid(True, color=GRID, lw=0.6)
hh, ll = e.get_legend_handles_labels()
e.legend(
    hh[::-1],
    ll[::-1],
    loc="upper left",
    bbox_to_anchor=(-0.035, 1.02),
    ncols=2,
    fontsize=SM,
    handlelength=1.4,
    labelspacing=0.16,
    handletextpad=0.3,
    columnspacing=0.42,
)
letter(e, "d", dx=-26, dy=2.8)
if __name__ == "__main__":
    save(fig, "fig7_products")
