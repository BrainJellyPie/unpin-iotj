"""Figure 3: example sequences and recovered sites"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import res
from scipy.spatial.distance import cdist

z = res.example("examples")
NAMES = [res.SHORT[q] for q in res.SEEN] + ["Smoother, 3 px", "Smoother, 5 px", "Smoother, 8 px"]
lx, g = 0.1005, 0.0054
w = (1 - lx - 0.003 - 7 * g) / 8
H = 3 * w * W + 0.345
fig = plt.figure(figsize=(W, H))
h = w * W / H
y1 = 1 - 0.160 / H - h
y2 = y1 - 0.143 / H - h
y3 = y2 - 0.026 / H - h  # inches: titles, scores, gap
for k, r in enumerate(NAMES):
    X = z[f"{k}_X"]
    S, P, Q = [z[f"{k}_{a}"] for a in "SPQ"]
    f1, e, PX = z[f"{k}_m"]
    lo, hi = np.quantile(X, [0.01, 0.99])
    x = lx + k * (w + g)
    d = cdist(P, S).min(1) if len(P) else np.zeros(0)
    ok = d < 1.5
    A = [fig.add_axes([x, y, w, h]) for y in (y1, y2, y3)]
    kw = dict(cmap=FIELD, vmin=lo, vmax=hi, origin="lower", interpolation="nearest")
    A[0].imshow(X, **kw)
    A[0].set_title(r, fontsize=7.4, pad=2.6, loc="center")
    A[1].imshow(X, alpha=0.28, **kw)
    A[1].plot(*S.T, "o", ms=5.0, mfc="none", mec=NAVY, mew=0.9)
    A[1].plot(*P[ok].T, "o", ms=2.3, mfc=BRICK, mec="none")
    A[1].plot(*P[~ok].T, "x", ms=3.3, mec=dark(OCHRE, 0.8), mew=1.2)
    c = cdist(S, S)
    good = [
        i
        for i in range(len(S))
        if len(P) and cdist(P, S[i : i + 1]).min() < 1.5 and (S[i] > 5).all() and (S[i] < 90).all()
    ] or [0]
    i = min(good, key=lambda i: np.sort(c[i])[1:3].sum() if len(S) > 2 else 0)
    s = S[i]
    R = 5.5  # the most crowded recovered site
    A[2].imshow(X, alpha=0.62, **kw)
    A[2].plot(*S.T, "o", ms=9.5, mfc="none", mec=NAVY, mew=1.1)
    A[2].plot(*Q.T, "D", ms=3.4, mfc=OCHRE, mec="white", mew=0.5)
    A[2].plot(*P.T, "o", ms=3.6, mfc=BRICK, mec="white", mew=0.5)
    for q in A:
        q.set_xticks([])
        q.set_yticks([])
        [t.set(visible=True, color="#9AA2A9", lw=0.4) for t in q.spines.values()]
    for q in A[:2]:
        q.set_xlim(-0.5, 95.5)
        q.set_ylim(-0.5, 95.5)
    A[2].set_xlim(s[0] - R, s[0] + R)
    A[2].set_ylim(s[1] - R, s[1] + R)
    A[1].add_patch(Rectangle(s - R, 2 * R, 2 * R, fc="none", ec=INK, lw=0.8))
    [t.set(color=INK, lw=0.7) for t in A[2].spines.values()]
    A[2].plot([s[0] - R + 0.8, s[0] - R + 0.8 + 500 / PX], [s[1] - R + 0.9] * 2, c=INK, lw=1.6, solid_capstyle="butt")
    bx = dict(boxstyle="round,pad=.14", fc="white", ec="none", alpha=0.88)
    A[1].set_title(f"F1 {f1:.2f}", fontsize=TK, pad=2.2, loc="center")
    U = (np.concatenate([S, P, Q]) - s + R) / (2 * R) if len(P) else (S - s + R) / (2 * R)
    cn = [((0.965, 0.955), "right", "top"), ((0.035, 0.955), "left", "top"), ((0.965, 0.045), "right", "bottom")]
    cost = [
        (
            ((U[:, 0] > 0.46) if ha == "right" else (U[:, 0] < 0.54))
            & ((U[:, 1] > 0.68) if va == "top" else (U[:, 1] < 0.32))
            & (abs(U - 0.5) < 0.62).all(1)
        ).sum()
        for _, ha, va in cn
    ]
    tp, ha, va = cn[int(np.argmin(cost))]
    if np.isfinite(e):
        A[2].text(*tp, f"{e*PX:.1f} m", transform=A[2].transAxes, ha=ha, va=va, fontsize=SM, bbox=bx)


def key(y, t, L=()):
    """row label with its own legend at the left"""
    fig.text(0.004, y + h - 0.004, t, fontsize=TK, fontfamily=SEMI, va="top", linespacing=1.05)
    if L:
        fig.legend(
            [q for q, _ in L],
            [n for _, n in L],
            loc="lower left",
            bbox_to_anchor=(0.002, y - 0.002),
            fontsize=SM,
            handlelength=0.85,
            handletextpad=0.25,
            labelspacing=0.28,
            borderaxespad=0.0,
        )


Lh = plt.Line2D
site = Lh([], [], marker="o", ls="", ms=5.2, mfc="none", mec=NAVY, mew=1.0)
red = Lh([], [], marker="o", ls="", ms=3.4, mfc=BRICK, mec="none")
key(y1, "one map")
key(
    y2,
    "all sites",
    [
        (site, "true"),
        (red, "recovered"),
        (Lh([], [], marker="x", ls="", ms=3.6, mec=dark(OCHRE, 0.8), mew=1.2), "false site"),
    ],
)
key(
    y3,
    "close-up",
    [
        (Lh([], [], marker="D", ls="", ms=3.6, mfc=OCHRE, mec="white", mew=0.4), "proposal"),
        (red, "recovered"),
        (Lh([], [], c=INK, lw=1.6, solid_capstyle="butt"), "500 m"),
    ],
)
if __name__ == "__main__":
    save(fig, "fig3_examples")
