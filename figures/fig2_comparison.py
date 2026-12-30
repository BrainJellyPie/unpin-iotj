"""Figure 2: main comparison"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import res
from matplotlib.patches import Polygon as Pg

M, B = res.main(), res.base()
ids = [i for i in sorted(set(M) & set(B)) if M[i]["meta"]["render"] in res.SEEN]
L0 = {
    "UNPIN": "UNPIN",
    "proposals": "proposal network",
    "UTAE": "U-TAE",
    "SwinUNet": "Swin U-Net",
    "HRNet": "HRNet",
    "CenterNet": "CenterNet",
    "PCAUNet": "U-Net on PCA",
    "P2PNet": "P2PNet",
    "SuperPoint": "SuperPoint",
}
CL = [k for k in B[ids[0]] if k != "meta" and k not in L0]


def rec(k, i):
    return M[i][k + ""] if k in ("UNPIN", "proposals") else (B[i][k + ""] if k in L0 else B[i][k])


TAB = {k: np.array([rec(k, i)["f1"] for i in ids]) for k in list(L0) + CL}
RN, ST, NT = [np.array([M[i]["meta"][q] for i in ids]) for q in ("render", "style", "net")]
seen = np.isin(RN, res.SEEN)
H = 2.46
fig = plt.figure(figsize=(W, H))
box = lambda x, w: fig.add_axes([x, 0.150, w, 0.768])
a = box(0.132, 0.212)
neu = sorted([k for k in L0 if k not in ("UNPIN", "proposals")], key=lambda k: -TAB[k][seen].mean())
cl = sorted(CL, key=lambda k: -TAB[k][seen].mean())[:4]
order = ["UNPIN", "proposals"] + neu + cl
col = lambda k: BRICK if k == "UNPIN" else (COPPER if k == "proposals" else (TEAL if k in L0 else SLATE))
y = 0.0
ys = []
for q, k in enumerate(order):
    y += 1.0 + (0.35 if q in (2, 2 + len(neu)) else 0)
    ys.append(y)
    c = col(k)
    mk = "o" if k in ("UNPIN", "proposals") else ("s" if k in L0 else "D")
    v = TAB[k]
    m = v[seen].mean()
    lo, hi = res.boot(v[seen], groups=np.array([q.split(" ")[0] for q in NT])[seen])
    a.barh(y, m, height=0.76, color=mix(c, 0.17 if k != "UNPIN" else 0.26), lw=0, zorder=1)
    a.plot(
        [v[RN == r].mean() for r in res.SEEN], np.full(len(res.SEEN), y), "|", ms=4.8, mew=1.0, c=mix(c, 0.78), zorder=2
    )
    a.plot([lo, hi], [y, y], c=c, lw=1.6, zorder=3)
    a.plot(m, y, mk, ms=4.6, c=c, mec="white", mew=0.5, zorder=4)
a.set_yticks(
    ys,
    [
        L0.get(
            k,
            {"HessianDet": "Hessian", "RingResidual": "ring residual", "LoG": "LoG blobs", "DoG": "DoG blobs"}.get(
                k, k
            ),
        )
        for k in order
    ],
    fontsize=TK,
)
a.tick_params(axis="y", length=0)
a.set_ylim(y + 0.55, 0.45)
a.set_xlim(0, 1)
a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
a.set_xlabel("F1 at 1.5 pixels")
a.xaxis.grid(True, color=GRID, lw=0.6)
a.spines["left"].set_visible(False)
letter(a, "a", dx=-64)
b = box(0.480, 0.250)
best = neu[0]
f = lambda z: on(BLUES(z * 0.86))
T = lambda z: f"{z:.3f}"
for i, r in enumerate(res.SEEN):
    for j, s in enumerate(res.STY):
        k = (RN == r) & (ST == s)
        u, v = TAB["UNPIN"][k].mean(), TAB[best][k].mean()
        b.add_patch(Pg([(j, i), (j + 1, i), (j, i + 1)], fc=BLUES(u * 0.86), ec="white", lw=0.8))
        b.add_patch(Pg([(j + 1, i), (j + 1, i + 1), (j, i + 1)], fc=BLUES(v * 0.86), ec="white", lw=0.8))
        b.text(j + 0.285, i + 0.285, T(u), ha="center", va="center", fontsize=TK, color=f(u))
        b.text(j + 0.715, i + 0.735, T(v), ha="center", va="center", fontsize=TK, color=f(v))
b.set_xlim(0, 3)
b.set_ylim(5, 0)
b.set_xticks([0.5, 1.5, 2.5], res.STY)
b.set_yticks(np.arange(5) + 0.5, [res.SHORT[r] for r in res.SEEN])
b.tick_params(length=0)
[s.set_visible(False) for s in b.spines.values()]
letter(b, "b", dx=-66)
b.set_title(f"upper left UNPIN, lower right {L0[best]}", fontsize=TK, loc="center", pad=3, x=0.478)
c = box(0.788, 0.205)
X = np.geomspace(0.3, 4000, 400)


def cdf(k, sel):
    return np.concatenate([np.array(rec(k, i)["near"]) * res.px(M[i]) for i, q in zip(ids, sel) if q])


for s, cc, mk in zip(res.STY, (NAVY, TEAL, OCHRE), "os^"):
    k = np.isin(RN, res.SEEN[:4]) & (ST == s)
    v, p, q = cdf("UNPIN", k), cdf("proposals", k), cdf(best, k)
    F = lambda v: np.array([(v < x).mean() for x in X])
    at = [np.argmin(abs(F(v) - g)) for g in (0.12, 0.42, 0.72)]
    c.fill_between(X, F(q), F(v), color=mix(cc, 0.18), lw=0, alpha=0.8)
    c.plot(X, F(v), c=cc, lw=1.8, marker=mk, markevery=at, ms=4.2, mec="white", mew=0.5, label=s)
    c.plot(X, F(q), c=cc, lw=1.0, ls=(0, (2.2, 1.6)), marker=mk, markevery=at, ms=2.8, mfc="white", mew=0.7)
c.plot([152.4] * 2, [0.50, 1.01], c=BRICK, lw=0.9, ls=(0, (4, 2)), zorder=0)
c.text(178, 0.52, "500 ft", color=dark(BRICK, 0.85), fontsize=TK, ha="left")
c.set_xscale("log")
c.set_xlim(0.3, 4000)
c.set_ylim(0, 1.01)
c.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
c.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
c.minorticks_off()
c.set_xlabel("distance (m)")
c.set_ylabel("share of true sites", labelpad=2)
c.grid(True, color=GRID, lw=0.6)
h = [
    plt.Line2D([], [], c=cc, lw=0, marker=mk, ms=4.6, mec="white", mew=0.4)
    for cc, mk in zip((NAVY, TEAL, OCHRE), "os^")
] + [plt.Line2D([], [], c=INK, lw=1.0, ls=(0, (2.2, 1.4)))]
c.legend(
    h,
    res.STY + [L0[best]],
    loc="lower right",
    bbox_to_anchor=(1.055, -0.02),
    handlelength=0.95,
    handletextpad=0.3,
    fontsize=SM,
    labelspacing=0.1,
)
letter(c, "c", dx=-25)
if __name__ == "__main__":
    save(fig, "fig2_comparison")
