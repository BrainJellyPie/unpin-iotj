"""Figure 6: kernel-smoothed maps and their inversion"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import res, collections

DD = res.folder("smoothing_main")
H = 2.44
fig = plt.figure(figsize=(W, H))
T = sorted({r["meta"]["T"] for r in DD})
BW = sorted({r["meta"]["bw"] for r in DD})
CB = dict(zip(BW, (TEAL, NAVY, PLUM)))
MK = dict(zip(BW, "o^s"))
z = res.example("smoothing")
S = z["S"]
h = 0.400
w = h * H / W
x0 = 0.018
for k, (ti, key) in enumerate(
    (("one map", "X"), ("from 6 maps", "P6"), ("its curvature", "C"), ("from 48 maps", "P48"))
):
    r, c = divmod(k, 2)
    ax = fig.add_axes([x0 + c * (w + 0.007), 0.922 - h - r * (h + 0.090), w, h])
    if key == "X":
        ax.imshow(z["X"], cmap=FIELD, origin="lower", interpolation="nearest")
    elif key == "C":
        q = np.quantile(np.abs(z["C"]), 0.985)
        ax.imshow(z["C"], cmap=DIV, vmin=-q, vmax=q, origin="lower")
        ax.plot(*S.T, "o", ms=4.2, mfc="none", mec=INK, mew=0.7)
    else:
        ax.imshow(z["X"], cmap=FIELD, origin="lower", alpha=0.3)
        P = z[key]
        ax.plot(*S.T, "o", ms=5.0, mfc="none", mec=NAVY, mew=0.9)
        d = np.linalg.norm(P[:, None] - S[None], axis=2).min(1)
        ax.plot(*P[d < 1.5].T, "o", ms=2.3, mfc=BRICK, mec="none")
        ax.plot(*P[d >= 1.5].T, "x", ms=3.3, mec=dark(OCHRE, 0.8), mew=1.2)
    ax.set_xlim(-0.5, 95.5)
    ax.set_ylim(-0.5, 95.5)
    ax.set_xticks([])
    ax.set_yticks([])
    [q.set(visible=True, color="#9AA2A9", lw=0.4) for q in ax.spines.values()]
    ax.set_title(ti, fontsize=TK, pad=2.2, loc="center")
    if k == 0:
        ax.annotate(
            "a",
            (0, 1),
            xycoords="axes fraction",
            xytext=(-8.5, 2.4),
            textcoords="offset points",
            fontsize=9.6,
            fontweight="bold",
        )
G = collections.defaultdict(list)
[G[r["meta"]["bw"], r["meta"]["T"]].append(r) for r in DD]
Z = [k for k in DD[0] if k not in ("meta", "UNPIN", "proposals", "before check", "info")]
a = fig.add_axes([0.360, 0.152, 0.192, 0.788])
for r0, ti, val in (
    (0, "UNPIN", lambda v: np.mean([r["UNPIN"]["f1"] for r in v])),
    (4.0, "best of 17 others", lambda v: max(np.mean([r[k]["f1"] for r in v]) for k in Z)),
):
    a.text(
        2.5, r0 + 0.60, ti, ha="center", va="center", fontsize=TK, color=dark(BRICK, 0.85) if ti == "UNPIN" else SOFT
    )
    for i, bw in enumerate(BW):
        for j, t in enumerate(T):
            u = val(G[bw, t])
            a.add_patch(Rectangle((j + 0.02, r0 + 1 + i + 0.02), 0.96, 0.96, fc=BLUES(u * 0.86), ec="white", lw=0.6))
            a.text(j + 0.5, r0 + 1.5 + i, f"{u:.2f}", ha="center", va="center", fontsize=TK, color=on(BLUES(u * 0.86)))
        a.text(-0.12, r0 + 1.5 + i, f"{bw:.0f} px", ha="right", va="center", fontsize=TK, color=dark(CB[bw], 0.85))
a.set_xlim(0, 5)
a.set_ylim(8.0, 0.12)
a.set_xticks(np.arange(len(T)) + 0.5, T)
a.set_yticks([])
a.tick_params(length=0)
[q.set_visible(False) for q in a.spines.values()]
a.set_xlabel("number of maps")
letter(a, "b", dx=-23, dy=1)
b = fig.add_axes([0.621, 0.152, 0.150, 0.770])
near = lambda v: np.clip(np.median(res.meters([v], "UNPIN")), 0.05, 9000)
X = np.array([((r["meta"]["T"] - 1) / (r["meta"]["n"] - 1), near(r), r["UNPIN"]["f1"], r["meta"]["bw"]) for r in DD])
jit = np.exp(np.random.default_rng(0).normal(0, 0.035, len(X)))
b.axvspan(0.15, 1, color=mix(BRICK, 0.12), lw=0, zorder=0)
b.text(0.395, 0.045, "fewer\nmaps", color=dark(BRICK, 0.85), fontsize=SM, ha="center", va="bottom", linespacing=1.05)
b.text(5.2, 2500, "more maps\nthan sites", color=SOFT, fontsize=SM, ha="center", va="center", linespacing=1.05)
for bw in BW:
    k = X[:, 3] == bw
    b.plot((X[:, 0] * jit)[k], X[k, 1], MK[bw], ms=3.8, mfc=mix(CB[bw], 0.50), mec=CB[bw], mew=0.6, alpha=0.9)
e = np.quantile(X[:, 0], np.linspace(0, 1, 8))
mid = np.array(
    [
        (np.exp(np.log(X[k, 0]).mean()), np.median(X[k, 1]))
        for l, u in zip(e[:-1], e[1:])
        for k in [(X[:, 0] >= l) & (X[:, 0] <= u)]
    ]
)
b.plot(*mid.T, c=INK, lw=1.6, zorder=6)
b.set_xscale("log")
b.set_yscale("log")
b.set_xlim(0.15, 24)
b.set_ylim(0.04, 14000)
b.set_xticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"])
b.set_yticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1000"])
b.minorticks_off()
b.grid(True, color=GRID, lw=0.6)
b.set_xlabel("(maps − 1) / (sites − 1)")
b.set_ylabel("median distance (m)", labelpad=1.5)
letter(b, "c", dx=-29, dy=2.4)
c = fig.add_axes([0.842, 0.152, 0.152, 0.770])
E = lambda r: 100 * abs(r["info"]["th"][0] / r["meta"]["bw"] - 1) if r["info"]["fam"] == "nw" else np.nan
for i, bw in enumerate(BW):
    m = []
    for j, t in enumerate(T):
        q = np.array([E(r) for r in G[bw, t]])
        q = q[~np.isnan(q)]
        c.plot(
            j + (i - 1) * 0.24 + np.linspace(-0.06, 0.06, len(q)),
            np.clip(q, 2e-4, 300),
            MK[bw],
            ms=2.4,
            mfc=mix(CB[bw], 0.45),
            mec="none",
            zorder=2,
        )
        m.append(np.clip(np.median(q), 2e-4, 300))
    c.plot(
        np.arange(len(T)) + (i - 1) * 0.24,
        m,
        c=CB[bw],
        lw=1.7,
        marker=MK[bw],
        ms=4.2,
        mec="white",
        mew=0.5,
        zorder=4,
        label=f"{bw:.0f} px",
    )
c.set_yscale("log")
c.set_ylim(2e-4, 400)
c.set_yticks([0.001, 0.01, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
c.minorticks_off()
c.set_xticks(range(len(T)), T)
c.set_xlabel("number of maps")
c.set_ylabel("bandwidth error (%)", labelpad=1.5)
c.grid(True, color=GRID, lw=0.6)
c.legend(loc="upper right", bbox_to_anchor=(1.04, 1.03), labelspacing=0.1)
letter(c, "d", dx=-33, dy=2.4)
if __name__ == "__main__":
    save(fig, "fig6_smoothing")
