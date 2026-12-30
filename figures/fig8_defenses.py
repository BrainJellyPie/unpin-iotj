"""Figure 8: protections against an attacker who knows them"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import res, collections
from matplotlib.gridspec import GridSpec

G = collections.defaultdict(list)
[G[r["meta"]["protection"], float(r["meta"]["strength"])].append(r) for r in res.folder("protections")]
K = sorted(G)
names = ["coarse colors", "blur", "noise", "kernel smoothing", "aggregation", "grid", "moved sites", "decoys"]
CO = dict(zip(names, [SLATE, OCHRE, SAGE, PLUM, NAVY, COPPER, TEAL, BRICK]))
MK = dict(zip(names, "sDv^PXoo"))
LB = {"moved sites": "moved sites", "decoys": "decoys, fitted", "grid": "grid, fitted"}
hit = lambda r, t=1.0: np.mean(np.array(r["near"]) < t)
full = set.intersection(*[{r["meta"]["u"] for r in v} for v in G.values()])
G = {k: [r for r in v if r["meta"]["u"] in full] for k, v in G.items()}
H = 2.40
fig = plt.figure(figsize=(W, H))
gs = GridSpec(
    1, 3, figure=fig, left=0.366, right=0.994, top=0.795, bottom=0.155, wspace=0.31, width_ratios=[1.60, 0.74, 0.94]
)
z = res.example("protections")
h = 0.400
w = h * H / W
q = np.abs(z["b"] - z["M"]).max() * 0.62
for k, (ti, Z, P, mk) in enumerate(
    (
        ("true map", z["M"], z["S"], NAVY),
        ("decoy map", z["a"], z["D"], BRICK),
        ("change, decoys", z["a"] - z["M"], None, None),
        ("change, moved", z["b"] - z["M"], None, None),
    )
):
    r, c = divmod(k, 2)
    ax = fig.add_axes([0.018 + c * (w + 0.007), 0.922 - h - r * (h + 0.090), w, h])
    ax.imshow(
        Z,
        cmap=FIELD if k < 2 else DIV,
        origin="lower",
        **(dict(vmin=z["M"].min(), vmax=z["M"].max()) if k < 2 else dict(vmin=-q, vmax=q))
    )
    if P is not None:
        ax.plot(
            *P.T,
            "D" if k else "o",
            ms=3.4 if k else 3.8,
            mfc="white" if k else mk,
            mec=mk if k else "white",
            mew=1.1 if k else 0.6
        )
    ax.set_xlim(-0.5, 95.5)
    ax.set_ylim(-0.5, 95.5)
    ax.set_xticks([])
    ax.set_yticks([])
    [s_.set(visible=True, color="#9AA2A9", lw=0.4) for s_ in ax.spines.values()]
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


def curves(ax, fx):
    v0 = G["none", 0.0]
    ax.plot(
        np.mean([fx(r) for r in v0]), np.mean([hit(r) for r in v0]), "*", ms=9, c=INK, mec="white", mew=0.6, zorder=8
    )
    for d in names:
        ks = sorted([k for k in K if k[0] == d], key=lambda k: k[1], reverse=d in ("coarse colors", "grid"))
        x = [np.mean([fx(r) for r in G[k]]) for k in ks]
        y = [np.mean([hit(r) for r in G[k]]) for k in ks]
        big = d == "decoys"
        op = d == "moved sites"
        ax.plot(
            x,
            y,
            c=CO[d],
            lw=2.0 if big else 1.2,
            marker=MK[d],
            ms=5 if big else 4.2,
            mfc="white" if op else CO[d],
            mec=CO[d] if op else "white",
            mew=1.0 if op else 0.5,
            label=LB.get(d, d),
            zorder=7 if big else 4,
        )
    ax.axhspan(-0.02, 0.1, color=mix(TEAL, 0.12), lw=0, zorder=0)
    ax.set_ylim(-0.02, 1.08)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.grid(True, color=GRID, lw=0.6)


a = fig.add_subplot(gs[0])
curves(a, lambda r: max(r["distortion"], 0.006))
a.set_xscale("log")
a.set_xlim(0.0045, 1.6)
a.text(0.0052, 0.036, "below 0.1", color=dark(TEAL, 0.8), fontsize=TK, va="center")
a.text(0.0075, 1.03, "no protection", fontsize=TK, va="center")
a.set_xlabel("distortion (share of map SD)")
a.set_ylabel("true sites found")
a.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
letter(a, "b", dx=-25, dy=1)
b = fig.add_subplot(gs[1])
curves(b, lambda r: 100 * (r["error"] / r["error_true"] - 1))
b.set_xlabel("prediction (%)")
b.set_yticklabels([])
letter(b, "c", dx=-6, dy=1)
c = fig.add_subplot(gs[2])
RR = sorted({k[1] for k in K if k[0] == "decoys"})
xr = np.array(RR, float)
for d in ("moved sites", "decoys"):
    v = [np.concatenate([r["near"] for r in G[d, a_]]) for a_ in RR]
    m = np.array([np.quantile(u, [0.25, 0.5, 0.75]) for u in v])
    c.fill_between(xr, m[:, 0], m[:, 2], color=mix(CO[d], 0.15), lw=0)
    c.plot(
        xr,
        m[:, 1],
        c=CO[d],
        lw=1.9,
        marker="o",
        ms=4.6,
        mfc=CO[d] if d == "decoys" else "white",
        mec="white" if d == "decoys" else CO[d],
        mew=0.6 if d == "decoys" else 1.0,
    )
g = np.linspace(0, xr[-1] * 1.05, 5)
c.plot(g, g / 2**0.5, c=INK, lw=0.9, ls=(0, (4, 2)))
c.text(
    xr[-1] * 0.56,
    xr[-1] * 0.56 / 2**0.5 + 0.5,
    "uniform in disk",
    fontsize=SM,
    ha="center",
    va="bottom",
    rotation=np.degrees(np.arctan(1 / 2**0.5)),
    rotation_mode="anchor",
    transform_rotates_text=True,
)
c.set_xlim(0, xr[-1] * 1.05)
c.set_ylim(0, None)
c.set_xticks([0, 5, 10])
c.set_xlabel("disk radius (pixels)")
c.set_ylabel("distance (pixels)", labelpad=2)
c.grid(True, color=GRID, lw=0.6)
letter(c, "d", dx=-20, dy=1)
h_, l_ = a.get_legend_handles_labels()
fig.legend(
    h_,
    l_,
    loc="upper left",
    bbox_to_anchor=(0.352, 1.018),
    ncols=4,
    columnspacing=1.0,
    labelspacing=0.22,
    handlelength=1.5,
)
if __name__ == "__main__":
    save(fig, "fig8_defenses")
