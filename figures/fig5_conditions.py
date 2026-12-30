"""Figure 5: one condition changed at a time"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import res, collections
from matplotlib.gridspec import GridSpec

DD = res.folder("conditions")
AX = [
    ("maps", "number of maps", [1, 3, 6, 12, 24, 48, 96]),
    ("colors", "number of colors", [5, 6, 8, 12, 20, 40, 256]),
    ("sites", "largest number of sites", [6, 10, 18, 32, 60, 100]),
]
KS = [
    ("UNPIN", "UNPIN", BRICK, "o", 1.9),
    ("proposals", "proposal network", COPPER, "p", 1.2),
    ("CenterNet", "CenterNet", TEAL, "s", 1.1),
    ("UTAE", "U-TAE", NAVY, "^", 1.1),
    ("SwinUNet", "Swin U-Net", OCHRE, "D", 1.1),
    ("HRNet", "HRNet", PLUM, "v", 1.1),
]
H = 2.36
fig = plt.figure(figsize=(W, H))
gs = GridSpec(2, 3, figure=fig, left=0.064, right=0.994, top=0.868, bottom=0.155, wspace=0.045, hspace=0.09)
G = collections.defaultdict(lambda: collections.defaultdict(list))
for r in DD:
    G[r["meta"]["axis"]][r["meta"]["x"]].append(r)
FU = {a: set.intersection(*[{r["meta"]["u"] for r in G[a][g]} for g in gr]) for a, _, gr in AX}
sel = lambda a, g: [r for r in G[a][g] if r["meta"]["u"] in FU[a]]
YL = (
    min(
        [np.mean([r[k]["f1"] for r in sel(a, g)]) for a, _, gr in AX for g in gr for k, *_ in KS]
        + [res.boot([r["UNPIN"]["f1"] for r in sel(a, g)])[0] for a, _, gr in AX for g in gr]
    )
    - 0.02
)
for j, (a, nm, gr) in enumerate(AX):
    x = np.arange(len(gr))
    p, q = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
    for k, l, c, mk, lw in KS[::-1]:
        m = np.array([np.mean([r[k]["f1"] for r in sel(a, g)]) for g in gr])
        big = lw > 1.5
        if big:
            L = np.array([res.boot([r[k]["f1"] for r in sel(a, g)]) for g in gr])
            p.fill_between(x, L[:, 0], L[:, 1], color=mix(c, 0.20), lw=0, zorder=1)
        e = np.array([np.median(res.meters(sel(a, g), k)) for g in gr])
        for t, v in ((p, m), (q, e)):
            t.plot(
                x,
                v,
                c=c,
                lw=lw,
                marker=mk,
                ms=4.8 if big else 4.0,
                mec="white",
                mew=0.4,
                label=l,
                zorder=5 if big else 3,
            )
    p.set_ylim(YL, 1.03)
    p.set_yticks(
        [v for v in (0.2, 0.4, 0.6, 0.8, 1.0) if v > YL], [f"{v:g}" for v in (0.2, 0.4, 0.6, 0.8, 1.0) if v > YL]
    )
    q.set_yscale("log")
    q.set_ylim(0.55, 190)
    [t.grid(True, color=GRID, lw=0.6) for t in (p, q)]
    [t.set_xlim(-0.3, len(gr) - 0.7) for t in (p, q)]
    p.set_xticks(x, [])
    q.set_xticks(
        x, [("none" if a == "jpeg" and g == 0 else (f"{g*100:.0f}" if a == "missing" else f"{g:g}")) for g in gr]
    )
    q.set_xlabel(nm)
    q.minorticks_off()
    q.set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"] if j == 0 else [])
    if j:
        p.set_yticklabels([])
    else:
        p.set_ylabel("F1")
        q.set_ylabel("median error (m)", labelpad=2.5)
        fig.align_ylabels([p, q])
    letter(p, "abcdef"[j], dx=-2, dy=2.6)
h, l = fig.axes[0].get_legend_handles_labels()
fig.legend(
    h[::-1], l[::-1], loc="upper center", ncols=6, bbox_to_anchor=(0.55, 1.018), columnspacing=1.5, handlelength=1.6
)
if __name__ == "__main__":
    save(fig, "fig5_conditions")
