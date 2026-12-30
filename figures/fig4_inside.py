"""Figure 4: ablation, fits from other detectors, self-check, and stated errors"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import res

M = res.main()
H = 2.46
fig = plt.figure(figsize=(W, H))
box = lambda x, w: fig.add_axes([x, 0.158, w, 0.766])
a = box(0.832, 0.162)
for s, c, mk, ms in zip(res.STY[::-1], (OCHRE, TEAL, NAVY), "^so", (2.4, 2.0, 2.0)):
    x, y = [], []
    for r in M.values():
        if r["meta"]["style"] != s or not r["info"]["ok"]:
            continue
        P, S = np.array(r["pos"]["S"]), np.array(r["meta"]["S"])
        d, sd = np.linalg.norm(P[:, None] - S[None], axis=2).min(1), np.array(r["pos"]["sd"])
        k = d < 1.5
        x += list(sd[k] * 1.1774 * res.px(r))
        y += list(d[k] * res.px(r))
    a.plot(x, y, mk, ms=ms, mfc=c, mec="none", alpha=0.42, label=s, rasterized=True)
g = np.geomspace(0.05, 3000, 9)
a.plot(g, g, c=INK, lw=1.0)
a.set_xscale("log")
a.set_yscale("log")
a.set_xlim(0.12, 400)
a.set_ylim(0.012, 400)
a.set_xticks([1, 10, 100], ["1", "10", "100"])
a.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
a.minorticks_off()
a.set_xlabel("stated error (m)")
a.set_ylabel("actual error (m)")
a.grid(True, color=GRID, lw=0.6)
h, l = a.get_legend_handles_labels()
lg = a.legend(
    h[::-1],
    l[::-1],
    loc="lower right",
    bbox_to_anchor=(1.06, -0.025),
    handletextpad=0.0,
    markerscale=2,
    labelspacing=0.1,
    fontsize=SM,
)
[q.set_alpha(1) for q in lg.legend_handles]
letter(a, "d", dx=-26)
b = box(0.612, 0.160)
for kn, c, mk, zo in ((False, SLATE, "D", 2), (True, TEAL, "o", 3)):
    for ok in (True, False):
        q = [
            (max(r["info"]["mismatch"], 0.0012), r["before check"]["f1"])
            for r in M.values()
            if (r["meta"]["render"] in res.SEEN) == kn and r["info"]["ok"] == ok
        ]
        if q:
            x, y = np.array(q).T
            b.plot(
                np.clip(x, None, 3),
                y,
                mk,
                ms=3.6,
                mfc=mix(c, 0.65) if ok else "white",
                mec=c,
                mew=0.8,
                zorder=zo,
                alpha=0.9,
            )
b.axvspan(0.22, 4, color=mix(BRICK, 0.12), lw=0, zorder=0)
b.set_xscale("log")
b.set_xlim(0.001, 4)
b.set_xticks([0.001, 0.01, 0.1, 1], ["0.1", "1", "10", "100"])
b.minorticks_off()
b.set_ylim(-0.03, 1.04)
b.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
b.set_xlabel("edge mismatch (%)")
b.set_ylabel("F1 before the check")
b.grid(True, color=GRID, lw=0.6)
letter(b, "c", dx=-24)
h = [
    plt.Line2D([], [], marker="o", ls="", ms=4, mfc=mix(TEAL, 0.65), mec=TEAL),
    plt.Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=TEAL),
    plt.Line2D([], [], marker="D", ls="", ms=3.6, mfc="white", mec=SLATE),
]
b.legend(
    h,
    ["accepted", "rejected", "triangulated"],
    loc="lower left",
    bbox_to_anchor=(-0.065, -0.01),
    handletextpad=0.0,
    labelspacing=0.1,
    fontsize=SM,
)
A = res.folder("ablation")
V = ["complete", "fixed number of sites", "colors as centers", "first-order procedure", "always IDW"]
NM = ["UNPIN", "fixed number", "center of color", "first-order", "always IDW"]
c = box(0.112, 0.152)
for y, k in enumerate(V):
    q = np.array([r[k]["f05"] for r in A])
    e = np.median(res.meters(A, k))
    lo, hi = res.boot(q)
    cc = BRICK if k == "complete" else NAVY
    c.barh(y, q.mean(), height=0.74, color=mix(cc, 0.22), lw=0)
    c.plot([lo, hi], [y, y], c=cc, lw=1.4)
    c.plot(q.mean(), y, "o" if k == "complete" else "s", ms=4.6 if k == "complete" else 4.1, c=cc, mec="white", mew=0.5)
    c.text(1.47, y, f"{e:.1f} m", ha="right", va="center", fontsize=SM, color=dark(cc, 0.85))
c.set_yticks(range(len(V)), NM)
c.tick_params(axis="y", length=0)
c.set_ylim(len(V) - 0.45, -0.55)
c.set_xlim(0, 1.47)
c.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
c.set_xlabel("F1 at 0.5 pixel")
c.spines["left"].set_visible(False)
c.xaxis.grid(True, color=GRID, lw=0.6)
letter(c, "a", dx=-57)
d = box(0.380, 0.172)
K = [
    ("UNPIN", "proposal\nnetwork"),
    ("UTAE", "U-TAE"),
    ("HRNet", "HRNet"),
    ("SwinUNet", "Swin U-Net"),
    ("CenterNet", "CenterNet"),
]
for y, (k, n) in enumerate(K):
    a, b = ("proposals", "complete") if k == "UNPIN" else (k, k + " detections")
    u = [r[a]["f05"] for r in A]
    v = [r[b]["f05"] for r in A]
    u, v = np.mean(u), np.mean(v)
    cc = BRICK if k == "UNPIN" else TEAL
    d.annotate(
        "",
        (v - 0.012, y),
        (u + 0.012, y),
        arrowprops=dict(
            arrowstyle="-|>,head_width=.16,head_length=.32", color=mix(cc, 0.75), lw=1.5, shrinkA=2, shrinkB=2
        ),
    )
    d.plot(u, y, "o" if k == "UNPIN" else "s", ms=4.8, mfc="white", mec=cc, mew=1.1)
    d.plot(v, y, "o" if k == "UNPIN" else "s", ms=5.4, c=cc, mec="white", mew=0.5)
d.set_yticks(range(len(K)), [n for _, n in K])
d.tick_params(axis="y", length=0)
d.set_ylim(len(K) - 0.35, -0.95)
d.set_xlim(0.46, 0.96)
d.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9], ["0.5", "0.6", "0.7", "0.8", "0.9"])
d.set_xlabel("F1 at 0.5 pixel")
d.spines["left"].set_visible(False)
d.grid(True, color=GRID, lw=0.6)
d.legend(
    [
        plt.Line2D([], [], marker="s", ls="", ms=4.6, mfc="white", mec=INK, mew=1.0),
        plt.Line2D([], [], marker="s", ls="", ms=5, c=INK),
    ],
    ["detector alone", "with fit"],
    loc="lower right",
    bbox_to_anchor=(1.03, 0.975),
    ncols=2,
    columnspacing=0.45,
    handletextpad=0.0,
    borderaxespad=0,
    fontsize=SM,
)
letter(d, "b", dx=-56)
if __name__ == "__main__":
    save(fig, "fig4_inside")
