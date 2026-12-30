"""Figure 1: overview of the method"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *

z = res.example("method")
X, E, S, Sr, P0, h = z["X"], z["E"], z["S"], z["Sr"], z["P0"], z["h"]
H, Wd = 187.0, W * 72
fig = plt.figure(figsize=(W, H / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, Wd)
ax.set_ylim(0, H)
ax.axis("off")
Zc = [2]


def nz():
    Zc[0] += 0.01
    return Zc[0]


def rbox(x, y, w, h, r):
    return FancyBboxPatch(
        (x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}", transform=ax.transData
    )


def grad(x, y, w, h, r, c0, c1, vertical=True, ec=None, lw=0.8, alpha=1):
    p = rbox(x, y, w, h, r)
    p.set(fc="none", ec="none")
    ax.add_patch(p)
    a = np.linspace(0, 1, 64)[:, None] * np.ones((1, 2))
    a = a if vertical else a.T
    im = ax.imshow(
        a,
        cmap=LSC.from_list("g", [c0, c1]),
        extent=(x, x + w, y, y + h),
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=nz(),
        alpha=alpha,
    )
    im.set_clip_path(p)
    if ec:
        q = rbox(x, y, w, h, r)
        q.set(fc="none", ec=ec, lw=lw, zorder=nz())
        ax.add_patch(q)


def shadow(x, y, w, h, r, k=4, a=0.030, dy=-0.9):
    for i in range(k):
        p = rbox(x - i * 0.5 + 0.3, y - i * 0.5 + dy, w + i, h + i, r + i * 0.5)
        p.set(fc="#3A3427", ec="none", alpha=a, zorder=nz())
        ax.add_patch(p)


def txt(x, y, s, size=7.6, c=INK, ha="center", va="center", f=None, **k):
    return ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, zorder=60, **({"fontfamily": f} if f else {}), **k)


def card(x, y, w, h, n, t, c):
    shadow(x, y, w, h, 5, 3, 0.026)
    grad(x, y, w, h, 5, mix(c, 0.13), mix(c, 0.03), ec=mix(c, 0.42), lw=0.5)
    q = rbox(x, y + h - 12.6, w, 12.6, 5)
    q.set(fc="none", ec="none")
    ax.add_patch(q)
    a = np.linspace(0, 1, 64)[None] * np.ones((2, 1))
    im = ax.imshow(
        a,
        cmap=LSC.from_list("g", [mix(c, 0.30), mix(c, 0.07)]),
        extent=(x, x + w, y + h - 12.6, y + h),
        aspect="auto",
        zorder=nz(),
    )
    im.set_clip_path(q)
    ax.add_patch(Circle((x + 7.6, y + h - 6.3), 4.6, fc="white", ec=c, lw=0.9, zorder=nz()))
    txt(x + 7.6, y + h - 6.6, str(n), 7.4, dark(c), f=SEMI)
    txt(x + 14.6, y + h - 6.6, t, 8.0, dark(c, 0.68), ha="left", f=SEMI)


def tile(x, y, s, img, cmap, vmin=None, vmax=None, ec="#8C949B", lw=0.4, r=1.6, sh=True, interp="nearest", s2=None):
    s2 = s2 or s
    if sh:
        shadow(x, y, s, s2, r, 3, 0.035, -0.6)
    p = rbox(x, y, s, s2, r)
    p.set(fc="white", ec="none", zorder=nz())
    ax.add_patch(p)
    if img is not None:
        im = ax.imshow(
            img,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            extent=(x, x + s, y, y + s2),
            origin="lower",
            aspect="auto",
            interpolation=interp,
            zorder=nz(),
        )
        im.set_clip_path(p)
    q = rbox(x, y, s, s2, r)
    q.set(fc="none", ec=ec, lw=lw, zorder=nz())
    ax.add_patch(q)


def pts(x, y, s, P, c, ms=2.6, ec="white", mk="o", lw=0.5, **k):
    ax.plot(
        x + (P[:, 0] + 0.5) / 96 * s,
        y + (P[:, 1] + 0.5) / 96 * s,
        mk,
        ms=ms,
        mfc=c,
        mec=ec,
        mew=lw,
        zorder=nz() + 1,
        **k,
    )


def wire(P, c, lw=1.15, r=3.2, head=True, ls="-", hs=3.4, start=False, z0=40):
    """poly-line with rounded corners and a small solid head"""
    P = [np.array(p, float) for p in P]
    v = [P[0]]
    cd = [Path.MOVETO]
    for a, b, d in zip(P[:-2], P[1:-1], P[2:]):
        u, w = (b - a) / np.linalg.norm(b - a), (d - b) / np.linalg.norm(d - b)
        q = min(r, np.linalg.norm(b - a) / 2, np.linalg.norm(d - b) / 2)
        v += [b - u * q, b, b + w * q]
        cd += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    u = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2])
    e = P[-1] - (u * hs * 0.8 if head else 0)
    v.append(e)
    cd.append(Path.LINETO)
    ax.add_patch(PathPatch(Path(v, cd), fc="none", ec="white", lw=lw + 1.5, zorder=z0 - 0.1, capstyle="butt"))
    ax.add_patch(PathPatch(Path(v, cd), fc="none", ec=c, lw=lw, zorder=z0, ls=ls, capstyle="round"))
    if head:
        n = np.array([-u[1], u[0]])
        ax.add_patch(
            Polygon(
                [P[-1], P[-1] - u * hs + n * hs * 0.46, P[-1] - u * hs * 0.72, P[-1] - u * hs - n * hs * 0.46],
                fc=c,
                ec=c,
                lw=0.3,
                zorder=z0 + 0.1,
            )
        )
    if start:
        ax.add_patch(Circle(P[0], 1.25, fc="white", ec=c, lw=0.9, zorder=z0 + 0.1))


def pill(x, y, w, h, s, c, size=7.6, f=None, tc=None):
    grad(x, y, w, h, min(h / 2, 4), mix(c, 0.20), mix(c, 0.05), ec=mix(c, 0.6), lw=0.5)
    txt(x + w / 2, y + h / 2 - 0.2, s, size, tc or INK, f=f)


def idw(S, p=2.0, g=96):
    y, x = np.mgrid[:g, :g]
    d = (x[..., None] - S[:, 0]) ** 2 + (y[..., None] - S[:, 1]) ** 2 + 1e-3
    w = d ** (-p / 2)
    return w / w.sum(-1, keepdims=True)


def nw(S, b, g=96):
    y, x = np.mgrid[:g, :g]
    d = (x[..., None] - S[:, 0]) ** 2 + (y[..., None] - S[:, 1]) ** 2
    w = np.exp(-(d - d.min(-1, keepdims=True)) / (2 * b * b))
    return w / w.sum(-1, keepdims=True)


F0, F1, F2, F3 = X[2], X[9], X[14], X[20]
y0, yh, yl, hl = 65.0, 120.0, 2.0, 50.0  # main row, lower strip
# ---------------------------------------------------------------- 1 decode
x, w = 2.0, 84.0
card(x, y0, w, yh, 1, "Decode colors", NAVY)
for i, f in enumerate((F3, F2, F1, F0)):
    tile(x + 17 - i * 3.6, y0 + 64.3 - i * 3.6, 42, f, FIELD, 0, 1)
txt(x + 32, y0 + 47.4, "$T$ hourly maps")
L = 14
for i in range(L):
    ax.add_patch(
        Rectangle((x + 69.5, y0 + 55 + i * 3.65), 6.4, 3.65, fc=FIELD((i + 0.5) / L), ec="white", lw=0.35, zorder=nz())
    )
k = 6
ax.add_patch(Rectangle((x + 68.2, y0 + 55 + k * 3.65 - 0.4), 9, 4.45, fc="none", ec=BRICK, lw=1.0, zorder=nz()))
wire(
    [
        (x + 77.4, y0 + 56.8 + k * 3.65),
        (x + 80.6, y0 + 56.8 + k * 3.65),
        (x + 80.6, y0 + 41.2),
        (x + 48.8, y0 + 41.2),
        (x + 48.8, y0 + 35.6),
    ],
    BRICK,
    0.8,
    2.2,
    hs=2.8,
)
bx, bw = x + 6, 72 / L * 1.0
for i in range(L):
    on = i == 8
    ax.add_patch(
        Rectangle(
            (bx + i * bw, y0 + 26 + (0.6 if on else 0)),
            bw,
            7.2 if not on else 8.4,
            fc=FIELD((i + 0.5) / L if not on else (k + 0.5) / L),
            ec=BRICK if on else "white",
            lw=1.0 if on else 0.35,
            zorder=nz() + (1 if on else 0),
        )
    )
for q, t in ((8, r"$\ell$"), (9, r"$u$")):
    ax.plot([bx + q * bw] * 2, [y0 + 18.4, y0 + 26.4], c=BRICK, lw=0.8, zorder=nz())
    txt(bx + q * bw + (-2.8 if q == 8 else 2.9), y0 + 20.8, t, 8.0, dark(BRICK, 0.85))
txt(x + 20, y0 + 21, "color")
txt(x + 69.3, y0 + 21, "value")
pill(x + 4, y0 + 3.6, 76, 12.4, r"$\ell_t(p)\leq M_t(p)\leq u_t(p)$", NAVY, 7.8)
# ---------------------------------------------------------------- 2 marks
x, w = 94.0, 92.0
card(x, y0, w, yh, 2, "Collect the marks", OCHRE)
txt(x + w / 2, y0 + 101.8, "12 local statistics")
for e in range(12):
    a = E[e].astype(float)
    a = (a - np.quantile(a, 0.02)) / (np.quantile(a, 0.985) - np.quantile(a, 0.02) + 1e-9)
    if e == 11:
        a = np.clip((np.abs(np.gradient(X.mean(0))[0]) + np.abs(np.gradient(X.mean(0))[1])) / 0.03, 0, 1)
    tile(
        x + 4.2 + (e % 6) * 14.1,
        y0 + 84.2 - (e // 6) * 14.1,
        13.1,
        np.clip(a, 0, 1),
        EVID,
        0,
        1,
        r=1.0,
        lw=0.3,
        sh=False,
    )
Q = X.reshape(24, -1) - X.reshape(24, -1).mean(0)
U, sv, Vt = np.linalg.svd(Q, full_matrices=False)
PC = Vt[:6].reshape(6, 96, 96)
txt(x + w / 2, y0 + 64.2, "principal components")
for i in range(6):
    a = PC[i] / np.abs(PC[i]).max()
    tile(x + 4.2 + i * 14.1, y0 + 46.6, 13.1, np.clip(a * 1.4, -1, 1), DIV, -1, 1, r=1.0, lw=0.3, sh=False)
rng = np.random.default_rng(5)
cols = [NAVY, TEAL, OCHRE, BRICK]
vx = [x + 4.2 + i * 21.4 for i in range(4)]
for i in range(6):
    for j in range(4):
        a = rng.uniform(0.3, 1.2)
        ax.plot(
            [x + 10.7 + i * 14.1, vx[j] + 9.8],
            [y0 + 45.8, y0 + 31.6],
            c=cols[j],
            lw=a * 0.8,
            alpha=0.35 + 0.5 * a / 1.2,
            zorder=nz(),
        )
for j in range(4):
    a = z["V"][j]
    a = (a - np.quantile(a, 0.02)) / (np.quantile(a, 0.98) - np.quantile(a, 0.02))
    tile(vx[j], y0 + 11.4, 19.4, np.clip(a, 0, 1), FIELD, 0, 1, ec=cols[j], lw=0.8, r=1.4)
txt(x + w / 2, y0 + 5.8, "mixed virtual maps")
# ---------------------------------------------------------------- 3 propose
x, w = 194.0, 124.0
card(x, y0, w, yh, 3, "Propose and identify", TEAL)
cy = y0 + 86.4


def slab(x, yc, w, h, c, d=3.2, n=1):
    for i in range(n):
        xx = x + i * (w + 0.8)
        shadow(xx, yc - h / 2, w, h, 0.8, 2, 0.03, -0.4)
        ax.add_patch(
            Polygon(
                [
                    (xx, yc + h / 2),
                    (xx + d, yc + h / 2 + d * 0.62),
                    (xx + w + d, yc + h / 2 + d * 0.62),
                    (xx + w, yc + h / 2),
                ],
                fc=mix(c, 0.20),
                ec=c,
                lw=0.5,
                zorder=nz(),
            )
        )
        ax.add_patch(
            Polygon(
                [
                    (xx + w, yc + h / 2),
                    (xx + w + d, yc + h / 2 + d * 0.62),
                    (xx + w + d, yc - h / 2 + d * 0.62),
                    (xx + w, yc - h / 2),
                ],
                fc=mix(c, 0.46),
                ec=c,
                lw=0.5,
                zorder=nz(),
            )
        )
        grad(xx, yc - h / 2, w, h, 0.3, mix(c, 0.42), mix(c, 0.12), ec=c, lw=0.5)


xs = dict(i=x + 5, e1=x + 16, e2=x + 33, b=x + 50, d2=x + 69, d1=x + 86, o=x + 107)
slab(xs["i"], cy, 3.2, 34, OCHRE)
slab(xs["e1"], cy, 4.2, 34, TEAL, n=2)
slab(xs["e2"], cy - 2.6, 4.2, 23.6, TEAL, n=2)
slab(xs["b"], cy - 5.2, 5.4, 14, NAVY, n=2)
slab(xs["d2"], cy - 2.6, 4.2, 23.6, TEAL, n=2)
slab(xs["d1"], cy, 4.2, 34, TEAL, n=2)
slab(xs["o"], cy, 2.8, 34, BRICK, n=3)
for a, b, yy in ((xs["e1"] + 13, xs["d1"], cy + 14.4), (xs["e2"] + 13, xs["d2"], cy + 4.4)):
    wire([(a, yy), (b, yy)], SAGE, 1.0, hs=2.8, ls="-")
for a, b, yy in (
    (xs["i"] + 6.6, xs["e1"], cy),
    (xs["e1"] + 12.6, xs["e2"], cy - 2.6),
    (xs["e2"] + 12.6, xs["b"], cy - 5.2),
    (xs["b"] + 15, xs["d2"], cy - 5.2),
    (xs["d2"] + 12.6, xs["d1"], cy - 2.6),
    (xs["d1"] + 12.6, xs["o"], cy),
):
    wire([(a, yy), (b, yy)], INK, 0.8, hs=2.4)
txt(xs["b"] + 7.4, cy + 10.1, "skip", 7.6, dark(SAGE, 0.7))
fam = ["inv. distance", "kriging", "spline", "triangulation", "smoother"]
g = np.array([0.92, 0.55, 0.34, 0.25, 0.18])
fy = [y0 + 52 - i * 9.4 for i in range(5)]
hx = x + 71.6
hw = 49.0
for i, (n, a) in enumerate(zip(fam, g)):
    grad(hx, fy[i] - 4, hw, 8.2, 1.8, "#FFFFFF", "#FFFFFF", ec=mix(PLUM, 0.30), lw=0.4)
    grad(hx, fy[i] - 4, hw * a, 8.2, 1.8, mix(PLUM, 0.38), mix(PLUM, 0.14), vertical=False)
    txt(hx + 2.2, fy[i] - 0.1, n, 7.6, ha="left")
tile(x + 6, y0 + 11.4, 44, np.sqrt(h / h.max()), EVID, 0, 1.05, r=1.8)
pts(x + 6, y0 + 11.4, 44, P0, "none", 4.4, NAVY, lw=0.7)
txt(x + 28, y0 + 5.8, "site heat map")
txt(hx + hw / 2, y0 + 5.6, "interpolator")
wire(
    [(xs["b"] + 4, cy - 12.6), (xs["b"] + 4, y0 + 61.6), (hx + hw / 2, y0 + 61.6), (hx + hw / 2, y0 + 56.4)],
    PLUM,
    0.9,
    2.4,
    hs=2.8,
)
wire(
    [(xs["o"] + 5, cy - 17.4), (xs["o"] + 5, y0 + 65.4), (x + 28, y0 + 65.4), (x + 28, y0 + 55.6)],
    BRICK,
    0.9,
    2.4,
    hs=2.8,
)
# ---------------------------------------------------------------- 4 re-render
x, w = 328.0, 122.0
card(x, y0, w, yh, 4, "Fit to the intervals", BRICK)
c3 = [x + 5.5, x + 45.5, x + 85.5]
ts = 31.0
yt, yb = y0 + 74.6, y0 + 12.0
tile(c3[0], yt, ts, None, None, ec=NAVY, lw=0.7)
for gg in np.arange(1, 4) / 4:
    ax.plot([c3[0] + gg * ts] * 2, [yt + 0.5, yt + ts - 0.5], c=GRID, lw=0.4, zorder=nz())
    ax.plot([c3[0] + 0.5, c3[0] + ts - 0.5], [yt + gg * ts] * 2, c=GRID, lw=0.4, zorder=nz())
q0 = z["S0"]
o = [np.argmin(np.linalg.norm(S - p, axis=1)) for p in q0]
for p, j in zip(q0, o):
    a = np.array([c3[0] + (p[0] + 0.5) / 96 * ts, yt + (p[1] + 0.5) / 96 * ts])
    b = np.array([c3[0] + (S[j][0] + 0.5) / 96 * ts, yt + (S[j][1] + 0.5) / 96 * ts])
    b = a + (b - a) * 2.6
    ax.annotate(
        "",
        b,
        a,
        arrowprops=dict(arrowstyle="-|>,head_length=.12,head_width=.07", lw=0.55, color=BRICK, shrinkA=0, shrinkB=0),
        zorder=nz(),
    )
pts(c3[0], yt, ts, q0, NAVY, 2.6, lw=0.4)
A = idw(q0, 2.2)[::4, ::4].reshape(-1, len(q0))
A = A[::8][:26]
tile(c3[1], yt, ts, A, EVID, 0, 0.55, ec=COPPER, lw=0.7)
tile(c3[2], yt, ts, z["R"][2], FIELD, 0, 1, ec=TEAL, lw=0.7, interp="bilinear")
for cx, t in zip(c3, (r"sites $S$", r"weights $A$")):
    txt(cx + ts / 2, yt - 4.9, t)
txt(c3[2] - 3.4, yt - 4.9, r"map $AV$", ha="left")
r = z["res"][2]
tile(c3[2], yb, ts, r, DIV, -np.abs(r).max() * 0.45, np.abs(r).max() * 0.45, ec=TEAL, lw=0.7)
tile(c3[1], yb, ts, None, None, ec=COPPER, lw=0.7)
from scipy.stats import norm

t = np.linspace(-1.6, 1.6, 240)
xx = c3[1] + 3 + (t + 1.6) / 3.2 * (ts - 6)
L1 = norm.cdf((1 - t) / 0.13) - norm.cdf((-1 + 0.35 - t) / 0.13)
L2 = norm.cdf((1 - t) / 0.42) - norm.cdf((-1 + 0.35 - t) / 0.42)
for a_, b_, cc in ((-1.6, -0.65, mix(NAVY, 0.16)), (-0.65, 1.0, mix(COPPER, 0.34)), (1.0, 1.6, mix(NAVY, 0.16))):
    ax.add_patch(
        Rectangle(
            (c3[1] + 3 + (a_ + 1.6) / 3.2 * (ts - 6), yb + 2.6),
            (b_ - a_) / 3.2 * (ts - 6),
            2.6,
            fc=cc,
            ec="white",
            lw=0.3,
            zorder=nz(),
        )
    )
ax.fill_between(xx, yb + 6, yb + 6 + L1 * 20, color=mix(COPPER, 0.20), lw=0, zorder=nz())
ax.plot(xx, yb + 6 + L2 * 20, c=SLATE, lw=0.8, ls=(0, (2, 1.4)), zorder=nz())
ax.plot(xx, yb + 6 + L1 * 20, c=COPPER, lw=1.3, zorder=nz())
tile(c3[0], yb, ts, None, None, ec=NAVY, lw=0.7)
pts(c3[0], yb, ts, q0, NAVY, 2.4, lw=0.4)
miss = np.array([[78.0, 58], [22, 16]])
pts(c3[0], yb, ts, miss, "none", 5.0, SAGE, lw=0.9)
pts(c3[0], yb, ts, miss, SAGE, 3.4, SAGE, mk="P", lw=0.1)
pts(c3[0], yb, ts, np.array([[80.0, 28], [16, 78]]), BRICK, 3.8, BRICK, mk="x", lw=1.1)
for cx, t in zip(c3, ("add / drop", "likelihood", "misfit")):
    txt(cx + ts / 2, yb - 6.2, t)
py = y0 + 50.0
pill(x + 33, py, 86.5, 12.4, r"$\tilde H=H_{xx}-H_{xV}H_{VV}^{-1}H_{Vx}$", COPPER, 7.6)
pill(x + 4.5, py, 25.5, 12.4, r"$\theta,\beta,k$", PLUM, 7.8)
ym, yn = yt + ts / 2, yb + ts / 2
wire([(c3[0] + ts, ym), (c3[1], ym)], INK, 0.95, hs=2.9)
wire([(c3[1] + ts, ym), (c3[2], ym)], INK, 0.95, hs=2.9)
wire([(c3[2] + 29.4, yt), (c3[2] + 29.4, py + 12.4)], INK, 0.95, hs=2.9)
wire([(c3[2] + 17, py), (c3[2] + 17, yb + ts)], INK, 0.95, hs=2.9)
wire([(c3[2], yn), (c3[1] + ts, yn)], INK, 0.95, hs=2.9)
wire([(c3[1], yn), (c3[0] + ts, yn)], INK, 0.95, hs=2.9)
wire(
    [(x + 17, py + 12.4), (x + 17, py + 14.6), (c3[1] - 3.2, py + 14.6), (c3[1] - 3.2, yt + 6), (c3[1], yt + 6)],
    PLUM,
    0.9,
    1.6,
    hs=2.6,
)
wire(
    [(c3[0] + 4, yb + ts), (c3[0] + 4, py - 3.4), (x + 2.4, py - 3.4), (x + 2.4, yt + 7), (c3[0], yt + 7)],
    SAGE,
    1.1,
    1.8,
    hs=2.8,
)
# ---------------------------------------------------------------- 5 check
x, w = 458.0, Wd - 458 - 2
card(x, y0, w, yh, 5, "Check", SAGE)
mx = x + w / 2
dy = ym
ax.add_patch(
    Polygon(
        [(mx + 0.4, dy + 14.4), (mx + 25.4, dy - 1.2), (mx + 0.4, dy - 16.4), (mx - 24.6, dy - 1.2)],
        fc="#3A3427",
        alpha=0.08,
        ec="none",
        zorder=nz(),
    )
)
ax.add_patch(
    Polygon(
        [(mx, dy + 15.4), (mx + 25, dy), (mx, dy - 15.4), (mx - 25, dy)],
        fc=mix(SAGE, 0.25),
        ec=SAGE,
        lw=0.8,
        joinstyle="round",
        zorder=nz(),
    )
)
txt(mx, dy + 3.9, "fit", 7.6)
txt(mx, dy - 4.3, "agrees?", 7.6)
cq = y0 + 63.0
ax.add_patch(Circle((mx, cq), 4.8, fc="white", ec=SAGE, lw=0.9, zorder=nz()))
ax.plot([mx - 2.8, mx + 2.8], [cq] * 2, c=SAGE, lw=1.1, zorder=nz())
ax.plot([mx] * 2, [cq - 2.8, cq + 2.8], c=SAGE, lw=1.1, zorder=nz())
wire([(mx, dy - 15.4), (mx, cq + 4.9)], SAGE, 1.1, hs=2.8)
txt(mx + 4, y0 + 71.4, "yes", 7.6, ha="left")
tsz = 42.0
ox, oy = mx - tsz / 2, y0 + 11.4
tile(
    ox,
    oy,
    tsz,
    z["R"].mean(0),
    LSC.from_list("p", ["#F4EFE2", "#DCE4DA", "#C5D8DA"]),
    0,
    1,
    ec=SAGE,
    lw=0.7,
    interp="bilinear",
)
wire([(mx, cq - 4.9), (mx, oy + tsz)], SAGE, 1.1, hs=2.8)
rng = np.random.default_rng(2)
for p in Sr:
    ax.add_patch(
        Ellipse(
            (ox + (p[0] + 0.5) / 96 * tsz, oy + (p[1] + 0.5) / 96 * tsz),
            rng.uniform(4, 7.4),
            rng.uniform(2.8, 4.4),
            angle=rng.uniform(0, 180),
            fc=mix(BRICK, 0.35),
            ec=BRICK,
            lw=0.5,
            alpha=0.75,
            zorder=nz(),
        )
    )
pts(ox, oy, tsz, Sr, NAVY, 2.1, lw=0.3)
txt(mx, y0 + 5.8, r"sites $\pm\,\sigma_i$")
# ---------------------------------------------------------------- lower strip
tsm = 26.0
ty = yl + 10.8
tl = yl + 5.4
p2, ph = ty + 14.6, 11.4  # tiles, labels, upper pill
x, w = 2.0, 250.0
card(x, yl, w, hl, 6, "Invert a kernel smoother in closed form", PLUM)
B = 9.0
Wk = nw(S, B)
M = Wk @ np.random.default_rng(3).normal(size=len(S))
tile(x + 8, ty, tsm, (M - M.min()) / (M.max() - M.min()), FIELD, 0, 1, interp="bilinear")
txt(x + 21, tl, "no marks")
j = np.argsort(np.linalg.norm(S - 48, axis=1))[:3]
g3 = np.log(Wk[..., j[0]] + 1e-30) - np.log(Wk[..., j[1]] + 1e-30)
tile(x + 57, ty, tsm, np.clip(g3, -6, 6), DIV, -6, 6, interp="bilinear")
ct = ax.contour(
    np.linspace(x + 57, x + 57 + tsm, 96),
    np.linspace(ty, ty + tsm, 96),
    g3,
    levels=np.arange(-6, 7, 2),
    colors=[INK],
    linewidths=0.4,
    linestyles="-",
    zorder=nz(),
)
ct.set_clip_path(rbox(x + 57, ty, tsm, tsm, 1.6))
txt(x + 70, tl, "log-odds")
K = np.random.default_rng(4).normal(size=(12, 12))
tile(x + 106, ty, tsm, np.tanh(K), DIV, -1.4, 1.4)
txt(x + 119, tl, "weights")
pill(x + 146, p2, 62, ph, r"$s_i=B\,\hat{a}_i+\mathbf{t}$", PLUM, 7.8)
pill(x + 146, ty, 62, ph, r"$\hat{g}_i\,\mapsto\,(B,\mathbf{t},c)$", PLUM, 7.8)
tile(x + 218, ty, tsm, None, None, ec=PLUM, lw=0.7)
cen = np.array([48.0, 48])
for p in S:
    q = cen + (p - cen) * 0.42
    a = np.array([x + 218 + (q[0]) / 96 * tsm, ty + q[1] / 96 * tsm])
    b = np.array([x + 218 + (p[0] + 0.5) / 96 * tsm, ty + (p[1] + 0.5) / 96 * tsm])
    ax.plot(*zip(a, b), c=mix(PLUM, 0.5), lw=0.5, zorder=nz())
pts(x + 218, ty, tsm, S, PLUM, 2.2, lw=0.3)
pts(x + 218, ty, tsm, cen + (S - cen) * 0.42, "white", 1.4, PLUM, lw=0.4)
txt(x + 231, tl, "sites")
for a, b, yy in (
    (x + 34, x + 57, ty + 13),
    (x + 83, x + 106, ty + 13),
    (x + 132, x + 146, p2 + ph / 2),
    (x + 208, x + 218, p2 + ph / 2),
):
    wire([(a, yy), (b, yy)], PLUM, 1.0, hs=2.8)
wire([(x + 177, ty + ph), (x + 177, p2)], PLUM, 0.8, hs=2.0)
x, w = 260.0, 96.0
card(x, yl, w, hl, 7, "Precision", COPPER)
Vh = np.random.default_rng(8).normal(size=len(S))
j = int(np.argmin(np.linalg.norm(S - [50, 50], axis=1)))
S2 = S.copy()
S2[j, 0] += 0.6
J = (idw(S2) - idw(S)) @ Vh
J /= np.abs(J).max()
tile(x + 7, ty, tsm, np.tanh(J * 9), DIV, -1.1, 1.1, interp="bilinear")
txt(x + 20, tl, r"$\partial M/\partial s_i$", 7.8)
pill(x + 43, p2, 48, ph, r"$C=\tilde H^{-1}$", COPPER, 7.8)
pill(x + 43, ty, 48, ph, r"$\sigma_i^2=\mathrm{tr}\,C_{ii}/2$", COPPER, 7.8)
txt(x + 65, tl, "site covariance")
wire([(x + 33, p2 + ph / 2), (x + 43, p2 + ph / 2)], COPPER, 1.0, hs=2.8)
wire([(x + 67, p2), (x + 67, ty + ph)], COPPER, 0.8, hs=2.0)
x, w = 364.0, Wd - 364 - 2
card(x, yl, w, hl, 8, "Decoys with fitted readings", TEAL)
tile(x + 9, ty, tsm, None, None, ec=TEAL, lw=0.7)
De = z["D"]
for a in S:
    ax.add_patch(
        Circle(
            (x + 9 + (a[0] + 0.5) / 96 * tsm, ty + (a[1] + 0.5) / 96 * tsm),
            9 / 96 * tsm,
            fc=mix(TEAL, 0.18),
            ec=mix(TEAL, 0.55),
            lw=0.35,
            alpha=0.8,
            zorder=nz(),
            clip_path=rbox(x + 9, ty, tsm, tsm, 1.6),
        )
    )
for a, b in zip(S, De):
    ax.plot(
        [x + 9 + (a[0] + 0.5) / 96 * tsm, x + 9 + (b[0] + 0.5) / 96 * tsm],
        [ty + (a[1] + 0.5) / 96 * tsm, ty + (b[1] + 0.5) / 96 * tsm],
        c=INK,
        lw=0.35,
        zorder=nz(),
    )
pts(x + 9, ty, tsm, S, "white", 2.0, NAVY, lw=0.6)
pts(x + 9, ty, tsm, De, BRICK, 2.0, lw=0.25)
txt(x + 22.4, tl, "move once")
pill(x + 45, p2, 60, ph, r"$\mathrm{min}_U\,\|A_DU-M\|$", TEAL, 7.8)
pill(x + 45, ty, 60, ph, r"$\tilde M=A_D\,U^{\ast}$", TEAL, 7.8)
txt(x + 75, tl, "fit readings")
tile(x + 115, ty, tsm, (z["prot"][2] - z["M"].min()) / (z["M"].max() - z["M"].min()), FIELD, 0, 1, interp="bilinear")
pts(x + 115, ty, tsm, De, "none", 2.6, BRICK, lw=0.6)
txt(x + 128, tl, "release")
wire([(x + 35, p2 + ph / 2), (x + 45, p2 + ph / 2)], TEAL, 1.0, hs=2.8)
wire([(x + 75, p2), (x + 75, ty + ph)], TEAL, 0.8, hs=2.0)
wire([(x + 105, ty + ph / 2), (x + 115, ty + ph / 2)], TEAL, 1.0, hs=2.8)
# ---------------------------------------------------------------- wires between the cards
wire([(86, y0 + 86.4), (94, y0 + 86.4)], NAVY, 1.4, hs=3.4)
wire([(186, cy), (194 + 4.6, cy)], OCHRE, 1.4, hs=3.4)
gy = [54.9, 57.4, 59.9, 62.4]
top = yl + hl
wire(
    [(44, y0 + 3.6), (44, gy[3]), (c3[2] + 22, gy[3]), (c3[2] + 22, y0 + 2.6)], NAVY, 1.0, 2.0, hs=2.6
)  # intervals to the misfit
wire([(16, y0), (16, top)], NAVY, 1.3, hs=3.2)
wire([(hx + hw, fy[4]), (321.2, fy[4]), (321.2, py + 6.2), (332.5, py + 6.2)], PLUM, 1.0, 2.0, hs=2.9)
wire(
    [(194 + 50, y0 + 22), (194 + 63, y0 + 22), (194 + 63, gy[2]), (324.8, gy[2]), (324.8, yt + 21), (c3[0], yt + 21)],
    BRICK,
    1.0,
    2.0,
    hs=2.9,
)
wire([(hx, fy[4]), (262.0, fy[4]), (262.0, gy[1]), (240, gy[1]), (240, top)], PLUM, 1.0, 1.4, hs=2.6)
wire(
    [(252, ty + 13), (256, ty + 13), (256, gy[0]), (c3[0] + 15.5, gy[0]), (c3[0] + 15.5, y0 + 2.6)],
    PLUM,
    1.0,
    1.8,
    hs=2.6,
)
wire([(346, y0), (346, top)], COPPER, 1.1, hs=2.9)
wire([(356, ty + 13), (360, ty + 13), (360, gy[1]), (mx - 13, gy[1]), (mx - 13, y0)], COPPER, 1.0, 1.8, hs=2.8)
wire([(mx + 13, y0), (mx + 13, top)], TEAL, 1.1, hs=2.9)
wire([(450, ym), (mx - 25, ym)], INK, 1.2, hs=3.2)
if __name__ == "__main__":
    fig.canvas.draw()
    save(fig, "fig1_method")
