"""Example data of Figures 1, 3, 6, 7, and 8. All maps are mirrored or rotated, so that
no address can be read from a figure.

Needs the experiments main_comparison, kernel_smoothing, gis_maps, and weather_service.
usage: examples.py [method] [examples] [smoothing] [protections] [other_software] [weather_service]"""

import json, os, pickle, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WANTED = sys.argv[1:] or ["method", "examples", "smoothing", "protections", "other_software", "weather_service"]
sys.argv = sys.argv[:1]
sys.path[:0] = [str(ROOT / p) for p in ("unpin", "experiments", "analysis")]
import numpy as np, torch
import drawing, first_order, marks, model, propose, protect, simulate, testset
from common import FINE, smoothed, unpin
from paths import DATA, RESULTS
from results import SIZE

mirror = lambda Q: np.c_[95 - np.asarray(Q).reshape(-1, 2)[:, 0], np.asarray(Q).reshape(-1, 2)[:, 1]]
near = lambda P, S: np.linalg.norm(P[:, None] - S[None], axis=2).min(0)
design = lambda: pickle.load(open(DATA / "networks/design.pkl", "rb"))


def save(name, **arrays):
    os.makedirs(RESULTS / "figures", exist_ok=True)
    np.savez_compressed(RESULTS / f"figures/{name}.npz", **arrays)


def method():
    """intermediate products of the method for one design city"""
    rng = np.random.default_rng(12)
    S, v, _ = drawing.cut(*design()["Ghent"], rng, T=24, nmax=22, mind=6.0)
    S, L = mirror(S), np.log1p(v)
    M = drawing.r_idw(S, L)
    X, lo, hi, _ = simulate.publish(M, dict(kind="web", levels=14, blur=0.5, jpeg=0, cmap="viridis"), rng)
    E = marks.statistics(X, np.random.default_rng(0))
    w = torch.randn(1, 4, 8, generator=torch.Generator().manual_seed(3)) * torch.linspace(1.2, 0.4, 8)
    V = torch.einsum("bvk,bkxy->bvxy", w.float(), torch.as_tensor(propose.comps(X))[None].float())[0].numpy()
    o = first_order.unpin(X, lo, hi, 0, thr=0.28)
    h, _, _ = propose.heat("UNPIN", X, 0)
    # one step of the fit: two sites are missing, and the others are displaced
    seq, md = model.Sequence(lo, hi, X), model.Model("idw", 0)
    S0 = (S + np.random.default_rng(1).normal(0, 1.6, S.shape))[2:]
    q = model.fit(seq, md, S0, np.log([2.4]), np.log(0.6), 0.0, 1, fixS=True, lrt=1e-6)
    T = lambda a: torch.as_tensor(a)
    A = md.A(T(S0), T(q[2]), T(q[3]), T(0.0)) @ q[6]
    R, res = [a.T.numpy().reshape(-1, 96, 96) for a in (A, seq.project(A) - A)]
    D = protect.relocate(S, 9.0, np.random.default_rng(4))
    prot = protect.draw(D, protect.fit_readings(D, M, "IDW"), "IDW")
    save("method", X=X, E=E, V=V, h=h, S=S, Sr=o["final"], P0=o["P0"], S0=S0, R=R, res=res, D=D, prot=prot, M=M)


def examples():
    """sequences with about the median F1 of each interpolator, and three kernel smoothers"""
    nets, out = testset.networks(), {}
    for k, i in enumerate((3, 106, 17, 32, 39)):
        f, r = testset.sequence(i, nets), json.load(open(RESULTS / f"main/{i:03d}.json"))
        P, Q, X = np.array(r["pos"]["final"]).reshape(-1, 2), r["pos"]["P0"], f["X"]
        m = (r["UNPIN"]["f1"], np.median(near(P, f["S"])), SIZE[f["net"]])
        X = X[int(np.argmax(X.std((1, 2))))][:, ::-1]
        out.update(
            {f"{k}_X": X, f"{k}_S": mirror(f["S"]), f"{k}_P": mirror(P), f"{k}_Q": mirror(Q), f"{k}_m": np.array(m)}
        )
    for k, (bw, u) in enumerate(((3.0, 1), (5.0, 3), (8.0, 1)), 5):
        meta, S, X, lo, hi = smoothed(u, bw, 24, 256, nets)
        o = unpin(X, lo, hi)
        r = json.load(open(RESULTS / f"smoothing_main/{bw}_24_256_{u}.json"))
        m = (r["UNPIN"]["f1"], np.median(near(o["final"], S)), SIZE[meta["net"]])
        # the figure draws the first row at the bottom, which already mirrors these maps
        X, P, Q = X[int(np.argmax(X.std((1, 2))))], o["final"], o["P0"]
        out.update({f"{k}_X": X, f"{k}_S": S, f"{k}_P": P, f"{k}_Q": Q, f"{k}_m": np.array(m)})
    save("examples", **out)


def smoothing():
    """a smoothed map of a design city, its curvature, and the sites recovered from 6 and from 48 maps"""
    from scipy.ndimage import gaussian_laplace

    rng = np.random.default_rng(4)
    S, v, _ = drawing.cut(*design()["Antwerp"], rng, T=96, nmax=18, mind=6.0)
    X, lo, hi, _ = simulate.publish(drawing.r_nw(S, np.log1p(v), 5.0), FINE, rng)
    out = dict(S=mirror(S), X=X[40][:, ::-1], C=gaussian_laplace(X[40] * 1.0, 1.5)[:, ::-1])
    for T in (6, 48):
        k = np.linspace(0, 95, T).round().astype(int)
        out[f"P{T}"] = mirror(unpin(X[k], lo[k], hi[k])["final"])
    save("smoothing", **out)


def protections():
    """a map of a design city, its replacement with decoys, and the map with moved sites"""
    rng = np.random.default_rng(5)
    S, v, _ = drawing.cut(*design()["Ghent"], rng, T=24, nmax=20, mind=5.0)
    L = np.log1p(v)
    M = protect.draw(S, L, "IDW")
    D = protect.relocate(S, 8.0, rng)
    a = protect.draw(D, protect.fit_readings(D, M, "IDW"), "IDW")
    b = protect.draw(D, L, "IDW")
    t = int(M.std((1, 2)).argmax())
    save("protections", S=mirror(S), D=mirror(D), M=M[t][:, ::-1], a=a[t][:, ::-1], b=b[t][:, ::-1])


def street_map(n, rows, seed=3):
    """larger street map for the figure"""
    from PIL import Image, ImageDraw, ImageFont

    w, h = 2 * n, 2 * rows
    r = np.random.default_rng(seed)
    im = Image.new("RGB", (w, h), (244, 241, 235))
    d, c = ImageDraw.Draw(im), np.array([w * 0.52, h * 0.5])
    for _ in range(16):
        x, y = r.uniform(0, w), r.uniform(0, h)
        a, b = r.uniform(40, 130, 2)
        d.rounded_rectangle([x - a, y - b, x + a, y + b], 30, fill=(205, 226, 184))
    t, turn, L = np.linspace(-0.1, 1.1, 60), 0.21, max(w, h)
    river = list(zip(w * (0.30 + 0.16 * np.sin(4.2 * t) + 0.05 * np.sin(11 * t)), h * t))
    Q = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    for o in np.arange(-L, L, 46.0):
        for a, b in (((-L, o), (L, o)), ((o, -L), (o, L))):
            d.line([tuple(Q @ np.array(a) + c), tuple(Q @ np.array(b) + c)], fill=(255, 255, 255), width=5)
    d.line(river, fill=(168, 208, 226), width=58, joint="curve")
    for q in (0.17, 0.33, 0.52):
        a = q * w * 1.1
        d.ellipse([c[0] - a, c[1] - a * 1.05, c[0] + a, c[1] + a * 1.05], outline=(240, 196, 132), width=13)
    for k in range(9):
        u = np.array([np.cos(2 * np.pi * k / 9 + 0.3), np.sin(2 * np.pi * k / 9 + 0.3)])
        d.line([tuple(c + 0.17 * w * u), tuple(c + 1.6 * L * u)], fill=(240, 196, 132), width=13)
    font = ImageFont.truetype(str(ROOT / "figures/InterFig-SemiBold.ttf"), 54)
    labels = {"Center": (0.47, 0.485), "Old Town": (0.60, 0.40), "Harbor": (0.10, 0.70), "University": (0.68, 0.66)}
    labels.update({"North": (0.55, 0.12), "Airport": (0.78, 0.86), "West Park": (0.05, 0.30), "Hill": (0.84, 0.30)})
    labels["Station"] = (0.42, 0.80)
    for name, (x, y) in labels.items():
        d.text((x * w, y * h), name, fill=(60, 66, 72), font=font, stroke_width=5, stroke_fill=(250, 249, 246))
    return im.resize((n, rows), Image.LANCZOS)


def other_software(name="Budapest"):
    """a map drawn by GDAL and its recovered sites"""
    from PIL import Image
    import gis_maps

    cities = pickle.load(open(DATA / "networks/test.pkl", "rb"))
    m = sorted(cities).index(name)
    _, la0, lo0 = gis_maps.TEST[name]
    rng = np.random.default_rng(940000 + m)
    S, LL, v = gis_maps.cut(*cities[name], la0, lo0, rng)
    with tempfile.TemporaryDirectory() as D:
        layer = gis_maps.web_map(Path(D), "gdal", m, S, LL, v, la0, lo0, rng)[2][0][:, ::-1]
    base = np.asarray(street_map(768, layer.shape[0])).astype(float)
    shot = Image.fromarray((0.6 * layer + 0.4 * base).round().astype(np.uint8)).resize((768, 768), Image.LANCZOS)
    P = json.load(open(RESULTS / f"maps_gdal/{m:02d}.json"))["degrees"]["sites"]
    mx = 0.155 / 96 * 111.32e3 * np.cos(np.radians(la0))
    save("other_software", shot=np.asarray(shot), S=mirror(S), P=mirror(P), mx=mx)


def weather_service(name="minimum_2026-07-15"):
    """the color layer of one map without its labels, the recovered sites, and the distances of all methods"""
    from PIL import Image
    from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, distance_transform_edt, label
    import weather_maps as W

    r = json.load(open(RESULTS / "weather_service.json"))
    grid = W.Positions(0.042, 0.042)
    true, methods = np.array(r["true"]), r["minimum"]["methods"]
    P = np.array(methods["UNPIN"]["sites"])
    picture = lambda Q: grid.to_picture(np.asarray(Q))
    a = np.asarray(Image.open(next(DATA.glob(f"weather/{name}.*"))).convert("RGB")).astype(int)
    d = np.abs(a[:, :, None] - np.array(W.LEGEND["temperature"])[None, None]).sum(-1)
    k = np.where(d.min(-1) > 40, -1, d.argmin(-1))
    k[395:550, 468:] = k[:, :20] = k[:25] = -1
    gray, blue = [np.abs(a - np.array(c)).sum(-1) < t for c, t in (((211, 211, 211), 14), ((204, 255, 255), 40))]
    color = binary_opening(k >= 0, iterations=1)
    land = binary_closing(np.pad(color, 8), iterations=5)[8:-8, 8:-8] & ~blue & ~gray
    land = (binary_fill_holes(land) & ~blue & ~gray) | color
    i = distance_transform_edt(~color, return_distances=False, return_indices=True)
    K = np.where(land, k[i[0], i[1]], -1)
    # neighboring countries: neither sea nor land with colors
    abroad = binary_closing(np.pad(gray, 20, mode="edge"), iterations=9)[20:-20, 20:-20]
    abroad[395:550, 440:] = True
    parts, _ = label(~abroad & ~land)
    n = np.bincount(parts.ravel())
    n[0] = 0
    parts, _ = label((parts != n.argmax()) & ~land)
    n = np.bincount(parts.ravel())
    abroad = np.isin(parts, np.nonzero(n > 1500)[0][1:])
    # recovered sites and randomly shifted stations on land
    seen = W.visible(grid.maps("minimum", W.FIRST + " " + W.SECOND))
    rng, chance = np.random.default_rng(0), []
    for _ in range(300):
        s = rng.uniform(4, 14) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        T = true + np.array([s.real, s.imag])
        T = T[(T > 0).all(1) & (T < 95).all(1)]
        T = T[seen[T[:, 1].round().astype(int), T[:, 0].round().astype(int)]]
        chance += list(np.linalg.norm((P[None] - T[:, None]) * grid.km, axis=2).min(1))
    e = np.linalg.norm(P[:, None] - true[None], axis=2).min(1)
    curves = {f"c_{m}": np.array(v["km"]) for m, v in methods.items()}
    save(
        "weather_service",
        K=K.astype(np.int8),
        gray=abroad,
        S=picture(true),
        P=picture(P),
        d=e,
        chance=np.array(chance),
        **curves,
    )


for name in WANTED:
    globals()[name]()
    print(name, "saved", flush=True)
