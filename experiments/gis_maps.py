"""Maps from other software: GDAL (IDW) or gstat (ordinary kriging) interpolates in longitude and latitude, GDAL colors the
layer and projects it to Web Mercator, and the layer lies over a street map with an opacity of 60 %. The attacker knows
legend, street map, and area. Further argument: gdal or gstat"""

import pickle, shutil, subprocess, sys, tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from common import *

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_prep"))
from cities import TEST

G, N, DEG, INF, OPACITY = 96, 768, 0.155, 1e6, 0.6
EARTH = 20037508.342789244 / 180  # meters of Web Mercator for each degree
PALETTE = np.array(
    [(68, 1, 84), (72, 33, 115), (64, 67, 135), (52, 94, 141), (41, 120, 142), (32, 144, 140), (34, 167, 132),
     (68, 190, 112), (121, 209, 81), (189, 222, 38), (253, 231, 36), (254, 180, 60)], float
)  # fmt: skip
mercator = lambda lat: np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
degrees = lambda y: np.degrees(y)


def run(*command):
    subprocess.run([str(c) for c in command], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def street_map(n, rng):
    im = Image.new("RGB", (n, n), (242, 239, 233))
    d = ImageDraw.Draw(im)
    for _ in range(9):
        x, y = rng.integers(0, n, 2)
        r = int(rng.integers(20, 70))
        d.ellipse([x - r, y - r, x + r, y + r], fill=[(200, 223, 176), (170, 211, 223)][int(rng.integers(2))])
    for _ in range(46):
        a, b = rng.integers(0, n, 2), rng.integers(0, n, 2)
        c = [(255, 255, 255), (252, 214, 164), (200, 196, 190)][int(rng.integers(3))]
        d.line([tuple(map(int, a)), tuple(map(int, b))], fill=c, width=int(rng.integers(2, 6)))
    font = ImageFont.load_default(size=18)
    names = "Center,North,Harbor,Old Town,University,Station,Airport,West Park,River,Hill"
    for t in names.split(","):
        d.text(tuple(map(int, rng.integers(20, n - 120, 2))), t, fill=(70, 70, 70), font=font)
    return im


def cut(V, pos, la0, lo0, rng, T=24):
    """24 consecutive hours of a city; positions in pixels of the degree grid and in degrees"""
    k = 111.32 * np.cos(np.radians(la0))
    lonlat = {c: (lo0 + (p[0] / 95 * 18 - 9) / k, la0 + (9 - p[1] / 95 * 18) / 110.57) for c, p in pos.items()}
    for _ in range(400):
        t0 = int(rng.integers(0, len(V) - T - 8))
        B = V.iloc[t0 : t0 + T + 6]
        if (B.index[-1] - B.index[0]).total_seconds() > (T + 6) * 3600 * 1.02:
            continue
        B = B.interpolate(limit=3).iloc[3 : 3 + T]
        ok = B.notna().all() & (B.std() > 0.2)
        md = B.median()
        ok &= md <= 5 * md[ok].median()  # an operator leaves out faulty sensors
        P, keep = [], []
        for c in rng.permutation(B.columns[ok]):
            x, y = lonlat[c]
            q = np.array([(x - (lo0 - DEG / 2)) / DEG * G - 0.5, ((la0 + DEG / 2) - y) / DEG * G - 0.5])
            if (q < 1.5).any() or (q > G - 2.5).any():
                continue
            if P and np.min(np.linalg.norm(np.array(P) - q, axis=1)) < 3:
                continue
            P.append(q)
            keep.append(c)
            if len(keep) == 40:
                break
        if len(keep) >= 8:
            return np.array(P), np.array([lonlat[c] for c in keep]), B[keep].values.astype(float)


def read_colors(image, base, la0, lo0, unit):
    """index of the legend color at G x G positions that are equally spaced in degrees or in meters"""
    n = image.shape[1]
    half = DEG / 2 * (1 if unit == "degrees" else np.cos(np.radians(la0)))
    lon = lo0 - DEG / 2 + (np.arange(G) + 0.5) / G * DEG
    lat = la0 + half - (np.arange(G) + 0.5) / G * 2 * half
    y0, y1 = mercator(la0 + DEG / 2), mercator(la0 - DEG / 2)
    cx = ((lon - (lo0 - DEG / 2)) / DEG * n).astype(int).clip(0, n - 1)
    cy = ((y0 - mercator(lat)) / (y0 - y1) * image.shape[0]).astype(int).clip(0, image.shape[0] - 1)
    p, b = image[np.ix_(cy, cx)].astype(float), base[np.ix_(cy, cx)].astype(float)
    expected = OPACITY * PALETTE[None, None] + (1 - OPACITY) * b[:, :, None]
    return ((p[:, :, None] - expected) ** 2).sum(-1).argmin(-1)


def interpolate(D, software, m, LL, v, box):
    """writes the interpolated rasters g00.tif, g01.tif, ... of all hours"""
    west, east, south, north = box
    if software == "gstat":
        np.savetxt(D / "points.csv", LL, delimiter=",", fmt="%.8f", header="x,y", comments="")
        np.savetxt(D / "values.csv", v, delimiter=",", fmt="%.6f")
        run("Rscript", Path(__file__).with_name("kriging.R"), D, ("Exp", "Sph")[m % 2], N, *box)
    for t in range(len(v)):
        vrt, tif = D / "input.vrt", D / f"g{t:02d}.tif"
        if software == "gstat":
            vrt.write_text(
                f'<VRTDataset rasterXSize="{N}" rasterYSize="{N}"><SRS>EPSG:4326</SRS><GeoTransform>{west},{DEG / N},0,'
                f'{north},0,{-DEG / N}</GeoTransform><VRTRasterBand dataType="Float32" band="1" subClass="VRTRawRasterBand">'
                f'<SourceFilename relativeToVRT="1">k{t:02d}.bin</SourceFilename><ImageOffset>0</ImageOffset><PixelOffset>4'
                f"</PixelOffset><LineOffset>{4 * N}</LineOffset><ByteOrder>LSB</ByteOrder></VRTRasterBand></VRTDataset>"
            )
            run("gdal_translate", vrt, tif)
            continue
        rows = "\n".join(f"{a:.8f},{b:.8f},{z:.6f}" for (a, b), z in zip(LL, v[t]))
        (D / "points.csv").write_text("x,y,z\n" + rows)
        vrt.write_text(
            f'<OGRVRTDataSource><OGRVRTLayer name="points"><SrcDataSource>{D}/points.csv</SrcDataSource><GeometryType>wkbPoint'
            '</GeometryType><LayerSRS>EPSG:4326</LayerSRS><GeometryField encoding="PointFromColumns" x="x" y="y" z="z"/>'
            "</OGRVRTLayer></OGRVRTDataSource>"
        )
        method = (
            "invdist:power=2.0:smoothing=0.0:radius1=0:radius2=0:max_points=0:min_points=0",
            "invdistnn:power=2.0:smoothing=0.0:radius=5:max_points=12:min_points=1",
        )[m % 2]
        run("gdal_grid", "-a", method, "-zfield", "z", "-txe", west, east, "-tye", north, south, "-outsize", N, N,
            "-ot", "Float32", "-of", "GTiff", "-a_srs", "EPSG:4326", "-l", "points", vrt, tif)  # fmt: skip


def web_map(D, software, m, S, LL, v, la0, lo0, rng):
    """legend edges, street map, and the projected color layers of all hours"""
    low, high = np.quantile(v, [0.02, 0.98])
    e = np.linspace(max(low, 0), high, len(PALETTE) + 1)
    west, east, south, north = lo0 - DEG / 2, lo0 + DEG / 2, la0 - DEG / 2, la0 + DEG / 2
    top, bottom = degrees(mercator(north)), degrees(mercator(south))
    rows = int(round(N * (top - bottom) / DEG))
    base = np.asarray(street_map(N, rng).resize((N, rows))).astype(float)
    legend = "\n".join(f"{a:.6f} {int(r)} {int(g)} {int(b)}" for a, (r, g, b) in zip((e[:-1] + e[1:]) / 2, PALETTE))
    (D / "legend.txt").write_text(legend + "\n")
    interpolate(D, software, m, LL, v, (west, east, south, north))
    layers = []
    for t in range(len(v)):
        run("gdaldem", "color-relief", D / f"g{t:02d}.tif", D / "legend.txt", D / "color.tif", "-nearest_color_entry")
        run("gdalwarp", "-overwrite", "-t_srs", "EPSG:3857", "-r", "near", "-te", west * EARTH, bottom * EARTH, east * EARTH,
            top * EARTH, "-ts", N, rows, D / "color.tif", D / "web.tif")  # fmt: skip
        layers.append(np.asarray(Image.open(D / "web.tif").convert("RGB")).astype(float))
    return e, base, layers


def main(software):
    cities = pickle.load(open(DATA / "networks/test.pkl", "rb"))
    for m, name in cases(list(enumerate(sorted(cities)))[:12]):
        p = path(f"maps_{software}", f"{m:02d}")
        if p.exists():
            continue
        _, la0, lo0 = TEST[name]
        rng = np.random.default_rng((940000 if software == "gdal" else 970000) + m)
        S, LL, v = cut(*cities[name], la0, lo0, rng)
        D = Path(tempfile.mkdtemp())
        try:
            e, base, layers = web_map(D, software, m, S, LL, v, la0, lo0, rng)
        finally:
            shutil.rmtree(D)
        images = [(OPACITY * a + (1 - OPACITY) * base).round().astype(np.uint8) for a in layers]
        edges = (e - e[0]) / (e[-1] - e[0])
        lo, hi = edges[:-1].copy(), edges[1:].copy()
        center = 0.5 * (lo + hi)
        lo[0], hi[-1] = -INF, INF
        r = dict(meta=dict(net=name, n=len(S), software=software))
        c = np.cos(np.radians(la0))
        for unit in ("degrees", "meters"):
            I = np.stack([read_colors(a, base, la0, lo0, unit) for a in images])
            X = center[I].astype(np.float32)
            o = unpin(X, lo[I], hi[I])
            half = DEG / 2 * (1 if unit == "degrees" else c)
            size = np.array([DEG / G * 111.32e3 * c, 2 * half / G * 110.57e3])  # meters for each pixel
            true = np.c_[S[:, 0], ((la0 + half) - LL[:, 1]) / (2 * half) * G - 0.5]

            def scored(P):
                q = score(P, true)
                d = (
                    np.linalg.norm((P[:, None] - true[None]) * size, axis=2).min(0)
                    if len(P)
                    else np.full(len(true), 9e3)
                )
                return dict(q, meters=d.round(2).tolist())

            r[unit] = dict(UNPIN=scored(o["final"]), proposals=scored(o["P0"]), ok=bool(o["ok"]), fam=o["fam"])
            r[unit].update(mismatch=o["viol"] / o["iota"], sites=np.round(o["final"], 4).tolist())
            for k in ("UTAE", "HRNet", "CenterNet"):
                r[unit][k] = scored(detect(k, X))
        save(p, r)
        print(
            {u: (round(r[u]["mismatch"], 3), r[u]["ok"], round(r[u]["UNPIN"]["f1"], 2)) for u in ("degrees", "meters")}
        )


if __name__ == "__main__":
    for software in ARGS or ("gdal", "gstat"):
        main(software)
