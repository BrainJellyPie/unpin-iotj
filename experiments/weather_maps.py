"""Reading of the daily maps of the Royal Netherlands Meteorological Institute (KNMI).

Input: the pictures (600 x 650 pixels) of the public page as data/weather/<quantity>_<date>.jpg or .png for the dates
below, e.g., minimum_2026-04-05.jpg. The proposal network reads eight maps of a sequence, so the order of the dates counts.
The positions are those of the public weather stations."""

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, distance_transform_edt, uniform_filter
from paths import DATA

G, INF = 96, 1e6
FIRST = "06-05 04-05 05-05 07-05 08-05 09-05 10-05 04-15 05-15 06-15 07-15 08-15 09-15 10-15 04-25 05-25 06-25 07-25 08-25 09-25 10-25"
SECOND = "04-10 04-20 04-30 05-10 05-20 05-30 06-10 06-30 06-20 07-10 07-20 07-30 08-10 08-20 09-10 08-30 09-20 09-30 10-10 10-20 10-30"
MAXIMUM = "04-05 05-05 06-05 07-05 08-05 09-05 10-05 04-15 05-15 06-15 07-15 08-15 09-15 10-15 04-25 05-25 06-25 07-25 08-25 09-25 10-25"
SUNSHINE = "06-15 03-08 03-03 03-18 03-13 03-28 03-23 04-05 04-15 04-25 05-05 05-15 05-25 06-05 07-15 07-25 08-15 08-25 09-05 09-15"
STATIONS = {  # longitude and latitude; the sunshine maps contain the first 32
    "Terschelling": (5.346, 53.392), "Lauwersoog": (6.200, 53.413), "Leeuwarden": (5.752, 53.224),
    "Nieuw Beerta": (7.150, 53.196), "Eelde": (6.585, 53.125), "De Kooy": (4.781, 52.928), "Stavoren": (5.384, 52.898),
    "Marknesse": (5.888, 52.703), "Hoogeveen": (6.574, 52.750), "Berkhout": (4.979, 52.644),
    "Wijk aan Zee": (4.603, 52.506), "Lelystad": (5.520, 52.458), "Heino": (6.259, 52.435), "Twenthe": (6.891, 52.274),
    "Schiphol": (4.790, 52.318), "Voorschoten": (4.437, 52.141), "Hoek van Holland": (4.122, 51.992),
    "Rotterdam": (4.447, 51.962), "De Bilt": (5.180, 52.100), "Cabauw": (4.926, 51.970), "Herwijnen": (5.146, 51.859),
    "Deelen": (5.873, 52.056), "Hupsel": (6.657, 52.069), "Wilhelminadorp": (3.884, 51.527),
    "Vlissingen": (3.596, 51.442), "Westdorpe": (3.861, 51.226), "Gilze-Rijen": (4.936, 51.566),
    "Eindhoven": (5.377, 51.451), "Volkel": (5.707, 51.659), "Arcen": (6.197, 51.498), "Ell": (5.763, 51.198),
    "Maastricht": (5.762, 50.906), "Vlieland": (4.921, 53.241), "Woensdrecht": (4.342, 51.449),
}  # fmt: skip
AT_SEA = [(3.84679, 52.68244), (4.33581, 52.69776), (4.08187, 52.31913), (3.09453, 51.70255)]
NAMES = list(STATIONS)
LEGEND = {  # seven colors from low to high values
    "temperature": [
        (247, 252, 0),
        (254, 225, 1),
        (252, 189, 0),
        (254, 154, 0),
        (250, 110, 0),
        (254, 58, 0),
        (253, 1, 0),
    ],
    "sunshine": [
        (255, 255, 199),
        (255, 224, 2),
        (255, 188, 0),
        (255, 153, 2),
        (255, 108, 1),
        (255, 58, 0),
        (253, 0, 1),
    ],
}
TO_PICTURE = np.array([[1.9048, -0.0268], [-0.0273, -1.9003], [51.439, 1210.7949]])  # Dutch grid (km) to pixels


def dutch_grid(lon, lat):
    """official approximation of the national coordinates, in km"""
    f, l = 0.36 * (lat - 52.15517440), 0.36 * (lon - 5.38720621)
    X = 155000 + 190094.945 * l - 11832.228 * f * l - 114.221 * f * f * l - 32.391 * l**3 - 0.705 * f
    X += -2.340 * f**3 * l - 0.608 * f * l**3 - 0.008 * l * l + 0.148 * f * f * l**3
    Y = 463000 + 309056.544 * f + 3638.893 * l * l + 73.077 * f * f - 157.984 * f * l * l + 59.788 * f**3
    Y += 0.433 * l - 6.439 * f * f * l * l - 0.032 * f * l + 0.092 * l**4 - 0.054 * f * l**4
    return X / 1000, Y / 1000


class Positions:
    """96 x 96 positions at which the colors are read, dx and dy degrees apart"""

    def __init__(s, dx, dy):
        s.d = np.array([dx, dy])
        s.lon, s.lat = 5.29 + dx * (np.arange(G) - 47.5), 52.17 - dy * (np.arange(G) - 47.5)
        X, Y = dutch_grid(*np.meshgrid(s.lon, s.lat))
        s.picture = (np.c_[X.ravel(), Y.ravel(), np.ones(G * G)] @ TO_PICTURE).round().astype(int)
        s.km = np.array([dx * 68.4, dy * 111.2])

    def to_picture(s, Q):
        """pixels of the picture for positions Q of the grid"""
        X, Y = dutch_grid(s.lon[0] + Q[:, 0] * s.d[0], s.lat[0] - Q[:, 1] * s.d[1])
        return np.c_[X, Y, np.ones(len(Q))] @ TO_PICTURE

    def pixel(s, lonlat):
        q = np.array(list(lonlat), float)
        return np.c_[(q[:, 0] - s.lon[0]) / s.d[0], (s.lat[0] - q[:, 1]) / s.d[1]]

    def read(s, name, kind):
        """index of the legend color; -1 at sea, abroad, and under lines and printed values"""
        f = next(DATA.glob(f"weather/{name}.*"))
        a = np.asarray(Image.open(f).convert("RGB")).astype(int)
        d = np.abs(a[:, :, None] - np.array(LEGEND[kind])[None, None]).sum(-1)
        k = d.argmin(-1)
        k[d.min(-1) > (30 if kind == "temperature" else 45)] = -1
        k[395:550, 468:] = k[:, :20] = k[:25] = -1  # legend and frame
        share = np.stack([uniform_filter((k == c).astype(float), 3) for c in range(7)])
        k = np.where((k >= 0) & (share.max(0) > 0.72) & (share.argmax(0) == k), k, -1)
        x, y = s.picture.T
        ok = (x >= 0) & (x < 600) & (y >= 0) & (y < 650)
        out = np.full(G * G, -1)
        out[ok] = k[y[ok], x[ok]]
        return out.reshape(G, G)

    def maps(s, quantity, dates):
        kind = "sunshine" if quantity == "sunshine" else "temperature"
        K = np.array([s.read(f"{quantity}_2026-{d}", kind) for d in dates.split()])
        return K[[len(np.unique(k[k >= 0])) > 1 for k in K]]


def visible(K):
    v = (K >= 0).any(0)
    return binary_closing(v, iterations=2) | v


def intervals(K, land):
    """a missing pixel receives the closest visible color as input of the networks and an unbounded interval"""
    v = (K >= 0) & land
    lo, hi = np.where(v & (K > 0), K / 7.0, -INF), np.where(v & (K < 6), (K + 1) / 7.0, INF)
    X = (K + 0.5) / 7.0
    for t in range(len(X)):
        i = distance_transform_edt(~v[t], return_distances=False, return_indices=True)
        X[t] = X[t][i[0], i[1]]
    return X.astype(np.float32), lo, hi
