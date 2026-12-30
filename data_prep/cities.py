"""Networks of citizen PM2.5 sensors in European cities, 18 km x 18 km windows.

Input: Zenodo record 24678450 in data/pm (Sensor_Information.csv and one <ISO3>.zip for each country).
usage: cities.py [design] [test] [extra]"""

import sys, os, io, pickle, zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "unpin"))
import numpy as np, pandas as pd
from paths import DATA

G, HALF = 96, 9.0  # pixels, half of the window in km
DESIGN = {
    "Skopje": ("MKD", 41.99, 21.43), "Zurich": ("CHE", 47.38, 8.54), "Basel": ("CHE", 47.56, 7.60),
    "Bern": ("CHE", 46.95, 7.44), "Vilnius": ("LTU", 54.69, 25.27), "Brussels": ("BEL", 50.85, 4.36),
    "Antwerp": ("BEL", 51.21, 4.41), "Ghent": ("BEL", 51.05, 3.73), "Leuven": ("BEL", 50.88, 4.70),
    "Paris": ("FRA", 48.86, 2.35), "Lyon": ("FRA", 45.76, 4.84),
}  # fmt: skip
TEST = {
    "Sofia": ("BGR", 42.69, 23.32), "Plovdiv": ("BGR", 42.14, 24.75), "Budapest": ("HUN", 47.50, 19.05),
    "Prague": ("CZE", 50.08, 14.43), "Brno": ("CZE", 49.19, 16.61), "Vienna": ("AUT", 48.21, 16.37),
    "Graz": ("AUT", 47.07, 15.44), "Linz": ("AUT", 48.30, 14.29), "Warsaw": ("POL", 52.23, 21.01),
    "Krakow": ("POL", 50.06, 19.94), "Wroclaw": ("POL", 51.11, 17.03), "London": ("GBR", 51.51, -0.12),
    "Bristol": ("GBR", 51.46, -2.59), "Sheffield": ("GBR", 53.38, -1.47), "Milan": ("ITA", 45.46, 9.19),
    "Verona": ("ITA", 45.44, 10.99), "Athens": ("GRC", 37.98, 23.73), "Patras": ("GRC", 38.25, 21.74),
    "Belgrade": ("SRB", 44.80, 20.46), "Sarajevo": ("BIH", 43.86, 18.41), "Stockholm": ("SWE", 59.33, 18.06),
    "Rennes": ("FRA", 48.11, -1.68),
}  # fmt: skip
EXTRA = {  # the first ten with enough sensors are used
    "Gothenburg": ("SWE", 57.71, 11.97), "Thessaloniki": ("GRC", 40.64, 22.94), "Poznan": ("POL", 52.41, 16.93),
    "Gdansk": ("POL", 54.35, 18.65), "Katowice": ("POL", 50.26, 19.02), "Varna": ("BGR", 43.21, 27.91),
    "Turin": ("ITA", 45.07, 7.69), "Salzburg": ("AUT", 47.81, 13.05), "Liege": ("BEL", 50.63, 5.57),
    "Innsbruck": ("AUT", 47.27, 11.40), "Nantes": ("FRA", 47.22, -1.55), "Grenoble": ("FRA", 45.19, 5.72),
    "Manchester": ("GBR", 53.48, -2.24), "Rome": ("ITA", 41.90, 12.50), "Lodz": ("POL", 51.76, 19.46),
    "Toulouse": ("FRA", 43.60, 1.44),
}  # fmt: skip


def first_rows(z, n):
    with z.open(n) as f:
        return [f.readline().decode().strip().split(",") for _ in range(2)]


def build(cities, name):
    """for each city: hourly readings (one column for each sensor) and the pixel positions of the sensors"""
    res, decimals = {}, [0, 0]
    for country in sorted({c for c, *_ in cities.values()}):
        z = zipfile.ZipFile(DATA / f"pm/{country}.zip")
        files = [n for n in z.namelist() if n.endswith(".csv") and "_B_" not in n and not n.endswith("_B.csv")]
        loc = {}
        for n in files:
            h, r = first_rows(z, n)
            try:
                la, lo = (r[h.index(k)] if k in h else r[d] for k, d in (("lat", 5), ("lon", 4)))
                loc[n] = float(la), float(lo), max(len(v.partition(".")[2]) for v in (la, lo))
            except (ValueError, IndexError):
                pass
        for k, (c, la, lo) in cities.items():
            if c != country:
                continue
            km = {n: ((x[1] - lo) * 111.32 * np.cos(np.radians(la)), (x[0] - la) * 110.57) for n, x in loc.items()}
            inside = {n: p for n, p in km.items() if abs(p[0]) < HALF and abs(p[1]) < HALF}
            series = []
            for n in inside:
                a = pd.read_csv(io.BytesIO(z.read(n)), usecols=["hour_timestamp", "raw_pm2.5"])
                a["t"] = pd.to_datetime(a.hour_timestamp).dt.tz_localize(None)
                a = a[a.t >= "2020-01-01"].drop_duplicates("t").set_index("t")["raw_pm2.5"]
                if len(a) > 500:
                    series.append(a.astype("float32").rename(n))
            if len(series) < 6:
                print(k, "has only", len(series), "sensors")
                continue
            V = pd.concat(series, axis=1).sort_index().clip(0, 200)
            px = lambda p: ((p[0] + HALF) / (2 * HALF) * (G - 1), (HALF - p[1]) / (2 * HALF) * (G - 1))
            res[k] = (V, {n: px(inside[n]) for n in V.columns})
            decimals[0] += sum(loc[n][2] <= 3 for n in V.columns)
            decimals[1] += len(V.columns)
            print(k, V.shape, flush=True)
    os.makedirs(DATA / "networks", exist_ok=True)
    pickle.dump({k: res[k] for k in cities if k in res}, open(DATA / f"networks/{name}.pkl", "wb"))
    print(name, "share of coordinates with at most three decimals %.2f" % (decimals[0] / max(decimals[1], 1)))


if __name__ == "__main__":
    for part in sys.argv[1:] or ("design", "test", "extra"):
        build(dict(design=DESIGN, test=TEST, extra=EXTRA)[part], part)
