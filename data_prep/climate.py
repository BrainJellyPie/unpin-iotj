"""Temperature and humidity networks: street stations in Freiburg, urban stations in Novi Sad, home weather stations around Brussels

Input in data/climate:
  Freiburg   Zenodo 12732565, ..._gap_filled_data_ta_rh_Plein_et_al.csv
             Zenodo 12732552, Freiburg-Street-Level-Weather-Station-Network-MetaData-V1-0.csv
  Novi Sad   Zenodo 7738094, unpacked folder "NSUNET_Ta dataset_and_site metadata"
  WOW-BE     Zenodo 24711881, observations_2025_09_public.csv.gz"""

import sys, os, json, pickle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "unpin"))
import numpy as np, pandas as pd
from paths import DATA, RESULTS

G, R = 96, DATA / "climate"


def pack(V, lat, lon, half=None, center=None):
    """readings and pixel positions in a square window; half: half of its side in km"""
    la, lo = center or ((lat.min() + lat.max()) / 2, (lon.min() + lon.max()) / 2)
    c = np.cos(np.radians(la))
    half = half or 1.12 * max((lat.max() - lat.min()) * 110.57, (lon.max() - lon.min()) * 111.32 * c) / 2
    pos = {
        s: (
            ((lon[s] - lo) * 111.32 * c + half) / (2 * half) * (G - 1),
            (half - (lat[s] - la) * 110.57) / (2 * half) * (G - 1),
        )
        for s in V.columns
    }
    keep = [s for s, p in pos.items() if 1 < p[0] < G - 2 and 1 < p[1] < G - 2]
    V = V[keep].astype("float32")
    V.attrs["half"] = half
    return V, {s: pos[s] for s in keep}


def freiburg():
    m = pd.read_csv(R / "Freiburg-Street-Level-Weather-Station-Network-MetaData-V1-0.csv", sep=None, engine="python")
    m = m.set_index("station_id")
    names = ["t", "s", "v", "x", "d"]
    f = pd.read_csv(
        next(R.glob("*gap_filled_data_ta_rh_Plein_et_al.csv")), quotechar='"', skiprows=1, header=None, names=names
    )
    f["t"] = pd.to_datetime(f.t).dt.tz_localize(None)
    f = f[f.d == "observed"]  # imputed values are not used
    f["x"] = pd.to_numeric(f.x)
    for v, n in (("Ta_deg_C", "temperature"), ("RH_percent", "humidity")):
        V = f[f.v == v].pivot_table(index="t", columns="s", values="x")
        yield "Freiburg " + n, pack(V[[c for c in V.columns if c in m.index]], m.station_lat, m.station_lon)


def brussels():
    cols = ["site_id", "dateutc", "humidity", "tempf", "longitude", "latitude"]
    w = pd.read_csv(R / "observations_2025_09_public.csv.gz", usecols=cols)
    w["t"] = pd.to_datetime(w.dateutc, errors="coerce").dt.floor("h")
    w = w.dropna(subset=["t", "longitude", "latitude"])
    P = w.groupby("site_id")[["latitude", "longitude"]].median()
    T = w.assign(T=(w.tempf - 32) / 1.8).groupby(["t", "site_id"])["T"].mean().unstack()
    H = w.groupby(["t", "site_id"])["humidity"].mean().unstack()
    T = T.where((T > -10) & (T < 40))
    H = H.where((H > 10) & (H <= 100))
    faulty = T.sub(T.median(axis=1), axis=0).abs().median() > 4
    T = T.loc[:, ~faulty]
    H = H[T.columns]
    la, lo = 50.85, 4.4
    near = (abs(P.latitude - la) * 110.57 < 25) & (abs((P.longitude - lo) * 111.32 * np.cos(np.radians(la))) < 25)
    s = [c for c in T.columns if near[c]]
    for V, n in ((T[s], "temperature"), (H[s], "humidity")):
        yield "Brussels region home " + n, pack(V, P.latitude, P.longitude, 25.0, (la, lo))


def novi_sad():
    d = R / "NSUNET_Ta dataset_and_site metadata"
    m = pd.read_excel(d / "Table 1_Content of site metadata.xlsx", header=0)
    m.columns = [str(c).strip() for c in m.columns]
    L = m.set_index("STATION ID")[["LATITUDE", "LONGITUDE"]].astype(float)
    n = pd.read_csv(d / "NSUNET_Ta_12urban_QC_2016_2017.csv")
    n.index = pd.to_datetime(n["date"] + " " + n["time"], format="%d.%m.%Y %H:%M")
    V = n.drop(columns=["date", "time"])
    yield "Novi Sad temperature", pack(V[[c for c in V.columns if c in L.index]], L.LATITUDE, L.LONGITUDE)


if __name__ == "__main__":
    out = {k: v for part in (freiburg, brussels, novi_sad) for k, v in part()}
    os.makedirs(DATA / "networks", exist_ok=True)
    pickle.dump(out, open(DATA / "networks/climate.pkl", "wb"))
    print({k: v[0].shape for k, v in out.items()})
    size = {k: 18000 / 95 for k in pickle.load(open(DATA / "networks/test.pkl", "rb"))}  # meters for each pixel
    size.update({k: float(2 * v[0].attrs["half"] * 1000 / 95) for k, v in out.items()})
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(size, open(RESULTS / "pixel_size_m.json", "w"), indent=1)
