"""Reads the result files of the experiments"""

import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "unpin"))
import numpy as np
from paths import RESULTS

FIVE = ["IDW", "IDW, 12 nearest", "Kriging, spherical", "Kriging, exponential", "Thin-plate spline"]
EIGHT = FIVE + ["Triangulation", "Natural neighbor", "Clough-Tocher"]
COLORS = ["256 colors", "16 colors", "8 colors"]
NEURAL = ["UTAE", "HRNet", "CenterNet", "SwinUNet", "SuperPoint", "PCAUNet", "P2PNet"]
CLASSICAL = "HessianDet RingResidual LoG DoG SPA SIVM VCA PPI SparseDeconv LocalExtrema".split()
METHODS = ["UNPIN", "proposals"] + NEURAL + CLASSICAL
STATED = (
    1.17741  # half of the errors of a two-dimensional normal distribution lie within this number of standard deviations
)


def read(name):
    return json.load(open(RESULTS / f"{name}.json"))


def folder(name):
    r = [json.load(open(p)) for p in sorted((RESULTS / name).glob("*.json"))]
    return [a for a in r if not a.get("skip")]


def size(r):
    """meters for each pixel"""
    return SIZE.get(r["meta"]["net"], SIZE["Sofia"])  # all windows of cities have the same size


def near(r, method):
    """distance in meters from each true site to the closest recovered one"""
    return np.array(r[method]["near"], float) * size(r)


def pooled(R, method):
    return np.concatenate([near(r, method) for r in R])


def mean(R, method, key="f1"):
    return float(np.mean([r[method][key] for r in R]))


def comparison(renderers=FIVE):
    """main comparison: results of UNPIN and of all other methods in one record for each sequence"""
    other = {r["meta"]["i"]: r for r in folder("detectors")}
    return [{**other[r["meta"]["i"]], **r} for r in folder("main") if r["meta"]["render"] in renderers]


def stations(r):
    """the temperature and humidity of one network belong to the same set of stations"""
    return r["meta"]["net"].split(" ")[0]


def interval(x, f=np.mean, n=4000, seed=0, groups=None):
    """95 % bootstrap interval; whole groups are resampled if groups are given"""
    x, g = np.asarray(x, float), np.random.default_rng(seed)
    if groups is None:
        b = f(x[g.integers(0, len(x), (n, len(x)))], axis=1)
    else:
        u = np.unique(groups)
        I = [np.where(np.asarray(groups) == a)[0] for a in u]
        b = np.array([f(x[np.concatenate([I[k] for k in g.integers(0, len(u), len(u))])]) for _ in range(n)])
    return np.quantile(b, [0.025, 0.975])


SIZE = read("pixel_size_m")
