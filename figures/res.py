"""Results and example data for the figures"""

import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
from results import *

RND, STY, SEEN = EIGHT, COLORS, FIVE
SHORT = {
    "IDW": "IDW", "IDW, 12 nearest": "IDW, 12 nearest", "Kriging, spherical": "Kriging, sph.",
    "Kriging, exponential": "Kriging, exp.", "Thin-plate spline": "Thin-plate spline",
}  # fmt: skip
px, boot = size, interval


def main():
    return {r["meta"]["i"]: r for r in folder("main")}


def base():
    return {r["meta"]["i"]: r for r in folder("detectors")}


def meters(R, method):
    """distance in meters from each true site to the closest recovered one"""
    return pooled(R, method) if R else np.zeros(0)


def example(name):
    return dict(np.load(RESULTS / f"figures/{name}.npz"))
