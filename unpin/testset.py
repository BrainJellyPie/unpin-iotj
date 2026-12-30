"""The 162 map sequences of the main comparison: 27 test networks with six sequences each"""

import pickle
import numpy as np
import drawing
from paths import DATA

PER, T = 6, 24


def networks():
    """name, hourly readings, pixel positions, and whether the readings are interpolated on a logarithmic scale"""
    C = pickle.load(open(DATA / "networks/test.pkl", "rb"))
    D = pickle.load(open(DATA / "networks/climate.pkl", "rb"))
    return [(k, *C[k], True) for k in sorted(C)] + [(k, *D[k], False) for k in sorted(D)]


def scale(v, log):
    return np.log1p(np.maximum(v, 0)) if log else v


def sequence(i, nets=None):
    """sequence i shows network i // 6; interpolators and numbers of colors are assigned evenly"""
    nets = nets or networks()
    nm, V, pos, log = nets[i // PER]
    rng = np.random.default_rng(700000 + i)
    c = drawing.cut(V, pos, rng, T=T, std=0.2 if log else 0.1)
    if c is None:
        return None
    S, v, t0 = c
    R, Y = list(drawing.RENDER), list(drawing.STYLES)
    j = (i * 7 + 11) % 24
    rn, sty = R[j % 8], Y[(j // 8 + i // 24 + 1) % 3]
    X, lo, hi, leg = drawing.make(S, v, rn, sty, rng, log)
    return dict(i=i, net=nm, S=S, V=v, t0=t0, render=rn, style=sty, X=X, lo=lo, hi=hi, leg=leg, log=log)
