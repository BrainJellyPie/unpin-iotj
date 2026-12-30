"""Scores, and all methods on one map sequence"""

import json, os
import numpy as np, torch
from scipy.optimize import linear_sum_assignment
import propose, classical, attack
from paths import NETS

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
NEURAL = ["CenterNet", "PCAUNet", "HRNet", "SwinUNet", "SuperPoint", "P2PNet", "UTAE"]
THR = json.load(open(NETS / "thresholds.json"))


def score(P, S):
    """F1, recall, precision, median error of the matched sites (pixels) at 1.5 pixels, F1 at 0.5 pixel, and the
    distance from each true site to the nearest recovered one (99 pixels if nothing is returned)"""
    P = np.asarray(P, float).reshape(-1, 2)
    out = {}
    for t in (1.5, 0.5):
        d = np.zeros(0)
        if len(P):
            D = np.linalg.norm(P[:, None] - S[None], axis=2)
            i, j = linear_sum_assignment(np.where(D <= t, D, 1e3))
            d = D[i, j]
            d = d[d <= t]
        out[t] = (2 * len(d) / (len(P) + len(S)), d)
    near = np.linalg.norm(P[:, None] - S[None], axis=2).min(0) if len(P) else np.full(len(S), 99.0)
    d = out[1.5][1]
    return dict(
        f1=out[1.5][0], f05=out[0.5][0], rec=len(d) / len(S), pre=len(d) / max(len(P), 1),
        err=float(np.median(d)) if len(d) else None, n=len(P), near=[round(float(x), 4) for x in near],
    )  # fmt: skip


def unpin(X, lo, hi, **kw):
    """the attack with the selected threshold of the proposal network"""
    kw.setdefault("thr", THR["UNPIN:0"])
    return attack.unpin(X, lo, hi, 0, **kw)


def detect(name, X):
    h, off, _ = propose.heat(name, X, 0)
    return propose.peaks(h, off, THR[name + ":0"])[0]


def detectors(X, S, neural=NEURAL, classic=False):
    r = {}
    if classic:  # these methods receive the true number of sites
        for k, f in classical.CLASSIC.items():
            try:
                r[k] = score(f(X.astype(np.float32), len(S), np.random.default_rng(1)), S)
            except Exception:
                r[k] = score([], S)
    for k in neural:
        r[k] = score(detect(k, X), S)
    return r


def summary(o, S, positions=False):
    """the result of the attack in the form in which it is stored"""
    r = {"UNPIN": score(o["final"], S), "proposals": score(o["P0"], S), "before check": score(o["S"], S)}
    r["info"] = dict(
        fam=o["fam"], k=int(o["k"]), th=[float(a) for a in o["th"]], blur=o["blur"], outside=o["viol"], edges=o["iota"],
        mismatch=o["viol"] / o["iota"], kept=o["kept"], ok=bool(o["ok"]), smooth=bool(o.get("smooth", False)),
    )  # fmt: skip
    if positions:
        r["pos"] = {a: np.round(o[b], 4).tolist() for a, b in (("final", "final"), ("S", "S"), ("P0", "P0"))}
        r["pos"]["sd"] = np.round(o["sd"], 5).tolist()
    return r


def evaluate(X, lo, hi, S, neural=NEURAL, classic=False, **kw):
    return {**detectors(X, S, neural, classic), **summary(unpin(X, lo, hi, **kw), S)}
