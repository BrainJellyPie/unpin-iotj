"""Shared parts of the experiments. Each experiment is called as

    python experiments/<name>.py [worker] [workers] [further arguments]

and leaves out the cases whose result file exists, so that several workers can share one experiment."""

import sys, os, json

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "unpin"))
import numpy as np
import testset, drawing, simulate, protect, compare
from compare import score, unpin, detect, detectors, evaluate, summary
from paths import DATA, NETS, RESULTS

FINE = dict(kind="layer", levels=256, blur=0.0, jpeg=0, cmap="viridis")
WEB = dict(kind="web", levels=16, blur=0.7, jpeg=85, cmap="turbo")
FIVE = ["IDW", "IDW, 12 nearest", "Kriging, spherical", "Kriging, exponential", "Thin-plate spline"]
WORKER = int(sys.argv[1]) if len(sys.argv) > 1 else 0
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
ARGS = sys.argv[3:]


def cases(jobs):
    """the part of the jobs that belongs to this worker"""
    return [j for k, j in enumerate(jobs) if k % WORKERS == WORKER]


def path(folder, name):
    os.makedirs(RESULTS / folder, exist_ok=True)
    return RESULTS / folder / f"{name}.json"


def load(folder, name):
    return json.load(open(RESULTS / folder / f"{name}.json"))


def save(p, r):
    json.dump(r, open(p, "w"))
    n = r.get("meta", {})
    s = {k: round(v["f1"], 3) for k, v in r.items() if isinstance(v, dict) and "f1" in v}
    print(p.parent.name, p.stem, {k: n[k] for k in ("net", "render", "n") if k in n}, s, flush=True)


def smoothed(u, bw, T, levels=256, nets=None):
    """maps of a Gaussian kernel smoother: network u, bandwidth in pixels, T maps from four days"""
    nets = nets or testset.networks()
    nm, V, pos, log = nets[(u * 7) % len(nets)]
    rng = np.random.default_rng(430000 + u)
    S, v, _ = drawing.cut(V, pos, rng, T=96, nmax=[8, 14, 20, 26][u % 4], nmin=6, mind=5.0, std=0.2 if log else 0.1)
    L = testset.scale(v[np.linspace(0, 95, T).round().astype(int)], log)
    style = FINE if levels == 256 else dict(FINE, kind="web", levels=levels)
    X, lo, hi, _ = simulate.publish(drawing.r_nw(S, L, bw), style, rng)
    return dict(bw=bw, T=T, u=u, net=nm, n=len(S)), S, X, lo, hi


def protected(u, nets=None):
    """sequence u of 48 maps in the study of the protections"""
    nets = nets or testset.networks()
    nm, V, pos, log = nets[(u * 7 + 3) % len(nets)]
    rng = np.random.default_rng(510000 + u)
    c = drawing.cut(V, pos, rng, T=48, nmax=26, nmin=10, std=0.2 if log else 0.1)
    S, v, _ = c
    L = testset.scale(v, log)
    rn = ["IDW", "IDW, 12 nearest", "Thin-plate spline"][u % 3]
    return nm, S, L, rn, protect.draw(S, L, rn)
