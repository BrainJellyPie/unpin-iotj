"""Errors that follow from the curvature of the likelihood at the true sites. Further argument: protections or operator"""

from common import *
import attack, model, second_order
from render import BLUR

FAMILY = {
    "IDW": ("idw", 0, [np.log(2.0)]), "IDW, 12 nearest": ("idw", 12, [np.log(2.0)]), "Thin-plate spline": ("tps", 0, []),
    "Kriging, spherical": ("krige_sph", 0, None), "Kriging, exponential": ("krige_exp", 0, None),
}  # fmt: skip
nets = testset.networks()
stderr = lambda q: np.sqrt(np.trace(q["cov"], axis1=1, axis2=2) / 2)


def protections():
    """fine and coarse colors, blur, and kernel smoothing in the six sequences of the protections"""
    kinds = [("none", 0.0), ("blur", 3.0), ("blur", 6.0)] + [("kernel smoothing", a) for a in (5.0, 8.0, 12.0)]
    kinds += [("coarse colors", a) for a in (16, 8, 5)]
    for u, (d, a) in cases([(u, k) for u in range(1, 7) for k in kinds]):
        p = path("true_sites_protections", f"{d.replace(' ', '_')}_{a}_{u}")
        if p.exists():
            continue
        nm, S, L, rn, M = protected(u, nets)
        rng = np.random.default_rng(u)
        D, _ = protect.publish(d, a, S, L, M, rn, rng)
        style = dict(FINE, kind="web", levels=int(a)) if d == "coarse colors" else FINE
        X, lo, hi, _ = simulate.publish(D, style, rng)
        fam, k, th = ("nw", 0, np.log([a])) if d == "kernel smoothing" else FAMILY[rn]
        blur = np.log(a if d == "blur" else 0.12)
        seq, md, old = model.Sequence(lo, hi, X), model.Model(fam, k), (BLUR["R"], model.SB["max"])
        if d == "blur":
            BLUR["R"], model.SB["max"] = int(np.ceil(3 * 1.4 * a)), 1.4 * a
        try:
            at = second_order.polish(seq, md, S, th, blur, None, its=1, maxel=6e7, s0=0.12)
            fit = second_order.polish(seq, md, S, th, blur, None, its=8, maxel=2e7, s0=0.5)
        finally:
            BLUR["R"], model.SB["max"] = old
        move = np.linalg.norm(fit["S"] - S, axis=1)
        meta = dict(protection=d, strength=a, u=u, net=nm, render=rn, n=len(S))
        save(p, dict(meta=meta, se=stderr(at).round(6).tolist(), move=move.round(5).tolist(), outside=fit["viol"]))


def operator():
    """what an operator, who knows sites, interpolator, and blur, can compute before a release; needs the main comparison"""
    blur = {"256 colors": 0.12, "16 colors": 0.7, "8 colors": 0.5}
    for i in cases(range(len(nets) * testset.PER)):
        p = path("operator", f"{i:03d}")
        m = load("main", f"{i:03d}")
        if p.exists() or m["meta"]["render"] not in FAMILY:
            continue
        f = testset.sequence(i, nets)
        seq = model.Sequence(f["lo"], f["hi"], f["X"])
        fam, k, th = FAMILY[f["render"]]
        group = None
        if th is None:  # the ranges of the variograms are fitted at the true sites
            seq, th, group = attack.map_ranges(seq, fam, f["S"])
        md = model.Model(fam, k, group)
        q = second_order.polish(seq, md, f["S"], th, np.log(blur[f["style"]]), None, its=1, maxel=6e7, s0=0.12)
        meta = {a: m["meta"][a] for a in ("i", "net", "render", "style", "n")}
        save(p, dict(meta=meta, se=stderr(q).tolist(), near=m["UNPIN"]["near"], ok=m["info"]["ok"]))


for name in ARGS or ("protections", "operator"):
    globals()[name]()
