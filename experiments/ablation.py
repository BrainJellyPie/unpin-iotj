"""One part of the attack removed or replaced at a time, and the fit started from the detections of other networks.
One sequence for each combination of five interpolators and three numbers of colors; needs the main comparison."""

import torch
from common import *
import second_order, first_order, propose

FAMILY = dict(zip(FIVE, ("idw", "idw", "krige_sph", "krige_exp", "tps")))
VARIANTS = [
    "first-order procedure", "colors as centers", "fixed number of sites", "always IDW", "interpolator given",
    "UTAE detections", "HRNet detections", "SwinUNet detections", "CenterNet detections",
]  # fmt: skip
interval = second_order.loglik


def center(m, lo, hi, s, eps=0.004):
    """the color taken as the center of its interval with a Gaussian error"""
    a, b = lo.abs() < 1e5, hi.abs() < 1e5
    q = torch.median((hi - lo)[a & b]) if (a & b).any() else torch.tensor(0.1)
    mid = torch.where(a & b, 0.5 * (lo + hi), torch.where(a, lo + 0.5 * q, hi - 0.5 * q))
    sd = max(float(q) / 12**0.5, s)
    z = (mid - m) / sd
    lp = -0.5 * z**2
    c = torch.sigmoid(lp - np.log(eps))
    return torch.logaddexp(lp, torch.full_like(lp, np.log(eps))), z / sd * c, torch.ones_like(m) / sd**2 * c


def attack(v, f):
    kw = {}
    if v == "first-order procedure":
        return first_order.unpin(f["X"], f["lo"], f["hi"], 0, thr=compare.THR["UNPIN:0"])
    if v == "fixed number of sites":
        kw["moves"] = False
    if v == "always IDW":
        kw["fams"] = dict(idw=1.0)
    if v == "interpolator given":
        kw["fams"] = {FAMILY[f["render"]]: 1.0}
    if v.endswith("detections"):  # the family of the interpolator still comes from the proposal network
        k = v.split()[0]
        h, off, _ = propose.heat(k, f["X"], 0)
        kw.update(net=(h, off, propose.heat("UNPIN", f["X"], 0)[2]), thr=compare.THR[k + ":0"])
    second_order.loglik = center if v == "colors as centers" else interval
    try:
        return unpin(f["X"], f["lo"], f["hi"], **kw)
    finally:
        second_order.loglik = interval


nets, chosen = testset.networks(), {}
for i in range(len(nets) * testset.PER):
    m = load("main", f"{i:03d}")["meta"]
    if m["render"] in FAMILY and 8 <= m["n"] <= 22:
        chosen.setdefault((m["render"], m["style"]), i)
for i in cases(sorted(chosen.values())):
    p = path("ablation", f"{i:03d}")
    if p.exists():
        continue
    f = testset.sequence(i, nets)
    full = load("main", f"{i:03d}")
    r = dict(meta=dict(i=i, net=f["net"], render=f["render"], style=f["style"], n=len(f["S"])), complete=full["UNPIN"])
    r["proposals"] = full["proposals"]
    for k in ("UTAE", "HRNet", "SwinUNet", "CenterNet"):
        r[k] = score(detect(k, f["X"]), f["S"])
    for v in VARIANTS:
        r[v] = score(attack(v, f)["final"], f["S"])
    save(p, r)
