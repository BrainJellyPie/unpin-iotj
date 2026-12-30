"""UNPIN, seven neural networks, and ten classical methods on the 162 sequences of the test networks"""

from common import *

nets = testset.networks()
for i in cases(range(len(nets) * testset.PER)):
    p, q = path("main", f"{i:03d}"), path("detectors", f"{i:03d}")
    if p.exists() and q.exists():
        continue
    f = testset.sequence(i, nets)
    meta = dict(i=i, net=f["net"], render=f["render"], style=f["style"], n=len(f["S"]))
    if not p.exists():
        o = unpin(f["X"], f["lo"], f["hi"])
        save(p, dict(meta=dict(meta, S=np.round(f["S"], 4).tolist()), **summary(o, f["S"], positions=True)))
    if not q.exists():
        save(q, dict(meta=meta, **detectors(f["X"], f["S"], classic=True)))
