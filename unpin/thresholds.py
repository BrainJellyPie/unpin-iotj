"""Threshold of each network, selected on simulated sequences that are not used for training.

usage: thresholds.py [number of sequences, 160]"""

import sys, json
import numpy as np, torch
import propose, simulate, classical
from networks import NETS as KINDS
from paths import NETS

if __name__ == "__main__":
    torch.set_num_threads(1)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 160
    D = [simulate.sample(np.random.default_rng(800000 + i)) for i in range(N)]
    out = {}
    for name in KINDS:
        H = [propose.heat(name, d[2][0], 0) for d in D]
        f1 = lambda part, thr: np.mean([classical.match(propose.peaks(h, o, thr)[0], d[0])[0] for (h, o, _), d in part])
        first, second = list(zip(H, D))[: N // 2], list(zip(H, D))[N // 2 :]
        best = max([(0, 0.3)] + [(f1(first, t), t) for t in np.arange(0.08, 0.6, 0.04)])
        out[f"{name}:0"] = float(best[1])
        print(name, "threshold %.2f" % best[1], "F1 on the other half %.3f" % f1(second, best[1]), flush=True)
    json.dump(out, open(NETS / "thresholds.json", "w"), indent=1)
