"""Inversion of Gaussian kernel smoothing. Further argument: main, colors, bandwidths, networks, or starts"""

from common import *
import attack, model, second_order

nets = testset.networks()
STUDY = dict(
    main=[(u, bw, T, 256) for u in range(6) for bw in (3.0, 5.0, 8.0) for T in (6, 12, 24, 48, 96)],
    colors=[(u, bw, T, L) for T, L in ((24, 64), (24, 16), (48, 16)) for u in range(6) for bw in (3.0, 5.0, 8.0)],
    bandwidths=[(u, bw, 24, 256) for u in range(6) for bw in (2.5, 4.0, 6.5, 10.0)],
    networks=[(u, 5.0, T, 256) for T in (24, 48) for u in range(6, 27)],
    starts=[(u, bw, 24, 256) for u in range(6) for bw in (3.0, 5.0, 8.0)],
)
for study in ARGS or STUDY:
    for u, bw, T, levels in cases(STUDY[study]):
        p = path(f"smoothing_{study}", f"{bw}_{T}_{levels}_{u}")
        if p.exists():
            continue
        meta, S, X, lo, hi = smoothed(u, bw, T, levels, nets)
        D = np.linalg.norm(S[:, None] - S[None], axis=2) + 99 * np.eye(len(S))
        meta.update(levels=levels, spacing=float(np.median(D.min(1))))
        if study == "starts":  # the fit from five random starts with the true number of sites
            seq, runs = model.Sequence(lo, hi, X), []
            for k in range(5):
                S0 = np.random.default_rng(1000 * u + k).uniform(2, 93, (len(S), 2))
                b0 = [3.0, 5.0, 8.0, 5.0, 4.0][k]
                try:
                    q = second_order.polish(
                        seq, model.Model("nw", 0), S0, np.log([b0]), np.log(0.12), None, its=12, maxel=4e6
                    )
                    runs.append((q["viol"] / attack.edges(X), score(q["S"], S)["f1"]))
                except Exception:
                    runs.append((9.0, 0.0))
            save(p, dict(meta=meta, starts=runs, best=dict(f1=min(runs)[1])))
            continue
        some = dict(main=compare.NEURAL, colors=["CenterNet", "UTAE", "HRNet"], bandwidths=["UTAE"], networks=[])[study]
        save(p, dict(meta=meta, **evaluate(X, lo, hi, S, neural=some, classic=study == "main")))
