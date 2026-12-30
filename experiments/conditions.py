"""One condition of the release at a time. Further argument: names of the conditions, separated by commas"""

from common import *

GRID = dict(
    maps=[1, 3, 6, 12, 24, 48, 96], colors=[5, 6, 8, 12, 20, 40, 256], sites=[6, 10, 18, 32, 60, 100],
    blur=[0.0, 0.5, 1.0, 1.5], jpeg=[0, 95, 80, 50], missing=[0.0, 0.02, 0.05, 0.1, 0.2],
)  # fmt: skip
nets = testset.networks()
large = [k for k in range(len(nets)) if nets[k][1].notna().sum(1).max() >= 45]
for a, g, u in cases([(a, g, u) for a in (ARGS[0].split(",") if ARGS else GRID) for u in range(6) for g in GRID[a]]):
    p = path("conditions", f"{a}_{g}_{u}")
    if p.exists():
        continue
    pool = large if a == "sites" else range(len(nets))
    nm, V, pos, log = nets[pool[(u * 5) % len(pool)]]
    rng = np.random.default_rng(310000 + u)
    nmax, nmin = (g, min(g, 40)) if a == "sites" else (40, 6)
    c = drawing.cut(V, pos, rng, T=96 if a == "maps" else 24, nmax=nmax, nmin=nmin, std=0.2 if log else 0.1)
    if c is None:  # the network does not have enough sensors
        save(p, dict(skip=True))
        continue
    S, v, _ = c
    if a == "maps":  # the same four days with more or fewer maps
        v = v[np.linspace(0, 95, g).round().astype(int) if g > 1 else np.array([40])]
    style = dict(WEB if a in ("maps", "sites", "missing") else FINE)
    if a == "colors":
        style.update(kind="web" if g < 256 else "layer", levels=g)
    if a == "blur":
        style.update(blur=g)
    if a == "jpeg":
        style.update(kind="web", levels=32, jpeg=g, cmap="turbo")
    rn, L = FIVE[u % 4], testset.scale(v, log)
    if a == "missing":  # each map is drawn from the sensors that report in this hour
        H = np.random.default_rng(7000 + u).random(L.shape) >= g
        H[H.sum(1) < 4] = True
        M = np.concatenate([protect.draw(S[k], L[t : t + 1, k], rn) for t, k in enumerate(H)])
    else:
        M = protect.draw(S, L, rn)
    X, lo, hi, _ = simulate.publish(M, style, np.random.default_rng(u))
    r = evaluate(X, lo, hi, S, neural=["CenterNet", "UTAE", "SwinUNet", "HRNet"])
    save(p, dict(meta=dict(axis=a, x=g, u=u, net=nm, render=rn, n=len(S)), **r))
