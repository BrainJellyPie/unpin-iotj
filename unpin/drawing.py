"""Maps of real networks, drawn by third-party interpolation software where it exists (PyKrige, SciPy, MetPy) and passed through a color legend.
The training simulator is not used here, only its color pipeline."""

import numpy as np, warnings, simulate
from simulate import G

warnings.filterwarnings("ignore")
gx = np.arange(G, dtype=float)
XX, YY = np.meshgrid(gx, gx)
PX = np.c_[XX.ravel(), YY.ravel()]


def r_idw(S, V, k=0, p=2.0):
    return simulate.draw(S, V, "idw", [p], k)


def r_pykrige(
    S, V, model="spherical"
):  # ordinary kriging, variogram fitted anew to every map as the package does by itself
    from pykrige.ok import OrdinaryKriging

    out = []
    for v in V:
        try:
            z, _ = OrdinaryKriging(
                S[:, 0],
                S[:, 1],
                v + 1e-9 * np.arange(len(v)),
                variogram_model=model,
                enable_plotting=False,
                verbose=False,
                nlags=8,
            ).execute("grid", gx, gx, backend="vectorized")
        except Exception:
            z = simulate.draw(S, v[None], "krige_exp", [60.0], 0)[0]
        out.append(np.asarray(z, float).reshape(G, G))
    return np.stack(out)


def r_rbf(S, V, kernel="thin_plate_spline"):
    from scipy.interpolate import RBFInterpolator

    return RBFInterpolator(S, V.T, kernel=kernel, epsilon=1 / 5.0 if kernel == "multiquadric" else 1.0)(PX).T.reshape(
        len(V), G, G
    )


def r_griddata(
    S, V, method="linear"
):  # blank outside the convex hull is filled with the nearest value, as web tiles do
    from scipy.interpolate import griddata

    out = []
    for v in V:
        z = griddata(S, v, PX, method=method)
        n = np.isnan(z)
        z[n] = griddata(S, v, PX[n], method="nearest") if n.any() else 0
        out.append(z.reshape(G, G))
    return np.stack(out)


def r_natural(S, V):
    from metpy.interpolate import natural_neighbor_to_grid

    out = []
    from scipy.interpolate import griddata

    for v in V:
        z = np.asarray(natural_neighbor_to_grid(S[:, 0], S[:, 1], v, XX, YY), float).ravel()
        n = np.isnan(z)
        z[n] = griddata(S, v, PX[n], method="nearest") if n.any() else 0
        out.append(z.reshape(G, G))
    return np.stack(out)


def r_nw(S, V, bw=5.0):
    return simulate.draw(S, V, "nw", [bw], 0)


RENDER = {  # label: (function, does the training simulator contain it?)
    "IDW": (lambda S, V: r_idw(S, V), True),
    "IDW, 12 nearest": (lambda S, V: r_idw(S, V, 12), True),
    "Kriging, spherical": (lambda S, V: r_pykrige(S, V, "spherical"), True),
    "Kriging, exponential": (lambda S, V: r_pykrige(S, V, "exponential"), True),
    "Thin-plate spline": (lambda S, V: r_rbf(S, V), True),
    "Triangulation": (lambda S, V: r_griddata(S, V), True),
    "Natural neighbor": (r_natural, False),
    "Clough-Tocher": (lambda S, V: r_griddata(S, V, "cubic"), False),
}


def cut(V, pos, rng, T=24, step=1, nmin=6, nmax=60, mind=3.0, tries=400, std=0.2):
    """a random period in which many sensors report without a gap"""
    for _ in range(tries):
        t0 = int(rng.integers(0, len(V) - T * step - 8))
        B = V.iloc[t0 : t0 + T * step + 6]
        if (B.index[-1] - B.index[0]).total_seconds() > (T * step + 6) * 3600 * 1.02:
            continue
        B = B.interpolate(limit=3).iloc[3 : 3 + T * step : step]
        ok = B.notna().all() & ((B.std() > std) if T > 1 else True)
        cols = list(rng.permutation(B.columns[ok]))
        P = []
        keep = []
        for c in cols:
            p = np.array(pos[c])
            if (p < 1.5).any() or (p > G - 2.5).any() or (P and np.min(np.linalg.norm(np.array(P) - p, axis=1)) < mind):
                continue
            P.append(p)
            keep.append(c)
            if len(keep) == nmax:
                break
        if len(keep) >= nmin:
            return np.array(P), B[keep].values.astype(float), str(B.index[0])
    return None


STYLES = {
    "256 colors": dict(kind="layer", levels=256, blur=0.0, jpeg=0, cmap="viridis"),
    "16 colors": dict(kind="web", levels=16, blur=0.7, jpeg=85, cmap="turbo"),
    "8 colors": dict(kind="bands", levels=8, blur=0.5, jpeg=0, cmap="RdYlGn_r"),
}


def make(S, V, render, style, rng, log=True):
    X, lo, hi, leg = simulate.publish(
        RENDER[render][0](S, np.log1p(np.maximum(V, 0)) if log else V),
        STYLES[style] if isinstance(style, str) else style,
        rng,
    )
    return X, lo, hi, leg
