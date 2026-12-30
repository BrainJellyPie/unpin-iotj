"""Two numerical examples: the nugget of ordinary kriging, and a site that crosses the circle through three others"""

import warnings
from common import *
from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator
from scipy.spatial.distance import cdist
from metpy.interpolate import natural_neighbor_to_points

warnings.filterwarnings("ignore")


def kriging_weights(S, length, nugget, g=96):
    n = len(S)
    y, x = np.mgrid[:g, :g]
    k = np.exp(-cdist(np.c_[x.ravel(), y.ravel()], S) / length)
    K = np.exp(-cdist(S, S) / length) + nugget * np.eye(n)
    C = np.block([[K, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    return np.linalg.solve(C, np.c_[k, np.ones(len(k))].T).T[:, :n]


rng, out = np.random.default_rng(0), dict(nugget=[], circle={})
for _ in range(20):
    S = simulate.layout(rng, 20, 4.0)
    A0 = kriging_weights(S, 30.0, 0.0)
    Q, _r = np.linalg.qr(A0)
    for nugget in (0.05, 0.3, 1.0, 3.0):
        A = kriging_weights(S, 30.0, nugget)
        outside = float(np.linalg.norm(A - Q @ (Q.T @ A)) / np.linalg.norm(A))
        out["nugget"].append((nugget, outside, float(np.linalg.norm(A - A0) / np.linalg.norm(A0))))
_, outside, change = map(max, zip(*out["nugget"]))
print("nugget: largest part of the weights outside the space without a nugget %.1e, largest change %.2f" % (outside, change))

g = np.linspace(-1.2, 1.2, 61) + 1e-4
xy = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
xy = xy[np.linalg.norm(xy, axis=1) < 0.6]
sites = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [3, 3], [-3, 3], [3, -3], [-3, -3], [3.5, 0], [-3.4, 0.1]], float)
v = np.array([1.0, 0, 1.2, 0.1, 0.3, 0.8, 0.2, 0.5, 0.9, 0.4])
METHODS = {
    "linear": lambda S: LinearNDInterpolator(S, v)(xy),
    "natural neighbor": lambda S: natural_neighbor_to_points(S, v, xy),
    "Clough-Tocher": lambda S: CloughTocher2DInterpolator(S, v)(xy),
}
for name, f in METHODS.items():
    a, b = sites.copy(), sites.copy()
    a[1, 1], b[1, 1] = 1 + 1e-4, 1 - 1e-4
    out["circle"][name] = float(np.nanmax(np.abs(f(a) - f(b))) / np.ptp(v))
    print(name, "largest change of the map, share of the range of the readings: %.1e" % out["circle"][name])
json.dump(out, open(path(".", "numerical_checks"), "w"))
