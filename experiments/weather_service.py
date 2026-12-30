"""UNPIN and the comparison methods on maps of a weather service whose stations are public"""

import itertools, warnings
import torch
import scipy.sparse as sp
from scipy.ndimage import binary_closing
from scipy.optimize import linprog, minimize
from common import *
import classical, model, render, second_order
from weather_maps import *

warnings.filterwarnings("ignore")


def spline(S):
    """thin-plate spline weights (96 x 96 pixels, n sites)"""
    P = np.stack(np.meshgrid(np.arange(96.0), np.arange(96.0)), -1).reshape(-1, 2)
    phi = lambda d: np.where(d > 0, d * d * np.log(np.maximum(d, 1e-9)), 0.0)
    A = phi(np.linalg.norm(S[:, None] - S[None], axis=2))
    B = phi(np.linalg.norm(P[:, None] - S[None], axis=2))
    Q = np.c_[np.ones(len(S)), S]
    M = np.block([[A, Q], [Q.T, np.zeros((3, 3))]])
    return np.linalg.solve(M.T, np.c_[B, np.ones(len(P)), P].T).T[:, : len(S)]


def mean_violation(W, k, sub=4):
    """smallest mean distance from the color intervals for free readings, in legend steps"""
    k = k.ravel()
    m = np.where(k >= 0)[0][::sub]
    A, k, n = W[m], k[m], len(m)
    lower, upper = k > 0, k < 6
    I = sp.identity(n, format="csr")
    C = sp.vstack([sp.hstack([sp.csr_matrix(A[upper]), -I[upper]]), sp.hstack([sp.csr_matrix(-A[lower]), -I[lower]])])
    cost, bound = np.r_[np.zeros(A.shape[1]), np.ones(n)], np.r_[k[upper] + 1.0, -k[lower].astype(float)]
    bounds = [(None, None)] * A.shape[1] + [(0, None)] * n
    return linprog(cost, A_ub=C, b_ub=bound, bounds=bounds, method="highs").x[A.shape[1] :].mean()


def fixed_sites(K, land, S, fam, th, steps=300):
    """readings that are fitted at given sites: root mean square deviation from the intervals, readings (legend steps)"""
    W = render.weights(torch.as_tensor(S), fam, torch.as_tensor(np.array(th, float)), 0).numpy()
    e, V = [], []
    for k in K:
        o = ((k >= 0) & land).ravel()
        k = k.ravel()[o]
        lo, hi = np.where(k <= 0, -INF, k / 7.0), np.where(k >= 6, INF, (k + 1) / 7.0)
        Q, R = np.linalg.qr(W[o])
        x = Q.T @ np.clip((k + 0.5) / 7, lo, hi)
        for _ in range(steps):  # over-relaxed projections onto the intervals
            m = Q @ x
            x = x + 1.7 * (Q.T @ (np.clip(m, lo, hi) - m))
        e.append(((np.clip(Q @ x, lo, hi) - Q @ x) ** 2).mean() * 49)
        V.append(np.linalg.solve(R, x) * 7)
    return float(np.sqrt(np.mean(e))), np.array(V)


def compare_methods(K, land, S, km, neural=compare.NEURAL):
    X, lo, hi = intervals(K, land)
    o = unpin(X, lo, hi)
    P = dict(UNPIN=o["final"], proposals=o["P0"], **{k: detect(k, X) for k in neural})
    out = {}
    for k, p in P.items():
        m = score(p, S)
        d = np.linalg.norm((p[None] - S[:, None]) * km, axis=2).min(1) if len(p) else np.full(len(S), np.inf)
        out[k] = dict(f1=m["f1"], found=m["rec"], n=m["n"], km=d.tolist(), sites=np.asarray(p).tolist())
    info = dict(mismatch=o["viol"] / o["iota"], ok=bool(o["ok"]), fam=o["fam"], sd=o["sd"].tolist())
    print(
        {
            k: (round(v["f1"], 3), round(100 * v["found"], 1), round(float(np.median(v["km"])), 1))
            for k, v in out.items()
        },
        info["ok"],
    )
    return dict(methods=out, info=info), X


grid = Positions(0.042, 0.042)
minimum = grid.maps("minimum", FIRST + " " + SECOND)
land = visible(minimum)
stations, sea = grid.pixel(STATIONS.values()), grid.pixel(AT_SEA)
everything = np.vstack([stations, sea])

# offset of the color layer: the spline through the listed stations is moved until it explains the colors of 11 maps
cost = lambda s: np.mean([mean_violation(spline(everything + np.array(s)), k) for k in minimum[::4]])
start = min(((a, b) for a in np.arange(-0.5, 3, 0.5) for b in np.arange(-1.5, 1, 0.5)), key=cost)
found_offset = minimize(cost, start, method="Nelder-Mead", options=dict(xatol=0.03, fatol=1e-7, maxiter=40)).x
offset = np.array(
    [1.46507813, -0.79601562]
)  # value of the study in grid steps, less than 0.1 km from the result of this search
true, km = stations + offset, grid.km
r = dict(
    offset_km=(offset * km).tolist(), found_offset_km=(found_offset * km).tolist(), stations=NAMES, true=true.tolist()
)
east, south = found_offset * km
print("offset of the color layer: %.1f km to the east, %.1f km to the north" % (east, -south))

# main result and other sets of maps
r["minimum"], X = compare_methods(minimum, land, true, km)
for k, f in classical.CLASSIC.items():  # these methods receive the true number of sites
    P = np.asarray(f(X, len(true), np.random.default_rng(1)))
    m, d = score(P, true), np.linalg.norm((P[None] - true[:, None]) * km, axis=2).min(1)
    r["minimum"]["methods"][k] = dict(f1=m["f1"], found=m["rec"], n=m["n"], km=d.tolist())
r["first half"], _ = compare_methods(minimum[:21], land, true, km)
r["second half"], _ = compare_methods(minimum[21:], land, true, km)
maximum = grid.maps("maximum", MAXIMUM)
r["maximum"], _ = compare_methods(maximum, land, true, km)
sunshine = grid.maps("sunshine", SUNSHINE)
r["sunshine"], _ = compare_methods(sunshine, visible(sunshine), true[:32], km)
metric = Positions(0.0526, 0.0324)
shift = offset * np.array([1, -1]) * grid.d  # the offset in degrees
moved = metric.pixel(np.array(list(STATIONS.values())) + shift)
K = metric.maps("minimum", FIRST + " " + SECOND)
r["read in meters"], _ = compare_methods(K, visible(K), moved, metric.km)

# interpolator: deviation of the maps from their intervals when the sites are fixed at the stations
s, log = everything + offset, np.log
r["deviation"] = dict(
    spline=fixed_sites(minimum, land, s, "tps", [])[0],
    spline_without_offset=fixed_sites(minimum, land, everything, "tps", [])[0],
    kriging=min(fixed_sites(minimum, land, s, "krige_sph", [log(a)])[0] for a in (20, 40, 80, 160, 400)),
    idw=min(fixed_sites(minimum, land, s, "idw", [log(a)])[0] for a in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)),
)
print("deviation in legend steps", {k: round(v, 4) for k, v in r["deviation"].items()})

# difference between a station and its closest neighbor, in legend steps
d = np.linalg.norm((true[:32, None] - true[None, :32]) * km, axis=2) + 1e9 * np.eye(32)
r["neighbors"] = {}
for name, K, L in (("minimum", minimum, land), ("maximum", maximum, land), ("sunshine", sunshine, visible(sunshine))):
    V = fixed_sites(K, L, s, "krige_sph", [log(400)])[1][:, :32]
    r["neighbors"][name] = float(np.median(np.abs(V - V[:, d.argmin(1)])))
print("difference between closest stations", r["neighbors"])

# fit that starts at the true positions
X, lo, hi = intervals(minimum, land)
q = second_order.polish(
    model.Sequence(lo, hi, X), model.Model("tps", 0), s, np.zeros(0), log(0.12), None, its=12, maxel=2e7, s0=0.5
)
se = np.sqrt(np.trace(q["cov"], axis1=1, axis2=2) / 2)[:34]
move = np.linalg.norm((q["S"] - s)[:34] * km, axis=1)
r["fit from the truth"] = dict(moved_km=float(np.median(move)), stated_km=float(1.1774 * np.median(se) * np.mean(km)))

# attackers without the station list: one or three known stations fix the offset
P = np.array(r["minimum"]["methods"]["UNPIN"]["sites"])


def known(ii):
    near = lambda i: P[np.argmin(np.linalg.norm((P - stations[i]) * km, axis=1))] - stations[i]
    rest = [j for j in range(34) if j not in ii]
    o = np.median([near(i) for i in ii], axis=0)
    e = P[None] - (stations[rest] + o)[:, None]
    return float((np.linalg.norm(e, axis=2).min(1) < 1.5).mean()), float(
        np.median(np.linalg.norm(e * km, axis=2).min(1))
    )


e = P[None] - stations[:, None]
r["known stations"] = dict(
    none=(float((np.linalg.norm(e, axis=2).min(1) < 1.5).mean()), float(np.median(np.linalg.norm(e * km, axis=2).min(1)))),
    de_bilt=known([NAMES.index("De Bilt")]), one=float(np.median([known([i])[0] for i in range(34)])),
    three=float(np.median([known(c)[0] for c in itertools.combinations(range(34), 3)])),
)  # fmt: skip
print("known stations", r["known stations"])

# controls: a shifted station list, and 34 further gaps at random places on land
rng, found = np.random.default_rng(0), []
for _ in range(4000):
    a, b = rng.uniform(0, 2 * np.pi), rng.uniform(4, 14)
    t = true + b * np.array([np.cos(a), np.sin(a)])
    found.append((np.linalg.norm(P[None] - t[:, None], axis=2).min(1) < 1.5).mean())
rng, K, gaps, places = np.random.default_rng(5), minimum.copy(), [], np.argwhere(binary_closing(land))
while len(gaps) < 34:
    y, x = places[rng.integers(len(places))]
    far = lambda Q, t: len(Q) == 0 or np.min(np.linalg.norm(np.asarray(Q) - [x, y], axis=1)) > t
    if far(true, 3.2) and far(stations, 3.2) and far(gaps, 3):
        gaps.append((x, y))
for x, y in gaps:
    K[:, max(0, y - 1) : y + 1, max(0, x - 2) : x + 3] = -1
o = unpin(*intervals(K, land))
r["controls"] = dict(shifted_list=float(np.mean(found)), sites_at_gaps=score(o["final"], np.array(gaps, float))["rec"])
print("controls", r["controls"])
json.dump(r, open(path(".", "weather_service"), "w"))
