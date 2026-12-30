"""Tables of the paper and of the supplement as CSV files in results/tables. Needs the results of all experiments.

usage: tables.py [name of a table ...]"""

import csv, os, sys
from scipy.stats import spearmanr, wilcoxon
from results import *

TABLES = {}


def table(name, *columns):
    def add(f):
        TABLES[name] = (columns, f)
        return f

    return add


def holm(p):
    p, out, m = np.array(p, float), np.empty(len(p)), 0.0
    for j, i in enumerate(np.argsort(p)):
        m = max(m, min(1, (len(p) - j) * p[i]))
        out[i] = m
    return out


def gains(R, key):
    """mean gain of UNPIN over each method, its interval, and the corrected p value of the test on the sets of stations"""
    g = np.array([stations(r) for r in R])
    out, p = {}, []
    for m in METHODS[1:]:
        d = np.array([r["UNPIN"][key] - r[m][key] for r in R])
        p.append(wilcoxon([d[g == a].mean() for a in np.unique(g)]).pvalue)
        out[m] = [d.mean(), *interval(d, groups=g, n=10000)]
    return {m: v + [q] for (m, v), q in zip(out.items(), holm(p))}


@table("accuracy", "method", "F1 1.5 px", "F1 0.5 px", "error m", *[f"error m, {c}" for c in COLORS], "% within 20 m",
       "gain F1 0.5 px", "low", "high", "F1 1.5 px, kernel smoother")  # fmt: skip
def accuracy():
    R, S = comparison(), [r for r in folder("smoothing_main") if r["meta"]["T"] >= 24]
    g = gains(R, "f05")
    for m in METHODS:
        e = pooled(R, m)
        by = [np.median(pooled([r for r in R if r["meta"]["style"] == c], m)) for c in COLORS]
        gain = g[m][:3] if m in g else [""] * 3
        yield [m, mean(R, m), mean(R, m, "f05"), np.median(e), *by, 100 * np.mean(e < 20), *gain, mean(S, m)]


@table(
    "by_network", "network", "pixel m", "fewest sensors", "most sensors", "all sequences", "sequences with the five interpolators",
    "F1 proposals", "F1 UNPIN", "error m proposals", "error m UNPIN",
)  # fmt: skip
def by_network():
    R, five = folder("main"), comparison()
    for a in sorted({r["meta"]["net"] for r in R}):
        n = [r["meta"]["n"] for r in R if r["meta"]["net"] == a]
        q = [r for r in five if r["meta"]["net"] == a]
        M = ("proposals", "UNPIN")
        v = [mean(q, m) for m in M] + [np.median(pooled(q, m)) for m in M]
        yield [a, size(q[0]), min(n), max(n), sum(n), len(q), *v]


@table("recall_precision_error", "method", "recall %", "precision %", "error m, matched", "error m", "low", "high",
       *FIVE, "PM2.5", "temperature, humidity")  # fmt: skip
def recall_precision_error():
    R = comparison()
    climate = lambda r: stations(r) in ("Freiburg", "Brussels", "Novi")
    names = sorted({stations(r) for r in R})
    for m in METHODS[:9]:
        e = pooled(R, m)
        matched = np.concatenate([near(r, m)[np.array(r[m]["near"]) < 1.5] for r in R])
        G = [pooled([r for r in R if stations(r) == a], m) for a in names]
        g = np.random.default_rng(0)
        b = [np.median(np.concatenate([G[j] for j in g.integers(0, len(G), len(G))])) for _ in range(4000)]
        by = [np.median(pooled([r for r in R if r["meta"]["render"] == a], m)) for a in FIVE]
        by += [np.median(pooled([r for r in R if climate(r) == c], m)) for c in (False, True)]
        yield [m, 100 * mean(R, m, "rec"), 100 * mean(R, m, "pre"), np.median(matched), np.median(e),
               *np.quantile(b, [0.025, 0.975]), *by]  # fmt: skip


@table("additional_cities", "method", "F1 1.5 px", "F1 0.5 px", "error m", "% within 20 m")
def additional_cities():
    R = folder("more_cities")
    for m in METHODS[:9] + CLASSICAL[:3]:
        e = pooled(R, m)
        yield [m, mean(R, m), mean(R, m, "f05"), np.median(e), 100 * np.mean(e < 20)]
    u = sorted({r["meta"]["net"] for r in R})
    x = np.array(
        [[np.median(pooled([r for r in R if r["meta"]["net"] == a], m)) for m in ("UNPIN", "UTAE")] for a in u]
    )
    yield [
        "cities with a smaller error of UNPIN",
        int((x[:, 0] < x[:, 1]).sum()),
        "p",
        wilcoxon(x[:, 0], x[:, 1]).pvalue,
    ]


@table("by_interpolator", "method", *EIGHT, "mean of five", "mean of eight")
def by_interpolator():
    R = comparison(EIGHT)
    for m in METHODS:
        by = [mean([r for r in R if r["meta"]["render"] == a], m) for a in EIGHT]
        yield [m, *by, mean([r for r in R if r["meta"]["render"] in FIVE], m), mean(R, m)]


@table(
    "by_colors",
    "method",
    *[f"{c}: {q}" for c in COLORS for q in ("F1 1.5 px", "F1 0.5 px", "error m", "% within 20 m")],
)
def by_colors():
    R = comparison()
    for m in METHODS:
        v = []
        for c in COLORS:
            q = [r for r in R if r["meta"]["style"] == c]
            e = pooled(q, m)
            v += [mean(q, m), mean(q, m, "f05"), np.median(e), 100 * np.mean(e < 20)]
        yield [m, *v]


@table("gain_over_each_method", "method", *[f"{a}: {q}" for a in ("eight, 1.5 px", "five, 1.5 px", "five, 0.5 px")
       for q in ("gain", "low", "high", "p")])  # fmt: skip
def gain_over_each_method():
    T = [gains(comparison(EIGHT), "f1"), gains(comparison(), "f1"), gains(comparison(), "f05")]
    for m in METHODS[1:]:
        yield [m, *T[0][m], *T[1][m], *T[2][m]]


@table("close_sensors", "method", "F1 1.5 px", "error m", "error m, neighbor closer than 3 px", "error m, others")
def close_sensors():
    R = folder("close_sensors")
    close = np.concatenate([np.array(r["meta"]["neighbor"]) for r in R]) < 3
    for m in ("UNPIN", "proposals", "UTAE", "HRNet"):
        e = pooled(R, m)
        yield [m, mean(R, m), np.median(e), np.median(e[close]), np.median(e[~close])]
    yield ["p value of the F1, UNPIN and UTAE", wilcoxon([r["UNPIN"]["f1"] - r["UTAE"]["f1"] for r in R]).pvalue]


@table("conditions", "condition", "value", "sequences", *[f"{q}, {m}" for q in ("F1 1.5 px", "error m")
       for m in ("UNPIN", "proposals", "UTAE", "HRNet", "SwinUNet", "CenterNet")])  # fmt: skip
def conditions():
    R = folder("conditions")
    for a in ("maps", "colors", "sites", "missing", "blur", "jpeg"):
        q = [r for r in R if r["meta"]["axis"] == a]
        x = sorted({r["meta"]["x"] for r in q})
        common = set.intersection(*[{r["meta"]["u"] for r in q if r["meta"]["x"] == b} for b in x])
        for b in x:
            s = [r for r in q if r["meta"]["x"] == b and r["meta"]["u"] in common]
            M = ("UNPIN", "proposals", "UTAE", "HRNet", "SwinUNet", "CenterNet")
            yield [a, b, len(s), *[mean(s, m) for m in M], *[np.median(pooled(s, m)) for m in M]]


def bandwidth_error(r):
    """relative error in percent if a kernel smoother was recognized"""
    return 100 * abs(r["info"]["th"][0] / r["meta"]["bw"] - 1) if r["info"]["fam"] == "nw" else np.nan


@table("kernel_smoothing", "study", "bandwidth px", "maps", "colors", "sequences", "F1 1.5 px", "error m", "best other F1",
       "bandwidth error %")  # fmt: skip
def kernel_smoothing():
    for study in ("main", "colors", "bandwidths", "networks"):
        R = folder(f"smoothing_{study}")
        for k in sorted({(r["meta"]["bw"], r["meta"]["T"], r["meta"]["levels"]) for r in R}):
            q = [r for r in R if (r["meta"]["bw"], r["meta"]["T"], r["meta"]["levels"]) == k]
            other = [m for m in METHODS[2:] if m in q[0]]
            best = max(mean(q, m) for m in other) if other else ""
            b = np.nanmedian([bandwidth_error(r) for r in q])
            yield [study, *k, len(q), mean(q, "UNPIN"), np.median(pooled(q, "UNPIN")), best, b]
    yield ["random starts", "", 24, 256, len(folder("smoothing_starts")), mean(folder("smoothing_starts"), "best")]


def protection_row(R):
    found = [100 * np.mean(np.array(r["near"]) < 1) for r in R]
    within = [100 * np.mean(np.array(r["near"]) * size(r) < 500) for r in R]
    e = np.median(np.concatenate([np.array(r["near"]) * size(r) for r in R]))
    change = [100 * (r["error"] / r["error_true"] - 1) for r in R]
    return [len(R), np.mean(found), np.mean(within), e, np.mean([r["distortion"] for r in R]), np.mean(change)]


@table("protections", "networks", "protection", "strength", "sequences", "% within 1 px", "% within 500 m", "error m",
       "distortion", "prediction error %")  # fmt: skip
def protections():
    R = folder("protections")
    names = ["none", "coarse colors", "blur", "noise", "kernel smoothing", "aggregation", "moved sites", "decoys"]
    names += ["laplace moved", "laplace fitted", "ring decoys", "grid"]
    first, further = [r for r in R if r["meta"]["u"] < 7], [r for r in R if r["meta"]["u"] > 6]
    for label, q in (("six", first), ("twelve further", further), ("all 18", R)):
        keys = {(r["meta"]["protection"], float(r["meta"]["strength"])) for r in (further if label == "all 18" else q)}
        for d, a in sorted(keys, key=lambda k: (names.index(k[0]), k[1])):
            s = [r for r in q if (r["meta"]["protection"], float(r["meta"]["strength"])) == (d, a)]
            yield [label, d, a, *protection_row(s)]


@table(
    "known_substitutes",
    "attacker",
    "protection",
    "R px",
    "maps",
    "distance before (R)",
    "after",
    "% within 1 px before",
    "after",
)
def known_substitutes():
    t = read("trained_attacker")
    for d in ("decoys", "moved sites"):
        for R in (4, 8):
            x = t[f"{d}|{R}"]
            yield ["regression", d, R, 24, x["before"], x["after"], 100 * x["found_before"], 100 * x["found_after"]]
    A = folder("correlation_attacker")
    for source in ("real", "simulated", "uniform"):
        for d in ("decoys", "moved sites"):
            for R in (4.0, 8.0):
                for T in (24, 240, 2400):
                    keys = sorted({k for r in A for k in r if k.startswith(f"{source}|{T}|{d}")})
                    v = []
                    for k in keys:  # mean of both interpolators for each weight of the likelihood
                        w = []
                        for rn in ("IDW", "Thin-plate spline"):
                            q = [r for r in A if r["meta"]["render"] == rn and r["meta"]["R"] == R and k in r]
                            b, a = [np.concatenate([r[c] for r in q]) for c in ("before", k)]
                            w.append((b.mean(), a.mean(), 100 * (b * R < 1).mean(), 100 * (a * R < 1).mean()))
                        v.append(np.mean(w, 0))
                    v = np.array(v)
                    label = {"real": "correlations, real readings", "simulated": "correlations, simulated readings"}
                    label = label.get(source, "correlations, uniform prior")
                    yield [label, d, R, T, v[0, 0], v[:, 1].min(), v[0, 2], v[:, 3].max()]


@table(
    "true_site_errors", "protection", "strength", "implied error m", "IDW", "thin-plate spline", "shift of the fit m"
)
def true_site_errors():
    R = folder("true_sites_protections")
    names = ["none", "blur", "kernel smoothing", "coarse colors"]
    pool = lambda q, k: np.median(np.concatenate([np.array(r[k]) * size(r) for r in q]))
    keys = {(r["meta"]["protection"], float(r["meta"]["strength"])) for r in R}
    for d, a in sorted(keys, key=lambda k: (names.index(k[0]), k[1])):
        q = [r for r in R if (r["meta"]["protection"], float(r["meta"]["strength"])) == (d, a)]
        s = [r for r in q if r["meta"]["render"] == "Thin-plate spline"]
        i = [r for r in q if r["meta"]["render"] != "Thin-plate spline"]
        yield [d, a, STATED * pool(q, "se"), STATED * pool(i, "se"), STATED * pool(s, "se"), pool(q, "move")]


@table("errors_before_release", "sequences", "sites", "% below the stated error", "median correlation", "lower quartile",
       "upper quartile", "% positive", "% of the most accurate quarter")  # fmt: skip
def errors_before_release():
    R = [r for r in folder("operator") if r["ok"]]
    rho, top, below = [], [], []
    for r in R:
        se, e = np.array(r["se"]), np.array(r["near"])
        below += list(e < STATED * se)
        if len(e) >= 5:
            rho.append(spearmanr(se, e)[0])
            m = max(1, round(len(e) / 4))
            top.append(len(set(np.argsort(se)[:m]) & set(np.argsort(e)[:m])) / m)
    q = np.quantile(rho, [0.5, 0.25, 0.75])
    yield [len(R), len(below), 100 * np.mean(below), *q, 100 * np.mean(np.array(rho) > 0), 100 * np.mean(top)]


@table("stated_errors", "colors", "fits", "matched sites", "stated m", "actual m", "% in the 50 % region", "% in the 95 % region",
       "rank correlation")  # fmt: skip
def stated_errors():
    R = [r for r in comparison() if r["info"]["ok"]]
    for c in COLORS + ["all"]:
        q = [r for r in R if c in (r["meta"]["style"], "all")]
        x, y = [], []
        for r in q:
            P, S = np.array(r["pos"]["S"]), np.array(r["meta"]["S"])
            d = np.linalg.norm(P[:, None] - S[None], axis=2).min(1)
            k = d < 1.5
            x += list(np.array(r["pos"]["sd"])[k] * size(r))
            y += list(d[k] * size(r))
        x, y = np.array(x), np.array(y)
        inside = [100 * np.mean(y < x * a) for a in (STATED, 2.4477)]
        yield [c, len(q), len(x), STATED * np.median(x), np.median(y), *inside, spearmanr(x, y)[0]]


@table("self_check", "interpolator", "sequences", "accepted", "accepted: F1 proposals", "F1 fit", "rejected: F1 proposals", "F1 fit",
       "edge mismatch %")  # fmt: skip
def self_check():
    R = comparison(EIGHT)
    for a in EIGHT:
        q = [r for r in R if r["meta"]["render"] == a]
        v = []
        for ok in (True, False):
            s = [r for r in q if r["info"]["ok"] == ok]
            v += [mean(s, "proposals"), mean(s, "before check")] if s else ["", ""]
        mismatch = 100 * np.median([r["info"]["mismatch"] for r in q])
        yield [a, len(q), sum(r["info"]["ok"] for r in q), *v, mismatch]


@table("ablation", "variant", "F1 1.5 px", "F1 0.5 px", "error m, matched", "error m", "p")
def ablation():
    R = folder("ablation")
    variants = ["complete", "interpolator given", "UTAE detections", "fixed number of sites", "colors as centers"]
    variants += ["always IDW", "first-order procedure"]
    med = lambda k: np.array([np.median(near(r, k)) for r in R])
    p = dict(zip(variants[3:], holm([wilcoxon(med(k) - med("complete")).pvalue for k in variants[3:]])))
    for k in variants:
        matched = np.concatenate([near(r, k)[np.array(r[k]["near"]) < 1.5] for r in R])
        yield [k, mean(R, k), mean(R, k, "f05"), np.median(matched), np.median(pooled(R, k)), p.get(k, "")]


@table(
    "fit_from_detectors",
    "detector",
    "F1 1.5 px alone",
    "with fit",
    "F1 0.5 px alone",
    "with fit",
    "error m alone",
    "with fit",
)
def fit_from_detectors():
    R = folder("ablation")
    for k in ("proposals", "UTAE", "HRNet", "SwinUNet", "CenterNet"):
        f = "complete" if k == "proposals" else f"{k} detections"
        v = [g(R, m, *a) for g, a in ((mean, ()), (mean, ("f05",))) for m in (k, f)]
        yield [k, *v, np.median(pooled(R, k)), np.median(pooled(R, f))]


@table("other_software", "software", "method", "F1 1.5 px", "F1 0.5 px", "error m", "% within 20 m")
def other_software():
    for software, unit in (("gdal", "degrees"), ("gstat", "meters")):
        R = [r[unit] for r in folder(f"maps_{software}")]
        for m in ("UNPIN", "proposals", "UTAE", "HRNet", "CenterNet"):
            e = np.concatenate([r[m]["meters"] for r in R])
            yield [software, m, mean(R, m), mean(R, m, "f05"), np.median(e), 100 * np.mean(e < 20)]
        x = np.array([[np.median(r[m]["meters"]) for m in ("UNPIN", "UTAE")] for r in R])
        yield [
            software,
            "cities with a smaller error of UNPIN",
            int((x[:, 0] < x[:, 1]).sum()),
            "p",
            wilcoxon(x[:, 0], x[:, 1]).pvalue,
        ]


@table("weather_service", "maps", "method", "F1 1.5 px", "% found", "error km")
def weather_service():
    r = read("weather_service")
    for a in ("minimum", "read in meters", "first half", "second half", "maximum", "sunshine"):
        for m, v in r[a]["methods"].items():
            yield [a, m, v["f1"], 100 * v["found"], np.median(v["km"])]
    x, y = [np.array(r["minimum"]["methods"][m]["km"]) for m in ("UNPIN", "UTAE")]
    yield ["minimum", "stations closer to UNPIN than to UTAE", int((x < y).sum()), "p", wilcoxon(x, y).pvalue]


@table("pixel_size", "pixel m", "method", "F1 1.5 px", "error m", "% within 20 m")
def pixel_size():
    R = folder("pixel_size")
    for px in (1.0, 0.5):
        q = [r for r in R if r["meta"]["px"] == px]
        for m in ("UNPIN", "proposals", "UTAE"):
            e = pooled(q, m) * px
            yield [SIZE["Sofia"] * px, m, mean(q, m), np.median(e), 100 * np.mean(e < 20)]


@table("scale_of_the_values", "sequences", "correct scale selected")
def scale_of_the_values():
    R = folder("scale")
    keys = sorted({(r["meta"]["i"], r["meta"]["drawn"]) for r in R})
    choose = lambda k: min(
        (r for r in R if (r["meta"]["i"], r["meta"]["drawn"]) == k), key=lambda r: r["info"]["mismatch"]
    )
    yield [len(keys), sum(choose(k)["meta"]["read"] == k[1] for k in keys)]


@table("numbers_in_the_text", "quantity", "value")
def numbers_in_the_text():
    R = comparison()
    a, b = [np.array([r[m]["f1"] for r in R]) for m in ("UNPIN", "proposals")]
    same = np.abs(a - b) < 1e-9
    ok = np.array([r["info"]["ok"] for r in R])
    closer = np.array([np.median(r["UNPIN"]["near"]) < np.median(r["proposals"]["near"]) for r in R])
    yield ["sequences with a higher F1 than the proposals", int(((a > b) & ~same).sum())]
    yield ["sequences with a lower F1", int(((a < b) & ~same).sum())]
    yield ["sequences with the same F1", int(same.sum())]
    yield ["  rejected fits among them", int((same & ~ok).sum())]
    yield ["  accepted fits among them with a smaller median error", int((same & ok & closer).sum())]
    for m in ("UNPIN", "proposals", "UTAE"):
        found = [round(r[m]["rec"] * len(r[m]["near"])) for r in R]
        returned = [round(f / r[m]["pre"]) if r[m]["pre"] > 0 else 0 for f, r in zip(found, R)]
        yield [f"false sites, {m}", sum(returned) - sum(found)]
        yield [f"recall for thin-plate splines, {m}", mean([r for r in R if r["meta"]["render"] == FIVE[-1]], m, "rec")]
    family = dict(zip(FIVE, ("idw", "idw", "krige_sph", "krige_exp", "tps")))
    yield [
        "% of the sequences with the correct family",
        100 * np.mean([family[r["meta"]["render"]] == r["info"]["fam"] for r in R]),
    ]
    names = sorted({stations(r) for r in R})
    e = np.array([[np.median(pooled([r for r in R if stations(r) == k], m)) for m in ("UNPIN", "UTAE")] for k in names])
    yield ["sets of stations with a smaller error than U-TAE", int((e[:, 0] < e[:, 1]).sum())]
    yield ["  p value", wilcoxon(e[:, 0], e[:, 1]).pvalue]
    g, chance = np.random.default_rng(0), []
    for r in R:  # random points in the number of the sites
        S = np.array(r["meta"]["S"])
        D = np.linalg.norm(g.uniform(0, 95, (50, len(S), 1, 2)) - S[None, None], axis=3)
        chance.append((D.min(1) < 1.5).mean())
    yield ["% of the sites within 1.5 px of random points", 100 * np.mean(chance)]
    inside = []
    for r in np.array(R, dtype=object)[ok]:
        P, S = np.array(r["pos"]["S"]), np.array(r["meta"]["S"])
        d, sd = np.linalg.norm(P[:, None] - S[None], axis=2).min(1), np.array(r["pos"]["sd"])
        inside += list(zip(d < STATED * sd, d < 2.4477 * sd))
    yield ["% of all returned sites in the 50 % region", 100 * np.mean(inside, 0)[0]]
    yield ["% of all returned sites in the 95 % region", 100 * np.mean(inside, 0)[1]]
    K = folder("smoothing_main")
    enough = [r for r in K if r["meta"]["T"] >= r["meta"]["n"]]
    fewer = [r for r in K if r["meta"]["T"] < r["meta"]["n"]]
    yield ["kernel smoother, at least as many maps as sensors: sequences", len(enough)]
    yield ["  mean F1", mean(enough, "UNPIN")]
    yield ["  largest error of the bandwidth %", np.nanmax([bandwidth_error(r) for r in enough])]
    yield ["kernel smoother, fewer maps: sequences", len(fewer)]
    yield ["  mean F1", mean(fewer, "UNPIN")]
    yield ["  largest error of the bandwidth %", np.nanmax([bandwidth_error(r) for r in fewer])]


if __name__ == "__main__":
    os.makedirs(RESULTS / "tables", exist_ok=True)
    text = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
    for name in sys.argv[1:] or TABLES:
        columns, f = TABLES[name]
        rows = [[float(v) if isinstance(v, np.floating) else v for v in r] for r in f()]
        with open(RESULTS / f"tables/{name}.csv", "w", newline="") as file:
            csv.writer(file).writerows([columns, *rows])
        print("\n" + name + "\n" + "\n".join(" | ".join(map(text, r)) for r in (columns, *rows)))
