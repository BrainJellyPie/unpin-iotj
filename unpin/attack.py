"""UNPIN: proposals -> candidates for the interpolator -> second-order fit of the color intervals -> added and removed
sites -> self-check. The covariances of the sites come with the result."""

import numpy as np, torch, time
from render import *
import model as F, second_order as Q, first_order as A1
from first_order import FAMS, KS, th0, kscan, half_loss
from scipy.ndimage import gaussian_filter, maximum_filter

TAU = 0.3
PEN = 3.0
CC = 4.0
RACE = 3
GATE = dict(viol=0.22, kept=0.75, smooth=0.3)
THR = 0.28
NF = 8


def map_ranges(seq, fam, S, nf=None, split=False):
    """kriging software may refit the variogram to every map: one range for all maps if they agree, otherwise one range each for the most informative maps"""
    nf = int(np.clip(240 // max(len(S), 1), NF, 24)) if nf is None else nf
    R = np.log(np.geomspace(4.0, 300.0, 14))
    L = []
    idx = torch.arange(G * G).reshape(G, G)[::2, ::2].ravel()
    idx = idx if seq.mask is None else idx[seq.mask[idx]]
    row = slice(None) if seq.mask is None else seq.mask.reshape(G, G)[::2, ::2].ravel()
    md = F.Model(fam)
    with torch.no_grad():
        for r in R:
            A = md.A(
                torch.as_tensor(S), torch.tensor([r]), torch.log(torch.tensor(0.5)), torch.as_tensor(0.0), 0.0, True
            )[row]
            Z = A @ F.solveV(A, seq.mid[idx])
            for _ in range(2):
                Z = A @ F.solveV(A, seq.project(Z, idx))
            L.append(torch.log((seq.project(Z, idx) - Z) ** 2 + seq.floor).mean(0).numpy())
    L = np.array(L)
    b = R[L.argmin(0)]
    info = seq.mid[idx].std(0).numpy()
    info = np.minimum(info / (np.median(info) + 1e-9), 1.0)
    n = [(info * (np.abs(b - r) <= 0.3)).sum() for r in R]
    r = R[int(np.argmax(n))]
    if not split and ((info * (np.abs(b - r) <= 0.3)).sum() > 0.85 * info.sum() or seq.T < 3):
        return seq, np.array([r]), None
    s = info * (L.mean(0) * 0 + 1) * (np.ptp(L, 0) > 0.02) + 1e-3 * np.ptp(L, 0)
    k = np.sort(np.argsort(-s)[: min(nf, seq.T)])
    return seq.sub(k), b[k], np.arange(len(k))


def edges(X):
    """share of pixels that touch another color: only these carry information, so misfits are counted relative to them"""
    Y = np.asarray(X)
    e = np.zeros(Y.shape, bool)
    d = Y[:, 1:] != Y[:, :-1]
    e[:, 1:] |= d
    e[:, :-1] |= d
    d = Y[:, :, 1:] != Y[:, :, :-1]
    e[:, :, 1:] |= d
    e[:, :, :-1] |= d
    return float(max(e.mean(), 0.01))


def prior_of(S, P, c, tau=None):
    """every site is tied to the closest mark within two pixels; the others are free"""
    tau = TAU if tau is None else tau
    T0, sd = np.array(S), np.full(len(S), 1e3)
    if len(P):
        D = np.linalg.norm(S[:, None] - P[None], axis=2)
        j = D.argmin(1)
        own = (D[np.arange(len(S)), j] < 2.0) & (D.argmin(0)[j] == np.arange(len(S)))
        T0[own] = P[j[own]]
        sd[own] = tau / np.sqrt(np.clip(c[j[own]], 0.1, 1.0))
    return torch.as_tensor(T0), torch.as_tensor(sd)[:, None]


def toll(seq, S, P, W=None):
    """what a site must explain to be kept: little if the network marked it, two coordinates and one reading per map if it did not, three times as much if it saw nothing at all there"""
    p = np.full(len(S), 1.0)
    near = lambda Q: np.linalg.norm(S[:, None] - Q[None], axis=2).min(1) < 1.6 if len(Q) else np.zeros(len(S), bool)
    if W is not None:
        p[~near(W)] = 3.0
    p[near(P)] = 0.2
    return PEN * (seq.T + 2) * p


def total(seq, r, S, P, c, W=None):
    """description length: likelihood of the colors, the toll of every site, marks that no site explains"""
    v = seq.P * seq.T / CC * r["ll"] - toll(seq, S, P, W).sum()
    if len(P):
        D = np.linalg.norm(P[:, None] - S[None], axis=2).min(1)
        v -= A1.KAPPA * float((c * (D > 1.6)).sum())
    return v


def cost_of_loss(seq, md, r, rows=1536):
    """log likelihood that is lost when a site is removed and the readings of the others adapt"""
    S, th, sb = torch.as_tensor(r["S"]), torch.as_tensor(r["th"]), torch.as_tensor(r["sb"])
    z = torch.as_tensor(0.0)
    n = len(S)
    g = np.random.default_rng(0)
    al = r["rows"]
    idx = torch.as_tensor(np.sort(g.choice(al, min(rows, len(al)), replace=False)))
    s = max(0.3 * seq.q, 5e-4)
    lo, hi = seq.lo[idx], seq.hi[idx]
    out = []
    parts = (
        [(th, torch.arange(seq.T))]
        if md.asg is None
        else [(th[m : m + 1], torch.as_tensor(np.where(md.asg == m)[0])) for m in range(len(th))]
    )
    parts = parts[:3]
    fa = torch.cat([f for _, f in parts])
    fa = fa if len(fa) <= 24 else fa[torch.linspace(0, len(fa) - 1, 24).long()]

    def ll(A, V, fr):
        for _ in range(3):
            m = A @ V
            _, gr, h = Q.loglik(m, lo[:, fr], hi[:, fr], s)
            H = torch.stack([(A * h[:, t : t + 1]).T @ A for t in range(len(fr))])
            H = H + (1e-6 * H.diagonal(dim1=1, dim2=2).mean(1) + 1e-12)[:, None, None] * torch.eye(A.shape[1])
            V = V + torch.linalg.solve(H, (A.T @ gr).T[..., None])[..., 0].T
        return float(Q.loglik(A @ V, lo[:, fr], hi[:, fr], s)[0].sum())

    with torch.no_grad():

        def run(keep):
            v = 0.0
            m = 0
            for t_, fr in parts:
                fr = fr[torch.isin(fr, fa)]
                A = md.A(S[keep], t_, sb, z)[idx]
                v += ll(A, r["V"][keep][:, fr], fr)
                m += len(fr) * len(idx)
            return v / m

        try:
            b = run(torch.arange(n))
        except Exception:
            return np.full(n, np.inf)
        for i in range(n):
            try:
                out.append(b - run(torch.cat([torch.arange(i), torch.arange(i + 1, n)])))
            except Exception:
                out.append(np.inf)
    return np.array(out) * seq.P * seq.T / CC


def births(seq, md, r, cand, many, scan=False):
    """places where the misfit is concentrated, and weak marks, ranked by how much a new site there explains"""
    S = r["S"]
    E = np.zeros(G * G)
    E[r["rows"]] = r["miss"] ** 2
    E = np.minimum(E, np.quantile(E, 0.995)).reshape(G, G)
    C = []
    L = half_loss(seq, md, r["th"], r["sb"], seq.project(seq.mid))
    if (
        scan
    ):  # one missing site can upset a whole neighborhood: try every place on a coarse grid, then on a finer one around the best
        g = np.stack(np.meshgrid(np.arange(4.0, G, 6.0), np.arange(4.0, G, 6.0)), -1).reshape(-1, 2)
        g = g[np.linalg.norm(g[:, None] - S[None], axis=2).min(1) > 1.6]
        v = np.array([L(np.vstack([S, p])) for p in g])
        for i in np.argsort(v)[:3]:
            q = g[i] + np.stack(np.meshgrid(*[np.arange(-3.0, 3.1, 1.5)] * 2), -1).reshape(-1, 2)
            q = q[(q > 0).all(1) & (q < G - 1).all(1)]
            q = q[np.linalg.norm(q[:, None] - S[None], axis=2).min(1) > 1.2]
            C.append(q[int(np.argmin([L(np.vstack([S, p])) for p in q]))])
    else:
        for s in (1.0, 2.5):
            H = gaussian_filter(E, s)
            pk = maximum_filter(H, 7) == H
            y, x = np.where(pk)
            o = np.argsort(-H[y, x])[: 30 if many else 6]
            C += [np.array([x[i], y[i]], float) for i in o if H[y[i], x[i]] > 1.5 * H.mean()]
        C += [np.asarray(c, float) for c in (cand[:12] if not many else [])]
    C = [
        c
        for i, c in enumerate(C)
        if np.min(np.linalg.norm(S - c, axis=1)) > (1.2 if scan else 1.6)
        and all(np.linalg.norm(c - d) > 1.5 for d in C[:i])
    ]
    if not C:
        return None
    b = np.log(L(S) + seq.floor)
    g = np.array([b - np.log(L(np.vstack([S, c])) + seq.floor) for c in C])
    add = []
    if scan:
        return np.vstack([S, C[int(g.argmax())]])
    for i in np.argsort(-g):
        if g[i] < max(0.004 if not many else 0.001, (0.25 if not many else 0.08) * g.max()) or len(add) >= (
            max(4, len(S) // 2) if many else max(2, len(S) // 8)
        ):
            break
        if all(np.linalg.norm(C[i] - c) > (4.0 if many else 7.0) for c in add):
            add.append(C[i])
    return np.vstack([S] + add) if add else None


def unpin(X, lo, hi, seed=0, blur0=None, **kw):
    if blur0:
        BLUR["R"], F.SB["max"], A1.SB0["v"] = int(np.ceil(3 * 1.4 * max(blur0, 1.2))), max(1.7, 1.4 * blur0), blur0
    try:
        return _unpin(X, lo, hi, seed, **kw)
    finally:
        BLUR["R"], F.SB["max"], A1.SB0["v"] = 5, 1.7, 0.6


def _unpin(
    X,
    lo,
    hi,
    seed=0,
    mask=None,
    passes=8,
    thr=None,
    fams=None,
    verbose=False,
    net=None,
    tag="",
    rounds=16,
    mel=4e6,
    tmax=30.0,
    moves=True,
    use_prior=True,
):
    import propose

    t0 = time.time()
    h, off, pf = propose.heat("UNPIN", X, seed, tag, passes) if net is None else net
    thr = THR if thr is None else thr
    P0, c = propose.peaks(h, off, thr)
    Pl, cl = propose.peaks(h, off, 0.04)
    if mask is not None:
        m = np.asarray(mask).reshape(G, G).astype(bool)
        ok = lambda P: (
            m[np.clip(P[:, 1].round().astype(int), 0, G - 1), np.clip(P[:, 0].round().astype(int), 0, G - 1)]
            if len(P)
            else np.zeros(0, bool)
        )
        P0, c = P0[ok(P0)], c[ok(P0)]
        Pl, cl = Pl[ok(Pl)], cl[ok(Pl)]
    fm = (
        {
            FAMS[j]: float(pf[j])
            for j in np.argsort(-pf)[:RACE]
            if pf[j] > (0.35 if FAMS[j] == "lok" else 0.08) or j == pf.argmax()
        }
        if fams is None
        else fams
    )
    S0, c0 = P0, np.clip(c, 0.2, 1.0)
    few = len(S0) < 6
    if few:
        S0, c0 = Pl[:8], np.clip(cl[:8], 0.05, 1.0)
    seq = F.Sequence(lo, hi, X, mask)
    seq.iota = edges(X)
    io = seq.iota
    rn = None
    tt = TAU if use_prior else 1e3
    cand = [p for p in Pl if len(S0) == 0 or np.linalg.norm(S0 - p, axis=1).min() > 1.6]
    say = (lambda *a: print("    ", *a, "%.0fs" % (time.time() - t0), flush=True)) if verbose else (lambda *a: None)
    pol = lambda fl, md, S, th, sb, V, its, el, s0=None: Q.polish(
        fl, md, S, th, sb, V, its=its, maxel=el, prior=prior_of(np.asarray(S), S0, c0, tt), s0=s0
    )
    if pf[FAMS.index("nw")] > 0.25 and len(X) >= 6 and fams is None:
        import smoother

        try:
            for k in (
                [np.arange(len(X))]
                if len(X) <= 24
                else [np.arange(len(X)), np.linspace(0, len(X) - 1, 24).round().astype(int)]
            ):  # if a long sequence is not explained, 24 of its maps are tried
                for q in smoother.start(np.asarray(X, float)[k], seq.q)[:3]:
                    if rn is not None and rn["viol"] / io < 0.06:
                        break
                    if q["res"] > 0.35 or not 1.0 < q["bw"] < 20.0:
                        continue
                    s = q["S"][((q["S"] > -4) & (q["S"] < G + 3)).all(1)]
                    if len(s) < 3:
                        continue
                    md = F.Model("nw")
                    fk = seq if len(k) == len(X) else seq.sub(k)
                    r = Q.polish(
                        fk,
                        md,
                        np.clip(s, 0, G - 1),
                        np.log([np.clip(q["bw"], 1.0, 20.0)]),
                        np.log(0.3),
                        None,
                        its=12,
                        maxel=1.5 * mel,
                    )
                    r.update(fam="nw", k=0, md=md, seq=fk, smooth=True)
                    say(
                        "smoother",
                        len(k),
                        "maps",
                        len(s),
                        "sites, viol %.3f (%.3f) rq %.3f" % (r["viol"], r["viol"] / io, r["rq"]),
                    )
                    if rn is None or r["viol"] < rn["viol"]:
                        rn = r
        except Exception as e:
            say("smoother branch failed", repr(e)[:60])
    R = []
    if len(S0) >= 3 and not (rn is not None and rn["viol"] / io < 0.06 and rn["rq"] < 0.1):
        slow = ("adw", "lok")
        solved = lambda r: r["viol"] / io < 0.008
        order = sorted(fm, key=lambda f: (f in slow, -fm[f]))
        order += [f for f in ("krige_exp", "idw", "krige_sph", "tps", "rbf_lin") if f not in order and fams is None]
        for (
            fam
        ) in (
            order
        ):  # race: every plausible family gets a short polish from the marks; it ends when one explains the sequence
            if any(solved(r) for r in R) or (fam not in fm and min([r["viol"] for r in R] + [1.0]) / io < 0.15):
                break  # families the network did not name are tried only if the named ones clearly fail
            fl, th, asg, k = seq, th0(fam), None, 0
            try:
                if fam in KS:
                    k = kscan(seq, fam, S0, th, np.log(0.4), seq.mid, True) if fam != "lok" else 12
                if fam.startswith("krige"):
                    fl, th, asg = map_ranges(seq, fam, S0)
                if fam == "nw":
                    q = F.fit(seq, F.Model(fam, k), S0, th, np.log(0.6), 0.0, 20, lr=0.3, sc=2.5, box=10.0)
                    S1, th = q[1], q[2]
                else:
                    S1 = S0
                md = F.Model(fam, k, asg)
                r = pol(fl, md, S1, th, np.log(A1.SB0["v"] * 0.7), None, 4, (0.2 if fam in slow else 0.5) * mel)
                r.update(fam=fam, k=k, md=md, seq=fl, rank=r["ll"] + 0.01 * np.log(fm.get(fam, 0.0) + 0.02))
                R.append(r)
                say(
                    fam,
                    k,
                    "T",
                    fl.T,
                    "ll %.4f viol %.3f (%.3f) rq %.3f" % (r["ll"], r["viol"], r["viol"] / io, r["rq"]),
                    "blur %.2f" % np.exp(r["sb"]),
                    np.exp(r["th"]).round(1)[:4],
                )
            except (torch.linalg.LinAlgError, F.QhullError, RuntimeError) as e:
                say(fam, k, "failed", repr(e)[:80])
    for r in list(R):
        if (
            r["fam"].startswith("krige")
            and r["md"].asg is None
            and len(X) >= 3
            and r["viol"] / io > 0.02
            and r is max(R, key=lambda a: a["rank"])
        ):
            try:
                fl, th, asg = map_ranges(seq, r["fam"], r["S"], split=True)
                md = F.Model(r["fam"], 0, asg)
                q = pol(fl, md, r["S"], th, r["sb"], None, 4, 0.5 * mel)
                q.update(fam=r["fam"], k=0, md=md, seq=fl, rank=q["ll"] - 0.002)
                say("one range per map: ll %.4f viol %.3f" % (q["ll"], q["viol"]), np.exp(q["th"]).round(1)[:6])
                R.append(q)
            except (torch.linalg.LinAlgError, F.QhullError, RuntimeError) as e:
                say("split failed", repr(e)[:60])
    keep = ("fam", "k", "md", "seq")
    per = lambda r, v: v / (r["seq"].P * r["seq"].T / CC)

    def grow(r):
        """polish one candidate, then test births and deaths until no move shortens the description"""
        if r["fam"] in KS and len(S0) > 5 and r["viol"] / io > 0.05 and r["fam"] != "lok":
            k2 = kscan(r["seq"], r["fam"], r["S"], r["th"], r["sb"], r["seq"].project(r["seq"].mid), True)
            if k2 != r["k"]:
                q = pol(seq, F.Model(r["fam"], k2), r["S"], r["th"], r["sb"], None, 4, 0.5 * mel)
                if q["ll"] > r["ll"]:
                    q.update(fam=r["fam"], k=k2, md=F.Model(r["fam"], k2), seq=seq)
                    r = q
                    say("k ->", k2, "ll %.4f" % q["ll"])
        q = pol(r["seq"], r["md"], r["S"], r["th"], r["sb"], r["V"], 5, mel, 0.3)
        q.update({a: r[a] for a in keep})
        r = q
        fl, md = r["seq"], r["md"]
        many = r["fam"] == "tin"
        lost = many and r["viol"] / io > 0.5
        W = None if r["fam"] in ("tps", "krige_gau", "rbf_mq", "tin", "nw") else Pl
        best = total(fl, r, r["S"], P0, c, W)
        say(
            r["fam"],
            r["k"],
            "polished: ll %.4f viol %.3f (%.3f) rq %.3f" % (r["ll"], r["viol"], r["viol"] / io, r["rq"]),
            "n",
            len(r["S"]),
        )
        stop_b = stop_d = not moves
        t1 = time.time()
        for it in range(
            rounds if moves and not lost else 0
        ):  # a triangulation that is mostly wrong cannot be repaired one vertex at a time
            if r["viol"] / io < 0.03:
                stop_b = True
            if it == 0:
                v0 = r["viol"]
            if it == 2 and r["viol"] / io > 0.45 and r["viol"] > 0.7 * v0:
                break  # no progress: the maps were not drawn by this family
            for full in (
                (False, True) if not stop_b else ()
            ):  # births where the misfit peaks; if they fail, one birth found by a scan of the whole map
                if full and (many or r["viol"] / io < 0.06):
                    stop_b = True
                    break
                S1 = births(fl, md, r, cand, many, full)
                v = -np.inf
                if S1 is not None:
                    try:
                        q = pol(fl, md, S1, r["th"], r["sb"], None, 5, 0.6 * mel)
                        v = total(fl, q, q["S"], P0, c, W)
                    except (torch.linalg.LinAlgError, F.QhullError, RuntimeError):
                        pass
                if v > best + 5.0:
                    n0 = len(r["S"])
                    q.update({a: r[a] for a in keep})
                    r, best = q, v
                    stop_d = False
                    say(
                        "birth" if not full else "scan",
                        len(S1) - n0,
                        "-> n",
                        len(S1),
                        "viol %.3f (%.3f) rq %.3f" % (r["viol"], r["viol"] / io, r["rq"]),
                    )
                    break
                if full:
                    stop_b = True
            if not stop_d and len(r["S"]) > 4:
                S = r["S"]
                D = np.linalg.norm(S[:, None] - S[None], axis=2) + 99 * np.eye(len(S))
                w = cost_of_loss(fl, md, r)
                need = toll(fl, S, P0, W)
                bad = (w < need * (6.0 if few else 1.0)) | (D.min(1) < 1.0)
                if D.min() < 1.0:
                    i, j = np.unravel_index(D.argmin(), D.shape)
                    bad[i] = w[i] < w[j]
                    bad[j] = not bad[i]
                if not bad.any():
                    stop_d = True
                else:
                    o = np.where(bad)[0]
                    o = o[np.argsort(w[o])][: max(1, len(S) // 5)]
                    kp = np.setdiff1d(np.arange(len(S)), o)
                    try:
                        q = pol(fl, md, S[kp], r["th"], r["sb"], r["V"][kp], 4, 0.6 * mel)
                        v = total(fl, q, q["S"], P0, c, W)
                    except (torch.linalg.LinAlgError, F.QhullError, RuntimeError):
                        v = -np.inf
                    if v > best:
                        q.update({a: r[a] for a in keep})
                        r, best = q, v
                        say(
                            "death",
                            len(o),
                            "-> n",
                            len(kp),
                            "viol %.3f (%.3f) rq %.3f" % (r["viol"], r["viol"] / io, r["rq"]),
                        )
                    else:
                        stop_d = True
            if (stop_b and stop_d) or time.time() - t1 > tmax:
                break
        r["total"] = per(r, best)
        return r

    r = None
    if R:
        for q in R:
            q["rank"] = per(q, total(q["seq"], q, q["S"], P0, c)) + 0.01 * np.log(fm.get(q["fam"], 0.0) + 0.02)
        R.sort(key=lambda a: -a["rank"])
        done = []
        for q in R:  # the two best families are carried on unless the first one explains the sequence
            if q["fam"] in [d["fam"] for d in done]:
                continue
            if len(done) == 2 or (done and (done[0]["viol"] / io < 0.06 or q["ll"] < 1.8 * R[0]["ll"] - 0.01)):
                break
            done.append(grow(q))
        r = max(done, key=lambda a: a["total"])
        if r["hist"][-1][3] > 1e-3 or r["hist"][-1][0] > 0.13:
            q = pol(r["seq"], r["md"], r["S"], r["th"], r["sb"], r["V"], 8, 2 * mel, 0.12)
            q.update({a: r[a] for a in keep})
            r = q
    if rn is not None and rn["viol"] / io > 0.06 and moves:  # the closed form may have missed or invented a cell
        try:
            rn = dict(grow(rn), smooth=True)
        except (torch.linalg.LinAlgError, F.QhullError, RuntimeError) as e:
            say("smoother moves failed", repr(e)[:60])
    if rn is not None and (r is None or rn["ll"] > r["ll"]):
        r = rn
    if r is None:
        return dict(
            S=P0,
            final=P0,
            P0=P0,
            c0=c,
            heat=h,
            pi=pf,
            fam=FAMS[int(pf.argmax())],
            k=0,
            th=np.zeros(0),
            blur=0.0,
            rq=np.inf,
            viol=1.0,
            iota=io,
            kept=0.0,
            ok=False,
            sd=np.full(len(P0), 0.5),
            q=seq.q,
            sec=time.time() - t0,
            ll=-np.inf,
            Tused=0,
        )
    S = r["S"]
    D = np.linalg.norm(P0[:, None] - S[None], axis=2).min(1) if len(P0) else np.zeros(0)
    kept = 1 - float((c * (D > 1.6)).sum() / c.sum()) if len(P0) else 1.0
    sm = bool(r.get("smooth"))
    kept = 1.0 if sm else kept
    ok = (
        r["viol"] / io < GATE["smooth"]
        if sm
        else (r["viol"] / io < GATE["viol"] and (kept > GATE["kept"] or r["viol"] / io < 0.06))
    )
    sd = np.sqrt(np.trace(r["cov"], axis1=1, axis2=2) / 2)
    return dict(
        S=S,
        final=S if ok else P0,
        P0=P0,
        c0=c,
        heat=h,
        pi=pf,
        fam=r["fam"],
        k=r["k"],
        th=np.exp(r["th"]),
        blur=float(np.exp(r["sb"])),
        rq=r["rq"],
        viol=r["viol"],
        iota=io,
        ll=r["ll"],
        kept=kept,
        ok=bool(ok),
        smooth=sm,
        sd=sd,
        cov=r["cov"],
        q=seq.q,
        Tused=r["seq"].T,
        sec=time.time() - t0,
    )
