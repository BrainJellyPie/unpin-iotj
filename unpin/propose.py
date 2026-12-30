"""Proposals of the trained networks for a map sequence X (T x 96 x 96, legend units)."""

import numpy as np, torch, marks, networks as zoo
from paths import NETS
from networks import G


class f32:  # the networks work in single precision, the renderer in double
    def __enter__(s):
        s.d = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)

    def __exit__(s, *a):
        torch.set_default_dtype(s.d)


_C = {}


def load(name, seed=0, tag=""):
    k = (name, seed, tag)
    if k not in _C:
        with f32():
            d = torch.load(f"{NETS}/{name}_{seed}{tag}.pt", weights_only=False)
            n = zoo.NETS[name]()
            n.load_state_dict(d["sd"])
            n.eval()
            n.mu, n.sdv = d["mu"], d["sdv"]
            _C[k] = n
    return _C[k]


def norm(X):
    return (X - X.mean((1, 2), keepdims=True)) / (X.std((1, 2), keepdims=True) + 1e-3)


def comps(X):
    Z = X.reshape(len(X), -1).astype(np.float32)
    Z = Z - Z.mean(0) if len(X) > 1 else Z - Z.mean()
    Vt = np.linalg.svd(Z, full_matrices=False)[2]
    Q = np.zeros((8, G * G), np.float32)
    m = min(8, len(Vt))
    Q[:m] = Vt[:m] * G
    return Q.reshape(8, G, G)


def d4(x, i):
    x = x.flip(-1) if i & 4 else x
    return torch.rot90(x, i & 3, (-2, -1))


def d4inv(o, i):  # heat + offsets back to the original orientation
    o = torch.rot90(o, -(i & 3), (-2, -1))
    h, dx, dy = o[:, 0], o[:, 1], o[:, 2]
    for _ in range(i & 3):
        dx, dy = -dy, dx  # one rot90 step of the image maps (x, y) -> (y, G-1-x), undone here
    if i & 4:
        h, dx, dy = h.flip(-1), -dx.flip(-1), dy.flip(-1)
    return torch.stack([h, dx, dy], 1)


@torch.no_grad()
def heat(name, X, seed=0, tag="", passes=8, rng=None, ev=None):
    """returns heat [G, G], offsets [2, G, G] and, for UNPIN, the interpolator posterior"""
    with f32():
        n = load(name, seed, tag)
        H = O = 0.0
        Pf = 0.0
        T = len(X)
        F = torch.as_tensor(norm(X).astype(np.float32))
        fr = np.linspace(0, T - 1, max(8, passes)).round().astype(int)
        if name == "UNPIN":
            E = (
                torch.as_tensor(marks.statistics(X.astype(np.float32), np.random.default_rng(0)) if ev is None else ev)[
                    None
                ]
                - n.mu
            ) / n.sdv
            gen = torch.Generator().manual_seed(seed)
        if name in ("UNPIN", "PCAUNet"):
            P = torch.as_tensor(comps(X))[None]
        for i in range(passes):
            if name == "UNPIN":
                x = torch.cat([E, F[fr[i]][None, None], zoo.virt(P, gen)], 1)
            elif name == "CenterNet":
                x = F[fr[i]][None, None]
            elif name == "PCAUNet":
                x = P * torch.sign(torch.randn(1, 8, 1, 1, generator=torch.Generator().manual_seed(i)))
            else:
                g = np.random.default_rng(i)
                x = F[
                    g.permutation(
                        np.linspace(0, T - 1, 8).round().astype(int)
                        if T <= 8 or i % 2 == 0
                        else np.sort(g.choice(T, 8, replace=False))
                    )
                ][None]
            o = n(d4(x, i))
            if name == "UNPIN":
                o = o[0]
                a, b = divmod(i % 4, 2)
                Pf = Pf + torch.softmax(
                    n(x[..., 48 * a : 48 * a + 48, 48 * b : 48 * b + 48])[1][0], 0
                )  # the family head was trained on 48-pixel windows
            if name == "P2PNet":
                h = torch.zeros(1, G, G)
                off = torch.zeros(1, 2, G, G)
                p = torch.sigmoid(o[0][0])
                q = o[1][0]
                k = p > 0.05
                q, p = q[k], p[k]
                j = q.round().long().clamp(0, G - 1)
                a = torch.argsort(p)
                h[0, j[a, 1], j[a, 0]] = p[a]
                off[0, 0, j[a, 1], j[a, 0]] = q[a, 0] - j[a, 0]
                off[0, 1, j[a, 1], j[a, 0]] = q[a, 1] - j[a, 1]
                o = torch.cat([h[:, None], off], 1)
            elif name == "SuperPoint":
                p, off = n.dense(o)
                o = torch.cat([p[:, None], off], 1)
            else:
                o = torch.cat([torch.sigmoid(o[:, :1]), o[:, 1:]], 1)
            o = d4inv(o, i)[0]
            H = H + o[0]
            O = O + o[1:] * o[:1]
        if name == "P2PNet":  # point votes of the passes are pooled in a small window
            w = torch.nn.functional.avg_pool2d(H[None, None], 3, 1, 1)[0, 0] * 9
            OO = torch.nn.functional.avg_pool2d((O + torch.stack([zoo.xx, zoo.yy]) * H)[None], 3, 1, 1)[0] * 9 / (
                w + 1e-6
            ) - torch.stack([zoo.xx, zoo.yy])
            return (w / passes).numpy(), OO.numpy(), None
        return (H / passes).numpy(), (O / (H + 1e-6)).numpy(), (Pf / passes).numpy() if name == "UNPIN" else None


def peaks(h, off, thr=0.3, n=None, r=1):
    H = torch.as_tensor(h)[None, None]
    m = (torch.nn.functional.max_pool2d(H, 2 * r + 1, 1, r) == H)[0, 0].numpy() & (h > 1e-4)
    y, x = np.where(m)
    v = h[y, x]
    o = np.argsort(-v)
    y, x, v = y[o], x[o], v[o]
    P = np.stack([x, y], 1).astype(float) + np.clip(off[:, y, x].T, -1.5, 1.5)
    keep = []
    for i in range(len(P)):  # non-maximum suppression at 1.5 pixels
        if v[i] < (thr if n is None else 0):
            break
        if all(np.linalg.norm(P[i] - P[j]) > 1.5 for j in keep):
            keep.append(i)
        if n is not None and len(keep) == n:
            break
    return P[keep].reshape(-1, 2), v[keep]
