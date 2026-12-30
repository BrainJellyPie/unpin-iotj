"""Proposal network of UNPIN and seven neural networks for comparison. All are trained with the same simulated map sequences, windows, and number of steps.

usage: networks.py <steps> <network:seed> ..."""

import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time, sys, os
from paths import DATA, NETS as NETDIR

G = 96
W0 = 16
FAMS = ["idw", "adw", "krige_exp", "krige_sph", "krige_gau", "lok", "rbf_lin", "rbf_mq", "tps", "tin", "nw"]

gn = lambda c: nn.GroupNorm(4, c)  # maps differ too much from one another for batch statistics


def cb(a, b, g=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1), gn(b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), gn(b), nn.SiLU()
    )


up = lambda x: F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


def head(w, c=3):
    o = nn.Conv2d(w, c, 1)
    nn.init.constant_(o.bias, -3.0)
    return o


class UNet(nn.Module):
    """two-scale U-Net; with fam=True a global head also names the interpolator"""

    def __init__(s, c, w=W0, fam=False):
        super().__init__()
        s.a, s.b, s.c, s.d, s.e, s.o = cb(c, w), cb(w, 2 * w), cb(2 * w, 3 * w), cb(5 * w, 2 * w), cb(3 * w, w), head(w)
        s.f = (
            nn.Sequential(nn.Linear(12 * w, 64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, len(FAMS))) if fam else None
        )

    def forward(s, x):
        a = s.a(x)
        b = s.b(F.max_pool2d(a, 2))
        c = s.c(F.max_pool2d(b, 2))
        o = s.o(s.e(torch.cat([up(s.d(torch.cat([up(c), b], 1))), a], 1)))
        return (
            (
                o,
                s.f(
                    torch.cat(
                        [
                            c.mean((2, 3)),
                            c.amax((2, 3)),
                            b.mean((2, 3)),
                            b.amax((2, 3)),
                            a.mean((2, 3)),
                            a.amax((2, 3)),
                        ],
                        1,
                    )
                ),
            )
            if s.f is not None
            else o
        )


class HRNet(nn.Module):
    """parallel full-, half- and quarter-resolution streams with repeated exchange"""

    def __init__(s, c, w=W0):
        super().__init__()
        s.s0 = cb(c, w)
        s.t1 = nn.Conv2d(w, 2 * w, 3, 2, 1)
        s.t2 = nn.Conv2d(2 * w, 3 * w, 3, 2, 1)
        s.A = nn.ModuleList([cb(w, w) for _ in range(2)])
        s.B = nn.ModuleList([cb(2 * w, 2 * w) for _ in range(2)])
        s.C = cb(3 * w, 3 * w)
        s.ab, s.ba, s.ca, s.cb_ = (
            nn.Conv2d(w, 2 * w, 3, 2, 1),
            nn.Conv2d(2 * w, w, 1),
            nn.Conv2d(3 * w, w, 1),
            nn.Conv2d(3 * w, 2 * w, 1),
        )
        s.o = nn.Sequential(nn.Conv2d(4 * w, w, 3, padding=1), gn(w), nn.SiLU(), head(w))
        s.p = nn.Conv2d(3 * w, w, 1)

    def forward(s, x):
        a = s.s0(x)
        b = s.t1(a)
        a, b = s.A[0](a), s.B[0](b)
        a, b = a + up(s.ba(b)), b + s.ab(a)
        c = s.C(s.t2(b))
        a, b = s.A[1](a), s.B[1](b)
        a = a + up(s.ba(b)) + up(up(s.ca(c)))
        b = b + up(s.cb_(c))
        return s.o(torch.cat([a, up(b), up(up(s.p(c)))], 1))


class Swin(nn.Module):
    """shifted-window transformer U-Net"""

    class Blk(nn.Module):
        def __init__(s, d, win=6, sh=0, h=4):
            super().__init__()
            s.n1, s.n2, s.q, s.p, s.m, s.w, s.s, s.h = (
                nn.LayerNorm(d),
                nn.LayerNorm(d),
                nn.Linear(d, 3 * d),
                nn.Linear(d, d),
                nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)),
                win,
                sh,
                h,
            )
            s.b = nn.Parameter(torch.zeros(1, h, win * win, win * win))

        def forward(s, x):  # B H W D
            B, H, W, D = x.shape
            y = torch.roll(s.n1(x), (-s.s, -s.s), (1, 2))
            w = s.w
            y = y.view(B, H // w, w, W // w, w, D).permute(0, 1, 3, 2, 4, 5).reshape(-1, w * w, D)
            q, k, v = s.q(y).view(-1, w * w, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=s.b)
            y = (
                s.p(y.transpose(1, 2).reshape(-1, w * w, D))
                .view(B, H // w, W // w, w, w, D)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(B, H, W, D)
            )
            x = x + torch.roll(y, (s.s, s.s), (1, 2))
            return x + s.m(s.n2(x))

    def __init__(s, c, w=W0):
        super().__init__()
        d = 3 * w
        s.a = cb(c, w)
        s.e = nn.Conv2d(w, d, 2, 2)
        s.b = nn.Sequential(s.Blk(d), s.Blk(d, sh=3), s.Blk(d), s.Blk(d, sh=3))
        s.d = nn.ConvTranspose2d(d, w, 2, 2)
        s.f = cb(2 * w, w)
        s.o = head(w)

    def forward(s, x):
        a = s.a(x)
        y = s.b(s.e(a).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return s.o(s.f(torch.cat([s.d(y), a], 1)))


class SuperPoint(nn.Module):
    """4 x 4 cells, 16 positions + a no-point bin"""

    def __init__(s, c, w=W0):
        super().__init__()
        s.n = nn.Sequential(
            cb(c, w), nn.MaxPool2d(2), cb(w, 2 * w), nn.MaxPool2d(2), cb(2 * w, 4 * w), cb(4 * w, 4 * w)
        )
        s.o = nn.Conv2d(4 * w, 17, 1)
        s.r = nn.Conv2d(4 * w, 32, 1)

    def forward(s, x):
        f = s.n(x)
        return s.o(f), s.r(f)

    @staticmethod
    def dense(o):
        p = F.softmax(o[0], 1)[:, :16]
        return F.pixel_shuffle(p, 4)[:, 0], F.pixel_shuffle(o[1].view(-1, 2, 16, *o[1].shape[2:]).flatten(1, 2), 4)


class P2PNet(nn.Module):
    """one point query for every 4 x 4 cell and 4 anchors, one-to-one matching"""

    def __init__(s, c, w=W0):
        super().__init__()
        s.a, s.b, s.c, s.d = cb(c, w), cb(w, 2 * w), cb(2 * w, 4 * w), cb(4 * w, 4 * w)
        s.p = nn.Conv2d(4 * w, 4 * 3, 3, padding=1)
        nn.init.constant_(s.p.bias, 0.0)
        s.p.bias.data[::3] = -2.0
        s.register_buffer("an", torch.tensor([[0.5, 0.5], [2.5, 0.5], [0.5, 2.5], [2.5, 2.5]]))

    def forward(s, x):
        f = s.d(s.c(F.max_pool2d(s.b(F.max_pool2d(s.a(x), 2)), 2)))
        o = s.p(f)
        B, _, h, w = o.shape
        o = o.view(B, 4, 3, h, w)
        y, xx = torch.meshgrid(torch.arange(h) * 4.0, torch.arange(w) * 4.0, indexing="ij")
        g = torch.stack([xx, y])[None, None] + s.an.view(1, 4, 2, 1, 1)
        return o[:, :, 0].flatten(1), (o[:, :, 1:] * 2.0 + g).permute(0, 1, 3, 4, 2).reshape(B, -1, 2)


class UTAE(nn.Module):
    """shared map encoder, pixel-wise temporal attention at the bottleneck reused at every scale"""

    def __init__(s, c, w=12, h=4):
        super().__init__()
        s.w, s.h = w, h
        s.a, s.b, s.c = cb(1, w), cb(w, 2 * w), cb(2 * w, 4 * w)
        s.k = nn.Conv2d(4 * w, h * 8, 1)
        s.q = nn.Parameter(torch.randn(h, 8) * 0.5)
        s.d, s.e, s.o = cb(6 * w, 2 * w), cb(3 * w, w), head(w)

    def forward(s, x):
        B, T, H, W = x.shape
        a = s.a(x.reshape(B * T, 1, H, W))
        b = s.b(F.max_pool2d(a, 2))
        c = s.c(F.max_pool2d(b, 2))
        k = s.k(c).view(B, T, s.h, 8, H // 4, W // 4)
        A = torch.softmax((k * s.q[None, None, :, :, None, None]).sum(3) / 8**0.5, 1)  # B T h H/4 W/4

        def pool(f, sc):
            C = f.shape[1]
            f = f.view(B, T, s.h, C // s.h, H // sc, W // sc)
            m = A.flatten(0, 1)
            m = F.interpolate(m, scale_factor=4 // sc, mode="bilinear", align_corners=False) if sc < 4 else m
            return (f * m.view(B, T, s.h, 1, H // sc, W // sc)).sum(1).flatten(1, 2)

        a, b, c = pool(a, 1), pool(b, 2), pool(c, 4)
        return s.o(s.e(torch.cat([up(s.d(torch.cat([up(c), b], 1))), a], 1)))


yy, xx = torch.meshgrid(torch.arange(G).float(), torch.arange(G).float(), indexing="ij")


def target(S, g, sig=0.9):
    X, Y = xx[:g, :g], yy[:g, :g]
    ok = S[..., 0] > -5
    d = (X - S[..., 0, None, None]) ** 2 + (Y - S[..., 1, None, None]) ** 2
    d = torch.where(ok[..., None, None], d, torch.full_like(d, 1e9))
    m, i = d.min(1)
    H = torch.exp(-m / (2 * sig**2))
    b = torch.arange(len(S))[:, None, None]
    return (
        torch.where(m <= 0.5001, torch.ones_like(H), H),
        torch.stack([S[b, i, 0] - X, S[b, i, 1] - Y], 1),
        (m < 2.5).float(),
    )


def heat_loss(o, S):
    H, off, near = target(S, o.shape[-1])
    p = torch.sigmoid(o[:, 0]).clamp(1e-4, 1 - 1e-4)
    pos = (H >= 0.999).float()
    l = -(pos * (1 - p) ** 2 * p.log() + (1 - pos) * (1 - H) ** 4 * p**2 * (1 - p).log()).sum() / pos.sum().clamp(min=1)
    return l + 0.3 * ((o[:, 1:] - off).abs().sum(1) * near).sum() / near.sum().clamp(min=1)


def sp_loss(o, S):
    H, off, near = target(S, o[0].shape[-1] * 4)
    u = lambda t: F.pixel_unshuffle(t, 4)
    pos = (H >= 0.999).float()[:, None]
    q = u(pos + 1e-3 * torch.rand_like(pos) * pos)
    has = q.amax(1) > 0
    t = torch.where(has, q.argmax(1), torch.full_like(q.argmax(1), 16))
    w = torch.ones(17)
    w[16] = 0.15
    l = F.cross_entropy(o[0], t, weight=w)
    r = F.pixel_shuffle(o[1].view(-1, 2, 16, *o[1].shape[2:]).flatten(1, 2), 4)
    return 3 * l + 0.3 * ((r - off).abs().sum(1) * near).sum() / near.sum().clamp(min=1)


def p2p_loss(o, S):
    from scipy.optimize import linear_sum_assignment

    L, P = o
    tot = 0.0
    n = 0
    for b in range(len(L)):
        s = S[b][S[b][:, 0] > -5]
        t = torch.zeros_like(L[b])
        if len(s):
            with torch.no_grad():
                C = (0.15 * torch.cdist(P[b], s) - torch.sigmoid(L[b])[:, None]).numpy()
            i, j = linear_sum_assignment(C)
            t[i] = 1.0
            tot = tot + 0.1 * ((P[b][i] - s[j]) ** 2).sum()
            n += len(s)
        tot = tot + F.binary_cross_entropy_with_logits(L[b], t, weight=torch.where(t > 0, 1.0, 0.25), reduction="sum")
    return tot / max(n, 1)


NV = 4


def virt(P, g=None):
    w = torch.randn(len(P), NV, 8, generator=g) * torch.linspace(1.2, 0.4, 8)
    V = torch.einsum("bvk,bkxy->bvxy", w, P)
    return V / (V.std((2, 3), keepdim=True) + 1e-4)


NETS = dict(
    UNPIN=lambda: UNet(12 + 1 + NV, fam=True),
    CenterNet=lambda: UNet(1),
    PCAUNet=lambda: UNet(8),
    HRNet=lambda: HRNet(8),
    SwinUNet=lambda: Swin(8),
    SuperPoint=lambda: SuperPoint(8),
    P2PNet=lambda: P2PNet(8),
    UTAE=lambda: UTAE(8),
)
LOSS = dict(SuperPoint=sp_loss, P2PNet=p2p_loss)


class Data:
    def __init__(s, d=DATA / "simulated"):
        L = lambda k: [np.load(f"{d}/{k}{w}.npy", mmap_mode="r") for w in (0, 1)]
        s.E, s.P, s.F, s.S, s.T = [L(k) for k in "EPFST"]
        s.n = len(s.S[0]) * 2
        s.fam = np.concatenate([np.load(f"{d}/fam{w}.npy") for w in (0, 1)])

    def get(s, A, i, y, x, c):
        h = s.n // 2
        return np.stack([A[j // h][j % h][:, y0 : y0 + c, x0 : x0 + c] for j, y0, x0 in zip(i, y, x)]).astype(
            np.float32
        )

    def batch(s, name, g, gen, bs, c=48, mu=0.0, sd=1.0):
        i = g.integers(0, s.n, bs)
        y, x = g.integers(0, G - c + 1, (2, bs))
        h = s.n // 2
        S = torch.as_tensor(np.stack([s.S[j // h][j % h] for j in i]))
        S = S - torch.as_tensor(np.stack([x, y], 1), dtype=torch.float32)[:, None]
        ok = (
            (torch.as_tensor(np.stack([s.S[j // h][j % h][:, 0] for j in i])) >= 0) & (S > -1).all(-1) & (S < c).all(-1)
        )
        S = torch.where(ok[..., None], S, torch.full_like(S, -1e4))
        t = lambda A: torch.as_tensor(s.get(A, i, y, x, c))
        if name == "UNPIN":
            f = t(s.F)
            f = f[torch.arange(bs), torch.as_tensor(g.integers(0, 8, bs))][:, None]
            X = torch.cat([(t(s.E) - mu) / sd, f, virt(t(s.P), gen)], 1)
        elif name == "CenterNet":
            f = t(s.F)
            X = f[torch.arange(bs), torch.as_tensor(g.integers(0, 8, bs))][:, None]
        elif name == "PCAUNet":
            X = t(s.P)
        else:
            X = t(s.F)[:, torch.as_tensor(g.permutation(8))]
        if g.random() < 0.5:
            X = X.flip(-1)
            S = torch.where(S < -5, S, torch.stack([c - 1 - S[..., 0], S[..., 1]], -1))
        for _ in range(int(g.integers(4))):
            X = torch.rot90(X, 1, (-2, -1))
            S = torch.where(S < -5, S, torch.stack([S[..., 1], c - 1 - S[..., 0]], -1))
        return X, S, i


def train(name, seed, its, out, bs=16, lr=3e-3):
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    D = Data()
    net = NETS[name]()
    mu, sd = 0.0, 1.0
    if name == "UNPIN":
        e = torch.as_tensor(np.asarray(D.E[0][:300], np.float32))
        mu, sd = e.mean((0, 2, 3), keepdim=True), e.std((0, 2, 3), keepdim=True) + 1e-3
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3)
    L = LOSS.get(name, heat_loss)
    run = None
    t0 = time.time()
    log = []
    acc = 0.0
    for it in range(its):
        for p in opt.param_groups:
            p["lr"] = lr * min(1, it / 100 + 0.02) * (0.5 + 0.5 * np.cos(np.pi * it / its))
        X, S, i = D.batch(name, g, gen, bs, mu=mu, sd=sd)
        o = net(X)
        if name == "UNPIN":
            o, f = o
            y = torch.as_tensor(D.fam[i])
            l = L(o, S) + 0.25 * F.cross_entropy(f, y)
            acc = 0.99 * acc + 0.01 * float((f.argmax(1) == y).float().mean())
        else:
            l = L(o, S)
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        run = l.item() if run is None else 0.98 * run + 0.02 * l.item()
        if it % 250 == 249:
            log.append((it + 1, run))
            print(name, seed, it + 1, round(run, 3), round(acc, 3), round(time.time() - t0), flush=True)
    net.eval()
    torch.save(
        dict(
            sd=net.state_dict(),
            mu=mu,
            sdv=sd,
            log=log,
            sec=time.time() - t0,
            par=sum(p.numel() for p in net.parameters()),
        ),
        out,
    )
    return net


if __name__ == "__main__":
    torch.set_num_threads(1)
    os.makedirs(NETDIR, exist_ok=True)
    its = int(sys.argv[1])
    for job in sys.argv[2:]:
        n, sd = job.split(":")
        o = f"{NETDIR}/{n}_{sd}.pt"
        if not os.path.exists(o):
            train(n, int(sd), its, o)
