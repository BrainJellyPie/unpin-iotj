"""U-TAE trained for 2,000 more steps from its final weights with a new learning-rate cycle, applied to the 102 sequences"""

from common import *
import torch, torch.nn as nn
import networks, propose

STEPS = 2000
out = NETS / "UTAE_0_longer.pt"
if not out.exists():
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(1)
    d = torch.load(NETS / "UTAE_0.pt", weights_only=False)
    net = networks.NETS["UTAE"]()
    net.load_state_dict(d["sd"])
    net.train()
    rng, gen, data = np.random.default_rng(1), torch.Generator().manual_seed(1), networks.Data()
    opt = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=1e-3)
    for it in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = 1.5e-3 * min(1, it / 50 + 0.02) * (0.5 + 0.5 * np.cos(np.pi * it / STEPS))
        X, S, _ = data.batch("UTAE", rng, gen, 16, mu=d["mu"], sd=d["sdv"])
        loss = networks.heat_loss(net(X), S)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
    torch.save(dict(sd=net.eval().state_dict(), mu=d["mu"], sdv=d["sdv"]), out)
    torch.set_default_dtype(torch.float64)

nets, size, r = testset.networks(), json.load(open(RESULTS / "pixel_size_m.json")), []
for i in range(len(nets) * testset.PER):
    if list(drawing.RENDER)[((i * 7 + 11) % 24) % 8] in FIVE:
        f = testset.sequence(i, nets)
        h, off, _ = propose.heat("UTAE", f["X"], 0, "_longer")
        s = score(propose.peaks(h, off, compare.THR["UTAE:0"])[0], f["S"])
        r.append(dict(i=i, net=f["net"], f1=s["f1"], near=s["near"]))
error = np.median(np.concatenate([np.array(a["near"]) * size[a["net"]] for a in r]))
print(len(r), "sequences, F1 %.3f, median position error %.1f m" % (np.mean([a["f1"] for a in r]), error))
json.dump(r, open(path(".", "longer_training"), "w"))
