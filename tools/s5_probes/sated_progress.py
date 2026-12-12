import sys, copy, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O
# Observation only (nothing is saved, nothing is a bar): a COPY of a being lives sated lives (its store held full on every beat:
# no need presses, nothing it does changes its body) and goes on learning to foretell its next senses as it always has
# (its own loss; reward plays no part). Four numbers of its picture are replaced by pure noise.
# Logged per 10 updates: its miss on the noise, on the rest of the picture, on its own last act; beside each the miss of
# "the next is the same as now"; how much it acts and goes forward; touches. Question: is there progress of learning anywhere
# it can reach, none on the noise, and does the progress fade?
DEV = RC.DEV; n = 256; UPD = int(sys.argv[2]) if len(sys.argv) > 2 else 150; NOISE = [3 * 40 + 20 + i for i in range(4)]   # four neighbouring numbers of the pooled picture, below the banner rows
NPIC = RC.FELT; REST = [i for i in range(NPIC) if i not in NOISE]
net = copy.deepcopy(RC.being(sys.argv[1])); RC.set_cond(SC.CONDS["home"]); net.train()
opt = torch.optim.Adam([p for k, p in net.named_parameters() if not k.startswith("far")], 1e-3)
sense0 = net.sense; gn = torch.Generator(device=DEV).manual_seed(29121)


def sense(img, felt, store, last):
    x = sense0(img, felt, store, last); x = x.clone(); x[:, NOISE] = torch.rand(len(x), len(NOISE), generator=gn, device=DEV); return x


net.sense = sense; g = torch.Generator(device=DEV).manual_seed(29122); acc = None
for u in range(UPD + 1):
    R = RC.make("carry", n, g); RC.place_free(R, g); R.store[:] = 1.
    X, H, A_ = [], [], []; st = dict(mov=0., fwd=0., tch=0.)

    def beat(b):
        X.append(b.x); H.append(b.h); A_.append(b.a)
        if b.t >= RC.SHOW: st["mov"] += float((b.a != 0).float().mean()); st["fwd"] += float((b.a == 1).float().mean())
        st["tch"] += float((b.kind >= 0).float().mean()); R.store[R.alive] = 1.

    RC.roll(net, R, grad=True, beat=beat)
    X = torch.stack(X); H = torch.stack(H); A1 = F.one_hot(torch.stack(A_), RC.ACTS).float()
    P = net.fore(torch.cat([H[:-1], A1[:-1]], -1), X[:-1]); tg = X[1:].detach(); raw = (P - tg) ** 2; cp = (X[:-1].detach() - tg) ** 2
    e_ = raw / net.var()
    loss = ((e_[..., :NPIC].sum(-1) + e_[..., RC.STORE + 1:].sum(-1)) / (NPIC + RC.ACTS) + e_[..., RC.FELT:RC.STORE + 1].mean(-1)).mean()
    with torch.no_grad():                                                                  # step 0 of M-1 (12-12): score each number against knowing only its own mean in this batch - s = max(0, 1 - miss / variance)
        ec = raw.detach().mean((0, 1)); vc = tg.var((0, 1)).clamp(min=1e-8); sc = (1 - ec / vc).clamp(min=0)
    row = torch.tensor([float(sc[NOISE].mean()), float(sc[REST].mean()), float(sc[NOISE].max()), float(raw.detach()[..., NOISE].mean()), float(cp[..., NOISE].mean()), float(raw[..., REST].mean()), float(cp[..., REST].mean()), float(raw[..., RC.STORE + 1:].mean()), float(cp[..., RC.STORE + 1:].mean()),
                        st["mov"] / (O.L - RC.SHOW), st["fwd"] / (O.L - RC.SHOW), st["tch"]])
    acc = row if acc is None or u % 10 == 1 else acc + row
    if u % 10 == 0:
        r = acc / (1 if u == 0 else 10)
        r, sk = r[3:], r[:3]
        print(f"{sys.argv[1][5:-3]} sated | updates {max(u - 9, 0)}-{u} | SCORE against its own mean: noise {sk[0]:.4f} (largest of the four {sk[2]:.4f}), rest of the picture {sk[1]:.4f} | miss on the noise {r[0]:.4f} (same-as-now {r[1]:.4f}; knowing only its mean .0833) | rest of the picture {r[2]:.5f} (same-as-now {r[3]:.5f}) | its own last act {r[4]:.4f} (same-as-now {r[5]:.4f}) | acts at all {r[6]:.2f}, goes forward {r[7]:.2f} | touches a life {r[8]:.2f}", flush=True)
    if u < UPD:
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
