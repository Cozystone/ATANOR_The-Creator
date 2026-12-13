"""The price of a record by thing (12-16; price first, nothing built, nothing grown).
If the being had, beside what it has, a plain record - "the last time I pressed something that looked like THIS, it felt so" -
how much better would that foretell what a press gives than its own near foretelling does?
Own lives with nothing told, own acts (the lives of rung7.py: in half, at the second feeding touch, OLD stops and NEW feeds).
At every own press that touches a thing: the picture before it (its own senses), what it foretold for that `do`, what it felt.
The record (computed here, by hand, from those same senses; no kind is given to it):
  key   = the picture minus the mean picture of all presses so far (over all lives: "what is always there")
  write = at every touching press, [key, felt]
  read  = at a press, the felt of the LATEST earlier press of this life whose key is like this one (cosine over 0); none -> no say
Compared at every press that has such an earlier press:  its own foretelling / the record / a record that knows the kind (ceiling)
against what was really felt (mean squared miss; and how often the sign of "fed or not" is right), in changed lives after the
change, and in unchanged lives.
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/price_record.py core_x.pt [...]
"""
import sys, torch
import torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O

DEV = RC.DEV; n = 4096; K = O.K; M = 32; LEFT = 80

for core in sys.argv[1:]:
    net = RC.being(core); nm = core[5:-3]
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(42401); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    gp = torch.Generator(device=DEV).manual_seed(42403); ar = torch.arange(n, device=DEV)
    old = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); new = 3 - old - hk
    coin = torch.rand(n, generator=gp, device=DEV) < .5
    nf = torch.zeros(n, dtype=torch.long, device=DEV); at = torch.zeros(n, dtype=torch.bool, device=DEV)
    KEY = torch.zeros(n, M, RC.NPIC, device=DEV); FE = torch.zeros(n, M, device=DEV); KD = torch.full((n, M), -1, dtype=torch.long, device=DEV); cnt = torch.zeros(n, dtype=torch.long, device=DEV)
    mu = torch.zeros(RC.NPIC, device=DEV); nmu = [0.]
    HU = torch.zeros(n, M, dtype=torch.bool, device=DEV)
    rows = []                                                                               # per press: group, own foretelling, record, ceiling, felt, has-record

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW) & (b.a == 4)
        if not hit.any(): return
        k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001); pic = b.x[:, :RC.NPIC]
        with torch.no_grad():
            p = net.fore(torch.cat([b.h, F.one_hot(b.a, RC.ACTS).float()], 1), b.x)[:, RC.FELT]
        i = ar[hit]; q = F.normalize(pic[i] - mu, dim=1)
        kk = F.normalize(KEY[i] - mu, dim=2); c = torch.einsum("nk,nmk->nm", q, kk); valid = torch.arange(M, device=DEV)[None] < cnt[i][:, None]
        like = valid & (c > 0); pos = torch.where(like, torch.arange(M, device=DEV)[None].expand_as(c), torch.full_like(c, -1, dtype=torch.long)).max(1).values
        has = pos >= 0; rec = FE[i, pos.clamp(min=0)]
        same = valid & (KD[i] == k[i][:, None]); pos2 = torch.where(same, torch.arange(M, device=DEV)[None].expand_as(c), torch.full_like(c, -1, dtype=torch.long)).max(1).values
        has2 = pos2 >= 0; ceil = FE[i, pos2.clamp(min=0)]
        hungry = b.x[i, RC.STORE] < .9                                                           # the store it sensed before the press: under .9 a feed is felt, so a miss there MEANS something
        ok3 = valid & (KD[i] == k[i][:, None]) & HU[i]; pos3 = torch.where(ok3, torch.arange(M, device=DEV)[None].expand_as(c), torch.full_like(c, -1, dtype=torch.long)).max(1).values; has3 = pos3 >= 0; ceil3 = FE[i, pos3.clamp(min=0)]
        grp = torch.where(at[i] & coin[i], 1, torch.where(at[i] & ~coin[i], 2, 0))               # 1 changed life after the change, 2 unchanged life after the same moment, 0 before
        rows.append(torch.stack([grp.float(), p[i], rec, ceil, b.felt[i], has.float(), has2.float(), (KD[i, pos.clamp(min=0)] == k[i]).float(), hungry.float(), has3.float(), ceil3], 1))
        j = cnt[i].clamp(max=M - 1); KEY[i, j] = pic[i]; FE[i, j] = b.felt[i]; KD[i, j] = k[i]; HU[i, j] = hungry; cnt[i] = (cnt[i] + 1).clamp(max=M)
        mu.mul_(nmu[0] / (nmu[0] + len(i))).add_(pic[i].sum(0) / (nmu[0] + len(i))); nmu[0] += len(i)
        nf[fed & ~at] += 1
        go = fed & ~at & (nf == 2) & (b.t < RC.L - LEFT)
        if go.any():
            at[go] = True; ch = go & coin; ii = ar[ch]; R.val[ii, old[ch]] = 0.; R.val[ii, new[ch]] = O.GAIN

    RC.roll(net, R, beat=beat)
    T = torch.cat(rows)
    for gi, gname in ((1, "changed lives, after the change"), (2, "unchanged lives, same stretch "), (0, "before the moment               ")):
        m = (T[:, 0] == gi) & (T[:, 5] > 0); t = T[m]
        if len(t) == 0: continue
        mse = lambda col: float(((t[:, col] - t[:, 4]) ** 2).mean()); sg = lambda col: float(((t[:, col] > .5) == (t[:, 4] > .5)).float().mean())
        allp = int((T[:, 0] == gi).sum())
        print(f"{nm} | {gname} | {len(t)} presses with an earlier like press (of {allp}) | mean squared miss: its own foretelling {mse(1):.2f}, the record {mse(2):.2f}, a record that knows the kind {mse(3):.2f}"
              f" | 'fed or not' right: own {sg(1):.2f}, record {sg(2):.2f}, by kind {sg(3):.2f} | the record's like press was the same kind in {float(t[:, 7].mean()):.2f}", flush=True)
        m3 = (T[:, 0] == gi) & (T[:, 8] > 0) & (T[:, 9] > 0); t3 = T[m3]
        if len(t3):
            s3 = lambda col: float(((t3[:, col] > .5) == (t3[:, 4] > .5)).float().mean())
            print(f"{nm} | {gname} | presses made HUNGRY (store under .9) with an earlier hungry press of that kind ({len(t3)}): 'fed or not' right - its own foretelling {s3(1):.2f}, the latest hungry outcome of that kind {s3(10):.2f} | squared miss own {float(((t3[:, 1] - t3[:, 4]) ** 2).mean()):.2f}, record {float(((t3[:, 10] - t3[:, 4]) ** 2).mean()):.2f}", flush=True)
