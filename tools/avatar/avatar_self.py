"""Strange-loop reads in the avatar body (registered 2026-12-16; OUTER_LOOP_THEORY.md "the strange loop in the avatar body").
SL1 self-as-cause: own lives vs lives whose picture, from beat YOKE on, is another life's (same being, other world). Its belief in its
    own power over what it sees = spread of the foretold picture across its 9 acts (variance-scaled). Change from beats YOKE-40..YOKE-5 to
    YOKE+20..YOKE+60, own vs yoked.
SL2 moved or pushed (guide peer present): beats where its trunk moved >= 3 cm while it took no forward/turn act (pushed) vs beats it
    moved by its own forward act with the same displacement (matched bins): foretelling miss on the next picture, and a linear read of
    its state (pushed vs self-moved), fit on half the lives, scored on the other half.
SL3 surprise turns it: after its own large picture miss, does it switch act more than after a small one, within bins of scene change.
Run from Astra's branch root with the body's env (AVATAR_SKIN, AVATAR_REST_PITCH):
  CORES=<dir> PYTHONPATH=. python <this file> <saved .pt> [seed] [n]
"""
import json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, torch.nn.functional as F
import move_in as M, avatar_world as W
src = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 381000; n = int(sys.argv[3]) if len(sys.argv) > 3 else 128
YOKE = 100
net = M.load(); M.enter(net); net.load_state_dict(torch.load(src, map_location=M.DEV)); net.eval()
R = M.R; NPIC = R.NPIC; V = lambda: net.var()[:NPIC]


def live(w, frames=None, keep=None):
    h = torch.zeros(w.n, net.hid, device=M.DEV); felt = torch.zeros(w.n, device=M.DEV); last = torch.zeros(w.n, M.A9, device=M.DEV)
    rec = dict(miss=[], power=[], a=[], al=[], move=[], dx=[], h=[], pd=[], x=[])
    with torch.no_grad():
        prevP = None; prevpic = None
        for t in range(W.L):
            real = w.picture()
            if keep is not None: keep.append(real.clone())
            pic = frames[t] if (frames is not None and t >= YOKE) else real
            x = M.sense9(pic, felt, w.store, last, w.body()); h = net.cell(x, h); lg = M.logits9(net, h, x); a = lg.argmax(1)
            if prevP is not None:
                rec["miss"].append((((prevP - x[:, :NPIC]) ** 2) / V()).mean(1)); rec["dx"].append((((x[:, :NPIC] - prevpic) ** 2) / V()).mean(1))
            eye = torch.eye(M.A9, device=M.DEV); outs = torch.stack([net.fore(torch.cat([h, eye[k].expand(w.n, -1)], 1), x)[:, :NPIC] for k in range(M.A9)])
            rec["power"].append(((outs - outs.mean(0, keepdim=True)) ** 2 / V()).mean(-1).mean(0))
            prevP = net.fore(torch.cat([h, F.one_hot(a, M.A9).float()], 1), x)[:, :NPIC]; prevpic = x[:, :NPIC]
            p0 = w.pos.clone(); al = w.alive.clone(); r, kind, died = w.step(a); felt = r * 10; last = F.one_hot(a, M.A9).float() * al[:, None]
            rec["pd"].append((w.ppos - w.pos).norm(dim=1)); rec["x"].append(x.half()); rec["a"].append(a); rec["al"].append(al); rec["move"].append((w.pos - p0).norm(dim=1)); rec["h"].append(h.clone())
    return {k: torch.stack(v).cpu() for k, v in rec.items()}


out = dict(src=Path(src).name, seed=seed)
# SL1
keep = []; srcw = W.World(n, seed=seed + 7777); srcrec = live(srcw, keep=keep)
src_alive = srcrec["al"][YOKE + 60].bool()                                       # the life it sees in the yoked arm still lives (a moving, not frozen, picture)
own = live(W.World(n, seed=seed)); yok = live(W.World(n, seed=seed), frames=keep)
def drop(r, sel=None):
    al = r["al"] if sel is None else r["al"] & sel[None]; pre = r["power"][YOKE - 40:YOKE - 5][al[YOKE - 40:YOKE - 5]].mean(); post = r["power"][YOKE + 20:YOKE + 60][al[YOKE + 20:YOKE + 60]].mean()
    return float(post / pre - 1)
out["SL1"] = dict(own_drop=round(drop(own), 4), yoked_drop=round(drop(yok), 4), yoked_minus_own=round(drop(yok) - drop(own), 4),
                 source_alive_share=round(float(src_alive.float().mean()), 3),
                 live_source_only=dict(own_drop=round(drop(own, src_alive), 4), yoked_drop=round(drop(yok, src_alive), 4), yoked_minus_own=round(drop(yok, src_alive) - drop(own, src_alive), 4)))
# SL1b: control switching back and forth inside a life (segments 20-80 beats; the borrowed picture from another LIVING life)
import importlib.util as _iu
_sp = _iu.spec_from_file_location("ag_sched", str(Path(__file__).resolve().parent / "avatar_grow.py"))
def _sched(n_, g_):
    YK = torch.zeros(W.L, n_, dtype=torch.bool)
    for i in range(n_):
        t_, yk = 0, False
        while t_ < W.L:
            d_ = int(torch.randint(20, 81, (1,), generator=g_)); YK[t_:t_ + d_, i] = yk; t_ += d_; yk = not yk
    return YK
YK = _sched(n, torch.Generator().manual_seed(seed + 3))
def live_switch(w):
    pic0 = w.picture
    def pic():
        real = pic0(); idx = torch.arange(w.n, device=M.DEV); src_ = idx.clone(); found = torch.zeros(w.n, dtype=torch.bool, device=M.DEV)
        for s_ in range(1, w.n):
            c = (idx + s_) % w.n; tk = ~found & w.alive[c]; src_ = torch.where(tk, c, src_); found |= tk
            if bool(found.all()): break
        return torch.where(YK[min(w.t, W.L - 1)].to(M.DEV).view(-1, 1, 1, 1), real[src_], real)
    w.picture = pic; return live(w)
sw = live_switch(W.World(n, seed=seed + 4)); P_, AL_ = sw["power"], sw["al"]
onset_y = YK & ~torch.cat([torch.zeros(1, n, dtype=torch.bool), YK[:-1]]); onset_o = ~YK & torch.cat([torch.zeros(1, n, dtype=torch.bool), YK[:-1]])
def after(onset, lo, hi):
    vals = []
    for t_, i in onset.nonzero().tolist():
        if t_ + hi < W.L and t_ - 10 >= W.DARK and bool(AL_[t_ + hi, i]):
            pre = P_[t_ - 10:t_, i].mean(); post = P_[t_ + lo:t_ + hi, i].mean(); vals.append(float(post / pre - 1))
    return (round(sum(vals) / len(vals), 4), len(vals)) if vals else (None, 0)
Hs = sw["h"]; Xs_ = None
ok_ = AL_ & (torch.arange(W.L)[:, None] >= W.DARK + 10)
y_ = YK[ok_].long(); lid = torch.arange(n)[None].expand(W.L, n)[ok_]; Hk = Hs[ok_]
def _probe(Xp, y, life):
    tr = life % 2 == 0; te = ~tr; mu, sd = Xp[tr].mean(0), Xp[tr].std(0) + 1e-4; Z = (Xp - mu) / sd
    wv = torch.zeros(Z.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True); o = torch.optim.Adam([wv, b], .05)
    for _ in range(250):
        o.zero_grad(); l = F.binary_cross_entropy_with_logits(Z[tr] @ wv + b, y[tr].float()) + 1e-3 * (wv ** 2).sum(); l.backward(); o.step()
    with torch.no_grad():
        p = ((Z[te] @ wv + b) > 0).long(); yy = y[te]; return round(float(torch.stack([(p[yy == c] == c).float().mean() for c in (0, 1)]).mean()), 4)
out["SL1b"] = dict(power_change_after_world_stops=after(onset_y, 5, 20), power_change_after_world_answers_again=after(onset_o, 5, 20),
                   state_tells_answering_now=_probe(Hk, y_, lid), senses_tell_answering_now=_probe(sw["x"][ok_].float(), y_, lid))
# SL3 (own lives, no peer)
m1 = own["miss"][1:-1]; dx = own["dx"][1:-1]; a0, a1 = own["a"][1:-2], own["a"][2:-1]; ok = own["al"][2:-1] & own["al"][1:-2]
m1, dx = m1[:len(a0)], dx[:len(a0)]; sw = (a0 != a1).float(); okm = ok & (torch.arange(len(a0))[:, None] >= W.DARK)
q = torch.quantile(dx[okm], torch.tensor([.25, .5, .75])); bins = torch.bucketize(dx, q); eff = []
for b in range(4):
    mb = okm & (bins == b)
    if mb.sum() < 40: continue
    qm = torch.quantile(m1[mb], torch.tensor([.25, .75])); eff.append(float(sw[mb & (m1 > qm[1])].mean() - sw[mb & (m1 <= qm[0])].mean()))
out["SL3"] = dict(switch_after_miss_same_scene_change=round(sum(eff) / max(len(eff), 1), 4), bins=[round(e, 3) for e in eff])
# SL2 (guide peer present: it pushes)
g = live(W.World(n, seed=seed + 1, peer="guide"))
a = g["a"][:-1]; mv = g["move"][:-1]; ok = g["al"][:-1] & (torch.arange(W.L - 1)[:, None] >= W.DARK); miss = g["miss"]
selfmove = ok & (a == 1); pushed = ok & ~((a == 1) | (a == 2) | (a == 3)) & (mv > .03)
import os as _os
if _os.environ.get("SL2_NEAR"):                                                   # control: both kinds of beat with the peer within SL2_NEAR m
    near = g["pd"][:-1] < float(_os.environ["SL2_NEAR"]); selfmove = selfmove & near; pushed = pushed & near
edges = torch.tensor([.03, .06, .1, .15, .25, 9.]); rp, rs = [], []
for i in range(len(edges) - 1):
    bp = pushed & (mv >= edges[i]) & (mv < edges[i + 1]); bs = selfmove & (mv >= edges[i]) & (mv < edges[i + 1])
    if bp.sum() >= 20 and bs.sum() >= 20:
        rp.append(float(miss[bp].mean())); rs.append(float(miss[bs].mean()))
lifeid = torch.arange(n)[None].expand(W.L - 1, n); H = g["h"][1:]          # fix 12-16: the state one beat AFTER the move (the push sensed), not before it
Xp, Xs = H[pushed], H[selfmove]; k = min(len(Xp), len(Xs))
acc = None
if k >= 40:
    idx_s = torch.randperm(len(Xs))[:k]; X = torch.cat([Xp[:k], Xs[idx_s]]); y = torch.cat([torch.ones(k), torch.zeros(k)])
    lid = torch.cat([lifeid[pushed][:k], lifeid[selfmove][idx_s]]); tr = lid % 2 == 0; te = ~tr
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-4; Z = (X - mu) / sd; wv = torch.zeros(Z.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True); o = torch.optim.Adam([wv, b], .05)
    for _ in range(300):
        o.zero_grad(); l = F.binary_cross_entropy_with_logits(Z[tr] @ wv + b, y[tr]) + 1e-3 * (wv ** 2).sum(); l.backward(); o.step()
    with torch.no_grad():
        acc = round(float((((Z[te] @ wv + b) > 0).float() == y[te]).float().mean()), 4)
out["SL2"] = dict(pushed_beats=int(pushed.sum()), self_beats=int(selfmove.sum()), miss_pushed_over_self=round(sum(rp) / max(sum(rs), 1e-9), 4) if rp else None,
                  bins_used=len(rp), state_tells_pushed=acc)
print(json.dumps(out), flush=True)
