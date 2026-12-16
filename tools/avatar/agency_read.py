"""Does its own foretelling already compute "how much my act matters now"? A read, no new part (2026-12-16).
Its foretelling of the next picture is asked twice each beat: with the act it took, and with no act named (all-zero act input - the
same network, nothing added). agency = miss(no act) - miss(own act), variance-scaled. In its own lives the world answers its acts; in
yoked lives (picture from another LIVING life, from beat 100 on) it does not. If its own foretelling holds the comparator, agency is
positive where the world answers and falls toward zero where it does not.
Run from Astra's branch root with the body's env: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt> [seed] [n]
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, torch.nn.functional as F
import move_in as M, avatar_world as W
src = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 391000; n = int(sys.argv[3]) if len(sys.argv) > 3 else 128
YOKE = 100
net = M.load(); M.enter(net); net.load_state_dict(torch.load(src, map_location=M.DEV)); net.eval(); NPIC = M.R.NPIC


def life(yoked):
    w = W.World(n, seed=seed); pic0 = w.picture
    if yoked:
        def pic():
            real = pic0(); idx = torch.arange(n, device=M.DEV); s_ = idx.clone(); f_ = torch.zeros(n, dtype=torch.bool, device=M.DEV)
            for k in range(1, n):
                c = (idx + k) % n; tk = ~f_ & w.alive[c]; s_ = torch.where(tk, c, s_); f_ |= tk
                if bool(f_.all()): break
            return torch.where(torch.tensor(w.t >= YOKE, device=M.DEV), real[s_], real)
        w.picture = pic
    ag, al, hs, xs, acts = [], [], [], [], []; prev = {}
    def beat(b):
        acts.append(torch.where(b.al, b.a, torch.full_like(b.a, -1)).cpu())
        if prev:
            v = net.var()[:NPIC]
            m_act = ((prev["pa"] - b.x[:, :NPIC]) ** 2 / v).mean(1); m_no = ((prev["p0"] - b.x[:, :NPIC]) ** 2 / v).mean(1)
            ag.append((m_no - m_act).cpu()); al.append((b.al & prev["al"]).cpu()); hs.append(prev["h"].cpu()); xs.append(prev["x"].half().cpu())
        with torch.no_grad():
            prev.update(pa=net.fore(torch.cat([b.h, F.one_hot(b.a, M.A9).float()], 1), b.x)[:, :NPIC],
                        p0=net.fore(torch.cat([b.h, torch.zeros(n, M.A9, device=M.DEV)], 1), b.x)[:, :NPIC], al=b.al, h=b.h.clone(), x=b.x.clone())
    with torch.no_grad():
        M.roll(net, w, beat=beat)
    LAST["yoked" if yoked else "own"] = dict(h=torch.stack(hs), x=torch.stack(xs), al=torch.stack(al), acts=torch.stack(acts))
    return torch.stack(ag), torch.stack(al)


LAST = {}


out = dict(src=Path(src).name)
for nm, yk in (("own", False), ("yoked", True)):
    A, AL = life(yk)
    pre = A[W.DARK + 20:YOKE - 1][AL[W.DARK + 20:YOKE - 1]].mean(); post = A[YOKE + 10:YOKE + 80][AL[YOKE + 10:YOKE + 80]].mean()
    out[nm] = dict(agency_before_100=round(float(pre), 4), agency_after_100=round(float(post), 4))
# is "the world answers my acts now" held in its state? yoked life, beats 40-99 (answering) vs 110-170 (not), state vs senses
def split(nm):
    Hy, Xy, okb = LAST[nm]["h"], LAST[nm]["x"].float(), LAST[nm]["al"]; T_ = Hy.shape[0]
    sel = torch.zeros_like(okb); sel[40:99] = True; sel[110:170] = True; sel &= okb
    y = (torch.arange(T_)[:, None].expand(T_, n) < YOKE)[sel].long(); lid = torch.arange(n)[None].expand(T_, n)[sel]
    return Hy[sel], Xy[sel], y, lid
def probe(Z, y, life):
    tr = life % 2 == 0; te = ~tr; mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-4; Z = (Z - mu) / sd
    wv = torch.zeros(Z.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True); o = torch.optim.Adam([wv, b], .05)
    for _ in range(250):
        o.zero_grad(); l = F.binary_cross_entropy_with_logits(Z[tr] @ wv + b, y[tr].float()) + 1e-3 * (wv ** 2).sum(); l.backward(); o.step()
    with torch.no_grad():
        p = ((Z[te] @ wv + b) > 0).long(); yy = y[te]; return round(float(torch.stack([(p[yy == c] == c).float().mean() for c in (0, 1)]).mean()), 4)
Hs_, Xs_, y, lid = split("yoked"); Ho, Xo, yo, lo = split("own")
out["answering_now"] = dict(state=probe(Hs_, y, lid), senses=probe(Xs_, y, lid), time_control_own_lives_state=probe(Ho, yo, lo), time_control_own_lives_senses=probe(Xo, yo, lo))
# extinction burst (infant criterion, Lewis 1990 / Zaadnoordijk 2018): act switching right after the world stops answering
def burst(nm):
    A_ = LAST[nm]["acts"]; sw = (A_[1:] != A_[:-1]) & (A_[1:] >= 0) & (A_[:-1] >= 0)
    return float(sw[YOKE:YOKE + 20].float().mean() - sw[YOKE - 20:YOKE].float().mean())
out["burst_yoked_minus_own"] = round(burst("yoked") - burst("own"), 4)
out["drop_yoked_minus_own"] = round((out["yoked"]["agency_after_100"] - out["yoked"]["agency_before_100"]) - (out["own"]["agency_after_100"] - out["own"]["agency_before_100"]), 4)
print(json.dumps(out), flush=True)
