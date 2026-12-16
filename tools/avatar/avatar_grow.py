"""The being moves into avatar v0 and lives on by its own rule (registered 2026-12-16). No peer.
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. python <this file> <seed> <updates> [--n 128] [--peer none|knower|guide]
Every --log updates: its own best acts on fresh lives (seed 380000): alive, meals, share of each act; saved beside the log."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import move_in as M, avatar_world as W
ap = argparse.ArgumentParser(); ap.add_argument("seed", type=int); ap.add_argument("updates", type=int); ap.add_argument("--n", type=int, default=128)
ap.add_argument("--log", type=int, default=50); ap.add_argument("--peer", default="none"); ap.add_argument("--read_n", type=int, default=128)
ap.add_argument("--imagine", type=int, default=0, help="choose by imagination K beats ahead (tools/avatar/imagine_choose.py's rule) while living AND in the reads; learning rule unchanged")
ap.add_argument("--yoke", type=float, default=0., help="share of lives in which, from a beat in 100-200 on, what it SEES is another life's picture (same batch, same moment) - its body senses still answer its acts")
ap.add_argument("--switch", type=float, default=0., help="share of lives whose picture switches back and forth (segments 20-80 beats) between answering its acts and another LIVING life's picture")
ap.add_argument("--babble", type=float, default=0., help="motor babbling while growing: on this share of beats its body makes a spontaneous act (uniform over its 9) instead of the chosen one; reads are without it")
ap.add_argument("--hold", type=int, default=1, help="a spontaneous act lasts this many beats (movements last)")
ap.add_argument("--src", default="", help="go on from this saved being (after entry); a fresh optimiser"); ap.add_argument("--start", type=int, default=0, help="update count it has already lived (names the log rows and the life seeds)"); ap.add_argument("--tag", default="")
a = ap.parse_args()
OUT = Path("D:/ATANOR-experiments/2026-09-19/developmental-research/tools/bench/results") / f"avatar_{a.peer}{'_rest' + str(int(W.REST_PITCH)) if W.REST_PITCH else ''}{'_skin' if W.SKIN else ''}{'_miss' if W.MISS else ''}{'_agency' if W.AGENCY else ''}{'_' + a.tag if a.tag else ''}{'_yoke' + str(a.yoke) if a.yoke else ''}{'_imag' + str(a.imagine) + 's' if a.imagine else ''}{'_switch' + str(a.switch) if a.switch else ''}{'_babble' + str(a.babble) + ('h' + str(a.hold) if a.hold > 1 else '') if a.babble else ''}{'_ahead' + str(M.K5) if M.K5 else ''}_{a.seed}"   # skin runs never overwrite a 6-sense checkpoint
net = M.load(); M.enter(net)
import torch.nn.functional as F_


SAMPLE_IMAG = False


def live_babble(w, p_, g_):
    """As M.live (first half of the lives sampled from its own worths), but on a share p_ of beats the body moves by itself (infants'
    spontaneous movements); what it did - not what it chose - is what its senses and its learning see."""
    X, A, Fe, AL = [], [], [], []; k = w.n // 2; st = {}
    def act(t, lg, x, h):
        a_ = lg.argmax(1)
        a_[:k] = torch.multinomial(torch.softmax(lg[:k] / net.msq2.sqrt().clamp(min=1e-3), 1), 1, generator=g_)[:, 0]
        if t % a.hold == 0:                                                           # a spontaneous movement begins (or not) and lasts a.hold beats
            st["sp"] = torch.rand(w.n, generator=g_, device=M.DEV) < p_; st["act"] = torch.randint(0, M.A9, (w.n,), generator=g_, device=M.DEV)
        return torch.where(st["sp"], st["act"], a_)
    M.roll(net, w, act=act, beat=lambda b: (X.append(b.x), A.append(b.a), Fe.append(b.felt), AL.append(b.al)))
    return dict(X=torch.stack(X), A=torch.stack(A), F=torch.stack(Fe), AL=torch.stack(AL))


def switch_schedule(n, share, g):
    """[L, n] bool: True = this beat its picture is another life's. In `share` of the lives, segments of 20-80 beats alternate, starting
    answering; the rest always answer."""
    YK = torch.zeros(W.L, n, dtype=torch.bool, device=M.DEV); on = torch.rand(n, generator=g, device=M.DEV) < share
    for i in on.nonzero()[:, 0].tolist():
        t, yoked = 0, False
        while t < W.L:
            d = int(torch.randint(20, 81, (1,), generator=g, device=M.DEV)); YK[t:t + d, i] = yoked; t += d; yoked = not yoked
    return YK


def living_source(w):
    """For each life, the next OTHER life that is still alive (so a borrowed picture moves, never frozen); itself if none."""
    n = w.n; idx = torch.arange(n, device=M.DEV); out = idx.clone(); found = torch.zeros(n, dtype=torch.bool, device=M.DEV)
    for s_ in range(1, n):
        cand = (idx + s_) % n; take = ~found & w.alive[cand]; out = torch.where(take, cand, out); found |= take
        if bool(found.all()): break
    return out


def imagine_act(K):
    def act(t, lg, x, h):
        n_ = h.shape[0]; hh = h.repeat_interleave(M.A9, 0); xx = x.repeat_interleave(M.A9, 0); a_ = torch.arange(M.A9, device=M.DEV).repeat(n_)
        worth = torch.zeros(n_ * M.A9, device=M.DEV)
        with torch.no_grad():
            for k in range(K):
                p = net.fore(torch.cat([hh, F_.one_hot(a_, M.A9).float()], 1), xx); worth += (M.R.FADE ** k) * p[:, M.R.FELT]
                xx = p; hh = net.cell(xx, hh); a_ = M.logits9(net, hh, xx).argmax(1)
            worth += (M.R.FADE ** K) * M.logits9(net, hh, xx).max(1).values
        W_ = worth.view(n_, M.A9); a_ = W_.argmax(1)
        if SAMPLE_IMAG:                                                                  # as live() samples: the first half of the lives draw from its imagined worth,
            k_ = n_ // 2                                                                 # as sharply as its far head has been right (its own msq2)
            a_[:k_] = torch.multinomial(torch.softmax(W_[:k_] / net.msq2.sqrt().clamp(min=1e-3), 1), 1)[:, 0]
        return a_
    return act


def live_imagined(w, K):
    global SAMPLE_IMAG
    SAMPLE_IMAG = True; X, A, Fe, AL = [], [], [], []
    M.roll(net, w, act=imagine_act(K), beat=lambda b: (X.append(b.x), A.append(b.a), Fe.append(b.felt), AL.append(b.al)))
    SAMPLE_IMAG = False


def switch_schedule(n, share, g):
    """[L, n] bool: True = this beat its picture is another life's. In `share` of the lives, segments of 20-80 beats alternate, starting
    answering; the rest always answer."""
    YK = torch.zeros(W.L, n, dtype=torch.bool, device=M.DEV); on = torch.rand(n, generator=g, device=M.DEV) < share
    for i in on.nonzero()[:, 0].tolist():
        t, yoked = 0, False
        while t < W.L:
            d = int(torch.randint(20, 81, (1,), generator=g, device=M.DEV)); YK[t:t + d, i] = yoked; t += d; yoked = not yoked
    return YK


def living_source(w):
    """For each life, the next OTHER life that is still alive (so a borrowed picture moves, never frozen)."""
    n = w.n; alive = w.alive; idx = torch.arange(n, device=M.DEV); out = (idx + 1) % n
    for s_ in range(1, n):
        cand = (idx + s_) % n; take = alive[cand] & ~(out != (idx + 1) % n) if False else alive[cand]
        out = torch.where(~alive[out] & take, cand, out)
    return out
    return dict(X=torch.stack(X), A=torch.stack(A), F=torch.stack(Fe), AL=torch.stack(AL))
if a.src: net.load_state_dict(torch.load(a.src, map_location=M.DEV), strict=False)
M.add_ahead(net)
opt = M.optim(net); g = torch.Generator(device=M.DEV).manual_seed(a.seed); torch.manual_seed(a.seed)


def read(u, o=None):
    net.eval(); w = W.World(a.read_n, seed=380000); acts = []; meals = torch.zeros(a.read_n, device=M.DEV)
    def beat(b):
        acts.append(torch.where(b.al, b.a, torch.full_like(b.a, -1)).cpu()); meals.add_((b.felt > 0).float())
    M.roll(net, w, act=imagine_act(a.imagine) if a.imagine else None, beat=beat); A = torch.stack(acts); lived = A >= 0
    new_w = float(sum(p_.abs().sum() for n_, p_ in net.named_parameters() if n_ in ("cell.weight_ih",)) ) 
    row = dict(update=u, alive=round(float(w.alive.float().mean()), 4), meals=round(float(meals.mean()), 3),
               acts=[round(float((A[lived] == k).float().mean()), 3) for k in range(9)], **(o or {}))
    print(json.dumps(row), flush=True); torch.save(net.state_dict(), str(OUT) + ".pt")


read(a.start)
for u in range(a.start + 1, a.start + a.updates + 1):
    net.train(); w = W.World(a.n, seed=a.seed * 100003 + u, peer=a.peer)
    if a.switch:
        gs = torch.Generator(device=M.DEV).manual_seed(a.seed * 11 + u); YK = switch_schedule(a.n, a.switch, gs); pic0 = w.picture
        def switched(pic0=pic0, YK=YK, w=w):
            real = pic0(); src_ = living_source(w); t_ = min(w.t, W.L - 1)
            return torch.where(YK[t_].view(-1, 1, 1, 1), real[src_], real)
        w.picture = switched
    if a.yoke:
        gy = torch.Generator(device=M.DEV).manual_seed(a.seed * 7 + u)
        on = torch.where(torch.rand(a.n, generator=gy, device=M.DEV) < a.yoke, torch.randint(100, 200, (a.n,), generator=gy, device=M.DEV), torch.full((a.n,), 10 ** 6, device=M.DEV))
        perm = torch.roll(torch.arange(a.n, device=M.DEV), 1); pic0 = w.picture
        def yoked(pic0=pic0, on=on, perm=perm, w=w):
            real = pic0(); return torch.where((w.t >= on).view(-1, 1, 1, 1), real[perm], real)
        w.picture = yoked
    o = M.grow_step(net, opt, live_imagined(w, a.imagine) if a.imagine else (live_babble(w, a.babble, g) if a.babble else M.live(net, w, g)))
    if u % a.log == 0 or u == a.start + a.updates:
        read(u, {k: round(v, 4) for k, v in o.items() if isinstance(v, float)})
