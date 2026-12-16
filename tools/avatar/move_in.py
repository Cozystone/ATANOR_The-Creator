"""Avatar v0: the room core moves into the physical body (avatar_world.World). Nothing about behaviour is wired.

enter(net) widens a loaded RoomCore for 9 acts and 6 more senses; EVERY new weight starts at zero, so at entry it computes
exactly what it did for its old five acts and old senses.
  senses (497): [480 picture, felt, store, 5 old last-act | 4 new last-act, 6 body (neck yaw, neck pitch, 4 touch)]
  (AVATAR_SKIN=1: 13 body senses - neck yaw, neck pitch, 9 pressure, living, hand - so 504 senses and +17 / +17 instead of +10)
  widened: cell input (+10 columns), pre act input (+4 columns), pre output (+10 rows), prex (+10 columns),
           far act input (+4 columns), m1 (+10 zeros), m2 (+10 ones)
logits9 = RoomCore.logits (foretold felt + far head; phase a: over its own rms miss) over 9 acts.
roll    = one life in the body.   live = a life recorded for learning.   grow_step = the being's own learning rule on it.
Run from the being's checkout with PYTHONPATH=. and CORES set."""
import os, sys
from pathlib import Path
os.environ.update(S5_PRESSALL="1", S5_UNTOLD="1", S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1"); os.environ.pop("S5_ECHO", None)
sys.path.insert(0, os.getcwd()); sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn as nn
import torch.nn.functional as F
from tools import s5_room_core as R
R.set_cond(R.HOME)
R.STREAMS = True; R.SAMPLE = True; R.ASIS = 1.; R.BOOT = True; R.LAM = 1; R.FARSTEPS = 8        # core 28422's own learning switches
import avatar_world as W

DEV = R.DEV; A0, A9, NB = R.ACTS, W.ACTS, W.NB          # NB body senses: 6 as built, 13 with AVATAR_SKIN=1 (skin v1)
NX0 = R.NX; NX9 = NX0 + (A9 - A0) + NB
LAST = slice(R.STORE + 1, R.STORE + 1 + A9)        # the 9 last-act channels (old 5, then new 4: they lie side by side)
BODY = slice(R.STORE + 1 + A9, NX9)                # the 6 new body senses


def load(name="core_t7mb_128_28422.pt"):
    return R.being(Path(os.environ["CORES"]) / name)


@torch.no_grad()
def _pad(lin, cols=0, rows=0):
    """The same Linear with `cols` more inputs and `rows` more outputs, all new weights (and biases) zero."""
    new = nn.Linear(lin.in_features + cols, lin.out_features + rows, bias=lin.bias is not None).to(lin.weight.device)
    new.weight.zero_(); new.weight[:lin.out_features, :lin.in_features] = lin.weight
    if lin.bias is not None:
        new.bias.zero_(); new.bias[:lin.out_features] = lin.bias
    return new


@torch.no_grad()
def enter(net):
    """Widen the being in place for the avatar body. Plain phase-a/b cores only (no outcome far head, fast share or recall)."""
    assert net.fo == 0 and net.fs == 0 and net.s6 == 0 and not hasattr(net, "wk") and net.cell.weight_ih.shape[1] == NX0
    k = NX9 - NX0; da = A9 - A0; dev = net.m1.device
    c = nn.GRUCell(NX9, net.hid).to(dev); c.weight_ih.zero_(); c.weight_ih[:, :NX0] = net.cell.weight_ih
    c.weight_hh.copy_(net.cell.weight_hh); c.bias_ih.copy_(net.cell.bias_ih); c.bias_hh.copy_(net.cell.bias_hh); net.cell = c
    net.pre[0] = _pad(net.pre[0], cols=da); net.pre[2] = _pad(net.pre[2], rows=k); net.far[0] = _pad(net.far[0], cols=da); net.prex = _pad(net.prex, cols=k)
    net.m1 = torch.cat([net.m1, torch.zeros(k, device=dev)]); net.m2 = torch.cat([net.m2, torch.ones(k, device=dev)])
    return net


K5 = int(os.environ.get("AVATAR_AHEAD", "0"))      # H2a (12-16): it also foretells its senses K5 beats ahead from [state, act now] (0 = off)


def add_ahead(net):
    """A second foretelling head for K5 beats ahead (new weights, not used for choice). Call after loading, before optim."""
    if K5 and not hasattr(net, "pre5"):
        net.pre5 = nn.Sequential(nn.Linear(net.hid + A9, 128), nn.Tanh(), nn.Linear(128, NX9)).to(net.m1.device)
    return net


def optim(net, lr=1e-3):
    """Its optimisers, made after entering (so the new weights are in them): the whole being, and the far head alone."""
    net.opt_far = torch.optim.Adam(net.far.parameters(), lr); return torch.optim.Adam(net.parameters(), lr)


def sense9(pic, felt, store, last, body):
    return torch.cat([F.avg_pool2d(pic, 4).flatten(1), felt[:, None], store[:, None], last, body], 1)


def logits9(net, h, x=None):
    """For each of the 9 acts: the felt it foretells for the next beat + what its far head foretells beyond (RoomCore.logits). No gradient."""
    n = h.shape[0]
    with torch.no_grad():
        ha = torch.cat([h[:, None].expand(-1, A9, -1), torch.eye(A9, device=h.device)[None].expand(n, -1, -1)], 2)
        xe = None if x is None else x[:, None].expand(-1, A9, -1); near = net.fore(ha, xe)[..., R.FELT]
        return near + net.judge(ha, xe) if net.phb > 0 else near / net.msq.sqrt().clamp(min=1e-3)


def roll(net, world, act=None, beat=None, grad=False):
    """One life of a batch of avatar bodies: picture + body senses -> cell -> its sum per act -> the act -> physics -> felt.
    act(t, lg, x, h) -> [n] acts (default: its own best). beat(R.Beat) is called after each beat. Returns the world."""
    n = world.n; h = torch.zeros(n, net.hid, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, A9, device=DEV); prevP = None
    with torch.set_grad_enabled(grad):
        for t in range(W.L):
            x = sense9(world.picture(), felt, world.store, last, world.body())
            if W.MISS:                                                                  # its own miss on this beat, per stream, felt on the next beat
                pass
            if W.MISS:
                with torch.no_grad():
                    if prevP is not None:
                        e = (prevP - x) ** 2 / net.var(); nb0 = NB - 3
                        world.miss_sense = torch.log1p(torch.stack([e[:, :R.NPIC].mean(1), e[:, R.FELT:R.STORE + 1].mean(1), e[:, BODY][:, :nb0].mean(1)], 1))
            if W.AGENCY:                                                                # its own model asked with and without its act: how much its act mattered
                with torch.no_grad():
                    if prevP is not None:
                        v = net.var()[:R.NPIC]
                        gain = (((prev0[:, :R.NPIC] - x[:, :R.NPIC]) ** 2) / v).mean(1) - (((prevP[:, :R.NPIC] - x[:, :R.NPIC]) ** 2) / v).mean(1)
                        world.agency_sense = torch.tanh(gain * 20)[:, None]
            h = net.cell(x, h); lg = logits9(net, h, x)
            a = lg.argmax(1) if act is None else act(t, lg, x, h)
            if W.MISS or W.AGENCY:
                with torch.no_grad():
                    prevP = net.fore(torch.cat([h, F.one_hot(a, A9).float()], 1), x)
                    if W.AGENCY: prev0 = net.fore(torch.cat([h, torch.zeros_like(F.one_hot(a, A9).float())], 1), x)
            al = world.alive.clone(); r, kind, died = world.step(a); felt = r * 10
            last = F.one_hot(a, A9).float() * al[:, None]
            if beat is not None:
                beat(R.Beat(t=t, x=x, h=h, lg=lg, a=a, al=al, d=None, r=r, kind=kind, died=died, felt=felt, last=last))
    return world


def live(net, world, g=None, sample=.5):
    """A batch of lives lived for learning (no gradient; grow_step recomputes the states). The first `sample` share of the lives
    draw their acts as live() does with SAMPLE (softmax of its sum over its far head's own rms miss); the rest take their best."""
    X, A, Fe, AL = [], [], [], []; k = int(sample * world.n)

    def act(t, lg, x, h):
        a = lg.argmax(1)
        if k:
            a[:k] = torch.multinomial(torch.softmax(lg[:k] / net.msq2.sqrt().clamp(min=1e-3), 1), 1, generator=g)[:, 0]
        return a
    roll(net, world, act=act, beat=lambda b: (X.append(b.x), A.append(b.a), Fe.append(b.felt), AL.append(b.al)))
    return dict(X=torch.stack(X), A=torch.stack(A), F=torch.stack(Fe), AL=torch.stack(AL))


def grow_step(net, opt, lives, farsteps=R.FARSTEPS):
    """The being's own rule (s5_room_core.live lines 465-532 with STREAMS, BOOT, LAM = 1) on a lived batch: foretell the next senses
    in two streams, each channel over its own running variance - outside (picture + the 9 last-act channels) and body (felt, store,
    the 6 body senses); the far head (state detached) learns the lived faded sum of felt beyond the next beat; then the far head
    alone goes over the same lives `farsteps` more times. Needs net.opt_far (see optim)."""
    X, A, rs, al = lives["X"], lives["A"], lives["F"], lives["AL"].float(); T, n = A.shape
    h = torch.zeros(n, net.hid, device=X.device); hs = []
    for t in range(T):
        h = net.cell(X[t], h); hs.append(torch.cat([h, F.one_hot(A[t], A9).float() * al[t][:, None]], 1))
    H = torch.stack(hs); P = net.fore(H[:-1], X[:-1]); tg = X[1:]; mk = al[:-1]; mm = lambda z: (z * mk).sum() / mk.sum().clamp(min=1)
    with torch.no_grad():                                                              # running mean / mean square of every channel, over the beats it lived
        w_ = mk[..., None] / mk.sum().clamp(min=1); b1, b2 = (tg * w_).sum((0, 1)), ((tg ** 2) * w_).sum((0, 1))
        if net.seen == 0:
            net.m1.copy_(b1); net.m2.copy_(b2); net.seen.fill_(1.)
        else:
            net.m1.mul_(.99).add_(.01 * b1); net.m2.mul_(.99).add_(.01 * b2)
        raw = (P - tg) ** 2; net.msq.mul_(.99).add_(.01 * mm(raw[..., R.FELT]))
    e = ((P - tg) ** 2) / net.var()
    per = (e[..., :R.NPIC].sum(-1) + e[..., LAST].sum(-1)) / (R.NPIC + A9) + e[..., R.FELT:R.STORE + 1].mean(-1) + e[..., BODY].mean(-1)   # three streams: outside, its insides (felt, store - weighted as before entry), its new body senses (12-16: folding the 6 new senses into the insides stream would have cut felt's weight 4x)
    loss = mm(per)
    if K5 and hasattr(net, "pre5") and T > K5 + 1:                                   # the same two-stream miss, K5 beats ahead
        P5 = net.pre5(H[:-K5]); e5 = ((P5 - X[K5:]) ** 2) / net.var(); mk5 = al[:-K5] * al[K5:]
        per5 = (e5[..., :R.NPIC].sum(-1) + e5[..., LAST].sum(-1)) / (R.NPIC + A9) + e5[..., R.FELT:R.STORE + 1].mean(-1) + e5[..., BODY].mean(-1)
        loss = loss + (per5 * mk5).sum() / mk5.sum().clamp(min=1)
    out = dict(foretell=float(loss.detach()), pic_mse=float(mm(raw[..., :R.NPIC].mean(-1))), felt_mse=float(mm(raw[..., R.FELT])), body_mse=float(mm(raw[..., BODY].mean(-1))))
    with torch.no_grad():                                                              # lam_target with LAM = 1: what was really felt beyond the next beat, faded; nothing beyond death
        ahead = torch.zeros_like(rs)
        for t in reversed(range(T - 1)):
            ahead[t] = R.FADE * al[t + 1] * (rs[t + 1] + ahead[t + 1])
    far = lambda Hc: (((net.judge(Hc, X, learn=True) - ahead) ** 2) * al).sum() / al.sum().clamp(min=1)
    if net.phb > 0:
        lf = far(H.detach()); loss = loss + lf; out["far"] = float(lf.detach())
        with torch.no_grad():
            net.msq2.mul_(.99).add_(.01 * lf.detach())
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
    if net.phb > 0:
        Hd = H.detach()
        for _ in range(farsteps):
            lf2 = far(Hd); net.opt_far.zero_grad(); lf2.backward(); net.opt_far.step()
    return out
