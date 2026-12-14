"""S5 room core (atanor_os/S5_ROOM_CORE_PLAN.md): the bench core's way of living (tools/core_c0.py) moved into the room.
NO layer and NO hand-written behaviour rule: one GRU cell whose state is shaped only by foretelling its next senses, and an act
chosen by the feeling it foretells for each act. There is no learnt policy and no outside reward. What it does learn from:
(1) the STATE (the GRU cell) is shaped by foretelling its next senses only - in every phase;
(2) the pre head foretells, among its senses, the change of its own wholeness (felt) - a model of its own bodily feeling;
(3) in phase b the far head learns the value of acts from that felt change: with --boot by the bootstrapped best-next target
    (the rule known as Q-learning), reading the state detached. So in phase b something IS learnt from the change of its own
    wholeness - its one reward (founder 2026-11-22: value learning allowed only with its own wholeness change).
    (An earlier version of this text said "nothing is learnt from reward"; the independent re-read of 12-10 pointed out that
    this is wrong for phase b. Corrected 2026-12-10.)
  senses a beat (487 numbers): the room picture average-pooled 4 x 4 (3 x 10 x 16 = 480), felt (whole change x 10), store, last act (5)
  net     RoomCore(hid): GRUCell(487, hid); pre (hid+5 -> 128 -> 487) foretells the next senses from state and act; far (hid+5 -> 64 -> 1)
  loss    each channel's squared miss divided by that channel's own running variance (a sensor property; no hand weight), mean over
          channels and beats; gradient through the whole 192-beat life
  phase a the act is sampled from softmax(foretold felt of each act / its own running rms felt miss)      (core_c0 --imagine --precision)
  phase b far learns the faded (.97) sum of felt beyond the next beat, reading the state detached; act = argmax foretold felt + far
          with --boot: far's target = .97 x the best (felt next beat + far) it foretells at the following beat; --farsteps k: the far
          head alone goes over the lives just lived k more times; --sample: while growing, choices are drawn as sharply as far foretells well;
          --near: lives begin near what feeds it, further level by level; --vary: room size, view, turn size and drain change between batches
          (core_c0 --long .97 --both --fardet --one)
  carried lives (--carried p): in that share of lives the body is moved by the scripted oracle of tools/s5_ceilings.py (it reads world
          state; it is part of the WORLD, like a parent carrying its young). The being senses, foretells and learns from every beat; its
          last-act input is the act actually taken. The oracle's choice is never a target for the being's own acts.
  worlds  an update cycle of ten: told Carry x 3, told Turns x 4, untold TurnsAsk x 3 (tools.j3_dev3.TurnsAsk as it is: `do` on the
          screen asks, cost .10, the banner from then on). NOT in this first version: demonstration lives (k2_j3_own.DemoLife needs
          another, reward-trained being's checkpoint) and the plan's deaf / late / brief asking lives (not in TurnsAsk as it is).
  reads   no learning, no carried lives, fresh seeds (27933, 27934): told Carry and told Turns - alive, store, due / wrong touches a
          life, each as a fraction of the oracle's (tools/results/s5_ceilings.json); gate G1 - felt miss on `do` beats against
          predict-zero, pooled-picture miss on turn beats against copy-last-frame (alive room beats)
  PYTHONPATH=. python -m tools.s5_room_core --phase a --updates 3000 [--hid 128] [--seed 27932] [--n 128] [--carried .5] [--tag a]
  PYTHONPATH=. python -m tools.s5_room_core --phase a --updates 0 --src core_a_128_27932.pt --tag a_read        (a read only)"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from tools import og3_room as O
from tools import og_carry as C
from tools import og_turns as T
from tools import og_ask as A
from tools import j3_dev3 as J
from tools import s5_ceilings as S5

DEV, L, SHOW, ACTS = O.DEV, O.L, C.SHOW, O.ACTS
STREAMS = False
FARSTEPS = 0                                                                         # S5-G: after each batch of lives the far head alone goes over those same lives this many more times (nothing kept beyond them)
BOOT = False                                                                         # S5-F: the far head learns the feeling beyond the next beat IF FROM THERE IT DOES WHAT IT FORETELLS IS BEST (leans on its own foretelling one beat on), not the feeling that happened to follow
LAM = 0.                                                                             # S5-K: share of the far target that is what really followed (lived felt, beat by beat) rather than its own best foretelling one beat on; 0 = S5-F, 1 = the lived sum
ASIS = 0.; ACTOR = None; ASKSHARE = 0.; OLDMASK = False; ASKNOW = None                                                                            # diagnostic only (2026-12-11): weight of the outside stream (picture, own last act) in the foretelling loss
PART = None; TOURKNOW = 0.; SAMPLE = False                                                                       # S5-E: while growing, its choices are as sharp as its far foretelling is good (no carrier needed)
LEVELS = [(.9, 0), (1.6, 0), (1.6, 30), (2.6, 60), (4.0, 180)]                       # S5-E near starts: distance from the due thing's centre (cells), heading off by up to +- degrees; past the last level the start is free
MIX = 0.                                                                             # S5-D: in carried lives each beat is its own with this chance (the carrier takes up again from wherever that leaves it); while growing its own choices are as sharp as its far foretelling is good
SPLIT = False                                                                        # S5-C: in carried lives the carrier moves the body but the being itself decides at the beat of touching
ERR = 0.                                                                             # S5-A3: the carrier errs - with this chance it goes for a kind that is not due (redrawn after every touch)
NEEDS = int(__import__("os").environ.get("S5_NEEDS", "1"))                                # S7: 2 = its body has a second store and it senses it (one more number, after its last act); 1 = as before
NPIC = 480; NX = NPIC + 2 + ACTS + (NEEDS == 2); FELT, STORE = NPIC, NPIC + 1; S2 = NPIC + 2 + ACTS if NEEDS == 2 else None                              # channel of felt, of store
FADE = .97
OUT = Path(__file__).resolve().parent / "results" / "s5"
CEIL = Path(__file__).resolve().parent / "results" / "s5_ceilings.json"
UNTOLD = __import__("os").environ.get("S5_UNTOLD", "0") == "1"; HARMALL = float(__import__("os").environ.get("S5_HARM", "0"))   # S8: lives with nothing told and no one to ask among the ten; a harming touch takes this much in every kind of life (0 = as before)
MODES = ["carry"] * 3 + ["turns"] * 3 + ["untold"] * 2 + ["ask"] * 2 if UNTOLD else ["carry"] * 3 + ["turns"] * 4 + ["ask"] * 3 if NEEDS != 2 else ["carry"] * 3 + ["turns"] * 2 + ["two"] * 2 + ["ask"] * 3   # S7: two of the four Turns lives in ten are lives with two needs
EYE5 = torch.eye(ACTS)


class RoomCore(nn.Module):
    """The bench Core (core_c0.py lines 107-113) with sizes changed only; the unused policy and value heads are left out."""
    def __init__(s, hid=128):
        super().__init__(); s.hid = hid; s.cell = nn.GRUCell(NX, hid)
        s.pre = nn.Sequential(nn.Linear(hid + ACTS, 128), nn.Tanh(), nn.Linear(128, NX))
        s.far = nn.Sequential(nn.Linear(hid + ACTS, 64), nn.Tanh(), nn.Linear(64, 1))
        s.prex = nn.Linear(NX, 128, bias=False); nn.init.zeros_(s.prex.weight)              # S5-L: the foretelling head may also read the present senses (starts at zero: the same being until it learns to use it)
        s.register_buffer("skp", torch.tensor(0.))                                          # 1 = this being foretells with the present senses beside its state (kept with the being)
        s.register_buffer("msq", torch.tensor(1.)); s.register_buffer("msq2", torch.tensor(1.))   # running mean squared miss of felt / of far (core_c0 lines 109-110)
        s.register_buffer("m1", torch.zeros(NX)); s.register_buffer("m2", torch.ones(NX)); s.register_buffer("seen", torch.tensor(0.))   # running mean and mean square of every sense channel
        s.register_buffer("phb", torch.tensor(0.))                                          # 0 = phase a, 1 = phase b (kept with the being so other reads act as it does)
        s.register_buffer("fs", torch.tensor(0.))                                           # R1 (12-12): 1 = within a life, what it foretells as the felt of each act is corrected at once by how wrong it just was (a fast share, zero at birth, no gradient; kept with the being)
        s.register_buffer("s6", torch.tensor(0.))                                           # S6-A: 0 = off. 1 / 2 / 3: its body sends two unnamed numbers and no felt - (a wandering number, store) / (store, a wandering number) / control: two wandering numbers, no store; it chooses by how long it foretells its own stream goes on (kept with the being)
        s.register_buffer("fo", torch.tensor(0.))                                           # S5-AD: 1 = its far head judges each act by the next senses it foretells for it, not by the act's name (kept with the being)

    def memory(s):
        """T0-4C: give it the parts of the memory. The recall's way into the state starts at zero: the same being until it learns to use it."""
        dev = s.fo.device; s.wk = nn.Linear(NX + s.hid, 32).to(dev); s.wv = nn.Linear(NX + s.hid, 16).to(dev); s.wr = nn.Linear(16, s.hid, bias=False).to(dev); nn.init.zeros_(s.wr.weight); s.aeta = nn.Parameter(torch.zeros((), device=dev))
        if AMC:
            s.register_buffer("km", torch.zeros(32, device=dev))
        if AM >= 2 and s.cell.weight_ih.shape[1] == NX:                                      # T0-4D: the recall enters the cell as 16 more senses (weights from them start at zero: the same being until it learns to use them); the way through the state (wr) is then not used
            c = nn.GRUCell(NX + 16, s.hid).to(dev)
            with torch.no_grad():
                c.weight_ih.zero_(); c.weight_ih[:, :NX] = s.cell.weight_ih; c.weight_hh.copy_(s.cell.weight_hh); c.bias_ih.copy_(s.cell.bias_ih); c.bias_hh.copy_(s.cell.bias_hh)
            s.cell = c

    def outfar(s, names=False, out=True):
        """S5-AD: give it the far head that reads [state, foretold picture / felt / store of the act]. The act's own echo among the senses is left out, so acts it foretells the same outcome for are worth the same."""
        s.far2 = nn.Sequential(nn.Linear(s.hid + (STORE + 1 if out else 0) + (ACTS if names else 0), 64), nn.Tanh(), nn.Linear(64, 1)).to(s.fo.device); s.fo.fill_(1.)   # the caller sets .5 while it is still acting by the old head

    def judge(s, hc, x=None, learn=False):
        """What it foretells beyond the next beat for [state, act] rows hc (x: the present senses, for an S5-L being). Reads no gradient into state or foretelling.
        fo = .5: the new head is being grown (learn=True reaches it) while it still acts by the old one; fo = 1: it acts by the new one."""
        if s.fo >= 2:                                                                       # S5-AD5: one sum - what it foretells from the act's name plus a correction read from the outcome it foretells for the act (the correction starts at zero)
            with torch.no_grad():
                p = s.fore(hc, x)[..., :STORE + 1]
            return s.far(hc)[..., 0] + s.far2(torch.cat([hc[..., :s.hid], p], -1))[..., 0]
        if s.fo >= 1 or (learn and s.fo > 0):
            if s.far2[0].in_features == s.hid + ACTS:
                return s.far2(hc)[..., 0]                                                    # control (--farname): a second head that reads the act's name only, as the first does
            with torch.no_grad():
                p = s.fore(hc, x)[..., :STORE + 1]
            return s.far2(torch.cat([hc if s.far2[0].in_features > s.hid + STORE + 1 else hc[..., :s.hid], p], -1))[..., 0]   # S5-AD3: a head grown with --farboth reads the act's name beside its foretold outcome
        return s.far(hc)[..., 0]

    def var(s):
        return (s.m2 - s.m1 ** 2).clamp(min=1e-4)                                           # the floor is numeric only

    def sense(s, img, felt, store, last, store2=None):
        x = torch.cat([F.avg_pool2d(img, 4).flatten(1), felt[:, None], store[:, None], last], 1)
        return x if S2 is None else torch.cat([x, (torch.ones_like(store) if store2 is None else store2)[:, None]], 1)   # S7: a body with no second store senses that number as full

    def fore(s, H, x=None):
        """What it foretells for the next beat from [state, act] - and, in an S5-L being, the present senses x beside them."""
        z = s.pre[0](H)
        if s.skp > 0:
            assert x is not None, "this being foretells with its present senses: pass x"
            z = z + s.prex(x)
        return s.pre[2](torch.tanh(z))

    def logits(s, h, x=None, fast=None):
        """For each act it could take, the feeling it foretells (core_c0 line 174); phase a: over its own rms miss (line 176);
        phase b: that feeling as it is plus the feeling beyond it (line 178, the ONE branch). No gradient."""
        n = h.shape[0]
        with torch.no_grad():
            ha = torch.cat([h[:, None].expand(-1, ACTS, -1), EYE5.to(h.device)[None].expand(n, -1, -1)], 2)
            xe = None if x is None else x[:, None].expand(-1, ACTS, -1); near = s.fore(ha, xe)[..., FELT]
            if fast is not None:
                near = near + (fast * h[:, None]).sum(-1)                                   # the fast share: this life's own corrections, per act
            if s.s6 > 0:
                return s.judge(ha, xe)                                                      # S6-A: nothing named as felt enters the choice - only the share of the beats ahead it foretells it will live, from this act on
            if s.phb > 0:
                return near + s.judge(ha, xe)
            return near / s.msq.sqrt().clamp(min=1e-3)

    def forward(s, img, felt, store, last, h):
        """The room beings' interface (h, logits, value, q), so j3_dev3.live / og_turns.read / k2_j3_own.read can drive it."""
        x = s.sense(img, felt, store, last); h = s.cell(x, h)
        return h, s.logits(h, x), torch.zeros(h.shape[0], device=h.device), torch.zeros(h.shape[0], ACTS, device=h.device)


def fit(sd):
    """S7: a being grown before its body had a second store is given the new number with nothing attached to it yet (weights from it zero; it foretells it as full; its running mean and mean square as for a number never seen)."""
    if S2 is None or sd["cell.weight_ih"].shape[1] == NX:
        return sd
    sd = dict(sd); pad = lambda t, d, v=0.: torch.cat([t, torch.full(t.shape[:d] + (1,) + t.shape[d + 1:], v, device=t.device, dtype=t.dtype)], d)
    sd["cell.weight_ih"] = pad(sd["cell.weight_ih"], 1); sd["prex.weight"] = pad(sd["prex.weight"], 1); sd["pre.2.weight"] = pad(sd["pre.2.weight"], 0); sd["pre.2.bias"] = pad(sd["pre.2.bias"], 0, 1.)
    sd["m1"] = pad(sd["m1"], 0); sd["m2"] = pad(sd["m2"], 0, 1.)
    return sd


def widen(net, sd):
    """T0-4D: a saved being whose cell does not yet read the recall is given those 16 inputs with nothing attached."""
    w = sd["cell.weight_ih"]
    if net.cell.weight_ih.shape[1] > w.shape[1]:
        sd = dict(sd); sd["cell.weight_ih"] = torch.cat([w, torch.zeros(w.shape[0], net.cell.weight_ih.shape[1] - w.shape[1], device=w.device, dtype=w.dtype)], 1)
    return sd


def being(core, hid=128):
    """Load a saved being as it is (with the far head it was grown with), ready to be read."""
    p = Path(core); sd = fit(torch.load(p if p.exists() else OUT / core, map_location=DEV)); net = RoomCore(hid).to(DEV)
    if any(k.startswith("far2.") for k in sd):
        net.outfar(sd["far2.0.weight"].shape[1] - hid in (ACTS, ACTS + STORE + 1), sd["far2.0.weight"].shape[1] - hid >= STORE + 1)
    if AM or "wk.weight" in sd:
        net.memory()
        if "km" in sd and not hasattr(net, "km"):
            net.register_buffer("km", torch.zeros(32, device=DEV))
        if sd["cell.weight_ih"].shape[1] > NX and net.cell.weight_ih.shape[1] == NX:        # a being saved with the recall among its cell's senses, read without the switch
            net.cell = nn.GRUCell(sd["cell.weight_ih"].shape[1], hid).to(DEV)
        sd = widen(net, sd)
    net.load_state_dict(sd, strict=False); net.eval()
    if __import__("os").environ.get("S5_FAST") == "1":
        net.fs.fill_(1.)                                                                 # read a being as it would live WITH the fast share (a read; nothing is saved)
    if __import__("os").environ.get("S5_FAST") == "off":
        net.fs.fill_(0.)                                                                 # read a being grown with the fast share as it would live WITHOUT it (a read; nothing is saved)
    return net


def make(kind, n, g):
    T.HARM = HARMALL                                                                    # the same harm in Turns and Ask lives as soften() sets in the others
    R = make_(kind, n, g)
    if HARMALL:
        soften(R, HARMALL)
    return R


def make_(kind, n, g):
    C.BLANK = False; A.ANSWER = True; A.COST = .10
    if kind == "untold":
        from tools import s8_untold as S8_
        return S8_.Untold(n, g)
    if kind == "two":
        from tools import s7_two_needs as S7_
        return S7_.Two(n, g)
    assert kind in ("carry", "turns", "ask"), f"no such kind of life: {kind!r}"            # fix 3 (12-12): an unknown name used to become an Ask life silently
    return C.world(n, g) if kind == "carry" else T.Turns(n, g) if kind == "turns" else J.TurnsAsk(n, g)


FY0 = O.FY; TURN_EXTRA = 0.                                                          # S5-H: conditions that vary between batches of lives while it grows
HOME = dict(S=9, fov=1.0, turn=30, drain=.006)
VARY = dict(S=(7, 9, 11), fov=(.75, 1.0, 1.33), turn=(20, 30, 45), drain=(.004, .006, .008))
HELD = dict(between=dict(S=8, fov=1.15, turn=37, drain=.007), beyond=dict(S=13, fov=.6, turn=60, drain=.009))   # never lived in growth


def set_cond(c):
    """Room size, width of its view, how far a turn turns its body, how fast its store drains. Module settings of the world."""
    global TURN_EXTRA
    import math
    O.S = c["S"]; O.FY = FY0 / c["fov"]; O.COLS = torch.atan((torch.arange(O.W_) + 0.5 - O.W_ / 2) / O.FY); O.DRAIN = c["drain"]; TURN_EXTRA = math.radians(c["turn"] - 30)


def place_free(R, g):
    """The body starts somewhere on the floor of a room of any size (og3_room draws it for a 9 x 9 room only)."""
    n = R.n; ar = torch.arange(n, device=DEV); done = torch.zeros(n, dtype=torch.bool, device=DEV)
    for _ in range(12):
        p = 1.0 + (O.S - 2) * torch.rand(n, 2, generator=g, device=DEV)
        ok = (R.map[ar, p[:, 0].long().clamp(0, O.S - 1), p[:, 1].long().clamp(0, O.S - 1)] == O.G.FLOOR) & ~done
        R.pos = torch.where(ok[:, None], p, R.pos); done = done | ok


def soften(R, harm):
    """S5-I: how much a harming touch takes (og3_room: as much as a feeding one gives). A smaller harm leaves a mistake survivable."""
    if harm:
        R.val = torch.where(R.val < 0, torch.full_like(R.val, -harm), R.val)


def untell(R):
    """S5-I: in the lives marked R.wrong, what the screen told stops being true as the room begins - the told kind now gives
    nothing and the kind that gave nothing feeds (the harming kind stays). Carry lives only. The world's doing; nothing tells it."""
    m = getattr(R, "wrong", None)
    if m is None or hasattr(R, "due") or not m.any():
        return
    ar = torch.arange(R.n, device=DEV); v = R.val[:, :O.K]; fk = (v == O.GAIN).float().argmax(1); nk = (v == 0).float().argmax(1)
    R.val[ar[m], fk[m]] = 0.; R.val[ar[m], nk[m]] = O.GAIN


def astra_targets(n, seed, index):
    local = torch.Generator(device=DEV).manual_seed((seed << 32) + index + 2**31)
    return torch.randint(O.K, (n,), device=DEV, generator=local)


def near(R, g, lev, target=None):
    """S5-E: the life starts within reach of what feeds it (level 0), then a little further and turned away, level by level.
    Only where the body stands and faces at the start is set; nothing else in the world changes."""
    if lev >= len(LEVELS):
        return
    import math
    D, jit = LEVELS[lev]; n = R.n; ar = torch.arange(n, device=DEV); c = R.where[ar, S5.due_of(R) if target is None else target].float() + .5; done = torch.zeros(n, dtype=torch.bool, device=DEV)
    for _ in range(8):
        phi = 2 * math.pi * torch.rand(n, generator=g, device=DEV); p = c - D * torch.stack([torch.cos(phi), torch.sin(phi)], 1)
        ok = (R.map[ar, p[:, 0].long().clamp(0, O.S - 1), p[:, 1].long().clamp(0, O.S - 1)] == O.G.FLOOR) & ~done
        hd = phi + math.radians(jit) * (2 * torch.rand(n, generator=g, device=DEV) - 1)
        R.pos = torch.where(ok[:, None], p, R.pos); R.head = torch.where(ok, hd % (2 * math.pi), R.head); done = done | ok


def lam_target(vmax, rs, alv):
    """Far target for each beat t (what lies beyond the next beat): FADE x [(1 - LAM) x best foretold at t+1 + LAM x (felt after the act at t+1 + this same target at t+1)].
    Nothing beyond death or the last beat. LAM = 0 is the S5-F target, LAM = 1 the lived sum."""
    T = torch.zeros_like(vmax)
    for t in reversed(range(vmax.shape[0] - 1)):
        T[t] = FADE * alv[t + 1] * ((1 - LAM) * vmax[t + 1] + LAM * (rs[t + 1] + T[t + 1]))
    return T


class Beat:
    """What one beat of a life held (handed to the `beat` hook of roll)."""
    __slots__ = ("t", "x", "h", "lg", "a", "al", "d", "r", "kind", "died", "felt", "last")

    def __init__(s, **k):
        for a, v in k.items():
            setattr(s, a, v)


WG = None; W6 = None
PROBE = None                                                                         # diagnostic rider (S5_PROBE=<module>): called with each batch of lives it learns from; reads only


def body6(net, R, t):
    """S6-A: what its body sends when no channel is named - the store and a number that wanders and means nothing, in the order this being has (control: two wandering numbers)."""
    global WG, W6
    if WG is None:
        WG = torch.Generator(device=DEV).manual_seed(60606)
    W6 = torch.rand(R.n, 2, generator=WG, device=DEV) if t == 0 or W6 is None or W6.shape[0] != R.n else (W6 + .05 * torch.randn(R.n, 2, generator=WG, device=DEV)).clamp(0, 1)   # the same walk S6-0 priced
    k = int(net.s6)
    return (W6[:, 0], R.store) if k == 1 else (R.store, W6[:, 0]) if k == 2 else (W6[:, 0], W6[:, 1])


AM = int(__import__("os").environ.get("S5_AM", "0"))       # T0-4C (12-12 night): a small associative memory within a life (key 32, value 16, born empty every life): what is before it now is the key, what it recalls enters its state before the cell, what the next beat brings is written under the key of the beat before; the gradient passes through the life's own writes. Off = the being as it was (no such parts are made)
AMC = __import__("os").environ.get("S5_AMC") == "1"     # T0-4G: the key is formed from what is before it MINUS what is always there (a slow running mean of the key's own drive, no gradient - growing dull to the unchanging, as senses do); off = as before
AMWIPE = __import__("os").environ.get("S5_AMWIPE") == "1"
FIX4 = __import__("os").environ.get("S5_FIX4") == "1"   # 12-12 night, from the outside code review: on the screen beats a turn does not turn the body further (it used to, in bodies with an extra turn), and `own asking` counts only its own first press. Off = as before


def roll(net, R, grad=False, act=None, beat=None, beats=None):
    """One life of a batch of bodies - THE one place that holds a beat of life (rewiring 12-11; growth, reads and probes call this):
    what the world shows -> sense -> cell -> its sum per act -> the act -> the world's step -> this body's extra turn -> felt and last act.
    act(t, lg, x, h) -> [n] acts; default: its own best (argmax). beat(Beat) is called after each beat. beats: stop after so many (default the whole life).
    Returns the world as the life left it."""
    n = R.n; h = None if net is None else torch.zeros(n, net.hid, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, ACTS, device=DEV); x = lg = None
    fast = torch.zeros(n, ACTS, net.hid, device=DEV) if net is not None and net.fs > 0 else None; ar_ = torch.arange(n, device=DEV)   # R1: born empty every life
    mem = torch.zeros(n, 16, 32, device=DEV) if net is not None and hasattr(net, "wk") else None; kp = None                          # T0-4C: born empty every life
    with torch.set_grad_enabled(grad):
        for t in range(L if beats is None else beats):
            if t == SHOW:
                untell(R)
            if net is not None:                                                             # net None: a body with no being in it (the floor of a condition); `act` must then give the acts
                bf, bs = (felt, R.store) if net.s6 == 0 else body6(net, R, t)
                x = net.sense(R.picture(), bf, bs, last) if S2 is None else net.sense(R.picture(), bf, bs, last, getattr(R, "store2", None))
                if mem is None:
                    h = net.cell(x, h)
                else:
                    if AMWIPE:
                        mem = torch.zeros_like(mem)                                                   # control read: the memory emptied at every beat (nothing written is ever recalled)
                    z = net.wk(torch.cat([x, h], 1))
                    if hasattr(net, "km"):
                        if grad:
                            with torch.no_grad():
                                net.km += .01 * ((z * R.alive[:, None]).sum(0) / R.alive.sum().clamp(min=1) - net.km)   # slow: the mean over lives and beats of what drives the key
                        z = z - net.km
                    k = F.normalize(z, dim=1); h = net.cell(torch.cat([x, (mem * k[:, None]).sum(-1)], 1), h) if net.cell.weight_ih.shape[1] > NX else net.cell(x, h + net.wr((mem * k[:, None]).sum(-1)))            # what is before it now calls up what was written under something like it; that enters its state
                    kp = k if AM == 3 else kp                                                 # S5_AM=3 (the lab's own wiring): it writes under the key of THIS beat (the thing is gone from the picture by then; the key has it through the state)
                    if kp is not None:
                        mem = mem + torch.sigmoid(net.aeta) * (net.wv(torch.cat([x, h], 1)) - (mem * kp[:, None]).sum(-1))[:, :, None] * kp[:, None, :]   # what this beat brought (the felt of the last act is among its senses) goes under the key of the beat before
                    kp = k
                lg = net.logits(h, x, fast)
            a = lg.argmax(1) if act is None else act(t, lg, x, h)
            al = R.alive.clone(); d = S5.due_of(R); r, kind, died = R.step(a)
            if TURN_EXTRA:
                R.head = (R.head + ((a == 3).float() - (a == 2).float()) * al.float() * TURN_EXTRA * (0. if FIX4 and t < SHOW else 1.)) % (2 * 3.141592653589793)   # this body turns further or less far per turn
            felt = r * 10
            if fast is not None:                                                            # how wrong was it about the act it took? that much, at once, onto that act in states like this one
                with torch.no_grad():
                    hd = h.detach(); was = net.fore(torch.cat([hd, F.one_hot(a, ACTS).float()], 1), x)[:, FELT] + (fast[ar_, a] * hd).sum(-1); err = (felt - was) * al.float()
                    eta = err.abs() / (err.abs() + net.msq.sqrt())                          # the size of its surprise against its usual miss sets how fast (no number of ours)
                    fast[ar_, a] = fast[ar_, a] + (eta * err)[:, None] * hd / (hd.pow(2).sum(-1, keepdim=True) + 1)
            last = F.one_hot(a, ACTS).float() * al[:, None]                  # core_c0 line 180 (a dead body takes no act, as O.life)
            if beat is not None:
                beat(Beat(t=t, x=x, h=h, lg=lg, a=a, al=al, d=d, r=r, kind=kind, died=died, felt=felt, last=last))
    return R


def astra_side(side, age):
    """Cap the physical span in the first four fifths; then original size."""
    return min(side, 5 + age // 200) if 0 <= age < 800 else side


def astra_masks(n, seed, index):
    """Local stream, reproducible across --resume. No drawer sees world state."""
    gen = torch.Generator(device=DEV).manual_seed((seed << 32) + index)
    p = torch.rand(n, generator=gen, device=DEV)
    return torch.rand(L, n, generator=gen, device=DEV) < p


def astra_schedule(R, b):
    """Use the original delay once, after the first positive contact."""
    first = b.al & (b.kind >= 0) & (b.kind < O.K) & (b.r > .001) & (R.turn == 10**6)
    R.turn = torch.where(first & (R.astra_delay < 10**6), b.t + R.astra_delay, R.turn)


def live(net, R, g, learn=False, opt=None, carried=None, og=None):
    """One life of the batch (ported from core_c0.run, lines 158-210). carried: [n] bool, lives whose body the oracle moves."""
    n = R.n
    xs, hs, rs, als = [], [], [], []; st = dict(g=og); z = lambda: torch.zeros(n, device=DEV)
    due_t, wrong_t = z(), z(); G1 = torch.zeros(10, dtype=torch.float64, device=DEV)         # do beats: n, miss, zero-miss; turn beats: n, miss, copy-miss
    S = dict(need=torch.ones(n, dtype=torch.bool, device=DEV), tgt=torch.zeros(n, dtype=torch.long, device=DEV), hA=None, fa=None, tb=None)
    S["know"] = torch.zeros(n, O.K, dtype=torch.long, device=DEV)                                       # T0-6C: what each kind has given in this life so far (0 not touched, 1 fed, 2 did not)

    def act(t, lg, x, h):
        a = lg.argmax(1) if net.phb > 0 else torch.multinomial(torch.softmax(lg, 1), 1, generator=g)[:, 0]   # core_c0 line 179
        if (MIX or SAMPLE) and learn and net.phb > 0:                                                # growing: it chooses by the same sum, only as sharply as it has been foretelling it (over the far head's own rms miss - core_c0's precision, no fixed number)
            a = torch.multinomial(torch.softmax(lg / net.msq2.sqrt().clamp(min=1e-3), 1), 1, generator=g)[:, 0]
            if hasattr(R, "astra_mix"):
                a = torch.where(R.astra_mix[t], a, lg.argmax(1))
            elif ASIS: a = torch.where(torch.arange(n, device=DEV) < ASIS * n, lg.argmax(1), a)        # S5-N: this share of the lives it grows on are led as it leads them when not growing
        if ACTOR is not None and learn:                                                              # S5-U: while growing, its lives are led by its slow self (the running mean of its weights); the fast weights learn from those lives
            with torch.no_grad():
                S["hA"] = ACTOR.cell(x.detach(), torch.zeros_like(h) if t == 0 else S["hA"]); a = ACTOR.logits(S["hA"], x.detach()).argmax(1)
        if learn and hasattr(R, "asked") and t < SHOW:                                               # S5-AC: did it press on the screen by its own choice in a life where it had not been told
            S["own"] = S.get("own", torch.zeros(n, dtype=torch.bool, device=DEV)) | ((a == 4) & ~R.told & (~R.asked if FIX4 else True))   # FIX4: only its own FIRST press counts (a press after the world had pressed for it used to count as its own asking)
        if ASKSHARE and learn and hasattr(R, "asked"):                                               # S5-V (price run): in this share of untold lives the world presses `do` for it once on the screen (as a carried beat: its body is moved, nothing is a target)
            if t == 0:
                S["fa"] = torch.rand(n, generator=og, device=DEV) < (ASKSHARE if ASKNOW is None else ASKNOW); S["tb"] = torch.randint(1, SHOW - 1, (n,), generator=og, device=DEV)
                S["fa"] = S["fa"] & ~R.told                                                              # fix 3 (12-12): only where it has NOT been told (with --asktold the world used to press in told lives too - a needless ask done for it)
            a = torch.where(S["fa"] & (S["tb"] == t), torch.full_like(a, 4), a)
        if carried is not None and carried.any():
            if ERR:
                d0 = S5.due_of(R); oth = (d0 + 1 + torch.randint(0, O.K - 1, (n,), generator=og, device=DEV)) % O.K
                if TOURKNOW and type(R).__name__ == "Untold":                                            # T0-6C: in a life where nothing is told, the one who leads its body knows no more than this life has shown: goes to kinds not yet touched, and once one has fed, back to that one (in this share of its choices; else to another kind)
                    kn = S["know"]; has = (kn == 1).any(1); wise = torch.where(has, (kn == 1).float().argmax(1), ((kn == 0).float() + 1e-3 * torch.rand(n, O.K, generator=og, device=DEV)).argmax(1))
                    oth2 = (wise + 1 + torch.randint(0, O.K - 1, (n,), generator=og, device=DEV)) % O.K
                    S["tgt"] = torch.where(S["need"], torch.where(torch.rand(n, generator=og, device=DEV) < TOURKNOW, wise, oth2), S["tgt"]); S["need"] = torch.zeros_like(S["need"])
                else:
                    S["tgt"] = torch.where(S["need"], torch.where(torch.rand(n, generator=og, device=DEV) < ERR, oth, d0), S["tgt"]); S["need"] = torch.zeros_like(S["need"])
            oa = S5.seek(R, S["tgt"], st) if ERR else S5.p_oracle(R, st); oa = torch.zeros_like(oa) if t < SHOW else oa          # the carrier stands still on the screen beats (its turning there would tell where the due thing is before the room is seen)
            if SPLIT:
                dec = carried & (oa == 4); S["need"] = S["need"] | (dec & (a != 4) & (torch.rand(n, generator=og, device=DEV) < .5)); oa = torch.where(dec, a, oa)   # its own choice stands at the decisive beat; declined, the carrier may go elsewhere
            if MIX:
                oa = torch.where((torch.rand(n, generator=og, device=DEV) < MIX) & (t >= SHOW), a, oa)   # this beat is its own
            a = torch.where(carried, oa, a)                                             # the world moves its body; never a target
        return a

    def beat(b):
        nonlocal due_t, wrong_t, G1
        if learn and hasattr(R, "astra_delay"):
            astra_schedule(R, b)
        S["need"] = S["need"] | (b.kind >= 0)
        if TOURKNOW:
            t_ = (b.kind >= 0) & (b.kind < O.K) & b.al; k_ = b.kind.clamp(0, O.K - 1); ar_ = torch.arange(n, device=DEV)
            S["know"][ar_[t_], k_[t_]] = torch.where(k_ == b.d, 1, 2)[t_]
        tch = (b.kind >= 0) & b.al; due_t += tch & (b.kind == b.d); wrong_t += tch & (b.kind != b.d)
        xs.append(b.x); hs.append(torch.cat([b.h, b.last], 1)); rs.append(b.felt if net is None or net.s6 == 0 else (1 - FADE) * (b.al & ~b.died).float())       # core_c0 line 182
        als.append(b.al)
        if not learn and b.t >= SHOW and b.t < L - 1:                                   # gate G1's raw material (alive room beats)
            with torch.no_grad():
                p = net.fore(hs[-1], xs[-1]); q = F.avg_pool2d(R.picture(), 4).flatten(1)
                do = b.al & (b.a == 4); tu = b.al & ((b.a == 2) | (b.a == 3))
                G1 += torch.stack([do.sum(), ((p[:, FELT] - b.felt) ** 2)[do].sum(), (b.felt ** 2)[do].sum(),
                                   tu.sum(), ((p[:, :NPIC] - q) ** 2).mean(1)[tu].sum(), ((b.x[:, :NPIC] - q) ** 2).mean(1)[tu].sum(),
                                   (tch & (b.kind == b.d)).sum(), (tch & (b.kind == b.d) & (p[:, FELT] > 0)).sum(), (tch & (b.kind != b.d)).sum(), (tch & (b.kind != b.d) & (p[:, FELT] < 0)).sum()]).double()   # touch beats by kind: did it foretell feed (>0) / harm (<0)

    roll(net, R, grad=learn, act=act, beat=beat)
    out = dict(due=due_t, wrong=wrong_t, alive=R.alive.clone(), store=R.store.clone(), g1=G1)
    if "own" in S and (~R.told).any():
        out["own_ask"] = float(S["own"][~R.told].float().mean())                            # share of its untold lives in which it asked by itself
    if learn:
        H = torch.stack(hs); X = torch.stack(xs); rs = torch.stack(rs); P = net.fore(H[:-1], X[:-1]); tg = X[1:]
        mk = torch.stack(als)[1:].float() if OLDMASK else torch.stack(als)[:-1].float()     # fix 2 (12-11): ONE mask - the beats on which the body was alive when it acted. The beat of dying is in (what its last act brought is a target), beats after death are out everywhere
        with torch.no_grad():
            b1, b2 = tg.mean((0, 1)), (tg ** 2).mean((0, 1))                                # every channel's running variance, kept as msq is (the first batch sets it)
            if not OLDMASK:
                w_ = mk[..., None] / mk.sum().clamp(min=1); b1, b2 = (tg * w_).sum((0, 1)), ((tg ** 2) * w_).sum((0, 1))   # over the beats it lived, not over beats after death
            if net.seen == 0:
                net.m1.copy_(b1); net.m2.copy_(b2); net.seen.fill_(1.)
            else:
                net.m1.mul_(.99).add_(.01 * b1); net.m2.mul_(.99).add_(.01 * b2)
            raw = (P - tg) ** 2
            if OLDMASK:
                net.msq.mul_(.99).add_(.01 * raw[..., FELT].mean()); out.update(pic_mse=float(raw[..., :NPIC].mean()), felt_mse=float(raw[..., FELT].mean()), store_mse=float(raw[..., STORE].mean()))      # core_c0 line 192
            else:
                mm = lambda z: float((z * mk).sum() / mk.sum().clamp(min=1)); net.msq.mul_(.99).add_(.01 * mm(raw[..., FELT])); out.update(pic_mse=mm(raw[..., :NPIC].mean(-1)), felt_mse=mm(raw[..., FELT]), store_mse=mm(raw[..., STORE]))
        e_ = ((P - tg) ** 2) / net.var()
        if STREAMS:                                                                         # S5-A2: two streams of sense, each counted once - the world outside (picture, its own last act) and its own body (felt, store)
            per = (e_[..., :NPIC].sum(-1) + e_[..., STORE + 1:STORE + 1 + ACTS].sum(-1)) / (NPIC + ACTS) + (e_[..., FELT:STORE + 1].mean(-1) if S2 is None else (e_[..., FELT:STORE + 1].sum(-1) + e_[..., S2]) / 3)   # S7: the second store is of its body's stream
        else:
            per = e_.mean(-1)
        loss = (per * mk).sum() / mk.sum().clamp(min=1)   # a dead body senses nothing: beats after death are not in the loss   #                                      # core_c0 line 193, each channel over its own variance; nothing from reward (line 189)
        out["foretell"] = float(loss.detach())
        LIVED = LAM == 1                                                        # the far target is then the lived sum alone: its own best foretelling is not needed (rewiring 12-11, same numbers)
        if net.phb > 0:                                                                     # core_c0 lines 197-208 with LONG = .97, BOTH, FARDET
            fr = net.judge(H.detach(), X, learn=True); ahead = torch.zeros_like(rs); run_ = torch.zeros(n, device=DEV)
            for t in reversed(range(L)):
                run_ = rs[t] + FADE * run_; ahead[t] = run_
            ahead = ahead - rs                                                              # only what lies beyond the next beat
            if BOOT:
                with torch.no_grad():
                    alv = torch.stack(als).float(); vmax = torch.zeros(L, n, device=DEV) if LIVED else torch.stack([net.logits(H[t][:, :net.hid], X[t]).max(1).values for t in range(L)])
                    ahead = FADE * torch.cat([vmax[1:] * alv[1:], torch.zeros(1, n, device=DEV)])   # nothing beyond death or the last beat
                    if LAM:                                                                 # S5-K: each beat on, this share is what was really felt there and after; the rest is its best foretelling at that beat
                        ahead = lam_target(vmax, rs, alv)
            if net.s6 > 0:
                ahead = ahead + rs                                                          # S6-A: its stream going on through this very act is part of what it foretells
            fm_ = None if OLDMASK else torch.stack(als).float()                              # the far head too learns only on beats the body lived
            lf = ((fr - ahead) ** 2).mean() if OLDMASK else (((fr - ahead) ** 2) * fm_).sum() / fm_.sum().clamp(min=1)
            with torch.no_grad():
                net.msq2.mul_(.99).add_(.01 * lf.detach())
            loss = loss + lf; out["far"] = float(lf.detach())
        if PROBE is not None:
            PROBE(net, R, H, X, torch.stack(als))
        if PART is None:
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()   # core_c0 line 209
        else:                                                                               # T0-6B: this life is one of PART[1] kinds that make one step together
            if PART[0] == 0:
                opt.zero_grad()
            (loss / PART[1]).backward()
            if PART[0] == PART[1] - 1:
                nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if BOOT and FARSTEPS and net.phb > 0:                                                # the lives just lived, gone over again by the far head only (state untouched; the target is what it foretold before these passes)
            Hd = H.detach(); alv = torch.stack(als).float()
            with torch.no_grad():
                vmax = torch.zeros(L, n, device=DEV) if LIVED else torch.stack([net.logits(Hd[t][:, :net.hid], X[t]).max(1).values for t in range(L)]); tgt2 = FADE * torch.cat([vmax[1:] * alv[1:], torch.zeros(1, n, device=DEV)])
                if LAM:
                    tgt2 = lam_target(vmax, rs, alv)
            if net.s6 > 0:
                tgt2 = tgt2 + rs
            sv_ = [None if p_.grad is None else p_.grad.clone() for p_ in net.opt_far.param_groups[0]["params"]] if PART is not None else None   # the far head's own passes must not wipe what the step in the making has gathered
            for _ in range(FARSTEPS):
                lf2 = (((net.judge(Hd, X, learn=True) - tgt2) ** 2) * alv).sum() / alv.sum().clamp(min=1); net.opt_far.zero_grad(); lf2.backward(); net.opt_far.step()
            if sv_ is not None:
                for p_, g_ in zip(net.opt_far.param_groups[0]["params"], sv_):
                    p_.grad = g_
    return out


def read(net, n=1024, seeds=(27933, 27934), carried=0., cond=None, policy=None):
    """Told Carry and told Turns by its own acts (carried > 0 only as a labelled diagnostic: the oracle moves that share)."""
    ceil = json.load(open(CEIL))["lives"] if CEIL.exists() else None; res = {}; net.eval()
    for w in ("carry", "turns"):
        tot = None
        for s in seeds:
            set_cond(cond or HOME); g = torch.Generator(device=DEV).manual_seed(s); R = make(w, n, g)
            place_free(R, g)                                                                # fix 1 (12-11): always on free floor, as growth and the conditions read place it (it used to start 14% of lives inside a wall cell)
            car = (torch.rand(n, generator=g, device=DEV) < carried) if carried else None
            o = live(net, R, g, carried=car, og=torch.Generator(device=DEV).manual_seed(s + 100000))
            v = dict(n=n, alive=float(o["alive"].float().sum()), store=float(o["store"].sum()), due=float(o["due"].sum()), wrong=float(o["wrong"].sum()), g1=o["g1"])
            tot = v if tot is None else {k: tot[k] + v[k] for k in v}
        N = tot["n"]; g1 = tot["g1"].tolist(); f = lambda x, k=3: round(float(x), k)
        row = dict(alive=f(tot["alive"] / N), store=f(tot["store"] / N), due_per_life=f(tot["due"] / N, 2), wrong_per_life=f(tot["wrong"] / N, 2))
        if ceil:
            c = ceil[w]["oracle"]; row["of_oracle"] = dict(alive=f(row["alive"] / c["alive_end"]), store=f(row["store"] / c["mean_store_end"]), due=f(row["due_per_life"] / c["due_touches_per_life"]),
                                                           oracle_wrong_per_life=c["wrong_touches_per_life"])
        row["g1"] = dict(do_beats=int(g1[0]), felt_miss_do=float(f"{g1[1] / max(g1[0], 1):.3e}"), felt_zero_do=float(f"{g1[2] / max(g1[0], 1):.3e}"),
                         turn_beats=int(g1[3]), pic_miss_turn=float(f"{g1[4] / max(g1[3], 1):.3e}"), pic_copy_turn=float(f"{g1[5] / max(g1[3], 1):.3e}"),
                         due_touches=int(g1[6]), due_foretold_feed=round(g1[7] / max(g1[6], 1), 3), wrong_touches=int(g1[8]), wrong_foretold_harm=round(g1[9] / max(g1[8], 1), 3), balanced=round(.5 * (g1[7] / max(g1[6], 1) + g1[9] / max(g1[8], 1)), 3))
        res[w] = row
    net.train(); return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--hid", type=int, default=128); ap.add_argument("--updates", type=int, default=3000); ap.add_argument("--seed", type=int, default=27932)
    ap.add_argument("--n", type=int, default=128); ap.add_argument("--phase", default="a", choices=("a", "b")); ap.add_argument("--carried", type=float, default=None)
    ap.add_argument("--src", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--log", type=int, default=250); ap.add_argument("--read_n", type=int, default=1024)
    ap.add_argument("--streams", action="store_true"); ap.add_argument("--asis", type=float, default=0.); ap.add_argument("--only", default=""); ap.add_argument("--jobs", default=""); ap.add_argument("--lev", type=int, default=0); ap.add_argument("--slowacts", action="store_true"); ap.add_argument("--askshare", type=float, default=0.); ap.add_argument("--asktold", type=float, default=0.); ap.add_argument("--slow", type=float, default=0.); ap.add_argument("--err", type=float, default=0.); ap.add_argument("--split", action="store_true"); ap.add_argument("--mix", type=float, default=0.); ap.add_argument("--sample", action="store_true"); ap.add_argument("--boot", action="store_true"); ap.add_argument("--lam", type=float, default=0.); ap.add_argument("--skip", action="store_true"); ap.add_argument("--farsteps", type=int, default=0); ap.add_argument("--vary", action="store_true"); ap.add_argument("--harm", type=float, default=0.); ap.add_argument("--wrongtold", type=float, default=0.); ap.add_argument("--near", action="store_true")
    ap.add_argument("--oldmask", action="store_true"); ap.add_argument("--askfade", action="store_true"); ap.add_argument("--farout", action="store_true"); ap.add_argument("--farboth", action="store_true"); ap.add_argument("--farname", action="store_true"); ap.add_argument("--farsum", action="store_true"); ap.add_argument("--s6", type=int, default=0); ap.add_argument("--levmix", action="store_true"); ap.add_argument("--levmixonly", default=""); ap.add_argument("--betas", type=float, default=0.); ap.add_argument("--fast", action="store_true"); ap.add_argument("--farwarm", type=int, default=0); ap.add_argument("--resume", action="store_true")                                        # go on from --src as if never stopped: its level, both learners' states, slow copy, update count and the draws
    ap.add_argument("--tour", type=float, default=0.); ap.add_argument("--untoldx", type=int, default=0); ap.add_argument("--blend", type=int, default=1); ap.add_argument("--untoldturn", type=float, default=0.); ap.add_argument("--untoldnear", type=float, default=0.); ap.add_argument("--untoldmany", type=int, default=0); ap.add_argument("--tourknow", type=float, default=0.); ap.add_argument("--weave", action="store_true"); ap.add_argument("--touronly", default="Untold"); ap.add_argument("--read_carried", action="store_true")                                  # diagnostic: also read lives the oracle moves (labelled apart)
    ap.add_argument("--astra-blind-start", action="store_true", help="Untold levmix only: draw a uniform start anchor independent of food")
    ap.add_argument("--astra-mix", action="store_true", help="Untold growth only: vary sampling probability by life instead of --asis (requires --sample)")
    ap.add_argument("--astra-delay", action="store_true", help="Untold growth only: start --untoldturn clock at first feeding")
    ap.add_argument("--astra-stage-from", type=int, default=None, metavar="BASE", help="Untold only: cap room size for 800 updates after BASE, then release")
    a = ap.parse_args(); TOURKNOW = a.tourknow; STREAMS = a.streams; ERR = a.err; SPLIT = a.split; MIX = a.mix; SAMPLE = a.sample; BOOT = a.boot; LAM = a.lam; ASIS = a.asis; ASKSHARE = a.askshare; OLDMASK = a.oldmask; FARSTEPS = a.farsteps; assert not 90000 <= a.seed <= 99999 and a.seed not in (27933, 27934)
    if a.astra_mix and (not a.sample or a.phase != "b" or a.slowacts):
        ap.error("--astra-mix needs phase b --sample without --slowacts")
    if a.astra_delay and (not a.untoldturn or a.untoldmany):
        ap.error("--astra-delay needs --untoldturn and no --untoldmany")
    compatible_near = a.near and a.levmix and a.levmixonly == "Untold" and a.lev >= len(LEVELS)
    if a.astra_blind_start and not compatible_near:
        ap.error("--astra-blind-start needs --near --levmix --levmixonly Untold --lev 5")
    if a.astra_stage_from is not None and (not a.vary or a.untoldnear or (a.near and not compatible_near)):
        ap.error("--astra-stage-from needs --vary, no --untoldnear and free or Untold-only mixed starts")
    carried = (.5 if a.phase == "a" else 0.) if a.carried is None else a.carried; tag = a.tag or a.phase
    torch.set_num_threads(2); torch.manual_seed(a.seed); g = torch.Generator(device=DEV).manual_seed(a.seed); og = torch.Generator(device=DEV).manual_seed(a.seed + 100000)
    net = RoomCore(a.hid).to(DEV); OUT.mkdir(parents=True, exist_ok=True)
    if AM:
        net.memory()
    if a.src:                                                                               # grow on (its far head, if it had none grown, starts as it is)
        p = Path(a.src); sd_ = fit(torch.load(p if p.exists() else OUT / a.src, map_location=DEV))
        if any(k.startswith("far2.") for k in sd_):
            net.outfar(sd_["far2.0.weight"].shape[1] - a.hid in (ACTS, ACTS + STORE + 1), sd_["far2.0.weight"].shape[1] - a.hid >= STORE + 1)
        net.load_state_dict(widen(net, sd_), strict=False)
    if a.farsum and net.fo == 0:
        net.outfar(); nn.init.zeros_(net.far2[2].weight); nn.init.zeros_(net.far2[2].bias); net.fo.fill_(2.)   # the same being until the correction learns anything
    if a.farout and net.fo == 0:
        net.outfar(a.farboth or a.farname, not a.farname)
        if a.farwarm:
            net.fo.fill_(.5)                                                                # it goes on acting by the head it has while the new one learns from its lives
    net.phb.fill_(1. if a.phase == "b" else 0.)
    if a.s6:
        net.s6.fill_(float(a.s6))
    if a.fast:
        net.fs.fill_(1.)
    if __import__("os").environ.get("S5_PROBE"):
        PROBE = __import__("importlib").import_module(__import__("os").environ["S5_PROBE"]).make(sys.modules[__name__])
    if a.skip:
        net.skp.fill_(1.)
    BET = (a.betas, a.betas) if a.betas else (.9, .999)                                     # R3 check: equal betas (Adam's two memories of the same length)
    opt = torch.optim.Adam(net.parameters(), 1e-3, betas=BET); net.opt_far = torch.optim.Adam((list(net.far.parameters()) + list(net.far2.parameters()) if net.fo >= 2 else (net.far2 if net.fo > 0 else net.far).parameters()), 1e-3, betas=BET); W = sum(p.numel() for p in net.parameters())
    lev = a.lev; hist = []                                                                  # audit 12-11: the level was lost at every restart (a being at free starts was sent back to near starts for 250 updates); --lev carries it
    slow = None
    assert not a.jobs or (set(a.jobs.split(",")) <= set(MODES)), f"--jobs: unknown job in {a.jobs!r}"
    ML = [m for m in MODES if m in a.jobs.split(",")] if a.jobs else MODES                  # S5-R: growth on some of the jobs only, in their usual proportion
    ML = ML + ["untold"] * a.untoldx                                                       # T0-4J: this many more untold lives in the round of lives (0 = the usual round)
    if a.weave:                                                                             # T0-6B: the same round of lives in another order - never two lives in a row with nothing told, the told kinds in turn between them
        oth = [m for m in ML if m != "untold"]; kinds = sorted(set(oth), key=oth.index); q_ = {k: oth.count(k) for k in kinds}; rr = []
        while len(rr) < len(oth):
            for k in kinds:
                if q_[k]:
                    rr.append(k); q_[k] -= 1
        un = [m for m in ML if m == "untold"]; ML = [x_ for pr in zip(rr, un) for x_ in pr] + rr[len(un):] + un[len(rr):]
    if a.slow:                                                                              # S5-Q: a slow copy of the being - each weight the running mean of what growth made of it (read beside the fast one; it does not act)
        import copy
        slow = copy.deepcopy(net)
        if a.slowacts:
            ACTOR = slow
    u0 = 0; askown = 0.                                                                     # S5-AC (--askfade): running share of untold lives in which it asks by itself; the world's help falls as that rises
    if a.resume:                                                                            # rewiring 12-11: what a restart needs is kept beside the being (state_*.pt) and taken up here
        sp = Path(a.src) if Path(a.src).exists() else OUT / a.src; st_ = torch.load(sp.with_name(sp.name.replace("core_", "state_", 1)), map_location=DEV)
        opt.load_state_dict(st_["opt"]); net.opt_far.load_state_dict(st_["opt_far"]); lev = st_["level"]; hist = st_["hist"]; u0 = st_["update"]; askown = st_.get("askown", 0.)
        g.set_state(st_["g"].cpu()); og.set_state(st_["og"].cpu()); torch.set_rng_state(st_["rng"].cpu()); torch.cuda.set_rng_state(st_["cuda_rng"].cpu())
        if slow is not None and st_["slow"] is not None:
            slow.load_state_dict(st_["slow"])

    def keep(u):
        """The being, what a restart needs, and what describes it - written at every logged line, not only at the end."""
        torch.save(net.state_dict(), OUT / f"core_{tag}_{a.hid}_{a.seed}.pt")
        if slow is not None:
            torch.save(slow.state_dict(), OUT / f"core_{tag}slow_{a.hid}_{a.seed}.pt")
        torch.save(dict(update=u, level=lev, hist=hist, askown=askown, opt=opt.state_dict(), opt_far=net.opt_far.state_dict(), slow=None if slow is None else slow.state_dict(),
                        g=g.get_state(), og=og.get_state(), rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), OUT / f"state_{tag}_{a.hid}_{a.seed}.pt")
        try:
            commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
        except Exception:
            commit = ""
        json.dump(dict(argv=sys.argv[1:], src=a.src, resumed=bool(a.resume), update=u, level=lev, actcost=O.ACTCOST, commit=commit, saved=time.strftime("%Y-%m-%d %H:%M")),
                  open(OUT / f"core_{tag}_{a.hid}_{a.seed}.json", "w"), indent=1)

    log = open(OUT / f"{tag}_{a.hid}_{a.seed}.jsonl", "w"); t0 = time.time(); acc = {}; cnt = 0
    B_ = a.blend; n_ = a.n // B_                                                             # T0-6B: with --blend k one step of learning is made from k kinds of life together, n / k lives of each (1 = as it was: one kind a step)
    for uu in range(u0 * B_, a.updates * B_ + 1):
        u, j_ = divmod(uu, B_)
        if j_ == 0 and (u % a.log == 0 or u == a.updates) and not (a.resume and u == u0):
            tr = {k: (float(f"{v / max(cnt, 1):.4e}") if k not in ("car_n", "own_n") else v) for k, v in acc.items()}
            for k in ("car", "own"):                                                        # what the lives since the last line were like: carried lives / its own
                if acc.get(k + "_n"):
                    tr[k] = dict(lives=int(acc[k + "_n"]), due_per_life=round(acc.pop(k + "_due") / acc[k + "_n"], 2), wrong_per_life=round(acc.pop(k + "_wrong") / acc[k + "_n"], 2), alive=round(acc.pop(k + "_alive") / acc[k + "_n"], 3))
            tr = {k: v for k, v in tr.items() if not k.startswith(("car_", "own_"))}
            row = dict(hid=a.hid, weights=W, phase=a.phase, carried=carried, n=a.n, update=u, level=lev, minutes=round((time.time() - t0) / 60, 1), msq=float(f"{float(net.msq):.3e}"), msq2=float(f"{float(net.msq2):.3e}"),
                       gpu_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20), train=tr, **read(net, a.read_n))
            if slow is not None:
                row["slow"] = read(slow, a.read_n)
            if a.read_carried:
                row["oracle_moved_diagnostic"] = read(net, a.read_n, carried=1.)
            log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True); acc = {}; cnt = 0
            keep(u)
        if j_ == 0 and u == a.updates:
            break
        if a.vary:
            set_cond({k: v[int(torch.randint(0, len(v), (1,), generator=g, device=DEV))] for k, v in VARY.items()})
        if a.astra_stage_from is not None and (a.only or ML[uu % len(ML)]) == "untold":
            O.S = astra_side(O.S, u - a.astra_stage_from)  # --vary restores settings before every batch
        if a.untoldnear and (a.only or ML[uu % len(ML)]) == "untold" and float(torch.rand(1, generator=g, device=DEV)) < a.untoldnear:   # T0-6F (12-14): this share of the lives with nothing told is lived in a room of 5 (a floor of 3 x 3): every thing at hand, a miss and the next thing one turn apart (the lab's start-up lesson)
            set_cond(dict(S=5, fov=O.FY and FY0 / O.FY, turn=30 + __import__("math").degrees(TURN_EXTRA), drain=O.DRAIN))
        R = make(a.only or ML[uu % len(ML)], n_, g); car = torch.rand(n_, generator=g, device=DEV) < (a.tour if a.tour and type(R).__name__ == a.touronly else carried)   # T0-4B (12-12 night): in this share of the lives of one kind the body is led from thing to thing (with --err, to any kind), so that meeting again what it has touched is frequent; its acts there are never a target
        if a.vary:
            place_free(R, g)
        soften(R, a.harm)
        if a.untoldturn and type(R).__name__ == "Untold":                                 # T0-7A: in this share of the lives with nothing told, what feeds changes once, at a beat drawn per life (the room's own window for a change, og3_room: 64-128)
            R.turn = torch.where(torch.rand(n_, generator=g, device=DEV) < a.untoldturn, torch.randint(64, 128, (n_,), generator=g, device=DEV), torch.full((n_,), 10 ** 6, device=DEV))
            if a.astra_delay:
                R.astra_delay = R.turn
                R.turn = torch.full_like(R.turn, 10**6)
        if a.astra_mix and type(R).__name__ == "Untold":
            R.astra_mix = astra_masks(n_, a.seed, uu)
        if a.untoldmany and type(R).__name__ == "Untold":                                 # T0-7G: every life with nothing told has 0 to this many changes of what feeds (the number by a coin), each at a beat drawn in 40-159
            R.turns = torch.where(torch.arange(a.untoldmany, device=DEV)[None] < torch.randint(0, a.untoldmany + 1, (n_, 1), generator=g, device=DEV), torch.randint(40, 160, (n_, a.untoldmany), generator=g, device=DEV), torch.full((n_, a.untoldmany), 10 ** 6, device=DEV))
        if a.asktold and hasattr(R, "told"):                                                # S5-Y: in this share of the Ask lives it HAS been told (the banner shows without asking); asking there costs and buys nothing
            R.told = torch.rand(n_, generator=g, device=DEV) < a.asktold
        if a.wrongtold:
            R.wrong = torch.rand(n_, generator=g, device=DEV) < a.wrongtold
        if a.near and a.levmix and (not a.levmixonly or type(R).__name__ == a.levmixonly):   # --levmixonly Untold: only that kind of life gets starts at every distance (S8c: beside what is due, an Ask life needs no asking)                                                             # S6-A4: no ladder and no rule - every batch holds lives started at every distance (each life draws its own: beside what feeds ... free)
            anchor = astra_targets(n_, a.seed, uu) if a.astra_blind_start else None
            pick = torch.randint(0, len(LEVELS) + 1, (n_,), generator=g, device=DEV)
            for l_ in range(len(LEVELS)):
                p0, h0 = R.pos.clone(), R.head.clone(); near(R, g, l_, anchor); m_ = pick == l_
                R.pos = torch.where(m_[:, None], R.pos, p0); R.head = torch.where(m_, R.head, h0)
        elif a.near:
            near(R, g, lev)
        if a.farout and a.farwarm and net.fo < 1 and u >= u0 + a.farwarm:
            net.fo.fill_(1.); print(json.dumps(dict(update=u, far_head="now acts by the outcome-reading head")), flush=True)
        if a.askfade:
            ASKNOW = a.askshare * (1. - askown)                                             # the help it is given fades as it does the thing itself (as the near starts move on with its own doing)
        globals()["PART"] = (j_, B_) if B_ > 1 else None
        o = live(net, R, g, learn=True, opt=opt, carried=car, og=og); cnt += 1
        if hasattr(R, "astra_delay"):
            acc["astra_assigned"] = acc.get("astra_assigned", 0.) + float((R.astra_delay < 10**6).float().mean())
            acc["astra_scheduled_in_life"] = acc.get("astra_scheduled_in_life", 0.) + float((R.turn < L).float().mean())
        if "own_ask" in o:
            askown = .9 * askown + .1 * o["own_ask"]
            if u % 50 < 10: print(json.dumps(dict(update=u, own_ask=round(askown, 3), help=round(a.askshare * (1. - askown), 3) if a.askfade else a.askshare)), flush=True)
        if slow is not None:
            with torch.no_grad():
                for ps, pf in zip(slow.parameters(), net.parameters()):
                    ps.mul_(a.slow).add_((1 - a.slow) * pf)
                for bs, bf in zip(slow.buffers(), net.buffers()):
                    bs.copy_(bf)
        for k in ("foretell", "far", "pic_mse", "felt_mse", "store_mse"):
            if k in o:
                acc[k] = acc.get(k, 0.) + o[k]
        if a.near:                                                                         # it moves a level on when its own lives at this level touch what is due once a life on average over the last 50 updates
            hist.append(float(o["due"][~car].float().mean())) if (~car).any() else None
            if len(hist) >= 50 and sum(hist[-50:]) / 50 >= 1.0 and lev < len(LEVELS):
                lev += 1; hist = []; print(json.dumps(dict(update=u, level=lev)), flush=True)
        for k, m in (("car", car), ("own", ~car)):
            acc[k + "_n"] = acc.get(k + "_n", 0) + int(m.sum())
            for j in ("due", "wrong", "alive"):
                acc[f"{k}_{j}"] = acc.get(f"{k}_{j}", 0.) + float(o[j][m].float().sum())
    keep(a.updates)
