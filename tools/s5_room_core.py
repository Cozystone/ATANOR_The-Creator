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
import argparse, json, time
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
SAMPLE = False                                                                       # S5-E: while growing, its choices are as sharp as its far foretelling is good (no carrier needed)
LEVELS = [(.9, 0), (1.6, 0), (1.6, 30), (2.6, 60), (4.0, 180)]                       # S5-E near starts: distance from the due thing's centre (cells), heading off by up to +- degrees; past the last level the start is free
MIX = 0.                                                                             # S5-D: in carried lives each beat is its own with this chance (the carrier takes up again from wherever that leaves it); while growing its own choices are as sharp as its far foretelling is good
SPLIT = False                                                                        # S5-C: in carried lives the carrier moves the body but the being itself decides at the beat of touching
ERR = 0.                                                                             # S5-A3: the carrier errs - with this chance it goes for a kind that is not due (redrawn after every touch)
NPIC = 480; NX = NPIC + 2 + ACTS; FELT, STORE = NPIC, NPIC + 1                              # channel of felt, of store
FADE = .97
OUT = Path(__file__).resolve().parent / "results" / "s5"
CEIL = Path(__file__).resolve().parent / "results" / "s5_ceilings.json"
MODES = ["carry"] * 3 + ["turns"] * 4 + ["ask"] * 3
EYE5 = torch.eye(ACTS)


class RoomCore(nn.Module):
    """The bench Core (core_c0.py lines 107-113) with sizes changed only; the unused policy and value heads are left out."""
    def __init__(s, hid=128):
        super().__init__(); s.hid = hid; s.cell = nn.GRUCell(NX, hid)
        s.pre = nn.Sequential(nn.Linear(hid + ACTS, 128), nn.Tanh(), nn.Linear(128, NX))
        s.far = nn.Sequential(nn.Linear(hid + ACTS, 64), nn.Tanh(), nn.Linear(64, 1))
        s.register_buffer("msq", torch.tensor(1.)); s.register_buffer("msq2", torch.tensor(1.))   # running mean squared miss of felt / of far (core_c0 lines 109-110)
        s.register_buffer("m1", torch.zeros(NX)); s.register_buffer("m2", torch.ones(NX)); s.register_buffer("seen", torch.tensor(0.))   # running mean and mean square of every sense channel
        s.register_buffer("phb", torch.tensor(0.))                                          # 0 = phase a, 1 = phase b (kept with the being so other reads act as it does)

    def var(s):
        return (s.m2 - s.m1 ** 2).clamp(min=1e-4)                                           # the floor is numeric only

    def sense(s, img, felt, store, last):
        return torch.cat([F.avg_pool2d(img, 4).flatten(1), felt[:, None], store[:, None], last], 1)

    def logits(s, h):
        """For each act it could take, the feeling it foretells (core_c0 line 174); phase a: over its own rms miss (line 176);
        phase b: that feeling as it is plus the feeling beyond it (line 178, the ONE branch). No gradient."""
        n = h.shape[0]
        with torch.no_grad():
            ha = torch.cat([h[:, None].expand(-1, ACTS, -1), EYE5.to(h.device)[None].expand(n, -1, -1)], 2)
            near = s.pre(ha)[..., FELT]
            if s.phb > 0:
                return near + s.far(ha)[..., 0]
            return near / s.msq.sqrt().clamp(min=1e-3)

    def forward(s, img, felt, store, last, h):
        """The room beings' interface (h, logits, value, q), so j3_dev3.live / og_turns.read / k2_j3_own.read can drive it."""
        h = s.cell(s.sense(img, felt, store, last), h)
        return h, s.logits(h), torch.zeros(h.shape[0], device=h.device), torch.zeros(h.shape[0], ACTS, device=h.device)


def make(kind, n, g):
    C.BLANK = False; A.ANSWER = True; A.COST = .10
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


def near(R, g, lev):
    """S5-E: the life starts within reach of what feeds it (level 0), then a little further and turned away, level by level.
    Only where the body stands and faces at the start is set; nothing else in the world changes."""
    if lev >= len(LEVELS):
        return
    import math
    D, jit = LEVELS[lev]; n = R.n; ar = torch.arange(n, device=DEV); c = R.where[ar, S5.due_of(R)].float() + .5; done = torch.zeros(n, dtype=torch.bool, device=DEV)
    for _ in range(8):
        phi = 2 * math.pi * torch.rand(n, generator=g, device=DEV); p = c - D * torch.stack([torch.cos(phi), torch.sin(phi)], 1)
        ok = (R.map[ar, p[:, 0].long().clamp(0, O.S - 1), p[:, 1].long().clamp(0, O.S - 1)] == O.G.FLOOR) & ~done
        hd = phi + math.radians(jit) * (2 * torch.rand(n, generator=g, device=DEV) - 1)
        R.pos = torch.where(ok[:, None], p, R.pos); R.head = torch.where(ok, hd % (2 * math.pi), R.head); done = done | ok


def live(net, R, g, learn=False, opt=None, carried=None, og=None):
    """One life of the batch (ported from core_c0.run, lines 158-210). carried: [n] bool, lives whose body the oracle moves."""
    n = R.n; h = torch.zeros(n, net.hid, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, ACTS, device=DEV)
    xs, hs, rs, als = [], [], [], []; st = dict(g=og); z = lambda: torch.zeros(n, device=DEV)
    due_t, wrong_t = z(), z(); G1 = torch.zeros(10, dtype=torch.float64, device=DEV); need = torch.ones(n, dtype=torch.bool, device=DEV); tgt = torch.zeros(n, dtype=torch.long, device=DEV)         # do beats: n, miss, zero-miss; turn beats: n, miss, copy-miss
    with torch.set_grad_enabled(learn):
        for t in range(L):
            x = net.sense(R.picture(), felt, R.store, last); h = net.cell(x, h); lg = net.logits(h)
            a = lg.argmax(1) if net.phb > 0 else torch.multinomial(torch.softmax(lg, 1), 1, generator=g)[:, 0]   # core_c0 line 179
            if (MIX or SAMPLE) and learn and net.phb > 0:                                                # growing: it chooses by the same sum, only as sharply as it has been foretelling it (over the far head's own rms miss - core_c0's precision, no fixed number)
                a = torch.multinomial(torch.softmax(lg / net.msq2.sqrt().clamp(min=1e-3), 1), 1, generator=g)[:, 0]
            if carried is not None and carried.any():
                if ERR:
                    d0 = S5.due_of(R); oth = (d0 + 1 + torch.randint(0, O.K - 1, (n,), generator=og, device=DEV)) % O.K
                    tgt = torch.where(need, torch.where(torch.rand(n, generator=og, device=DEV) < ERR, oth, d0), tgt); need = torch.zeros_like(need)
                oa = S5.seek(R, tgt, st) if ERR else S5.p_oracle(R, st); oa = torch.zeros_like(oa) if t < SHOW else oa          # the carrier stands still on the screen beats (its turning there would tell where the due thing is before the room is seen)
                if SPLIT:
                    dec = carried & (oa == 4); need = need | (dec & (a != 4) & (torch.rand(n, generator=og, device=DEV) < .5)); oa = torch.where(dec, a, oa)   # its own choice stands at the decisive beat; declined, the carrier may go elsewhere
                if MIX:
                    oa = torch.where((torch.rand(n, generator=og, device=DEV) < MIX) & (t >= SHOW), a, oa)   # this beat is its own
                a = torch.where(carried, oa, a)                                             # the world moves its body; never a target
            al = R.alive.clone(); d = S5.due_of(R); r, kind, died = R.step(a)
            if TURN_EXTRA:
                R.head = (R.head + ((a == 3).float() - (a == 2).float()) * al.float() * TURN_EXTRA) % (2 * 3.141592653589793)   # this body turns further or less far per turn
            felt = r * 10; last = F.one_hot(a, ACTS).float() * al[:, None]                  # core_c0 line 180 (a dead body takes no act, as O.life)
            need = need | (kind >= 0)
            tch = (kind >= 0) & al; due_t += tch & (kind == d); wrong_t += tch & (kind != d)
            xs.append(x); hs.append(torch.cat([h, last], 1)); rs.append(felt)               # core_c0 line 182
            als.append(al)
            if not learn and t >= SHOW and t < L - 1:                                       # gate G1's raw material (alive room beats)
                with torch.no_grad():
                    p = net.pre(hs[-1]); q = F.avg_pool2d(R.picture(), 4).flatten(1)
                    do = al & (a == 4); tu = al & ((a == 2) | (a == 3))
                    G1 += torch.stack([do.sum(), ((p[:, FELT] - felt) ** 2)[do].sum(), (felt ** 2)[do].sum(),
                                       tu.sum(), ((p[:, :NPIC] - q) ** 2).mean(1)[tu].sum(), ((x[:, :NPIC] - q) ** 2).mean(1)[tu].sum(),
                                       (tch & (kind == d)).sum(), (tch & (kind == d) & (p[:, FELT] > 0)).sum(), (tch & (kind != d)).sum(), (tch & (kind != d) & (p[:, FELT] < 0)).sum()]).double()   # touch beats by kind: did it foretell feed (>0) / harm (<0)
    out = dict(due=due_t, wrong=wrong_t, alive=R.alive.clone(), store=R.store.clone(), g1=G1)
    if learn:
        H = torch.stack(hs); X = torch.stack(xs); rs = torch.stack(rs); P = net.pre(H[:-1]); tg = X[1:]
        with torch.no_grad():
            b1, b2 = tg.mean((0, 1)), (tg ** 2).mean((0, 1))                                # every channel's running variance, kept as msq is (the first batch sets it)
            if net.seen == 0:
                net.m1.copy_(b1); net.m2.copy_(b2); net.seen.fill_(1.)
            else:
                net.m1.mul_(.99).add_(.01 * b1); net.m2.mul_(.99).add_(.01 * b2)
            net.msq.mul_(.99).add_(.01 * ((P[..., FELT] - tg[..., FELT]) ** 2).mean())      # core_c0 line 192
            raw = (P - tg) ** 2; out.update(pic_mse=float(raw[..., :NPIC].mean()), felt_mse=float(raw[..., FELT].mean()), store_mse=float(raw[..., STORE].mean()))
        mk = torch.stack(als)[1:].float(); e_ = ((P - tg) ** 2) / net.var()
        if STREAMS:                                                                         # S5-A2: two streams of sense, each counted once - the world outside (picture, its own last act) and its own body (felt, store)
            per = (e_[..., :NPIC].sum(-1) + e_[..., STORE + 1:].sum(-1)) / (NPIC + ACTS) + e_[..., FELT:STORE + 1].mean(-1)
        else:
            per = e_.mean(-1)
        loss = (per * mk).sum() / mk.sum().clamp(min=1)   # a dead body senses nothing: beats after death are not in the loss   #                                      # core_c0 line 193, each channel over its own variance; nothing from reward (line 189)
        out["foretell"] = float(loss.detach())
        if net.phb > 0:                                                                     # core_c0 lines 197-208 with LONG = .97, BOTH, FARDET
            fr = net.far(H.detach())[..., 0]; ahead = torch.zeros_like(rs); run_ = torch.zeros(n, device=DEV)
            for t in reversed(range(L)):
                run_ = rs[t] + FADE * run_; ahead[t] = run_
            ahead = ahead - rs                                                              # only what lies beyond the next beat
            if BOOT:
                with torch.no_grad():
                    vmax = torch.stack([net.logits(H[t][:, :net.hid]).max(1).values for t in range(L)]); alv = torch.stack(als).float()
                    ahead = FADE * torch.cat([vmax[1:] * alv[1:], torch.zeros(1, n, device=DEV)])   # nothing beyond death or the last beat
            with torch.no_grad():
                net.msq2.mul_(.99).add_(.01 * ((fr - ahead) ** 2).mean())
            lf = ((fr - ahead) ** 2).mean(); loss = loss + lf; out["far"] = float(lf.detach())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()   # core_c0 line 209
        if BOOT and FARSTEPS and net.phb > 0:                                                # the lives just lived, gone over again by the far head only (state untouched; the target is what it foretold before these passes)
            Hd = H.detach(); alv = torch.stack(als).float()
            with torch.no_grad():
                vmax = torch.stack([net.logits(Hd[t][:, :net.hid]).max(1).values for t in range(L)]); tgt2 = FADE * torch.cat([vmax[1:] * alv[1:], torch.zeros(1, n, device=DEV)])
            for _ in range(FARSTEPS):
                lf2 = (((net.far(Hd)[..., 0] - tgt2) ** 2) * alv).sum() / alv.sum().clamp(min=1); net.opt_far.zero_grad(); lf2.backward(); net.opt_far.step()
    return out


def read(net, n=1024, seeds=(27933, 27934), carried=0., cond=None, policy=None):
    """Told Carry and told Turns by its own acts (carried > 0 only as a labelled diagnostic: the oracle moves that share)."""
    ceil = json.load(open(CEIL))["lives"] if CEIL.exists() else None; res = {}; net.eval()
    for w in ("carry", "turns"):
        tot = None
        for s in seeds:
            set_cond(cond or HOME); g = torch.Generator(device=DEV).manual_seed(s); R = make(w, n, g)
            if cond is not None:
                place_free(R, g)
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
    ap.add_argument("--streams", action="store_true"); ap.add_argument("--err", type=float, default=0.); ap.add_argument("--split", action="store_true"); ap.add_argument("--mix", type=float, default=0.); ap.add_argument("--sample", action="store_true"); ap.add_argument("--boot", action="store_true"); ap.add_argument("--farsteps", type=int, default=0); ap.add_argument("--vary", action="store_true"); ap.add_argument("--near", action="store_true")
    ap.add_argument("--read_carried", action="store_true")                                  # diagnostic: also read lives the oracle moves (labelled apart)
    a = ap.parse_args(); STREAMS = a.streams; ERR = a.err; SPLIT = a.split; MIX = a.mix; SAMPLE = a.sample; BOOT = a.boot; FARSTEPS = a.farsteps; assert not 90000 <= a.seed <= 99999 and a.seed not in (27933, 27934)
    carried = (.5 if a.phase == "a" else 0.) if a.carried is None else a.carried; tag = a.tag or a.phase
    torch.set_num_threads(2); torch.manual_seed(a.seed); g = torch.Generator(device=DEV).manual_seed(a.seed); og = torch.Generator(device=DEV).manual_seed(a.seed + 100000)
    net = RoomCore(a.hid).to(DEV); OUT.mkdir(parents=True, exist_ok=True)
    if a.src:                                                                               # grow on (its far head, if it had none grown, starts as it is)
        p = Path(a.src); net.load_state_dict(torch.load(p if p.exists() else OUT / a.src, map_location=DEV), strict=False)
    net.phb.fill_(1. if a.phase == "b" else 0.)
    opt = torch.optim.Adam(net.parameters(), 1e-3); net.opt_far = torch.optim.Adam(net.far.parameters(), 1e-3); W = sum(p.numel() for p in net.parameters())
    lev = 0; hist = []
    log = open(OUT / f"{tag}_{a.hid}_{a.seed}.jsonl", "w"); t0 = time.time(); acc = {}; cnt = 0
    for u in range(a.updates + 1):
        if u % a.log == 0 or u == a.updates:
            tr = {k: (float(f"{v / max(cnt, 1):.4e}") if k not in ("car_n", "own_n") else v) for k, v in acc.items()}
            for k in ("car", "own"):                                                        # what the lives since the last line were like: carried lives / its own
                if acc.get(k + "_n"):
                    tr[k] = dict(lives=int(acc[k + "_n"]), due_per_life=round(acc.pop(k + "_due") / acc[k + "_n"], 2), wrong_per_life=round(acc.pop(k + "_wrong") / acc[k + "_n"], 2), alive=round(acc.pop(k + "_alive") / acc[k + "_n"], 3))
            tr = {k: v for k, v in tr.items() if not k.startswith(("car_", "own_"))}
            row = dict(hid=a.hid, weights=W, phase=a.phase, carried=carried, n=a.n, update=u, level=lev, minutes=round((time.time() - t0) / 60, 1), msq=float(f"{float(net.msq):.3e}"), msq2=float(f"{float(net.msq2):.3e}"),
                       gpu_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20), train=tr, **read(net, a.read_n))
            if a.read_carried:
                row["oracle_moved_diagnostic"] = read(net, a.read_n, carried=1.)
            log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True); acc = {}; cnt = 0
        if u == a.updates:
            break
        if a.vary:
            set_cond({k: v[int(torch.randint(0, len(v), (1,), generator=g, device=DEV))] for k, v in VARY.items()})
        R = make(MODES[u % 10], a.n, g); car = torch.rand(a.n, generator=g, device=DEV) < carried
        if a.vary:
            place_free(R, g)
        if a.near:
            near(R, g, lev)
        o = live(net, R, g, learn=True, opt=opt, carried=car, og=og); cnt += 1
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
    torch.save(net.state_dict(), OUT / f"core_{tag}_{a.hid}_{a.seed}.pt")
