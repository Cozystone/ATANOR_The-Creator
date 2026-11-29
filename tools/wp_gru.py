"""WP1 control (atanor_os/WORLD_A_PROTOCOL.md): the small recurrent learner of HL1, corrected - the value of the next state is now computed
from the same input the next choice will get (the act just done and the change just felt), not from the one before - at the WP1 device
(problems of 6, 30 or 60 choices). Eight independent learners a process; three hand acts; the change of its own wholeness is all it
values. Logged per choice as the being's; probes: right after a press the whole state is saved; one branch lives on, in the other the
press's outcome is flipped; the probability it gives to the same hand at the first free beat and the next hand pressed are read.
  PYTHONPATH=. python -m tools.wp_gru OUT.json --being DIR --life object|side --trials 6|30|60 --seed N"""
import argparse, copy, json, random, threading, time, types
import numpy as np, torch, torch.nn as nn
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being
from tools.pair_world import PairBody, layout, TRAIN
from tools.pair_gru import Learner
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel

for _t in (types.ModuleType, torch.Generator, type(threading.Lock()), type(threading.RLock())):
    copy._deepcopy_dispatch[_t] = lambda x_, memo_: x_


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--life", required=True, choices=["object", "side"]); ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--n", type=int, default=8); ap.add_argument("--beats", type=int, default=6000); ap.add_argument("--probe-from", type=int, default=1000); ap.add_argument("--probe-every", type=int, default=500)
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time(); n = a.n; rows, info = layout(); torch.manual_seed(a.seed); gen = torch.Generator(); gen.manual_seed(a.seed + 5)
    B = PairBody(n, rows, drain=1 / 50.0, seed=a.seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.setup(gen, a.life, TRAIN); B.trials_per = a.trials; O, Mi = being(B, n, a.being); every = torch.ones(n, dtype=torch.bool, device=DEV)
    B.w.store[:] = 0.75; place(B, info); O.reset(every); x = O(B.raw()); d = x.shape[1]; G = Mi.going; ins = [G.ins[2], G.ins[1]]; idx = {tuple(c): i for i, c in enumerate(B.combos)}; code = torch.tensor([idx[(0, 0, 0)], idx[(0, 0, 1)], idx[(0, 0, 2)]], device=DEV)
    nets = [Learner(d).to(DEV) for _ in range(n)]; opts = [torch.optim.Adam(m.parameters(), 3e-3) for m in nets]
    S = dict(B=B, O=O, nets=nets, opts=opts, x=x, h=[torch.zeros(1, 64, device=DEV) for _ in range(n)], last=torch.zeros(n, 4, device=DEV), buf=[[] for _ in range(n)], seen=(B.left.cpu().numpy().copy(), B.right.cpu().numpy().copy()), probs=None)
    whole = lambda x_: 1 - (1 - x_[:, ins].clamp(0, 1)).square().mean(1)

    def beat(learn=True):
        B_, O_ = S["B"], S["O"]; x = S["x"]; tr = B_.trial.cpu().numpy().copy(); pb = B_.problem.cpu().numpy().copy(); took_pair = (B_.left.cpu().numpy().copy(), B_.right.cpu().numpy().copy()); seen = S["seen"]; acts = []; probs = []
        o = torch.cat([x.detach(), S["last"]], 1)
        for i in range(n):
            lg, v, h = S["nets"][i](o[i:i + 1], S["h"][i]); dist = torch.distributions.Categorical(logits=lg); a_ = dist.sample(); S["h"][i] = h; acts.append(int(a_)); probs.append(torch.softmax(lg, -1)[0].detach().cpu().numpy()); S["buf"][i].append([dist.log_prob(a_), v, dist.entropy(), None])
        S["probs"] = np.array(probs); act = code[torch.tensor(acts, device=DEV)]; B_.step(act); x2 = O_(B_.raw()); r = (whole(x2) - whole(x)).detach() * 10.0; dead = B_.dead.clone()
        new_last = torch.cat([nn.functional.one_hot(torch.tensor(acts, device=DEV), 3).float(), r[:, None]], 1)      # what the next choice will be given; the value of the next state is read from the same
        for i in range(n):
            S["buf"][i][-1][3] = float(r[i]) if not bool(dead[i]) else -1.0
            if len(S["buf"][i]) >= 20 or bool(dead[i]):
                if learn:
                    with torch.no_grad():
                        R = 0.0 if bool(dead[i]) else float(S["nets"][i](torch.cat([x2[i:i + 1].detach(), new_last[i:i + 1]], 1), S["h"][i])[1])
                    loss = 0.0
                    for lp, v, en, rw in reversed(S["buf"][i]):
                        R = rw + 0.95 * R; adv = R - v; loss = loss - lp * adv.detach() + 0.5 * adv.pow(2) - 0.01 * en
                    S["opts"][i].zero_grad(); loss.sum().backward(); S["opts"][i].step()
                S["buf"][i] = []; S["h"][i] = S["h"][i].detach()
        S["last"] = new_last; out = dict(pr=B_.pressed.cpu().numpy().copy(), obj=B_.took_obj.cpu().numpy().copy(), ok=B_.right_now.cpu().numpy().copy(), died=dead.cpu().numpy().copy(), tr=tr, pb=pb,
                                         aligned=(seen[0] == took_pair[0]) & (seen[1] == took_pair[1]))
        if bool(dead.any()):
            B_.w.store[dead] = 0.75; B_.w.dead[dead] = False; B_.busy[dead] = 0; B_.rise_in[dead] = -1; B_.swap_in[dead] = -1; x2 = O_(B_.raw())
            for i in torch.nonzero(dead)[:, 0].tolist():
                S["h"][i] = torch.zeros(1, 64, device=DEV); S["buf"][i] = []
        S["x"] = x2; S["seen"] = (B_.left.cpu().numpy().copy(), B_.right.cpu().numpy().copy()); return out

    def save():
        S["h"] = [h.detach() for h in S["h"]]; S["buf"] = [[] for _ in range(n)]; S["x"] = S["x"].detach(); S["last"] = S["last"].detach()
        return copy.deepcopy(S), gen.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, np.random.get_state(), random.getstate()

    def load(pack):
        snap, gs, ts, cs, ns, rs = pack; S.update(copy.deepcopy(snap)); S["B"].gen = gen; gen.set_state(gs); torch.set_rng_state(ts); np.random.set_state(ns); random.setstate(rs)
        if cs is not None:
            torch.cuda.set_rng_state_all(cs)

    def branch(flip, who):
        """All learners live on; flip = the outcome of the press just taken is reversed for the learners in `who`. Per learner in `who`: the probability of the same hand at its first free beat, and the next hand pressed."""
        B_ = S["B"]
        if flip:
            for i in who:
                B_.rise_in[i] = -1 if int(B_.rise_in[i]) >= 0 else 7
        pf = {}; nh = {}
        for _ in range(80):
            free = (B_.busy == 0).cpu().numpy(); pending = [i for i in who if i not in nh]
            if not pending:
                break
            o = beat()
            for i in pending:
                if free[i] and i not in pf:
                    pf[i] = S["probs"][i]
                if o["died"][i]:
                    nh[i] = None
                elif o["pr"][i]:
                    nh[i] = int(o["pr"][i])
        return pf, nh

    life = [[] for _ in range(n)]; probes = [[] for _ in range(n)]; nxt = np.full(n, a.probe_from); died_in = [set() for _ in range(n)]; mis = np.zeros(n, int); t = 0
    while t < a.beats:
        o = beat(); t += 1; who = []
        for i in range(n):
            if o["died"][i]:
                died_in[i].add(int(o["pb"][i]))
            if o["pr"][i]:
                mis[i] += not o["aligned"][i]; life[i].append((t, int(o["pb"][i]), int(o["tr"][i]), int(o["pr"][i]), int(o["obj"][i]), int(o["ok"][i])))
                if t >= nxt[i] and int(o["tr"][i]) + 1 < a.trials:
                    who.append(i); nxt[i] += a.probe_every
        if who:
            hand = {i: int(o["pr"][i]) for i in who}; right = {i: bool(o["ok"][i]) for i in who}; pack = save(); pa, na = branch(False, who); load(pack); pb_, nb = branch(True, who); load(pack)
            for i in who:
                h = hand[i]
                probes[i].append(dict(t=t, trial=int(o["tr"][i]), hand=h, was_right=right[i], p_same_as_lived=None if i not in pa else round(float(pa[i][h]), 4), p_same_flipped=None if i not in pb_ else round(float(pb_[i][h]), 4),
                                      next_same_as_lived=None if na.get(i) is None else bool(na[i] == h), next_same_flipped=None if nb.get(i) is None else bool(nb[i] == h)))
    learners = [dict(seed=a.seed * 100 + i, presses=len(life[i]), problems_met=max([c[1] for c in life[i]] or [0]), problems_with_a_death=len(died_in[i]), presses_where_the_seen_arrangement_was_not_the_one_taken=int(mis[i]), choices=[list(c) for c in life[i]], probes=probes[i]) for i in range(n)]
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md WP1 control", who="recurrent", life=a.life, trials=a.trials, seed=a.seed, beats=a.beats, learners=learners, seconds=round(time.time() - t0))
    print(json.dumps(dict(life=a.life, trials=a.trials, seconds=r["seconds"], presses=[l["presses"] for l in learners], misaligned=int(mis.sum()))), flush=True); json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
