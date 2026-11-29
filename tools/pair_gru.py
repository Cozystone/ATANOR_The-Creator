"""HL1 control (atanor_os/WORLD_A_PROTOCOL.md): a small recurrent learner at the same two-thing device - the same inner input from the
being's eye and insides at the same beats, the same outcomes, the same beats of life, the same cloned tests at checkpoints. It has
three hand acts only (rest / first / second), which makes its search easier than the being's 90 gestures: it answers "can a simple
motor system solve this from these senses at this budget", not "is the being's memory worse". Eight independent learners a process.
  PYTHONPATH=. python -m tools.pair_gru OUT.json --being DIR --life object|side [--seed 9401]"""
import argparse, copy, json, random, threading, time, types
import numpy as np, torch, torch.nn as nn
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being
from tools.pair_world import PairBody, layout, TRAIN, HELD
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel

for _t in (types.ModuleType, torch.Generator, type(threading.Lock()), type(threading.RLock())):
    copy._deepcopy_dispatch[_t] = lambda x_, memo_: x_


class Learner(nn.Module):
    def __init__(self, d):
        super().__init__(); self.inp = nn.Linear(d + 4, 64); self.gru = nn.GRUCell(64, 64); self.pi = nn.Linear(64, 3); self.v = nn.Linear(64, 1)

    def forward(self, o, h):
        h = self.gru(torch.tanh(self.inp(o)), h); return self.pi(h), self.v(h)[:, 0], h


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--life", required=True, choices=["object", "side"]); ap.add_argument("--seed", type=int, default=9401)
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--beats", type=int, default=6000); ap.add_argument("--every", type=int, default=2000); ap.add_argument("--problems", type=int, default=12); ap.add_argument("--cap", type=int, default=1600)
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time(); n = a.n; rows, info = layout(); torch.manual_seed(a.seed); gen = torch.Generator(); gen.manual_seed(a.seed + 5)
    B = PairBody(n, rows, drain=1 / 50.0, seed=a.seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.setup(gen, a.life, TRAIN); O, Mi = being(B, n, a.being); every = torch.ones(n, dtype=torch.bool, device=DEV)
    B.w.store[:] = 0.75; place(B, info); O.reset(every); x = O(B.raw()); d = x.shape[1]; G = Mi.going; ins = [G.ins[2], G.ins[1]]; idx = {tuple(c): i for i, c in enumerate(B.combos)}; code = torch.tensor([idx[(0, 0, 0)], idx[(0, 0, 1)], idx[(0, 0, 2)]], device=DEV)
    nets = [Learner(d).to(DEV) for _ in range(n)]; opts = [torch.optim.Adam(m.parameters(), 3e-3) for m in nets]
    S = dict(B=B, O=O, nets=nets, opts=opts, x=x, h=[torch.zeros(1, 64, device=DEV) for _ in range(n)], last=torch.zeros(n, 4, device=DEV), buf=[[] for _ in range(n)])
    whole = lambda x_: 1 - (1 - x_[:, ins].clamp(0, 1)).square().mean(1)

    def beat(learn=True):
        B_, O_ = S["B"], S["O"]; x = S["x"]; tr = B_.trial.cpu().numpy().copy(); pb = B_.problem.cpu().numpy().copy(); sw = B_.swapped.cpu().numpy().copy(); acts = []; o = torch.cat([x.detach(), S["last"]], 1)
        for i in range(n):
            lg, v, h = S["nets"][i](o[i:i + 1], S["h"][i]); dist = torch.distributions.Categorical(logits=lg); a_ = dist.sample(); S["h"][i] = h; acts.append(int(a_)); S["buf"][i].append([dist.log_prob(a_), v, dist.entropy(), None])
        act = code[torch.tensor(acts, device=DEV)]; B_.step(act); x2 = O_(B_.raw()); r = (whole(x2) - whole(x)).detach() * 10.0; dead = B_.dead.clone()
        for i in range(n):
            S["buf"][i][-1][3] = float(r[i]) if not bool(dead[i]) else -1.0
            if learn and (len(S["buf"][i]) >= 20 or bool(dead[i])):       # the only thing it values: the change of its own wholeness (the first bedrock); twenty beats at a time
                with torch.no_grad():
                    R = 0.0 if bool(dead[i]) else float(S["nets"][i](torch.cat([x2[i:i + 1].detach(), S["last"][i:i + 1]], 1), S["h"][i])[1])
                loss = 0.0
                for lp, v, en, rw in reversed(S["buf"][i]):
                    R = rw + 0.95 * R; adv = R - v; loss = loss - lp * adv.detach() + 0.5 * adv.pow(2) - 0.01 * en
                S["opts"][i].zero_grad(); loss.sum().backward(); S["opts"][i].step(); S["buf"][i] = []; S["h"][i] = S["h"][i].detach()
            elif not learn and len(S["buf"][i]) >= 20:
                S["buf"][i] = []; S["h"][i] = S["h"][i].detach()
        S["last"] = torch.cat([nn.functional.one_hot(torch.tensor(acts, device=DEV), 3).float(), r[:, None]], 1); out = (B_.pressed.cpu().numpy().copy(), B_.took_obj.cpu().numpy().copy(), B_.right_now.cpu().numpy().copy(), dead.cpu().numpy().copy(), tr, pb, sw)
        if bool(dead.any()):                                              # a life ends and the body is filled again; the learner goes on
            B_.w.store[dead] = 0.75; B_.w.dead[dead] = False; B_.busy[dead] = 0; B_.rise_in[dead] = -1; B_.swap_in[dead] = -1; x2 = O_(B_.raw())
            for i in torch.nonzero(dead)[:, 0].tolist():
                S["h"][i] = torch.zeros(1, 64, device=DEV); S["buf"][i] = []
        S["x"] = x2; return out

    def save():
        S["h"] = [h.detach() for h in S["h"]]; S["buf"] = [[] for _ in range(n)]; S["x"] = S["x"].detach(); S["last"] = S["last"].detach()      # what is being learned from at this very beat is let go: a saved life holds no half-built step
        return copy.deepcopy(S), gen.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, np.random.get_state(), random.getstate()

    def load(pack):
        snap, gs, ts, cs, ns, rs = pack; S.update(copy.deepcopy(snap)); S["B"].gen = gen; gen.set_state(gs); torch.set_rng_state(ts); np.random.set_state(ns); random.setstate(rs)
        if cs is not None:
            torch.cuda.set_rng_state_all(cs)

    def test(form, t):
        B_ = S["B"]; rs = np.random.RandomState(a.seed * 7 + t + (0 if form == "object" else 1)); plan = [True] * (a.problems // 2) + [False] * (a.problems - a.problems // 2); rs.shuffle(plan)
        B_.rule = form; B_.pool = HELD; B_.trials_per = 3; B_.plan = plan; B_.problem[:] = 0
        for i in range(n):
            B_.new_problem(i)
        B_.swapped[:] = False; B_.draw(); B_.busy[:] = 0; B_.rise_in[:] = -1; B_.swap_in[:] = -1; P = [dict() for _ in range(n)]; dead_ = [set() for _ in range(n)]
        for _ in range(a.cap):
            pr, obj, ok, died, tr, pb, sw = beat()
            if (pb > a.problems).all():
                break
            for i in range(n):
                if died[i]:
                    dead_[i].add(int(pb[i]))
                if pr[i] and pb[i] <= a.problems:
                    P[i].setdefault(int(pb[i]), []).append(dict(trial=int(tr[i]), hand=int(pr[i]), obj=int(obj[i]), right=bool(ok[i]), exchanged_before=bool(sw[i])))
        out = []
        for i in range(n):
            L_ = []
            for pb, L in sorted(P[i].items()):
                if pb in dead_[i] or len(L) < 2 or L[0]["trial"] != 0 or L[1]["trial"] != 1:
                    continue
                L_.append(dict(first_right=L[0]["right"], exchanged=L[1]["exchanged_before"], second_right=L[1]["right"], second_same_hand=L[1]["hand"] == L[0]["hand"], second_same_thing=L[1]["obj"] == L[0]["obj"], third_right=(L[2]["right"] if len(L) > 2 and L[2]["trial"] == 2 else None)))
            out.append(L_)
        return out

    life = [[] for _ in range(n)]; tests = {}; t = 0
    while True:
        if t % a.every == 0:
            pack = save(); tests[t] = {}
            for form in ("object", "side"):
                tests[t][form] = test(form, t); load(pack)
            print("checkpoint", t, "s", round(time.time() - t0), flush=True)
        if t >= a.beats:
            break
        pr, obj, ok, died, tr, pb, sw = beat(); t += 1
        for i in range(n):
            if pr[i]:
                life[i].append((t, int(pb[i]), int(tr[i]), int(pr[i]), int(obj[i]), int(ok[i])))
    learners = []
    for i in range(n):
        L = np.array(life[i]) if life[i] else np.zeros((0, 6), int)
        learners.append(dict(seed=a.seed * 100 + i, choices_made=int(len(L)), problems_completed=int(L[:, 1].max()) if len(L) else 0, choices_by_checkpoint={str(c): int((L[:, 0] <= c).sum()) for c in tests}, problems_completed_by_checkpoint={str(c): int(L[L[:, 0] <= c][:, 1].max()) if (L[:, 0] <= c).any() else 0 for c in tests},
                             right_in_life_by_choice_within_problem={str(k): (round(float(L[L[:, 2] == k][:, 5].mean()), 3) if (L[:, 2] == k).any() else None) for k in range(6)}, right_in_life_last_third=round(float(L[L[:, 0] > a.beats * 2 // 3][:, 5].mean()), 3) if (L[:, 0] > a.beats * 2 // 3).any() else None,
                             tests={str(k): {f: v[f][i] for f in v} for k, v in tests.items()}))
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md HL1 control", life=a.life, kind="recurrent learner, three hand acts", beats=a.beats, learners=learners, seconds=round(time.time() - t0))
    print(json.dumps(dict(life=a.life, seconds=r["seconds"], right_last_third=[l["right_in_life_last_third"] for l in learners], choices=[l["choices_made"] for l in learners])), flush=True); json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
