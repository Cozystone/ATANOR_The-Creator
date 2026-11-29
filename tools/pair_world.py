"""HL1 (atanor_os/WORLD_A_PROTOCOL.md): a learning-set device in the being's own body. Two things of different colour stand before it,
left and right; its first hand gesture takes the left one, its second the right one. One of them restores the body 8 beats later.
A problem lasts a few choices; then two other things come. In an OBJECT life the thing that restores stays the same thing through a
problem while the two change sides by lot; in a SIDE life the side that restores stays the same side while the things change sides
by lot. Both lives act, both can change what follows by what they take; they differ in which relation can be used again.
  PYTHONPATH=. python -m tools.pair_world OUT.json --being DIR      (the scripted check of the body's starting conditions; no being chooses)"""
import argparse, json, time
import numpy as np, torch
from tools.need_fork import DEV
from tools.a1_channel import V2
from tools.s4_kin import being
from tools.lever_world import LeverBody, BUSY, RISE, RISE_AT
from atanor_os.emerge import room3d_gpu as G
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel

S = 16; LX, RX, OY = 7, 9, 6                                               # the two places the things stand in (cells), two cells ahead of the body, left and right
PALETTE = [[0.95, 0.85, 0.15], [0.85, 0.20, 0.85], [0.15, 0.85, 0.85], [0.95, 0.55, 0.10], [0.55, 0.30, 0.90], [0.60, 0.90, 0.20], [0.95, 0.40, 0.55], [0.25, 0.45, 0.25],
           [0.90, 0.90, 0.90], [0.45, 0.20, 0.10], [0.10, 0.20, 0.60], [0.70, 0.70, 0.30]]            # twelve looks: the first eight for lives, the last four kept for the test
if G.COLOR.shape[0] < 6 + len(PALETTE):
    G.COLOR = torch.cat([G.COLOR[:6], torch.tensor(PALETTE)])
TRAIN, HELD = list(range(8)), list(range(8, 12)); TRIALS = 6


def layout():
    g = np.full((S, S), "#"); g[7:10, 7:10] = "."; g[1, 1] = "w"; g[1, 14] = "f"
    return ["".join(r) for r in g], dict(x0=8.5, ys=8.5, layout="pair", mirror=False)


class PairBody(LeverBody):
    def setup(self, gen, rule, pool=TRAIN, force_swap=False):
        n, d = self.n, self.dev; self.gen = gen; self.rule = rule; self.pool = pool; self.force_swap = force_swap; self.trials_per = TRIALS; self.plan = None; self.swapped = torch.zeros(n, dtype=torch.bool, device=d); self.left = torch.zeros(n, dtype=torch.long, device=d); self.right = torch.zeros(n, dtype=torch.long, device=d)
        self.good_obj = torch.zeros(n, dtype=torch.long, device=d); self.good_side = torch.ones(n, dtype=torch.long, device=d); self.trial = torch.zeros(n, dtype=torch.long, device=d); self.problem = torch.zeros(n, dtype=torch.long, device=d)
        self.swap_in = torch.full((n,), -1, dtype=torch.long, device=d); self.rose = torch.zeros(n, dtype=torch.bool, device=d); self.right_now = torch.zeros(n, dtype=torch.bool, device=d); self.took_obj = torch.full((n,), -1, dtype=torch.long, device=d)
        for i in range(n):
            self.new_problem(i)
        self.draw()

    def new_problem(self, i):
        p = torch.randperm(len(self.pool), generator=self.gen)[:2]; a, b = self.pool[int(p[0])], self.pool[int(p[1])]; self.left[i], self.right[i] = a, b
        self.good_obj[i] = a if torch.rand(1, generator=self.gen).item() < 0.5 else b; self.good_side[i] = 1 if torch.rand(1, generator=self.gen).item() < 0.5 else 2; self.trial[i] = 0; self.problem[i] += 1

    def draw(self):
        ar = torch.arange(self.n, device=self.dev); self.w.map[ar, LX, OY] = (6 + self.left).to(self.w.map.dtype); self.w.map[ar, RX, OY] = (6 + self.right).to(self.w.map.dtype)

    @torch.no_grad()
    def step(self, act, dt=None):
        f = RoomBody.step(self, act, dt); w = self.w; alive = ~w.dead; hd = self.hand[act]; press = (hd != 0) & (self.busy == 0) & alive
        obj = torch.where(hd == 1, self.left, self.right); right = press & ((obj == self.good_obj) if self.rule == "object" else (hd == self.good_side))
        self.pressed = torch.where(press, hd, torch.zeros_like(hd)); self.right_now = right; self.took_obj = torch.where(press, obj, torch.full_like(obj, -1))
        self.rise_in = torch.where(right, torch.full_like(self.rise_in, RISE_AT), self.rise_in); self.swap_in = torch.where(press, torch.full_like(self.swap_in, RISE_AT + 1), self.swap_in)
        self.busy = torch.where(press, torch.full_like(self.busy, BUSY), (self.busy - 1).clamp(min=0)); rise_now = (self.rise_in == 0) & alive; self.rose = rise_now
        if bool(rise_now.any()):
            low = w.store.argmin(1); idx = torch.nonzero(rise_now)[:, 0]; w.store[idx, low[idx]] = (w.store[idx, low[idx]] + RISE).clamp(max=1.0); f[idx, low[idx]] = True
        self.rise_in = torch.where(self.rise_in >= 0, self.rise_in - 1, self.rise_in)
        for i in torch.nonzero(self.swap_in == 0)[:, 0].tolist():        # after the outcome has had its beat: the next choice is set out (the things may have changed sides; a new pair after the last choice of a problem)
            self.trial[i] += 1
            if int(self.trial[i]) >= self.trials_per:
                self.new_problem(i); self.swapped[i] = False; continue
            if int(self.trial[i]) == 1 and self.plan is not None:        # the test: whether the things change sides between the first and second choice follows a balanced plan the body cannot foresee
                sw = bool(self.plan[(int(self.problem[i]) - 1) % len(self.plan)])
            else:
                sw = (self.force_swap and int(self.trial[i]) == 1) or torch.rand(1, generator=self.gen).item() < 0.5
            self.swapped[i] = sw
            if sw:
                self.left[i], self.right[i] = self.right[i].clone(), self.left[i].clone()
        if bool((self.swap_in == 0).any()):
            self.draw()
        self.swap_in = torch.where(self.swap_in >= 0, self.swap_in - 1, self.swap_in); w.dead |= (w.store <= 0).any(1)
        return f


def scripted(B, O, hand_rule, beats, info):
    """Judge's hands (they are told what the body is not): 'object' keeps the THING that restored it and leaves one that did not; 'side' does the same with the side; 'lot' takes by lot."""
    from tools.need_fork import place
    n = B.n; idx = {tuple(c): i for i, c in enumerate(B.combos)}; code = torch.tensor([idx[(0, 0, 0)], idx[(0, 0, 1)], idx[(0, 0, 2)]], device=DEV); rng = np.random.RandomState(5)
    want_obj = np.full(n, -1); want_side = rng.randint(1, 3, n); last = [None] * n; T2 = []; seen_before_second = []; sides = np.zeros(2, int)
    for t in range(beats):
        L, R_, tr = B.left.cpu().numpy(), B.right.cpu().numpy(), B.trial.cpu().numpy(); a = np.zeros(n, int)
        for i in range(n):
            if int(B.busy[i]) == 0:
                if hand_rule == "lot" or (tr[i] == 0):
                    a[i] = rng.randint(1, 3)
                elif hand_rule == "object":
                    a[i] = 1 if L[i] == want_obj[i] else 2
                else:
                    a[i] = want_side[i]
        B.w.store[:] = 0.75; B.w.dead[:] = False; B.step(code[torch.tensor(a, device=DEV)]); pr = B.pressed.cpu().numpy(); ok = B.right_now.cpu().numpy(); ob = B.took_obj.cpu().numpy(); ro = B.rose.cpu().numpy()
        for i in range(n):
            if pr[i]:
                sides[pr[i] - 1] += 1
                if tr[i] == 1 and last[i] is not None:
                    T2.append((last[i][2], bool(ok[i])))                 # (was the first choice right, is the second right)
                    seen_before_second.append(t - last[i][3] > RISE_AT)
                other = R_[i] if pr[i] == 1 else L[i]; want_obj[i] = ob[i] if ok[i] else other; want_side[i] = pr[i] if ok[i] else 3 - pr[i]; last[i] = (ob[i], pr[i], bool(ok[i]), t)
    T2 = np.array(T2); g = T2[:, 0]
    return dict(second_choices=len(T2), second_right_after_a_first_that_was_right=round(float(T2[g][:, 1].mean()), 3), second_right_after_a_first_that_was_wrong=round(float(T2[~g][:, 1].mean()), 3),
                first_outcome_felt_before_the_second_choice=round(float(np.mean(seen_before_second)), 3), presses_left_right=[int(sides[0]), int(sides[1])])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time()
    from tools.need_fork import place
    rows, info = layout(); r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md HL1 check")
    # (a) can the body tell the two things apart by its own senses: the same two things, sides exchanged - its picture and its inner input
    torch.manual_seed(1); gen = torch.Generator(); gen.manual_seed(1); n = 12; B = PairBody(n, rows, drain=1 / 50.0, seed=1, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.setup(gen, "object", HELD)
    O, Mi = being(B, n, a.being); every = torch.ones(n, dtype=torch.bool, device=DEV); B.w.store[:] = 0.75; place(B, info); O.reset(every)
    pic = []; inner = []
    for k in range(4):                                                    # the body standing still: the same arrangement twice (how much its senses differ with nothing changed), then the sides exchanged twice
        if k == 2:
            B.left, B.right = B.right.clone(), B.left.clone(); B.draw()
        rw = B.raw(); pic.append(rw[6].float().clone()); inner.append(O(rw).clone())
    same_p = float((pic[0] - pic[1]).abs().mean()); swap_p = float((pic[1] - pic[2]).abs().mean()); same_x = float((inner[0] - inner[1]).abs().mean()); swap_x = float((inner[1] - inner[2]).abs().mean()); after = float((inner[2] - inner[3]).abs().mean())
    colours = torch.stack([pic[0][i].reshape(-1, 3).float().unique(dim=0).shape[0] for i in range(1)]) if False else None
    r["senses"] = dict(picture_change_nothing_changed=round(same_p, 4), picture_change_sides_exchanged=round(swap_p, 4), inner_input_change_nothing_changed=round(same_x, 5), inner_input_change_sides_exchanged=round(swap_x, 5), inner_input_change_the_beat_after=round(after, 5),
                       share_of_the_picture_showing_the_two_things=round(float(((pic[0] - pic[2]).abs().sum(-1) > 1).float().mean()), 4))
    # (b), (c), (d): both can be taken, the first outcome is felt before the second choice, and what solves each test
    for rule in ("object", "side"):
        for hr in ("object", "side", "lot"):
            torch.manual_seed(2); gen = torch.Generator(); gen.manual_seed(2); B2 = PairBody(n, rows, drain=1 / 50.0, seed=2, device=DEV, regrow=None); B2.c.sensors[2] = Channel("vector", (3,), motion=True); B2.setup(gen, rule, HELD, force_swap=True); B2.w.store[:] = 0.75; place(B2, info)
            r[f"test where the {rule} stays | hand that follows the {hr}"] = scripted(B2, None, hr, 1500, info)
    r["seconds"] = round(time.time() - t0); print(json.dumps(r, indent=1)); json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
