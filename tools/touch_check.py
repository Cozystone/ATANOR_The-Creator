"""TC1 scripted check of the skin (atanor_os/WORLD_A_PROTOCOL.md; no being): the touch follows hand and lever, and foretells nothing.
  PYTHONPATH=. python -m tools.touch_check OUT.json"""
import json, sys
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.lever_world import layout
from tools.device_fault import FaultBody
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel

V2["on"] = True; RoomBody.default_eye = 1.1; RoomBody.default_cues = True
KINDS = ("answering", "moved, the old lever pushed", "dead"); per = 16; n = per * len(KINDS); rows, info = layout(); torch.manual_seed(9971); gen = torch.Generator(); gen.manual_seed(9971)
B = FaultBody(n, rows, drain=1 / 50.0, seed=9971, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.setup(torch.zeros(n, device=DEV), gen); B.touch = True
B.work[:] = 1; B.nxt[:] = 10 ** 6; B.mode[per:2 * per] = 2; B.work[per:2 * per] = 2; B.mode[2 * per:] = 3; B.w.store[:] = 0.75; place(B, info)
idx = {tuple(c): i for i, c in enumerate(B.combos)}; code = torch.tensor([idx[(0, 0, 0)], idx[(0, 0, 1)]], device=DEV); rng = np.random.default_rng(1); T = 600
feel = np.zeros((T, n), np.float32); inp = np.zeros((T, n), int); acc = np.zeros((T, n), int); rose = np.zeros((T, n), bool); other = np.zeros((T, n), np.float32)
for t in range(T):
    a = (rng.random(n) < 0.5).astype(int)                                 # a hand that pushes the first lever on half the beats, whatever happens
    B.w.store[:] = 0.75; B.w.dead[:] = False; B.step(code[torch.tensor(a, device=DEV)]); r = B.raw()
    feel[t] = r[3][:, 19].cpu().numpy(); other[t] = r[3][:, :19].sum(1).cpu().numpy(); inp[t] = a; acc[t] = B.pressed.cpu().numpy() > 0; rose[t] = B.rose.cpu().numpy()
out = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md TC1 skin check", give_exactly_when_the_lever_travels=bool(((feel == 0.5) == (acc == 1)).all()), stop_exactly_when_pushing_a_locked_lever=bool(((feel == 1.0) == ((inp == 1) & (acc == 0))).all()),
           nothing_when_no_hand=bool(((feel == 0) == (inp == 0)).all()), rest_of_the_skin_unchanged=bool(np.ptp(other) < 1e-6), by_kind={})
for k, name in enumerate(KINDS):
    S = slice(k * per, (k + 1) * per); g = feel[:T - 8, S] == 0.5; st = feel[:T - 8, S] == 1.0
    out["by_kind"][name] = dict(gives=int(g.sum()), stops=int(st.sum()), share_of_beats_with_a_give=round(float(g.mean()), 4), gives_followed_by_a_rise_8_beats_later=round(float(rose[8:, S][g].mean()), 3), stops_followed_by_a_rise_8_beats_later=round(float(rose[8:, S][st].mean()), 3))
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[1], "w"), indent=1)
