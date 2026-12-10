"""K2 / J3-own (registered in OUTER_LOOP_THEORY.md before any growth): ledger D3, D4, D5, D6, D7 removed at once for the ordered job.
No layer: no hypothesis space, no rule of the job, no reading of pixels at fixed places, no belief painted into the picture, no
number of kinds. The demonstration (another frozen being's first presses in a told ordered-job life, drawn by the WORLD as a tile
of the pressed kind's colour and its bar bright if the press fed it, dark if it harmed it) is simply what the being's own eye sees
on the first E screen beats; then the neutral screen (it may still ask: press `do`, cost 0.10, the true banner from then on); then
the room. Whether what it watched becomes what it does is left to whole() alone, in growth beside its old lives.
  growth : updates cycle  demo life / the asking ordered-job life (half told) / the colleague life
  reads  : shown (full demo), hidden bars (nothing to learn from: should ask), shuffled order (order must matter), no demo at all
  PYTHONPATH=. python -m tools.k2_j3_own [--updates 1000] [--seed 27201] [--hid 128] [--src being_ask_turns_26961.pt]"""
import json, time, argparse, torch
from tools import og3_room as O
from tools import og_panel as PN
from tools import og_ask as A
from tools import og_colleague as K
from tools import og_whole as WH
from tools import j3_dev3 as J
from tools import j3_dev as JD
from tools import k_width_price as KW

N, EVAL = 256, 250
OUT = J.OUT


class DemoLife(J.TurnsAsk):
    """The ordered-job life whose first E screen beats show another's presses; nothing else is given."""
    def __init__(self, n, g, other, mode="", told=False):
        super().__init__(n, g); self.ev_k, self.on, self.bar = J.demonstrate(other, self, g, mode); self.mode = mode
        if told:
            self.told[:] = True

    def picture(self):
        if self.t >= J.E or self.mode == "none":
            return super().picture()
        n = self.n; ar = torch.arange(n, device=O.DEV); e = self.t; img = PN.BG.to(O.DEV)[None, None, None].expand(n, O.H_, O.W_, 3).clone(); img[:, :6] = PN.BAN0.to(O.DEV)
        on = self.on[:, e]; img[on, 14:30, 20:44] = self.col[ar, self.ev_k[:, e].clamp(min=0)][on][:, None, None]
        d = on & (self.bar[:, e] >= 0); img[d, :6] = self.bar[d, e][:, None, None, None].expand(-1, 6, O.W_, 3)
        img[:, 34:37, O.W_ // 2 - 1:O.W_ // 2 + 1] = 1.0
        return img.permute(0, 3, 1, 2).contiguous()

    def step(self, a):
        if self.t < J.E and self.mode != "none":                                        # while it watches, pressing `do` asks nothing (there is nobody to ask yet)
            return O.Room.step(self, torch.zeros_like(a))
        return super().step(a)


def read(net, other, n=1024, seeds=(27211, 27212)):
    A.COST, A.ANSWER = .10, True; out = {}
    for nm, kw in (("shown", dict()), ("hidden", dict(mode="hidden")), ("shuffled", dict(mode="shuffled")), ("no_demo", dict(mode="none")), ("told", dict(mode="none", told=True))):
        rows = []
        for s in seeds:
            g = torch.Generator(device=O.DEV).manual_seed(s); o = J.summ(J.live(net, DemoLife(n, g, other, **kw))); rows.append((o["alive"], o["first_due"], o["asked"], o["due_share"]))
        m = torch.tensor(rows).mean(0).tolist(); out[nm] = dict(alive=round(m[0], 4), first_due=round(m[1], 4), asked=round(m[2], 3), due_share=round(m[3], 3))
    g = torch.Generator(device=O.DEV).manual_seed(seeds[0]); A.ANSWER = False; o = J.summ(J.live(net, DemoLife(n, g, other))); A.ANSWER = True; out["shown_no_answer"] = dict(alive=o["alive"], first_due=o["first_due"], asked=o["asked"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--updates", type=int, default=1000); ap.add_argument("--seed", type=int, default=27201); ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--src", default=str(OUT / "being_ask_turns_26961.pt")); ap.add_argument("--other", default=str(OUT / "being_turnsb_26673.pt")); ap.add_argument("--read_only", action="store_true")
    a = ap.parse_args(); assert not 90000 <= a.seed <= 99999
    sd = torch.load(a.src, map_location=O.DEV); sd = sd["net"] if "net" in sd else sd; h0 = sd["cell.weight_hh"].shape[1]
    if a.hid == h0:
        net = O.Being(hid=h0, assoc=1).to(O.DEV); net.load_state_dict(sd)
    else:
        net = KW.widen(sd, a.hid)
    net.mem_on.fill_(1.); other = JD.load(a.other); torch.manual_seed(a.seed); g = torch.Generator(device=O.DEV).manual_seed(a.seed); opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    tag = f"k2_own_{a.hid}_{a.seed}"; log = open(OUT / f"{tag}.jsonl", "a" if a.read_only else "w"); t0 = time.time()
    for u in range(a.updates + 1):
        if u % EVAL == 0 or a.read_only:
            net.eval(); row = dict(update=u, minutes=round((time.time() - t0) / 60, 1), **read(net, other), colleague=WH.colleague(net)); net.train(); log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
        if u == a.updates or a.read_only:
            break
        A.COST, A.ANSWER = .10, True
        if u % 3 == 0:
            R = DemoLife(N, g, other)
        elif u % 3 == 1:
            R = J.TurnsAsk(N, g); R.told = torch.rand(N, generator=g, device=O.DEV) < .5
        else:
            A.COST = K.COST; R = K.Life(N, g)
        O.life(net, R, learn=True, opt=opt)
        if u % 250 == 249:
            torch.save(net.state_dict(), OUT / f"being_{tag}.pt")
    torch.save(net.state_dict(), OUT / f"being_{tag}.pt")
