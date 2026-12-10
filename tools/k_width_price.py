"""K-width price (registered in OUTER_LOOP_THEORY.md before any run; founder 2026-12-08: «신경망 9만 여 신경들이 너무 작아?»).
Is the being's size the wall? The asking being (being_ask_turns_26961: 91,064 weights, a fast state of 128 units) goes on growing in
the very life that grew it (even updates the ordered-job life with asking, odd updates the colleague life; whole() alone), twice from
the same start and the same seed: as it is, and with its fast state widened (128 -> --hid units). The widening adds units whose
outgoing weights start at zero, so at update 0 the wide being is the same being, number for number; whatever it gains it has to
grow into the new units itself.
  PYTHONPATH=. python -m tools.k_width_price --hid 128|512 [--updates 500] [--seed 27101]"""
import json, time, argparse, torch
from tools import og3_room as O
from tools import og_ask as A
from tools import og_colleague as K
from tools import og_whole as WH
from tools import j3_dev3 as J
from tools import ask_turns_diag as D
from tools import og_ask_turns as G

N, EVAL = 256, 250
OUT = J.OUT


def widen(sd, hid):
    """The same being with a fast state of `hid` units: old units keep every weight; new units read the world (small random input
    and recurrent rows) but nothing reads them yet (zero columns everywhere)."""
    net = O.Being(hid=hid, assoc=1).to(O.DEV); new = net.state_dict(); h0 = sd["cell.weight_hh"].shape[1]; g = torch.Generator(device="cpu").manual_seed(0)
    for k, v in sd.items():
        if k in ("cell.weight_ih", "cell.weight_hh", "cell.bias_ih", "cell.bias_hh"):
            t = torch.zeros_like(new[k])
            for b in range(3):                                                         # the GRU's three gate blocks: r, z, n
                if v.ndim == 2:
                    blk = torch.randn(hid, t.shape[1], generator=g).to(O.DEV) * .05; blk[:h0] = 0.
                    if k == "cell.weight_hh":
                        blk[:h0, :h0] = v[b * h0:(b + 1) * h0]
                    else:
                        blk[:h0] = v[b * h0:(b + 1) * h0]
                    t[b * hid:(b + 1) * hid] = blk
                else:
                    t[b * hid:b * hid + h0] = v[b * h0:(b + 1) * h0]
            new[k] = t
        elif k == "rate.0.weight":                                                      # inputs: column (24), state (hid), memory read (dv)
            t = torch.zeros_like(new[k]); ch = v.shape[1] - h0 - net.dv; t[:, :ch + h0] = v[:, :ch + h0]; t[:, ch + hid:] = v[:, ch + h0:]; new[k] = t
        elif k == "mot.weight":                                                         # inputs: ratings (2 x 64), state
            t = torch.zeros_like(new[k]); t[:, :v.shape[1]] = v; new[k] = t
        elif k == "val.weight":
            t = torch.zeros_like(new[k]); t[:, :h0] = v; new[k] = t
        elif k == "pred.weight":                                                        # inputs: state, predicted change (64)
            t = torch.zeros_like(new[k]); t[:, :h0] = v[:, :h0]; t[:, hid:] = v[:, h0:]; new[k] = t
        else:
            new[k] = v
    net.load_state_dict(new); return net


def read(net, n=2048, seeds=(27111, 27112)):
    A.COST = .10; rows = []
    for s in seeds:
        R = J.world(n, s); R.told[:] = True; A.ANSWER = True; t = J.summ(J.live(net, R)); u = J.summ(J.live(net, J.world(n, s))); rows.append((t["alive"], u["alive"], t["first_due"], u["first_due"], u["asked"], D.ask_beats(net, n, s)["beat_median"]))
    m = torch.tensor(rows).mean(0).tolist(); return dict(told_alive=round(m[0], 4), untold_alive=round(m[1], 4), told_first_due=round(m[2], 4), untold_first_due=round(m[3], 4), untold_asked=round(m[4], 3), ask_beat=m[5])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--hid", type=int, default=128); ap.add_argument("--updates", type=int, default=500); ap.add_argument("--seed", type=int, default=27101)
    ap.add_argument("--src", default=str(OUT / "being_ask_turns_26961.pt")); a = ap.parse_args(); assert not 90000 <= a.seed <= 99999
    sd = torch.load(a.src, map_location=O.DEV); sd = sd["net"] if "net" in sd else sd
    net = O.Being(assoc=1).to(O.DEV) if a.hid == 128 else widen(sd, a.hid)
    if a.hid == 128:
        net.load_state_dict(sd)
    net.mem_on.fill_(1.); torch.manual_seed(a.seed); g = torch.Generator(device=O.DEV).manual_seed(a.seed); opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    log = open(OUT / f"k_width_{a.hid}_{a.seed}.jsonl", "w"); t0 = time.time(); print(json.dumps(dict(hid=a.hid, weights=sum(p.numel() for p in net.parameters()))), flush=True)
    for u in range(a.updates + 1):
        if u % EVAL == 0:
            net.eval(); row = dict(update=u, minutes=round((time.time() - t0) / 60, 1), **read(net), colleague=WH.colleague(net)); net.train(); log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
        if u == a.updates:
            break
        if u % 2 == 0:
            A.COST, A.ANSWER = .10, True; R = G.Grow(N, g)
        else:
            A.COST, A.ANSWER = K.COST, True; R = K.Life(N, g)
        O.life(net, R, learn=True, opt=opt)
    torch.save(net.state_dict(), OUT / f"being_k_width_{a.hid}_{a.seed}.pt")
