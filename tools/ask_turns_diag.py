"""Diagnostic (not a gate): why does OG-whole's answer to asking not carry the ordered job?
Frozen being, the turns life with asking (tools/j3_dev3.TurnsAsk). Cells: told (banner from beat 0), told_from_k (the true two-part
banner appears only from beat k: the timing an answer would give), untold (it may ask; when it asks the answer appears from that beat),
and the beat at which it asks.
  PYTHONPATH=. python -m tools.ask_turns_diag [--src being_whole_26701.pt] [--n 512] [--seed 26955]"""
import json, argparse, os, torch
import torch.nn.functional as F
from tools import og3_room as O
from tools import og_ask as A
from tools import j3_dev3 as J
from tools import j3_dev as JD


class Late(J.TurnsAsk):
    k = 0

    def picture(self):
        self.told[:] = self.t >= self.k
        return super().picture()


def ask_beats(net, n, seed):
    R = J.world(n, seed); h = torch.zeros(n, net.hid, device=O.DEV); felt = torch.zeros(n, device=O.DEV); last = torch.zeros(n, O.ACTS, device=O.DEV)
    beat = torch.full((n,), -1, device=O.DEV)
    with torch.no_grad():
        for t in range(J.SHOW):
            h, lg, v, q = net(R.picture(), felt, R.store, last, h); a = lg.argmax(1); was = R.asked.clone()
            r, kind, died = R.step(a); beat = torch.where(R.asked & ~was, torch.full_like(beat, t), beat)
            felt = r * 10; last = F.one_hot(a, O.ACTS).float() * R.alive[:, None]
    b = beat[beat >= 0]
    return dict(asked=round(float((beat >= 0).float().mean()), 3), beat_median=float(b.median()) if len(b) else -1, beat_hist=torch.bincount(b.long(), minlength=J.SHOW).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default=str(J.OUT / "being_whole_26701.pt")); ap.add_argument("--n", type=int, default=512); ap.add_argument("--seed", type=int, default=26955)
    a = ap.parse_args(); A.COST = .10; torch.manual_seed(0); net = JD.load(a.src); out = dict(src=os.path.basename(a.src))
    R = J.world(a.n, a.seed); R.told[:] = True; out["told"] = J.summ(J.live(net, R))
    for k in (1, 2, 4, 8, 12):
        Late.k = k; g = torch.Generator(device=O.DEV).manual_seed(a.seed); A.ANSWER = True; R = Late(a.n, g); out[f"told_from_{k}"] = J.summ(J.live(net, R))
    out["untold"] = J.summ(J.live(net, J.world(a.n, a.seed))); out["ask_beats"] = ask_beats(net, a.n, a.seed)
    for k, v in out.items():
        print(k, json.dumps(v))
    json.dump(out, open(J.OUT / f"ask_turns_diag_{out['src'].replace('.pt', '')}.json", "w"), indent=1)

