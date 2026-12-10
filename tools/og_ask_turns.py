"""OG-ask-turns (registered in OUTER_LOOP_THEORY.md before growth): does whole() alone move the being's asking to where the answer can
carry an ordered job? OG-whole asks always at beat 10 (its colleague-life habit); an ordered-job answer that late is worth nothing
(ask_turns_diag: told from beat 8 -> alive 16%, untold-and-asked 5.7%, told 41%). Growth: even updates a turns life with asking
(tools/j3_dev3.TurnsAsk: half told, half untold; press `do` on the screen = ask, cost 0.10, the true two-part banner from then on);
odd updates a colleague life as in OG-whole (its old asking lived beside). Nothing tells it when to ask.
  PYTHONPATH=. python -m tools.og_ask_turns [--updates 1000] [--seed 26961]"""
import json, time, argparse, torch
from tools import og3_room as O
from tools import og_ask as A
from tools import og_colleague as K
from tools import og_whole as WH
from tools import j3_dev3 as J
from tools import j3_dev as JD
from tools import ask_turns_diag as D

N, EVAL = 256, 250
OUT = J.OUT


def read(net, n=512, seed=26962):
    A.COST = .10; row = {}
    R = J.world(n, seed); R.told[:] = True; row["told"] = J.summ(J.live(net, R))
    row["untold"] = J.summ(J.live(net, J.world(n, seed)))
    R = J.world(n, seed); A.ANSWER = False; o = J.live(net, R); A.ANSWER = True; row["untold_no_answer"] = J.summ(o)
    row["ask_beat"] = D.ask_beats(net, n, seed)["beat_median"]
    return row


class Grow(J.TurnsAsk):
    def __init__(self, n, g):
        super().__init__(n, g); self.told = torch.rand(n, generator=g, device=O.DEV) < .5


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--updates", type=int, default=1000); ap.add_argument("--seed", type=int, default=26961)
    ap.add_argument("--src", default=str(OUT / "being_whole_26701.pt")); ap.add_argument("--stop", type=int, default=500)
    a = ap.parse_args(); assert not 90000 <= a.seed <= 99999
    torch.manual_seed(a.seed); g = torch.Generator(device=O.DEV).manual_seed(a.seed)
    net = JD.load(a.src); net.train(); opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    log = open(OUT / f"ask_turns_{a.seed}.jsonl", "w"); t0 = time.time()
    for u in range(a.updates + 1):
        if u % EVAL == 0:
            net.eval(); row = dict(update=u, minutes=round((time.time() - t0) / 60, 1), turns=read(net), colleague=WH.colleague(net)); net.train()
            log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
        if u == a.updates or (u == a.stop and row["turns"]["ask_beat"] >= 10 and row["turns"]["untold"]["alive"] < row["turns"]["told"]["alive"] - .25):              # registered stop rule
            break
        if u % 2 == 0:
            A.COST, A.ANSWER = .10, True; R = Grow(N, g)
        else:
            A.COST, A.ANSWER = K.COST, True; R = K.Life(N, g)
        O.life(net, R, learn=True, opt=opt)
    torch.save(net.state_dict(), OUT / f"being_ask_turns_{a.seed}.pt")
