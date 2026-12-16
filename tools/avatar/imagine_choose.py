"""Choosing by imagination (registered 2026-12-16; founder 11-27: "the world model chooses by imagination"). A read, no learning.
Each beat, for each of its 9 acts, it runs its OWN foretelling K beats ahead without acting: the first imagined act is the candidate,
the later ones are what it would itself choose in that imagined state (its own sum, argmax); the foretold senses are fed back into its
cell as if sensed. The candidate's worth = the felt it foretells along the way (faded by its own FADE) + its own sum at the end. It does
the candidate with the highest worth. Nothing is added: every number comes from its own foretelling and far head.
Compared with its usual choice (one beat: foretold felt + far head) on the same lives.
Run from Astra's branch root with the body's env: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt> [K] [seed] [n]
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, torch.nn.functional as F
import move_in as M, avatar_world as W
src = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 4; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 384000; n = int(sys.argv[4]) if len(sys.argv) > 4 else 128
import os
NA = int(os.environ.get("IMAG_ACTS", "9"))
FAMILIAR = os.environ.get("IMAG_FAMILIAR", "0") == "1"   # worth that knows where it has not been: trust each imagined worth by how familiar the imagined senses are                                          # diagnostic: imagine with the first NA acts only (5 = its old, well-known acts)
net = M.load(); M.enter(net); net.load_state_dict(torch.load(src, map_location=M.DEV)); net.eval(); R = M.R; A9 = M.A9; FADE = R.FADE


def imagine(t, lg, x, h):
    n_ = h.shape[0]; hh = h.repeat_interleave(NA, 0); xx = x.repeat_interleave(NA, 0); a = torch.arange(NA, device=M.DEV).repeat(n_)
    worth = torch.zeros(n_ * NA, device=M.DEV)
    with torch.no_grad():
        for k in range(K):
            p = net.fore(torch.cat([hh, F.one_hot(a, A9).float()], 1), xx)
            worth += (FADE ** k) * p[:, R.FELT]
            if FAMILIAR:                                                                 # how far the imagined senses lie from what it has lived, in its own
                z2 = ((p - net.m1) ** 2 / net.var()).mean(1)                            # running statistics (variance units); 1 = as usual as its life
                nov = nov + (z2 - 1).clamp(min=0) if k else (z2 - 1).clamp(min=0)
            xx = p; hh = net.cell(xx, hh); a = M.logits9(net, hh, xx)[:, :NA].argmax(1)
        worth += (FADE ** K) * M.logits9(net, hh, xx)[:, :NA].max(1).values
        if FAMILIAR:                                                                    # an unfamiliar imagining counts less; the rest is its usual one-beat worth
            trust = 1 / (1 + nov); worth = trust * worth + (1 - trust) * lg[:, :NA].reshape(-1)
    return worth.view(n_, NA).argmax(1)


def run(act):
    w = W.World(n, seed=seed); acts = []; harms = torch.zeros(n, device=M.DEV)
    def beat(b):
        acts.append(torch.where(b.al, b.a, torch.full_like(b.a, -1)).cpu())
    M.roll(net, w, act=act, beat=beat); A = torch.stack(acts); lived = (A >= 0) & (torch.arange(W.L)[:, None] >= W.DARK)
    share = [round(float((A[lived] == k).float().mean()), 3) for k in range(A9)]
    sw = (A[1:] != A[:-1]) & lived[1:] & lived[:-1]
    return dict(alive=round(float(w.alive.float().mean()), 4), meals=round(float(w.meals.mean()), 3), harms=round(float(w.harms.mean()), 3),
                top_turn=round(max(share[2], share[3]), 3), stay=share[0], gaze=round(sum(share[5:]), 3), switch=round(float(sw.float().sum() / lived[1:].sum()), 3), acts=share)


out = dict(src=Path(src).name, K=K, acts_imagined=NA, familiar=FAMILIAR, seed=seed, usual=run(None), imagined=run(imagine))
print(json.dumps(out), flush=True)
