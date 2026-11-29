"""HL1 reading of the eye (atanor_os/WORLD_A_PROTOCOL.md): a picture that changes shows only that a change of scene can be sensed. Is WHICH
thing stands WHERE kept in what the being's eye hands on (its inner input)? Readers are trained on the eight looks of the lives and
scored on the four looks never shown; the body stands still, its heading varied a little. No being chooses.
  PYTHONPATH=. python -m tools.pair_eye OUT.json --being DIR"""
import argparse, json, time
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being
from tools.pair_world import PairBody, layout, TRAIN, HELD, PALETTE
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time()
    rows, info = layout(); n = 64; torch.manual_seed(3); gen = torch.Generator(); gen.manual_seed(3); B = PairBody(n, rows, drain=1 / 50.0, seed=3, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.setup(gen, "object", TRAIN)
    O, Mi = being(B, n, a.being); every = torch.ones(n, dtype=torch.bool, device=DEV); pal = torch.tensor(PALETTE, device=DEV); rs = np.random.RandomState(3)

    def batch(pool):
        """Bodies standing still before two things drawn from `pool`; then the same things with the sides exchanged in half of the bodies. Returns inner input before, after, the two looks, whether exchanged."""
        L = torch.tensor(rs.choice(pool, n), device=DEV); R = torch.tensor([rs.choice([p for p in pool if p != int(l)]) for l in L], device=DEV); B.left, B.right = L.clone(), R.clone(); B.draw()
        B.w.store[:] = 0.75; place(B, info); B.w.head[:] = B.w.head + torch.tensor(rs.uniform(-0.2, 0.2, n), device=DEV, dtype=B.w.head.dtype); O.reset(every); O(B.raw()); x0 = O(B.raw()).clone()
        ex = torch.tensor(rs.rand(n) < 0.5, device=DEV); B.left = torch.where(ex, R, L); B.right = torch.where(ex, L, R); B.draw(); O(B.raw()); x1 = O(B.raw()).clone()
        return x0, x1, L, R, ex
    D = {k: [batch(TRAIN) for _ in range(40)] for k in ("train",)}; D["test"] = [batch(HELD) for _ in range(12)]; cat = lambda k, j: torch.cat([b[j] for b in D[k]])
    out = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md HL1 eye", inner_input_size=int(cat("train", 0).shape[1]), train_samples=int(cat("train", 0).shape[0]), test_samples=int(cat("test", 0).shape[0]))

    def ridge(X, Y, Xt, lam=1e-2):
        mu, sd = X.mean(0), X.std(0) + 1e-6; Xn = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, device=DEV)], 1); Xtn = torch.cat([(Xt - mu) / sd, torch.ones(len(Xt), 1, device=DEV)], 1)
        W = torch.linalg.solve(Xn.t() @ Xn + lam * len(X) * torch.eye(Xn.shape[1], device=DEV), Xn.t() @ Y); return Xtn @ W
    # (1) what stands left and what stands right: the look (its three colour numbers) read from the inner input, for looks never shown
    X, Xt = cat("train", 0).float(), cat("test", 0).float(); Y = torch.cat([pal[cat("train", 2)], pal[cat("train", 3)]], 1); Yt = torch.cat([pal[cat("test", 2)], pal[cat("test", 3)]], 1); P = ridge(X, Y, Xt)
    r2 = lambda p, y: float(1 - ((p - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
    out["look_read_from_inner_input_unseen_things"] = dict(left_r2=round(r2(P[:, :3], Yt[:, :3]), 3), right_r2=round(r2(P[:, 3:], Yt[:, 3:]), 3))
    # nearest of the four unseen looks: which thing is on the left
    hp = pal[torch.tensor(HELD, device=DEV)]; pick = ((P[:, None, :3] - hp[None]) ** 2).sum(-1).argmin(1); out["names_the_unseen_thing_on_the_left_of_4"] = round(float((torch.tensor(HELD, device=DEV)[pick] == cat("test", 2)).float().mean()), 3)
    # (2) did the two things change sides: read from the inner input before and after, for things never shown
    Xp = torch.cat([cat("train", 0), cat("train", 1), cat("train", 1) - cat("train", 0)], 1).float(); Xpt = torch.cat([cat("test", 0), cat("test", 1), cat("test", 1) - cat("test", 0)], 1).float(); ye = cat("train", 4).float()[:, None]; yet = cat("test", 4)
    torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Linear(Xp.shape[1], 128), torch.nn.ReLU(), torch.nn.Linear(128, 1)).to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); mu, sd = Xp.mean(0), Xp.std(0) + 1e-6
    for _ in range(2000):
        j = torch.randint(0, len(Xp), (128,), device=DEV); loss = torch.nn.functional.binary_cross_entropy_with_logits(net((Xp[j] - mu) / sd), ye[j]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = float(((net((Xpt - mu) / sd)[:, 0] > 0) == yet).float().mean()); acc_tr = float(((net((Xp - mu) / sd)[:, 0] > 0) == ye[:, 0].bool()).float().mean())
    out["exchange_read_from_inner_input"] = dict(unseen_things=round(acc, 3), things_of_the_lives=round(acc_tr, 3), chance=0.5); out["seconds"] = round(time.time() - t0)
    print(json.dumps(out, indent=1)); json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
