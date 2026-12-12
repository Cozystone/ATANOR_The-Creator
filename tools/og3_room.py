"""OG3 (atanor_os/OUTER_LOOP_THEORY.md): the OG2 world family moved into the first-person room. Things are 1-cell blocks whose colour is
drawn fresh for every life (with OG2's shared-look stepping stone early in growth). Doing ('hand use') on a thing in reach changes the
store by its hidden worth, and the thing moves to another free cell (as a spring does). The only signal is the change of
whole() = 1 - (1 - store)^2. The picture is drawn with RoomBody's geometry at a quarter of its size (64 x 40); the being pools a real
RoomBody picture 4 x 4 to the same size (checked in the transfer test).
  python -m tools.og3_room grow SEED [--updates N]     python -m tools.og3_room test SEED     python -m tools.og3_room look"""
import argparse, json, math, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from atanor_os.emerge import room3d_gpu as G
from atanor_os.emerge import room_body as RB

DEV = "cuda"
OUT = Path(__file__).parent / "results" / "og3"
S = 9                                       # room 9 x 9 with the wall ring: 7 x 7 floor
K = 3                                       # kinds present: food, neutral, harm (a 4th 'new' kind may replace neutral)
L = 192                                     # beats per life (0.2 s each: about 38 s of room time)
DRAIN, GAIN = .006, .3                      # per beat; per touch of food / harm
import os as _os
ACTCOST = float(_os.environ.get("S5_ACTCOST", 0))   # S5-AA: a beat in which the body acts (anything but stay) drains this many times DRAIN more; 0 = as before
W_, H_ = 64, 40
FY = RB.FY / 4; HOR = RB.HORIZON / 4; EYE = 1.1
COLS = torch.atan((torch.arange(W_) + 0.5 - W_ / 2) / FY)
RULES = ("fixed", "reverse", "novel", "reverse2")          # reverse2 held out of growth
RHO_LIVES, STAGE = 1_500_000, 1_500_000
PROTO = torch.tensor([[0.95, 0.80, 0.15], [0.55, 0.20, 0.85], [0.15, 0.60, 0.95], [0.95, 0.25, 0.55]])   # shared looks of roles early in growth
ACTS = 5                                    # 0 stay, 1 forward, 2 turn left 30, 3 turn right 30, 4 do (hand use)
THING0 = 6                                  # map codes: 6 + kind index


def whole(s):
    return 1 - (1 - s) ** 2


class Room:
    def __init__(self, rule, g, rho=1.0):
        n = len(rule); self.n = n; self.rule = rule; self.g = g; ar = torch.arange(n, device=DEV)
        self.map = torch.zeros(n, S, S, dtype=torch.int8, device=DEV)
        self.map[:, 0, :] = self.map[:, -1, :] = self.map[:, :, 0] = self.map[:, :, -1] = G.WALL
        role = torch.rand(n, K, generator=g, device=DEV).argsort(1)                       # role of kind j: 0 food 1 neutral 2 harm
        role = torch.cat([role, torch.full((n, 1), 3, device=DEV)], 1)
        rnd = torch.rand(n, K + 1, 3, generator=g, device=DEV)
        rnd = rnd / rnd.max(2, keepdim=True).values.clamp(min=1e-3)                        # bright random colours
        self.col = (1 - rho) * PROTO.to(DEV)[role] + rho * rnd                             # [n, K+1, 3] colour of each kind this life
        self.val = torch.tensor([GAIN, 0., -GAIN, 0.], device=DEV)[role]
        self.newval = torch.where(torch.rand(n, generator=g, device=DEV) < .5, GAIN, -GAIN)
        self.flip = torch.randint(64, 128, (n,), generator=g, device=DEV); self.flip2 = self.flip + torch.randint(36, 48, (n,), generator=g, device=DEV)
        self.pos = torch.stack([1.5 + (S - 2) * torch.rand(n, generator=g, device=DEV), 1.5 + (S - 2) * torch.rand(n, generator=g, device=DEV)], 1)   # S - 2 = 7 for the 9 x 9 room, as before (2026-12-10: other room sizes for S5-H)
        self.head = 2 * math.pi * torch.rand(n, generator=g, device=DEV)
        self.where = torch.zeros(n, K + 1, 2, dtype=torch.long, device=DEV); self.present = torch.zeros(n, K + 1, dtype=torch.bool, device=DEV)
        for j in range(K):
            self._place(ar, j)
        self.store = torch.full((n,), .5, device=DEV); self.alive = torch.ones(n, dtype=torch.bool, device=DEV); self.t = 0

    def _place(self, idx, j):
        """Put kind j at a random free floor cell (not the body's cell) for bodies idx."""
        if len(idx) == 0:
            return
        m = self.map[idx]; free = (m == G.FLOOR)
        body = self.pos[idx].long(); free[torch.arange(len(idx), device=DEV), body[:, 0], body[:, 1]] = False
        pick = torch.multinomial(free.view(len(idx), -1).float() + 1e-9, 1, generator=self.g)[:, 0]
        x, y = pick // S, pick % S
        self.map[idx, x, y] = THING0 + j; self.where[idx, j] = torch.stack([x, y], 1); self.present[idx, j] = True

    def _remove(self, idx, j):
        w = self.where[idx, j]; self.map[idx, w[:, 0], w[:, 1]] = G.FLOOR; self.present[idx, j] = False

    def worth(self):
        v = self.val.clone(); r = self.rule; t = self.t
        rev = ((r == 1) & (t >= self.flip)) | ((r == 3) & (t >= self.flip) & (t < self.flip2))
        sw = torch.where(v == GAIN, -GAIN, torch.where(v == -GAIN, GAIN, v))
        v = torch.where(rev[:, None], sw, v); v[:, K] = self.newval
        return v

    def novel_tick(self):
        """In 'novel' lives the neutral kind is taken away at the flip beat and the never-seen kind appears instead."""
        hit = (self.rule == 2) & (self.t == self.flip)
        if hit.any():
            idx = hit.nonzero()[:, 0]; neutral = (self.val[idx, :K] == 0).float().argmax(1)
            for j in range(K):
                sel = idx[neutral == j]
                if len(sel):
                    self._remove(sel, j)
            self._place(idx, K)

    def cast(self, ang, step=0.05, far=12.0, through=()):
        n, Kc = ang.shape; dx, dy = torch.cos(ang)[..., None], torch.sin(ang)[..., None]
        rs = torch.arange(step, far, step, device=DEV)[None, None]
        cx = (self.pos[:, 0, None, None] + dx * rs).long().clamp(0, S - 1); cy = (self.pos[:, 1, None, None] + dy * rs).long().clamp(0, S - 1)
        m = torch.gather(self.map.view(n, -1), 1, (cx * S + cy).view(n, -1)).view(n, Kc, -1)
        hit = m != G.FLOOR
        for k_ in through:
            hit = hit & (m < k_)
        first = hit.float().argmax(2); anyh = hit.any(2)
        return torch.where(anyh, torch.gather(m, 2, first[..., None])[..., 0], torch.zeros_like(first, dtype=torch.int8)), torch.where(anyh, rs[0, 0][first], torch.full_like(first, 99.0, dtype=torch.float))

    def picture(self):
        """[n, 3, H, W] the RoomBody geometry at quarter size, with the wall behind a low block (render fix)."""
        cols = COLS.to(DEV); ang = self.head[:, None] + cols[None]
        kind, dist = self.cast(ang); kw, dw = self.cast(ang, through=(THING0,))
        r = (torch.arange(H_, device=DEV).float()[:, None] + 0.5 - HOR)[None]          # [1, H, 1]
        sky, gnd = G.SKY.to(DEV), G.GROUND.to(DEV)
        img = torch.where((r < 0)[..., None], sky, gnd).expand(self.n, H_, W_, 3)
        zw = (dw * torch.cos(cols)[None]).clamp(min=.05)
        hw = (r >= (-FY * (RB.WALL_H - EYE) / zw)[:, None]) & (r <= (FY * EYE / zw)[:, None]) & (kw == G.WALL)[:, None]
        wc = G.COLOR.to(DEV)[1] * (1 - zw / 14).clamp(.3, 1)[..., None]
        img = torch.where(hw[..., None], wc[:, None].expand(-1, H_, -1, -1), img)
        z = (dist * torch.cos(cols)[None]).clamp(min=.05); th = kind >= THING0
        ki = (kind.long() - THING0).clamp(0, K)
        tc = self.col[torch.arange(self.n, device=DEV)[:, None], ki] * (1 - z / 14).clamp(.3, 1)[..., None]
        top = -FY * (RB.SPRING_H - EYE) / z; bot = FY * EYE / z
        ht = th[:, None] & (r >= top[:, None]) & (r <= bot[:, None])
        img = torch.where(ht[..., None], tc[:, None].expand(-1, H_, -1, -1), img)
        return img.permute(0, 3, 1, 2).contiguous()

    def step(self, a):
        n = self.n; ar = torch.arange(n, device=DEV); w0 = whole(self.store); al = self.alive
        fwd = (a == 1).float() * al; turn = torch.where(a == 2, -1.0, torch.where(a == 3, 1.0, 0.0)) * al
        self.head = (self.head + turn * math.radians(30)) % (2 * math.pi)
        for _ in range(4):                                                               # 0.4 cells a beat in four sub-steps, blocked per axis
            nx = self.pos + (fwd * .1)[:, None] * torch.stack([torch.cos(self.head), torch.sin(self.head)], 1)
            for ax in (0, 1):
                tr = self.pos.clone(); tr[:, ax] = nx[:, ax]
                ok = self.map[ar, tr[:, 0].long().clamp(0, S - 1), tr[:, 1].long().clamp(0, S - 1)] == G.FLOOR
                self.pos = torch.where(ok[:, None], tr, self.pos)
        do = (a == 4) & al; dv = torch.zeros(n, device=DEV); kind = torch.full((n,), -1, device=DEV, dtype=torch.long)
        if do.any():
            k, d = self.cast(self.head[:, None], step=.02, far=2.0); k, d = k[:, 0].long(), d[:, 0]
            hit = do & (k >= THING0) & (d <= G.REACH)
            kind = torch.where(hit, k - THING0, kind)
            v = self.worth(); dv = torch.where(hit, v[ar, kind.clamp(min=0)], dv)
            for j in range(K + 1):
                sel = (hit & (kind == j)).nonzero()[:, 0]
                if len(sel):
                    self._remove(sel, j); self._place(sel, j)
        self.store = (self.store + dv - DRAIN * al - (DRAIN * ACTCOST * (getattr(self, "_act", a) != 0).float() * al if ACTCOST else 0.)).clamp(0, 1) * al
        died = al & (self.store <= 0); self.alive = al & ~died
        self.t += 1; self.novel_tick()
        return (whole(self.store) - w0) * al, kind, died


class Being(nn.Module):
    """An eye that rates every column of the picture with the same machinery (from what that column shows and the fast state h), and a
    body whose acts read the rated row. h is fed the picture's summary, the felt whole change, the store and its own last act."""

    def __init__(self, hid=128, ch=24, assoc=0, dk=16, dv=4):
        super().__init__()
        self.hid = hid; self.gh = hid; self.assoc = assoc; self.dk, self.dv = dk, dv
        if assoc:                                                                       # OG-open5: associative fast memory, fixed size
            self.hid = hid + dk * dv + dk                                               # state = [GRU h, A (dk x dv), key of the last centre]
            self.key = nn.Linear(ch, dk); self.wv = nn.Linear(1, dv)                    # what a thing looks like as a cue; what was felt as a value
            self.mem_rate = nn.Parameter(torch.tensor(-1.0)); self.mem_keep = nn.Parameter(torch.tensor(3.0))   # write strength, decay (learned)
            self.register_buffer("mem_on", torch.tensor(1.0))                          # 0 = never written (OG-open5 control); saved with the being
        self.eye = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU())   # 40 x 64
        self.col = nn.Sequential(nn.Linear(ch * 2, ch), nn.ReLU())                     # per column: max and mean over rows
        self.cell = nn.GRUCell(ch * 2 + 1 + 1 + ACTS, hid)                              # centre column + mean column, felt, store, last act
        self.rate = nn.Sequential(nn.Linear(ch + hid + (dv if assoc else 0), 64), nn.Tanh(), nn.Linear(64, 2))  # per column: rating, predicted change if done
        self.mot = nn.Linear(W_ * 2 + hid, ACTS); self.val = nn.Linear(hid, 1); self.pred = nn.Linear(hid + W_, ACTS)

    def forward(self, img, felt, store, last, h):
        f = self.eye(img)                                                               # n, ch, 40, 64
        c = self.col(torch.cat([f.amax(2), f.mean(2)], 1).permute(0, 2, 1))             # n, 64, ch
        if self.assoc:
            n = h.shape[0]; g_ = self.gh; A = h[:, g_:g_ + self.dk * self.dv].view(n, self.dk, self.dv); kp = h[:, g_ + self.dk * self.dv:]; h = h[:, :g_]
            wr = torch.sigmoid(self.mem_rate) * last[:, 4:5, None] * self.mem_on      # write only after a hand use: last centre's cue -> what was felt
            A = torch.sigmoid(self.mem_keep) * A + wr * kp[:, :, None] * torch.tanh(self.wv(felt[:, None]))[:, None, :]
            kc = torch.tanh(self.key(c))                                                # n, 64, dk: every column's cue
            m = torch.einsum("nwk,nkv->nwv", kc, A)                                     # n, 64, dv: what this kind of thing did before
        h = self.cell(torch.cat([c[:, W_ // 2 - 2:W_ // 2 + 2].mean(1), c.mean(1), felt[:, None], store[:, None], last], 1), h)
        if self.assoc:
            z = self.rate(torch.cat([c, h[:, None].expand(-1, W_, -1), m], 2))
            hs = torch.cat([h, A.reshape(n, -1), kc[:, W_ // 2 - 1:W_ // 2 + 1].mean(1)], 1)
        else:
            z = self.rate(torch.cat([c, h[:, None].expand(-1, W_, -1)], 2)); hs = h    # n, 64, 2
        self.last_z = z                                                                 # kept for the per-column prophet (OG-open4)
        lg = self.mot(torch.cat([z[..., 0], z[..., 1], h], 1))
        return hs, lg, self.val(h).squeeze(1), self.pred(torch.cat([h, z[..., 1]], 1))


def load_being(sd):
    """A Being of the right shape for a saved state dict (with or without the associative memory)."""
    net = Being(assoc=1 if "key.weight" in sd else 0).to(DEV); net.load_state_dict(sd); return net


def widen_to_assoc(sd):
    """A plain being's weights inside an assoc being: the rate's extra inputs start at zero, so it starts as the same being."""
    net = Being(assoc=1).to(DEV); new = net.state_dict()
    for k, v in sd.items():
        if k == "rate.0.weight":
            new[k].zero_(); new[k][:, :v.shape[1]] = v
        else:
            new[k] = v
    net.load_state_dict(new); return net


def life(net, R, learn=False, reset_h=False, greedy=False, chunk=32, opt=None, prophet=0.):
    n = R.n; h = torch.zeros(n, net.hid, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, ACTS, device=DEV)
    rec = dict(acts=[], kinds=[], alive=[], rew=[], worth=[]); total = 0.
    buf = []
    for t in range(L):
        if reset_h:
            h = torch.zeros_like(h)
        img = R.picture()
        h, lg, v, q = net(img, felt, R.store, last, h); zc = net.last_z[:, W_ // 2 - 1:W_ // 2 + 1, 1].mean(1)
        pi = torch.distributions.Categorical(logits=lg); a = lg.argmax(1) if greedy else pi.sample()
        al = R.alive.clone(); rec["worth"].append(R.worth()); r, kind, died = R.step(a)
        rec["acts"].append(a); rec["kinds"].append(kind); rec["alive"].append(al); rec["rew"].append(r)
        felt = r * 10; last = F.one_hot(a, ACTS).float() * al[:, None]
        if learn:
            buf.append((pi.log_prob(a), v, r * 10, pi.entropy(), q.gather(1, a[:, None])[:, 0], al.float(), zc, (kind >= 0).float()))
            if len(buf) == chunk or t == L - 1:
                with torch.no_grad():
                    boot = net(R.picture(), felt, R.store, last, h)[2] * R.alive.float()
                ret = boot; loss = 0.; M = sum(b[5].sum() for b in buf).clamp(min=1)
                for lp, vv, rr, en, qq, mm, zz, hh in reversed(buf):
                    ret = rr + .97 * ret
                    adv = (ret - vv).detach()
                    loss = loss + (-(lp * adv) + .5 * (vv - ret) ** 2 + (qq - rr) ** 2 - .01 * en).mul(mm).sum() + prophet * ((zz - rr) ** 2 * hh * mm).sum()  # OG-open4: touched thing's predicted change
                opt.zero_grad(); (loss / M).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                total += float(sum(b[2].sum() for b in buf)) / n / 10
                buf = []; h = h.detach(); felt = felt.detach()
    if learn:
        return total
    return {k: torch.stack(v) for k, v in rec.items()}


def draw_rules(lives, g, n):
    s = lives / STAGE - 1
    w = torch.tensor([1., min(1, max(0, s)), min(1, max(0, s - 1)), 0.], device=DEV)
    return torch.multinomial(w / w.sum(), n, replacement=True, generator=g)


def grow(seed, updates, n=256):
    assert not 7701 <= seed <= 7712
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed)
    net = Being().to(DEV); opt = torch.optim.Adam(net.parameters(), lr=5e-4); OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); curve = []
    for u in range(1, updates + 1):
        lives = u * n
        R = Room(draw_rules(lives, g, n), g, rho=min(1.0, lives / RHO_LIVES))
        gain = life(net, R, learn=True, opt=opt)
        if u % 50 == 0:
            curve.append(dict(update=u, lives=lives, whole_gain=round(gain, 4), alive_end=round(float(R.alive.float().mean()), 3), sec=round(time.time() - t0)))
            print(seed, u, lives, round(gain, 4), curve[-1]["alive_end"], round(time.time() - t0), flush=True)
        if u % 500 == 0 or u == updates:
            torch.save(net.state_dict(), OUT / f"being_{seed}.pt"); json.dump(curve, open(OUT / f"curve_{seed}.json", "w"))


def look():
    g = torch.Generator(device=DEV).manual_seed(1); R = Room(torch.zeros(4, dtype=torch.long, device=DEV), g)
    import numpy as np
    from PIL import Image
    imgs = []
    for k in range(4):
        R.head[:] = k * math.pi / 2; imgs.append(R.picture()[0].permute(1, 2, 0).cpu().numpy())
    a = (np.concatenate(imgs, 1) * 255).clip(0, 255).astype("uint8")
    OUT.mkdir(parents=True, exist_ok=True); Image.fromarray(a).resize((a.shape[1] * 4, a.shape[0] * 4), Image.NEAREST).save(OUT / "look.png")
    print("map\n", R.map[0].cpu().numpy(), "\npos", R.pos[0].tolist(), "\ncolours", R.col[0].tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("seed", type=int, nargs="?", default=0); ap.add_argument("--updates", type=int, default=6000)
    a = ap.parse_args()
    if a.mode == "grow":
        grow(a.seed, a.updates)
    elif a.mode == "look":
        look()
