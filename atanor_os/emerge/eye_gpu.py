"""정본 중심와 눈 (packages/eye/fovea.py, 읽기 전용)을 몸 여럿에 한꺼번에 GPU로 - 같은 셈 (공통 접면: 방과 마크가 같은 눈 길을 쓰게).
정본의 RetinaSpec(fovea_px=16, rings=4, ring_px=16, falloff=2, ring_peak=True), 고정점 관성 0.45, 놀람 격자 12를 그대로 따른다.
  ret = RetinaGPU(n, H, W); out = ret.look(rgb)   # rgb [n, H, W, 3] 0~255 float -> [n, 27, 16, 16] (0~1): 가운데 + 고리 4 + 고리의 센 빛깔 4
정본과 다를 수 있는 곳 (재서 적음): 정수 배가 아닌 줄이기 (놀람 격자 160/12)는 영역 평균을 adaptive pooling으로 (cv2 INTER_AREA와 아주 조금 다름).

Newborn eye (founder 12-17: "신생아 눈 층 바뀐 것들까지 통합해서 RetinaGPU 개선"; what and why: atanor_os/NEWBORN_EYE_1213.md).
Off by default: RetinaGPU(n, H, W) is the canon eye exactly as before. RetinaGPU(..., newborn=True) or ATANOR_NEWBORN=1 adds what a
human is BORN with, at newborn strength (moved here from tools/cam_being/cam_being_flow.py / cam_being_octo.py, 12-13/14):
  - saccades only, no smooth pursuit: the canon pull to picture change is applied as a jump, no sooner than `latency` s after the last,
    only when the change stands above this eye's own noise floor (3x), landing `hypo` (80%) of the way (a corrective jump follows);
  - inhibition of return: a landing place just looked at is held back `ior` s (cleared by a head turn);
  - a narrow field: jump targets lie within +-`field_deg` of the view's middle (fov_deg = the camera's own view);
  - a weak top-heavy pull (the newborn face-like bias: more contrast above than below; no face detector);
  - VOR: when its own head turns, the fixation moves by a gain it LEARNS per direction from how far the picture really slid (phase
    correlation); starts at 0, as a miscalibrated reflex. Driven by its own motor command (the camera has no vestibular organ);
  - OKR (new here; in the 12-13 note, never coded before): when the whole view slides and it sent no turn, the fixation follows the slide;
  - after its own turn the eye may go to what its turn did NOT explain (a surprise map with the self-made part taken out);
  - eye-head synergy: an eye held far out (> `eyehead_deg`) gives that head turn a pull - a pull, not a command.
What to look at among the landing places (newness) is the being's own judgement: it passes scores to choose(); the eye adds only the
innate parts. Nothing here names a colour, an object or a face. The A1 colour attention (ATANOR_ATTEND) stays separate and off."""
import os as _os
import time as _time
import torch, torch.nn.functional as F

FOVEA, RINGS, RING_PX, FALLOFF, INERTIA, GRID = 16, 4, 16, 2.0, 0.45, 12
NEWBORN = dict(latency=0.6,      # newborn saccade latency ~0.5-1 s
               hypo=0.8,         # hypometric first jump (lands 80% of the way), then a corrective jump
               ior=2.5,          # inhibition of return (s)
               field_deg=30.0,   # detection field ~+-30 deg at birth
               top_w=0.15,       # top-heavy preference, weak
               eyehead_deg=20.0, eyehead_w=0.6,
               vor_lr=0.3,       # how fast the reflex gain is tuned (cerebellar adaptation)
               min_jump=0.03, slide_conf=0.05)
DIRS = ("left", "right", "up", "down")


def phase_shift(a, b):
    """how far picture b slid from a: [n, h, w] -> (dx, dy) in fractions of the view [n, 2], confidence [n]. Same sense as
    cv2.phaseCorrelate(a, b) (b = a moved by +d); sub-pixel by the 3x3 centroid around the peak."""
    n, h, w = a.shape
    fa = torch.fft.rfft2(a.float() - a.float().mean((1, 2), keepdim=True))
    fb = torch.fft.rfft2(b.float() - b.float().mean((1, 2), keepdim=True))
    r = fb * fa.conj(); r = r / r.abs().clamp(min=1e-9)
    c = torch.fft.irfft2(r, s=(h, w))                                                # [n, h, w]
    conf, idx = c.reshape(n, -1).max(1)
    py, px = idx // w, idx % w
    oy = torch.arange(-1, 2, device=a.device); ox = torch.arange(-1, 2, device=a.device)
    yy = (py[:, None, None] + oy[None, :, None]) % h; xx = (px[:, None, None] + ox[None, None, :]) % w
    bi = torch.arange(n, device=a.device)[:, None, None]
    win = c[bi, yy, xx].clamp(min=0); ws = win.sum((1, 2)).clamp(min=1e-9)
    sy = py.float() + (win * oy[None, :, None]).sum((1, 2)) / ws
    sx = px.float() + (win * ox[None, None, :]).sum((1, 2)) / ws
    sy = torch.where(sy > h / 2, sy - h, sy); sx = torch.where(sx > w / 2, sx - w, sx)
    return torch.stack([sx / w, sy / h], 1), conf


class RetinaGPU:
    def __init__(self, n, H, W, device="cuda", newborn=None, fov_deg=(110.0, 62.0)):
        self.n, self.H, self.W, self.dev = n, H, W, device
        self.cx = torch.full((n,), 0.5, device=device); self.cy = torch.full((n,), 0.5, device=device)
        self.prev = None
        self.boxes = []
        # A1 (founder 2026-11-27, "build gaze attention now"): top-down attention learned from the bedrock only. The eye keeps a short trace
        # of the colours in view; when the body's insides rise (a relief), the colours that were in view before it gain relevance (and lose
        # it when in view without relief). The gaze then goes to the centre of (picture change + learned relevance of what is where), each
        # part normalised - the eyes go to what has mattered, not only to what moved. No colour or object is named. Off unless ATANOR_ATTEND=1.
        import os as _os
        self.attend = _os.environ.get("ATANOR_ATTEND", "0") == "1"
        self.aw = torch.zeros(3, device=device); self.ae = torch.zeros(n, 3, device=device); self.ab = torch.zeros(3, device=device); self.phi = None
        # newborn eye (off unless asked): its own reflex state, per body
        if newborn is None:
            newborn = _os.environ.get("ATANOR_NEWBORN", "0") == "1"
        self.newborn = bool(newborn)
        self.nb = {**NEWBORN, **(newborn if isinstance(newborn, dict) else {})}
        self.fov = fov_deg
        f = self.nb["field_deg"]
        xs = [0.5 + k * f / fov_deg[0] for k in (-0.9, -0.3, 0.3, 0.9)]
        self.cand = torch.tensor([(x, y) for y in (0.2, 0.5, 0.8) for x in xs], device=device)   # [12, 2] landing places in the field
        self.noise = torch.full((n,), 0.01 * 255, device=device)    # its own noise floor of picture change (same 0..255 grid as the canon)
        self.change = torch.zeros(n, device=device)
        self.last_jump = torch.full((n,), -1e9, device=device, dtype=torch.float64)
        self.turning = torch.zeros(n, dtype=torch.bool, device=device)
        self.ior = torch.full((n, len(self.cand)), -1e9, device=device, dtype=torch.float64)
        self.pending = torch.full((n,), -1, dtype=torch.long, device=device)       # the corrective jump still owed (landing index)
        self.vor = torch.zeros(n, 4, 2, device=device)                              # learned slide per own head step (x, y), per direction
        self.pre = torch.zeros(n, 2, device=device)                                 # the VOR shift applied when the turn began
        self.saccades = torch.zeros(n, dtype=torch.long, device=device)

    def reset(self, which):
        self.cx[which] = 0.5; self.cy[which] = 0.5
        if self.prev is not None:
            self.prev[which] = -1.0                                  # 다음에 놀람 0 (정본: 처음 본 그림은 놀람 없음)
        self.last_jump[which] = -1e9; self.ior[which] = -1e9; self.pending[which] = -1; self.turning[which] = False
        self.pre[which] = 0.0                                        # a new life keeps nothing of the old one's gaze; the learned VOR stays with the body

    def _crop(self, img, x0, y0, h, w):
        """img [n, H, W, 3], 몸마다 다른 (x0, y0)에서 h x w 잘라 냄 -> [n, h, w, 3]."""
        iy = (y0[:, None] + torch.arange(h, device=self.dev)[None]).clamp(0, self.H - 1)
        ix = (x0[:, None] + torch.arange(w, device=self.dev)[None]).clamp(0, self.W - 1)
        b = torch.arange(self.n, device=self.dev)[:, None, None]
        return img[b, iy[:, :, None], ix[:, None, :]]

    def _area(self, patch, h, w):
        x = patch.permute(0, 3, 1, 2)                               # [n, 3, H, W]
        H, W = x.shape[2:]
        if H % h == 0 and W % w == 0:
            return F.avg_pool2d(x, (H // h, W // w))
        return F.adaptive_avg_pool2d(x, (h, w))

    def _peak(self, patch, h, w):
        a = patch
        opp = torch.stack([(a[..., k] - 0.5 * (a[..., (k + 1) % 3] + a[..., (k + 2) % 3])).clamp(min=0) for k in range(3)], 1)   # [n, 3, H, W]
        H, W = opp.shape[2:]
        bh, bw = max(1, H // h), max(1, W // w)
        o = opp[:, :, :bh * h, :bw * w]
        return F.max_pool2d(o, (bh, bw))

    @torch.no_grad()
    def look(self, rgb, t=None):
        """t: the clock in seconds for the newborn eye's timings (default: wall clock); ignored by the canon eye."""
        n, H, W = self.n, self.H, self.W
        if self.newborn:
            pcx, pcy = self.cx.clone(), self.cy.clone()
        px, py = self.cx * W, self.cy * H
        half = FOVEA // 2
        x0 = (px - half).clamp(0, max(W - FOVEA, 0)).long(); y0 = (py - half).clamp(0, max(H - FOVEA, 0)).long()
        fov = self._crop(rgb, x0, y0, FOVEA, FOVEA).permute(0, 3, 1, 2)          # [n, 3, 16, 16]
        self.boxes = [(x0, y0, FOVEA, FOVEA)]
        lv, pk = [fov], []
        extent = FOVEA
        for r in range(RINGS):
            extent = int(extent * FALLOFF); h, w = min(extent, H), min(extent, W)
            rx = (px - w / 2).clamp(0, max(W - w, 0)).long(); ry = (py - h / 2).clamp(0, max(H - h, 0)).long()
            patch = self._crop(rgb, rx, ry, h, w)
            lv.append(self._area(patch, RING_PX, RING_PX)); pk.append(self._peak(patch, RING_PX, RING_PX))
            self.boxes.append((rx, ry, h, w))
            if w >= W and h >= H:
                break
        while len(lv) < 5:
            lv.append(lv[-1])
        while len(pk) < 4:
            pk.append(pk[-1])
        out = torch.cat(lv[:5] + pk[:4], 1) / 255.0                               # [n, 27, 16, 16]
        # 놀람: 앞 그림과의 차이 (격자 12) -> 그 무게 중심으로 고정점을 옮김 (관성 0.45)
        g = F.adaptive_avg_pool2d(rgb.mean(3)[:, None], (GRID, GRID))[:, 0]
        if self.prev is None:
            self.prev = g.clone(); s = torch.zeros_like(g)
        else:
            fresh = self.prev[:, 0, 0] < 0
            s = (g - self.prev).abs(); s[fresh] = 0; self.prev = g.clone()
        if self.attend:
            phi = F.adaptive_avg_pool2d(rgb.permute(0, 3, 1, 2) / 255.0, (GRID, GRID)).permute(0, 2, 3, 1)      # [n, 12, 12, 3] colour of each place in view
            self.phi = phi; m = phi.mean((1, 2))
            self.ae = 0.9 * self.ae + 0.1 * m; self.ab = 0.999 * self.ab + 0.001 * m.mean(0)                     # what was in view lately; its usual
            rel = ((phi - self.ab) * self.aw).sum(3).clamp(min=0)                                                   # learned relevance of each place now
            rs = rel.sum((1, 2), keepdim=True); ss = s.sum((1, 2), keepdim=True)
            s = s / ss.clamp(min=1e-9) * (ss > 1e-6) + rel / rs.clamp(min=1e-9) * (rs > 1e-6)
        tot = s.sum((1, 2))
        gy, gx = torch.meshgrid(torch.arange(GRID, device=self.dev, dtype=torch.float32), torch.arange(GRID, device=self.dev, dtype=torch.float32), indexing="ij")
        ty = (s * gy).sum((1, 2)) / tot.clamp(min=1e-9) / (GRID - 1); tx = (s * gx).sum((1, 2)) / tot.clamp(min=1e-9) / (GRID - 1)
        mv = tot > 1e-6
        self.cx = torch.where(mv, INERTIA * self.cx + (1 - INERTIA) * tx, self.cx); self.cy = torch.where(mv, INERTIA * self.cy + (1 - INERTIA) * ty, self.cy)
        if self.newborn:
            self._newborn_jump(s, pcx, pcy, t)
        return out.clamp(0, 1)

    # ------------------------------------------------------------------ newborn eye (see the module note)
    def _now(self, t):
        return torch.tensor(_time.time() if t is None else float(t), device=self.dev, dtype=torch.float64)

    def _newborn_jump(self, s, pcx, pcy, t):
        """the canon pull (now in cx, cy) becomes a newborn saccade or nothing: no glide."""
        nb = self.nb; now = self._now(t)
        change = s.mean((1, 2)); self.change = change
        still = ~self.turning
        self.noise = torch.where(still, 0.98 * self.noise + 0.02 * torch.minimum(change, 3 * self.noise), self.noise)
        dist = (self.cx - pcx).abs() + (self.cy - pcy).abs()
        go = still & (change >= 3 * self.noise) & (dist > nb["min_jump"]) & (now - self.last_jump > nb["latency"])
        h = nb["hypo"]
        self.cx = torch.where(go, pcx + h * (self.cx - pcx), pcx); self.cy = torch.where(go, pcy + h * (self.cy - pcy), pcy)
        self.last_jump = torch.where(go, now, self.last_jump); self.pending[go] = -1; self.saccades += go.long()

    def quiet(self):
        """[n] bool: nothing above its noise floor is moving in view and the head is still - the moments the eye explores by itself."""
        return (~self.turning) & (self.change < 3 * self.noise)

    @torch.no_grad()
    def topheavy(self, rgb):
        """[n, 12] newborn top-heavy preference at each landing place: how much more contrast the surround (64 px, the canon ring 2)
        has in its upper half than in its lower half, 0..1. Not a face detector."""
        g = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])[:, None]                    # [n, 1, H, W]
        kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=self.dev)[None, None]
        gp = F.pad(g, (1, 1, 1, 1), mode="reflect")
        e = (F.conv2d(gp, kx).abs() + F.conv2d(gp, kx.transpose(2, 3)).abs())[:, 0]                           # [n, H, W]
        sz = min(64, self.H, self.W); half = sz // 2
        px = (self.cand[:, 0] * self.W).long(); py = (self.cand[:, 1] * self.H).long()
        x0 = (px - half).clamp(0, self.W - sz); y0 = (py - half).clamp(0, self.H - sz)
        out = torch.zeros(self.n, len(self.cand), device=self.dev)
        for j in range(len(self.cand)):
            p = e[:, y0[j]:y0[j] + sz, x0[j]:x0[j] + sz]
            up, dn = p[:, :half].mean((1, 2)), p[:, half:].mean((1, 2))
            out[:, j] = ((up - dn) / (up + dn + 1e-6)).clamp(min=0)
        return out

    @torch.no_grad()
    def choose(self, scores, rgb=None, t=None, span=1.0, which=None):
        """the eye explores by itself in quiet moments. scores [n, 12]: the being's own worth of each landing place (e.g. how new it
        is to its memory); None = all equal. The eye adds the innate parts: top-heavy pull (x top_w x span), inhibition of return,
        latency, and the newborn staircase (80% first, the owed corrective jump next). which [n] bool: bodies allowed to jump now
        (default: quiet ones). Returns the landing index chosen per body (-1 = no jump)."""
        nb = self.nb; now = self._now(t); k = len(self.cand)
        sc = torch.zeros(self.n, k, device=self.dev) if scores is None else scores.to(self.dev).float().clone()
        if rgb is not None and nb["top_w"] > 0:
            sc = sc + self.topheavy(rgb) * nb["top_w"] * span
        sc = sc + torch.distributions.Gumbel(0.0, 0.02).sample(sc.shape).to(self.dev)
        sc[(now - self.ior) < nb["ior"]] = -float("inf")
        ok = (self.quiet() if which is None else which.to(self.dev)) & ((now - self.last_jump) > nb["latency"])
        owed = ok & (self.pending >= 0)
        pick = torch.where(owed, self.pending, sc.argmax(1))
        ok = ok & (owed | torch.isfinite(sc.max(1).values))
        tgt = self.cand[pick.clamp(min=0)]
        f = torch.where(owed, torch.ones_like(self.cx), torch.full_like(self.cx, nb["hypo"]))
        self.cx = torch.where(ok, self.cx + f * (tgt[:, 0] - self.cx), self.cx)
        self.cy = torch.where(ok, self.cy + f * (tgt[:, 1] - self.cy), self.cy)
        b = torch.arange(self.n, device=self.dev)
        land = ok & owed
        self.ior[b[land], pick[land]] = now
        self.pending = torch.where(ok & ~owed, pick, torch.where(ok, torch.full_like(self.pending, -1), self.pending))
        self.last_jump = torch.where(ok, now, self.last_jump); self.saccades += ok.long()
        return torch.where(ok, pick, torch.full_like(pick, -1))

    def land_on(self, which, j, t=None):
        """put the eye straight on landing place j (e.g. a first look into another body's view): no staircase."""
        now = self._now(t)
        self.cx[which] = self.cand[j, 0]; self.cy[which] = self.cand[j, 1]; self.ior[which, j] = now
        self.pending[which] = -1; self.last_jump[which] = now

    def _clamp(self):
        self.cx = self.cx.clamp(0.05, 0.95); self.cy = self.cy.clamp(0.05, 0.95)

    @torch.no_grad()
    def head_turn_start(self, which, direction):
        """its own head starts a step in `direction` (left/right/up/down): VOR moves the fixation by the learned slide, before seeing."""
        d = DIRS.index(direction)
        g = self.vor[which, d]
        x0, y0 = self.cx[which].clone(), self.cy[which].clone()
        self.cx[which] = self.cx[which] + g[..., 0]; self.cy[which] = self.cy[which] + g[..., 1]; self._clamp()
        self.pre[which] = torch.stack([self.cx[which] - x0, self.cy[which] - y0], -1)    # what was really applied (after the edge)
        self.turning[which] = True

    @torch.no_grad()
    def head_turn_end(self, which, direction, before=None, after=None, turned=True):
        """the step is over. before / after: gray pictures [h, w] (or [k, h, w] for several bodies) from just before and after it.
        If the head really turned, the VOR gain is tuned toward the slide seen (phase correlation); if it did not (a limit), the
        pre-shift is undone. Either way a new view begins: inhibition of return and any owed jump are cleared."""
        d = DIRS.index(direction); lr = self.nb["vor_lr"]
        if turned and before is not None and after is not None:
            a = before if before.dim() == 3 else before[None]; b = after if after.dim() == 3 else after[None]
            sh, conf = phase_shift(a.to(self.dev), b.to(self.dev))
            sure = conf > self.nb["slide_conf"]
            g = self.vor[which, d].reshape(-1, 2)
            g = torch.where(sure[:, None], g + lr * (sh - g), g)
            self.vor[which, d] = g.reshape(self.vor[which, d].shape)
        elif not turned:
            self.cx[which] = self.cx[which] - self.pre[which][..., 0]; self.cy[which] = self.cy[which] - self.pre[which][..., 1]
        self.pre[which] = 0.0; self.turning[which] = False
        self.ior[which] = -1e9; self.pending[which] = -1; self._clamp()

    @torch.no_grad()
    def follow_slide(self, before, after, which=None):
        """OKR: the whole view slid and it sent no turn (it was moved): the fixation follows the measured slide. before / after
        [n, h, w] gray. Returns the slide [n, 2] and whether it was sure [n]."""
        sh, conf = phase_shift(before.to(self.dev), after.to(self.dev))
        ok = (conf > self.nb["slide_conf"]) & ~self.turning
        if which is not None:
            ok = ok & which.to(self.dev)
        self.cx = torch.where(ok, self.cx + sh[:, 0], self.cx); self.cy = torch.where(ok, self.cy + sh[:, 1], self.cy); self._clamp()
        return sh, ok

    @torch.no_grad()
    def look_unexplained(self, miss, which=None):
        """after its own act: the eye goes toward what the act did NOT explain. miss [n, h, w] = its foreteller's error map (the
        self-made change taken out). Same grid and inertia as the canon reflex; uniform error gives no pull (mean taken out)."""
        g = F.adaptive_avg_pool2d(miss.to(self.dev).float()[:, None], (GRID, GRID))[:, 0]
        s = (g - g.mean((1, 2), keepdim=True)).clamp(min=0); tot = s.sum((1, 2))
        gy, gx = torch.meshgrid(torch.arange(GRID, device=self.dev, dtype=torch.float32), torch.arange(GRID, device=self.dev, dtype=torch.float32), indexing="ij")
        ty = (s * gy).sum((1, 2)) / tot.clamp(min=1e-9) / (GRID - 1); tx = (s * gx).sum((1, 2)) / tot.clamp(min=1e-9) / (GRID - 1)
        mv = tot > 1e-6
        if which is not None:
            mv = mv & which.to(self.dev)
        self.cx = torch.where(mv, INERTIA * self.cx + (1 - INERTIA) * tx, self.cx); self.cy = torch.where(mv, INERTIA * self.cy + (1 - INERTIA) * ty, self.cy)
        self._clamp()

    def head_pull(self):
        """[n, 4] eye-head synergy (left, right, up, down): an eye held far out lends that head turn a pull, 0..eyehead_w."""
        ex = (self.cx - 0.5) * self.fov[0]; ey = (0.5 - self.cy) * self.fov[1]
        lim, w = self.nb["eyehead_deg"], self.nb["eyehead_w"]
        e = torch.stack([-ex, ex, ey, -ey], 1)
        return w * ((e - lim) / 25.0).clamp(0, 1)

    def state(self):
        """what the eye carries across a restart: its tuned reflex and noise floor."""
        return {"vor": self.vor.cpu(), "noise": self.noise.cpu(), "saccades": self.saccades.cpu()}

    def load_state(self, st):
        if "vor" in st: self.vor = st["vor"].to(self.dev).float()
        if "noise" in st: self.noise = st["noise"].to(self.dev).float()
        if "saccades" in st: self.saccades = st["saccades"].to(self.dev)

    @torch.no_grad()
    def relief(self, rose):
        """A1: rose [n] bool - the body's insides rose this beat. What was in view before gains relevance; in view without relief, loses a little."""
        if not self.attend:
            return
        d = (self.ae - self.ab)                                                                     # [n, 3]
        r = rose.float()[:, None]
        self.aw += 0.05 * (r * d).mean(0) - 0.0005 * ((1 - r) * d).mean(0)
