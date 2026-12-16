"""Avatar v0 world: a physical MuJoCo body in a 7 x 7 m room, for the room core ("the being") to move into.

N independent lives: ONE MjModel, N MjData, stepped by a thread pool (mj_step releases the GIL). Physics step 0.005 s,
frame 0.02 s (4 steps), brain beat 0.1 s (5 frames), life 384 beats (38.4 s), the first 32 beats the screen is dark.
Body   trunk sliding on the floor (2 slides + yaw hinge, damped: it has inertia and stops by itself), driven by a forward
       force and a yaw torque; head on a neck with 2 damped hinges (yaw +-90, pitch -15 up .. +30 down, weak spring to
       centre); eye site on the head; 4 touch sensors on the trunk (front, right, back, left). AVATAR_SKIN=1: skin v1 instead
       (13 body senses; see the note at SKIN below).
World  walls, three boxes (feeds / nothing / harms; role and colour drawn per life), re-placed when the hand touches them.
       Optional peer: a second physical trunk (dark, tall, with a flat bar held out in front - its arms), scripted:
       'knower' or 'guide'. Its contacts push the being.
Eye    [3, 40, 64] picture by exact 2D ray geometry from the eye along the head direction, drawn with og3_room's
       projection (same constants and colours), shifted by head pitch (r + FY tan(pitch)). Own body is never hit.
Store  as the room: drain .006 per 0.2 s, food +.3, harm -.1, death at 0, felt = change of whole() x 10 per beat.
Acts   0 stay, 1 forward, 2 trunk left, 3 trunk right, 4 hand (touches the box in reach straight ahead of the TRUNK),
       5 gaze left, 6 gaze right, 7 gaze down, 8 gaze up. Each is a force / torque held for one beat.
Run from the being's checkout (PYTHONPATH=.) - the picture constants are read from its room code."""
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import mujoco
from tools import og3_room as O
from atanor_os.emerge import room3d_gpu as G, room_body as RB

DEV = O.DEV
S = 7.0                                            # floor side (m): the grid room's 7 x 7 cells
DT, FRAME, BEAT = .005, 4, 5                       # physics step (s); steps per frame; frames per brain beat
L, DARK = 384, 32                                  # beats per life; dark beats at its start
GAIN, HARM, REACH, ACTS = O.GAIN, .1, G.REACH, 9
R_BODY, BOX = .25, .4                              # trunk radius; box half side
F_FWD, T_YAW, T_NECK = 200., 13., 1.               # forward force (N), trunk yaw torque, neck torque (N m)
PEER_H, HUNGRY = 1.4, 15                           # peer height (m); beats without a meal before the guide comes (the store lasts 167 beats from the start)
BG = torch.tensor([.12, .12, .14]); PEER_COL = torch.tensor([.08, .06, .14])
EYE_FWD = .1                                       # eye site ahead of the neck axis (m)
YAW_MAX, PITCH_MAX = math.pi / 2, math.radians(30)


import os as _os
REST_PITCH = float(_os.environ.get("AVATAR_REST_PITCH", "0"))   # degrees down at which the neck rests (body design; 0 = level, as built)
SKIN = _os.environ.get("AVATAR_SKIN", "0") == "1"                # skin v1 (12-16); 0 = the body as built (6 body senses, same xml)
# Skin v1 (AVATAR_SKIN=1). Body senses [13]: neck yaw, neck pitch, 8 trunk pressure zones, head pressure, living touch, hand touch.
#   Pressure: the normal force of every contact on the being's trunk (mj_contactForce, read after each frame), assigned by the angle of
#   the contact point around the trunk axis in the trunk's frame: zone k is centred at k x 45 deg COUNTER-CLOCKWISE from the front
#   (0 front, 1 front-left, 2 left, 3 back-left, 4 back, 5 back-right, 6 right, 7 front-right); a contact between two zone centres is
#   shared linearly between them. Head zone: contacts on the head sphere (collidable only with skin on). Read after EVERY physics
#   step and averaged over the frame's 4 steps (the force of a frame = its impulse / 0.02 s, so a bump does not depend on which step
#   happens to be sampled), max over the beat's 5 frames, then tanh(log(1 + f / F0_SKIN) / K_SKIN): a log (Weber-like) response,
#   because forces span 30x - a peer leaning on it ~80 N, a steady wall push 200 N, a bump at walking speed 1,300-3,100 N - and a
#   plain tanh(f / scale) either saturates on every bump or leaves the leaning near zero.  Living: the same, counting only contacts
#   whose partner is the peer's trunk or its arm bar.  Hand: 1 in the beat the hand act reaches anything (box, wall or peer) within
#   REACH straight ahead of the trunk; nothing else changes in the world.
MISS = _os.environ.get("AVATAR_MISS", "0") == "1"   # candidate 2 (12-16): its own last foretelling miss (3 streams) comes back as senses
AGENCY = _os.environ.get("AVATAR_AGENCY", "0") == "1"   # candidate 3 (12-16, dev, pending the founder's ruling): how much knowing its own act helped its foretelling, sensed next beat
NB = (13 if SKIN else 6) + (3 if MISS else 0) + (1 if AGENCY else 0)
F0_SKIN, K_SKIN = 50., 4.                                        # 80 N -> .23, 200 N -> .38, 1,300 N -> .68, 3,100 N -> .78, 10 kN -> .87
HEADC = '' if SKIN else 'contype="0" conaffinity="0" '


def xml(box_h):
    wall = lambda nm, x, y, sx, sy: f'<geom name="{nm}" type="box" pos="{x} {y} 1" size="{sx} {sy} 1" rgba=".62 .6 .56 1"/>'
    h = S / 2
    trunk = lambda p, hh, rgba: f"""
    <body name="{p}trunk">
      <joint name="{p}x" type="slide" axis="1 0 0" damping="100"/> <joint name="{p}y" type="slide" axis="0 1 0" damping="100"/>
      <joint name="{p}yaw" type="hinge" axis="0 0 1" damping="5"/>
      <geom name="{p}trunk" type="cylinder" size="{R_BODY} {hh}" pos="0 0 {hh + .05}" mass="30" rgba="{rgba}"/>
      <site name="{p}drive" pos="0 0 .5" size=".02"/>"""
    return f"""<mujoco model="avatar_v0">
  <option timestep="{DT}"/>
  <default><geom friction=".3 .005 .0001"/></default>
  <worldbody>
    <geom name="floor" type="plane" pos="{h} {h} 0" size="{h} {h} .1" contype="0" conaffinity="0" rgba=".38 .4 .34 1"/>
    {wall("ws", h, -.1, h + .2, .1)} {wall("wn", h, S + .1, h + .2, .1)} {wall("ww", -.1, h, .1, h + .2)} {wall("we", S + .1, h, .1, h + .2)}
    {"".join(f'<body name="box{j}" mocap="true" pos="{1 + j} 1 {box_h / 2}"><geom type="box" size="{BOX} {BOX} {box_h / 2}"/></body>' for j in range(3))}
    {trunk("", .45, ".3 .5 .8 1")}
      <site name="t_front" type="box" pos="{R_BODY} 0 .5" size=".15 .18 .5" rgba="0 0 0 0"/> <site name="t_right" type="box" pos="0 -{R_BODY} .5" size=".18 .15 .5" rgba="0 0 0 0"/>
      <site name="t_back" type="box" pos="-{R_BODY} 0 .5" size=".15 .18 .5" rgba="0 0 0 0"/> <site name="t_left" type="box" pos="0 {R_BODY} .5" size=".18 .15 .5" rgba="0 0 0 0"/>
      <body name="head" pos="0 0 {O.EYE}">
        <joint name="nyaw" type="hinge" axis="0 0 1" range="-90 90" damping=".5" stiffness=".3" armature=".05"/>
        <joint name="npitch" type="hinge" axis="0 1 0" range="-15 30" damping=".5" stiffness=".3" armature=".05" springref="{REST_PITCH}"/>
        <geom name="head" type="sphere" size=".12" mass="3" {HEADC}rgba=".9 .8 .6 1"/>
        <site name="eye" pos="{EYE_FWD} 0 0" size=".02"/>
      </body>
    </body>
    {trunk("p", PEER_H / 2 - .025, ".08 .06 .14 1")}
      <geom name="parms" type="box" pos="{R_BODY + .03} 0 .5" size=".03 .35 .25" mass="1" rgba=".08 .06 .14 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="fwd" site="drive" gear="1 0 0 0 0 0"/> <motor name="yaw" joint="yaw"/> <motor name="nyaw" joint="nyaw"/> <motor name="npitch" joint="npitch"/>
    <motor name="pfwd" site="pdrive" gear="1 0 0 0 0 0"/> <motor name="pyaw" joint="pyaw"/>
  </actuator>
  <sensor><touch site="t_front"/> <touch site="t_right"/> <touch site="t_back"/> <touch site="t_left"/></sensor>
</mujoco>"""                                        # qpos: x y yaw nyaw npitch | px py pyaw      ctrl: fwd yaw nyaw npitch | pfwd pyaw


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class World:
    def __init__(s, n, seed=0, peer="none", peer_until=None, box_h=RB.SPRING_H, dark=DARK, press_cost=0., hungry=HUNGRY, store0=.5, threads=16):
        """peer: 'none' | 'knower' | 'guide'; peer_until: the beat at which the peer is taken out of the room (None = stays).
        press_cost: what a first hand act on the dark screen costs (the home room with S5_PRESSALL takes .10; 0 = off)."""
        assert peer in ("none", "knower", "guide")
        s.n, s.mode, s.until, s.box_h, s.dark, s.press_cost, s.hungry = n, peer, peer_until, box_h, dark, press_cost, hungry
        s.rng = np.random.default_rng(seed); s.m = mujoco.MjModel.from_xml_string(xml(box_h)); s.d = [mujoco.MjData(s.m) for _ in range(n)]
        s.pool = ThreadPoolExecutor(threads); s.threads = threads; s.drain = O.DRAIN * DT * FRAME * BEAT / G.TICK
        role = np.argsort(s.rng.random((n, 3)), 1)                                     # role of box j: 0 feeds, 1 nothing, 2 harms
        s.role = torch.tensor(role, device=DEV); s.val = torch.tensor([GAIN, 0., -HARM], device=DEV)[s.role]; s.food = role.argmin(1)
        c = torch.tensor(s.rng.random((n, 3, 3)), dtype=torch.float32, device=DEV); s.col = c / c.amax(2, keepdim=True).clamp(min=1e-3)   # bright random colours, as the room draws them
        s.q = np.zeros((n, 8)); s.boxn = np.full((n, 3, 2), -100.); s.touch = np.zeros((n, 4)); s.ctrl = np.zeros((n, 6))
        s.q[:, :2] = s.rng.uniform(.6, S - .6, (n, 2)); s.q[:, 2] = s.rng.uniform(-np.pi, np.pi, n); s.q[:, 5:7] = -20.   # peer parked outside the walls
        s.peer_on = np.full(n, peer != "none")
        for i in range(n):
            for j in range(3):
                s._place_box(i, j)
            if s.peer_on[i]:
                s.q[i, 5:7] = s._free(i, R_BODY); s.q[i, 7] = s.rng.uniform(-np.pi, np.pi)
            s.d[i].qpos[:] = s.q[i]; mujoco.mj_forward(s.m, s.d[i])
        s.store = torch.full((n,), store0, device=DEV); s.alive = torch.ones(n, dtype=torch.bool, device=DEV); s.t = 0
        s.meals = torch.zeros(n, device=DEV); s.harms = torch.zeros(n, device=DEV); s.pressed = torch.zeros(n, dtype=torch.bool, device=DEV)
        s.last_meal = np.full(n, dark); s.pst = np.zeros(n, dtype=int); s.ptm = np.zeros(n, dtype=int); s.pwait = np.zeros(n, dtype=int); s.ppush = np.zeros(n, dtype=bool)
        if SKIN:                                                                       # skin v1: raw forces of the last beat (N), hand touch of the last beat
            gid = lambda nm: mujoco.mj_name2id(s.m, mujoco.mjtObj.mjOBJ_GEOM, nm)
            s.g_trunk, s.g_head, s.g_peer = gid("trunk"), gid("head"), (gid("ptrunk"), gid("parms"))
            s.skin = np.zeros((n, 10)); s.handf = torch.zeros(n, device=DEV)            # skin: 8 trunk zones, head, living
        s._sync()

    # ---- placing things -------------------------------------------------------------------------------------------
    def _free(s, i, half, skip=-1):
        """A random spot for a thing of half-size `half` in life i, clear of the boxes and of both bodies."""
        for _ in range(200):
            p = s.rng.uniform(half + .1, S - half - .1, 2)
            ok = all(np.abs(p - s.boxn[i, k]).max() > BOX + half + .15 for k in range(3) if k != skip)
            if ok and np.linalg.norm(p - s.q[i, :2]) > 1.42 * half + R_BODY + .15 and np.linalg.norm(p - s.q[i, 5:7]) > 1.42 * half + R_BODY + .15:
                return p
        return p

    def _place_box(s, i, j):
        s.boxn[i, j] = s._free(i, BOX, skip=j); s.d[i].mocap_pos[j] = (*s.boxn[i, j], s.box_h / 2)

    def set_pose(s, i, x, y, yaw, nyaw=0., pitch=0.):
        """Put the being's body somewhere, at rest (for checks)."""
        d = s.d[i]; d.qpos[:5] = (x, y, yaw, nyaw, pitch); d.qvel[:] = 0; mujoco.mj_forward(s.m, d); s.q[i] = d.qpos; s._sync()

    def set_box(s, i, j, x, y):
        s.boxn[i, j] = (x, y); s.d[i].mocap_pos[j] = (x, y, s.box_h / 2); mujoco.mj_forward(s.m, s.d[i]); s._sync()

    def _sync(s):
        q = torch.tensor(s.q, dtype=torch.float32, device=DEV)
        s.pos, s.yaw, s.nyaw, s.pitch, s.ppos = q[:, :2], q[:, 2], q[:, 3], q[:, 4], q[:, 5:7]; s.gaze = s.yaw + s.nyaw
        s.eye = s.pos + EYE_FWD * torch.cos(s.pitch)[:, None] * torch.stack([torch.cos(s.gaze), torch.sin(s.gaze)], 1)
        s.box = torch.tensor(s.boxn, dtype=torch.float32, device=DEV); s.pon = torch.tensor(s.peer_on, device=DEV)

    # ---- senses ---------------------------------------------------------------------------------------------------
    def _rays(s, o, ang):
        """Exact distances along rays from o [n, 2] at angles ang [n, K]: to the walls [n, K], each box [n, 3, K], the peer [n, K] (inf = missed)."""
        dx, dy = torch.cos(ang), torch.sin(ang); d = torch.stack([dx, dy], -1); d = torch.where(d.abs() < 1e-6, torch.full_like(d, 1e-6), d)
        dw = ((torch.where(d > 0, S, 0.) - o[:, None]) / d).amin(-1)
        t1 = (s.box[:, :, None] - BOX - o[:, None, None]) / d[:, None]; t2 = (s.box[:, :, None] + BOX - o[:, None, None]) / d[:, None]
        tn, tf = torch.minimum(t1, t2).amax(-1), torch.maximum(t1, t2).amin(-1); inf = torch.full_like(tn, float("inf"))
        db = torch.where((tf >= tn) & (tf > 0), tn.clamp(min=0), inf)
        s._dbfar = torch.where((tf >= tn) & (tf > 0), tf, inf)                         # where each ray leaves the box (its lid spans near .. far)
        ov = s.ppos - o; along = ov[:, :1] * dx + ov[:, 1:] * dy; perp2 = (ov ** 2).sum(-1, keepdim=True) - along ** 2
        dk = along - (R_BODY ** 2 - perp2).clamp(min=0).sqrt()
        return dw, db, torch.where((perp2 < R_BODY ** 2) & (dk > .02) & s.pon[:, None], dk, inf[:, 0])

    def picture(s):
        """[n, 3, 40, 64]: og3_room.Room.picture's projection from the eye along the head direction; head pitch shifts the rows."""
        n, H, W = s.n, O.H_, O.W_
        if s.t < s.dark:
            img = BG.to(DEV).expand(n, H, W, 3).clone(); img[:, :6] = 0.; return img.permute(0, 3, 1, 2).contiguous()
        cols = O.COLS.to(DEV); FY = O.FY; cz = torch.cos(cols)[None]
        dw, db, dp = s._rays(s.eye, s.gaze[:, None] - cols[None])                      # left columns look to the left (right-handed world)
        r = (torch.arange(H, device=DEV).float()[None, :, None] + .5 - O.HOR) + (FY * torch.tan(s.pitch))[:, None, None]   # looking down moves the scene up
        img = torch.where((r < 0)[..., None], G.SKY.to(DEV), G.GROUND.to(DEV)).expand(n, H, W, 3)

        def paint(img, z, hgt, col, on):
            m = on[:, None] & (r >= (-FY * (hgt - O.EYE) / z)[:, None]) & (r <= (FY * O.EYE / z)[:, None])
            return torch.where(m[..., None], (col * (1 - z / 14).clamp(.3, 1)[..., None])[:, None], img)
        img = paint(img, (dw * cz).clamp(min=.05), RB.WALL_H, G.COLOR.to(DEV)[1].expand(n, W, 3), torch.ones(n, W, dtype=torch.bool, device=DEV))
        dist, ki = db.min(1); seenb, seenp = torch.isfinite(dist), torch.isfinite(dp)
        img = paint(img, (dp * cz).clamp(min=.05), PEER_H, PEER_COL.to(DEV).expand(n, W, 3), seenp)   # the peer: a tall dark body
        bcol = s.col[torch.arange(n, device=DEV)[:, None], ki]; showb = seenb & ~(seenp & (dp < dist))
        img = paint(img, (dist * cz).clamp(min=.05), s.box_h, bcol, showb)
        far = torch.gather(s._dbfar, 1, ki[:, None])[:, 0] * cz                         # fix 12-16 (founder saw the top of a box missing): the lid,
        zn = (dist * cz).clamp(min=.05)                                                 # seen from above (the box is lower than the eye), spans
        lid = showb[:, None] & (r >= (-FY * (s.box_h - O.EYE) / far.clamp(min=.05))[:, None]) & (r < (-FY * (s.box_h - O.EYE) / zn)[:, None])   # top edge far .. top edge near
        img = torch.where(lid[..., None], (bcol * 1.15 * (1 - zn / 14).clamp(.3, 1)[..., None]).clamp(max=1)[:, None], img)
        return img.permute(0, 3, 1, 2).contiguous()

    def body(s):
        b = s._body()
        if MISS:                                                                        # set by the being's own loop (move_in.roll); zero at birth
            b = torch.cat([b, getattr(s, "miss_sense", torch.zeros(s.n, 3, device=DEV))], 1)
        if AGENCY:
            b = torch.cat([b, getattr(s, "agency_sense", torch.zeros(s.n, 1, device=DEV))], 1)
        return b

    def _body(s):
        """[n, 6] proprioception and touch: neck yaw, neck pitch (normalised), touch front / right / back / left (0..1).
        Skin v1 (AVATAR_SKIN=1): [n, 13] neck yaw, neck pitch, 8 trunk pressure zones (counter-clockwise from the front), head pressure,
        living touch, hand touch."""
        if SKIN:
            sk = torch.tanh(torch.log1p(torch.tensor(s.skin, dtype=torch.float32, device=DEV) / F0_SKIN) / K_SKIN)
            return torch.cat([(s.nyaw / YAW_MAX)[:, None], (s.pitch / PITCH_MAX)[:, None], sk, s.handf[:, None]], 1)
        return torch.cat([(s.nyaw / YAW_MAX)[:, None], (s.pitch / PITCH_MAX)[:, None], torch.tanh(torch.tensor(s.touch, dtype=torch.float32, device=DEV) / 100.)], 1)

    # ---- the scripted peer (part of the world) --------------------------------------------------------------------
    def _drive(s, c, m, tgt, scale, tol=.15, around=True):
        """Peer of lives m steers toward tgt: turns to face it, pushes forward when roughly facing it. around: if the being stands
        in its way it first heads for a spot beside the being (so it does not plough through it)."""
        pp = s.q[:, 5:7]; v = tgt - pp; dist = np.linalg.norm(v, axis=1)
        if around:
            dr = v / np.maximum(dist, 1e-6)[:, None]; rel = s.q[:, :2] - pp; al = (rel * dr).sum(1); lat = dr[:, 0] * rel[:, 1] - dr[:, 1] * rel[:, 0]
            blk = (al > 0) & (al < dist) & (np.abs(lat) < 2 * R_BODY + .2)
            side = s.q[:, :2] - np.where(lat >= 0, 1., -1.)[:, None] * (2 * R_BODY + .45) * np.stack([-dr[:, 1], dr[:, 0]], 1)
            v = np.where(blk[:, None], np.clip(side, .3, S - .3) - pp, v)
        err = wrap(np.arctan2(v[:, 1], v[:, 0]) - s.q[:, 7])
        c[:, 5] = np.where(m, np.clip(3 * err, -1, 1) * T_YAW, c[:, 5])
        c[:, 4] = np.where(m & (np.abs(err) < .6) & (dist > tol), F_FWD * scale * np.clip(dist / .5, .2, 1), c[:, 4])
        return dist

    def _peer(s, c, alive):
        on = s.peer_on & alive
        if not on.any():
            return
        ar = np.arange(s.n); bp, pp, fp = s.q[:, :2], s.q[:, 5:7], s.boxn[ar, s.food]; norm = lambda v: np.linalg.norm(v, axis=1)
        unit = lambda v: v / np.maximum(norm(v), 1e-6)[:, None]
        stand = fp + (BOX + R_BODY + .3) * unit(pp - fp)                                # a spot beside the food, on the peer's side of it
        if s.mode == "knower":                                                         # walks to what feeds and waits there
            s._drive(c, on, stand, .5); return
        st = s.pst; go = on & (st == 0) & (s.t - s.last_meal > s.hungry); st[go] = 1; s.ptm[go] = 0      # guide: the being has not fed for a while
        gz = s.q[:, 2] + s.q[:, 3]; front = np.clip(bp + np.stack([np.cos(gz), np.sin(gz)], 1), .5, S - .5)
        m = on & (st == 1); d1 = s._drive(c, m, front, 1.); s.ptm[m] += 1              # 1: comes in front of the being (where it looks)
        go = m & ((d1 < .4) | (s.ptm > 40)); st[go] = 2; s.pwait[go] = 0; s.ptm[go] = 0
        m = on & (st == 2); gap = norm(bp - pp); near = gap <= 2.0                     # 2: leads toward the food slowly; waits when the being is > 2 m behind; after a wait (or 6 s of leading) it nudges
        s._drive(c, m & near, stand, .35)
        s.pwait[m & (~near | ((norm(pp - stand) < .3) & (norm(bp - fp) > BOX + .6)))] += 1
        s.ptm[m] += 1; go = m & ((s.pwait > 12) | (s.ptm > 60)); st[go] = 3; s.ptm[go] = 0; s.ppush[go] = False
        m = on & (st == 3); u = unit(fp - bp); rel = pp - bp; fwd = (rel * u).sum(1); side = np.abs(rel[:, 0] * u[:, 1] - rel[:, 1] * u[:, 0])
        behind = np.clip(bp - (2 * R_BODY + .2) * u, .3, S - .3)                        # 3: goes round the being to behind it ...
        s.ppush = (s.ppush & (fwd < 0) & (side < .4)) | (m & (norm(pp - behind) < .25))   # ... and nudges its trunk toward the food while it is behind and in line; else it lines up again
        s._drive(c, m & ~s.ppush, behind, 1.); s._drive(c, m & s.ppush, bp + u, .8, around=False); s.ptm[m] += 1
        go = m & ((s.ptm > 120) | (norm(bp - fp) < BOX + .6)); st[go] = 2; s.pwait[go] = 0; s.ptm[go] = 0

    # ---- one brain beat -------------------------------------------------------------------------------------------
    def _skin_frame(s, d, f6):
        """Skin v1: forces on the being this frame (N): [8 trunk zones, head, living] (see the note at SKIN)."""
        out = np.zeros(10); nc = d.ncon
        if nc == 0:
            return out
        gg = d.contact.geom[:nc]; me1 = (gg[:, 0] == s.g_trunk) | (gg[:, 0] == s.g_head); me2 = (gg[:, 1] == s.g_trunk) | (gg[:, 1] == s.g_head)
        x, y, yaw = d.qpos[0], d.qpos[1], d.qpos[2]
        for c in np.nonzero(me1 | me2)[0]:
            me, other = (gg[c, 0], gg[c, 1]) if me1[c] else (gg[c, 1], gg[c, 0])
            mujoco.mj_contactForce(s.m, d, int(c), f6); fn = abs(f6[0])
            if me == s.g_head:
                out[8] += fn
            else:
                p = d.contact.pos[c]; u = (wrap(math.atan2(p[1] - y, p[0] - x) - yaw) / (math.pi / 4)) % 8; k = int(u); fr = u - k
                out[k % 8] += (1 - fr) * fn; out[(k + 1) % 8] += fr * fn
            if other in s.g_peer:
                out[9] += fn
        return out

    def _run(s, idx):
        for i in idx:
            d = s.d[i]; d.ctrl[:] = s.ctrl[i]; tm = np.zeros(4)
            if SKIN:
                sk = np.zeros(10); f6 = np.zeros(6)
            for _ in range(BEAT):
                if SKIN:                                                                # the same FRAME physics steps, one at a time, to read the skin after each
                    fm = np.zeros(10)
                    for _ in range(FRAME):
                        mujoco.mj_step(s.m, d); fm += s._skin_frame(d, f6)
                    np.maximum(sk, fm / FRAME, out=sk)
                else:
                    mujoco.mj_step(s.m, d, FRAME)
                np.maximum(tm, d.sensordata[:4], out=tm)
            s.q[i] = d.qpos; s.touch[i] = tm
            if SKIN:
                s.skin[i] = sk

    def step(s, a):
        """a [n] acts 0..8 -> (change of whole() this beat, box touched (-1 none), died)."""
        n = s.n; ar = torch.arange(n, device=DEV); al = s.alive.clone(); w0 = O.whole(s.store)
        if s.t == s.until:                                                              # the peer leaves the room
            s.peer_on[:] = False
            for i in range(n):
                s.d[i].qpos[5:7] = -20.; s.d[i].qvel[5:] = 0.; s.q[i, 5:7] = -20.
            s._sync()
        dv = torch.zeros(n, device=DEV); kind = torch.full((n,), -1, dtype=torch.long, device=DEV)
        if s.t < s.dark:                                                                # on the dark screen its acts move nothing (as in the room)
            if s.press_cost:
                p = (a == 4) & al & ~s.pressed; s.pressed |= p; dv = dv - s.press_cost * p.float()
            a = torch.zeros_like(a)
        a = torch.where(al, a, torch.zeros_like(a)); do = a == 4
        if SKIN:
            s.handf = torch.zeros(n, device=DEV)
        if do.any():                                                                    # hand: the box straight ahead of the trunk, within reach, nothing in between
            dw, db, dp = s._rays(s.pos, s.yaw[:, None]); dist, k = db[:, :, 0].min(1); hit = do & (dist <= REACH) & (dist < dp[:, 0])
            if SKIN:                                                                    # skin v1: the hand feels whatever it reaches first (box, wall or peer); no new effect on the world
                s.handf = (do & (torch.minimum(torch.minimum(dist, dp[:, 0]), dw[:, 0]) <= REACH)).float()
            kind = torch.where(hit, k, kind); dv = torch.where(hit, s.val[ar, k], dv)
            s.meals += hit & (s.role[ar, k] == 0); s.harms += hit & (s.role[ar, k] == 2)
            for i in hit.nonzero()[:, 0].tolist():
                s._place_box(i, int(k[i]))
                if s.role[i, k[i]] == 0:
                    s.last_meal[i] = s.t; s.pst[i] = 0
        an, aln = a.cpu().numpy(), al.cpu().numpy(); c = s.ctrl; c[:] = 0.
        c[:, 0] = F_FWD * (an == 1); c[:, 1] = T_YAW * ((an == 2) * 1. - (an == 3)); c[:, 2] = T_NECK * ((an == 5) * 1. - (an == 6)); c[:, 3] = T_NECK * ((an == 7) * 1. - (an == 8))
        s._peer(c, aln)
        idx = np.nonzero(aln)[0]
        if len(idx):
            list(s.pool.map(s._run, np.array_split(idx, min(s.threads, len(idx)))))
        s._sync()
        s.store = (s.store + dv - s.drain * al).clamp(0, 1) * al; died = al & (s.store <= 0); s.alive = al & ~died; s.t += 1
        return (O.whole(s.store) - w0) * al, kind, died
