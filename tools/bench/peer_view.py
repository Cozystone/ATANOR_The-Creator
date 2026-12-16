"""Live viewer: the main-line room core living untold home lives, with a peer body in the room (2026-12-16). Port 8792.
Shows the being's own eye (what it sees, the peer included), a top-down map for the watcher only (walls, things - the one that
feeds ringed in yellow -, the being as an arrow, the peer as a grey dot), and the life's state. Lives loop at about 6 beats a second.
Which being and which peer: D:/ATANOR-experiments/2026-09-19/developmental-research/tools/bench/results/peer_view.json
  {"model": "<saved .pt or original>", "core": "core_t7mb_128_28422.pt", "peer": "knower|random|none", "label": "..."}
re-read at the start of every life (switch without restarting).
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. python <this file> [--port 8792]
"""
import base64, io, json, os, sys, threading, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ASTRA = os.environ.get("ASTRA_ROOT", "C:/<founder-folder>/27., ATANOR DEMO/ATANOR-astra-1214")
os.chdir(ASTRA); sys.path.insert(0, ASTRA)                          # the room core lives in Astra's branch
os.environ.setdefault("CORES", "D:/ATANOR-experiments/2026-09-19/developmental-research/tools/results/s5")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import peer_room as PR
import numpy as np
from PIL import Image, ImageDraw
t, R, O, C = PR.t, PR.R, PR.O, PR.C
PTR = Path(__file__).resolve().parent / "results" / "peer_view.json"
STATE, LOCK = {"label": "시작 중"}, threading.Lock()
PAGE = """<!doctype html><meta charset=utf-8><title>ATANOR - 방 안의 또래</title><style>body{background:#111;color:#ddd;font:14px sans-serif;margin:16px}
img{image-rendering:pixelated;border:1px solid #333;margin:4px}#l{font-size:17px;margin:8px 0}pre{font-size:14px}</style>
<div id=l></div><div><img id=e width=640><img id=m width=300></div><pre id=t></pre>
<script>async function f(){try{const r=await fetch('state');const d=await r.json();l.textContent=d.label||'';
if(d.e)e.src='data:image/png;base64,'+d.e;if(d.m)m.src='data:image/png;base64,'+d.m;t.textContent=d.text||''}catch(x){}setTimeout(f,80)}f()</script>"""


def serve(port):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path.startswith("/state"):
                with LOCK: body = json.dumps(STATE).encode(); ct = "application/json"
            else:
                body = PAGE.encode(); ct = "text/html; charset=utf-8"
            self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    threading.Thread(target=lambda: ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever(), daemon=True).start()


def png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, "PNG"); return base64.b64encode(b.getvalue()).decode()


def top_down(w):
    S, cell = O.S, 32; im = Image.new("RGB", (S * cell, S * cell), (40, 44, 40)); d = ImageDraw.Draw(im)
    m = w.map[0].cpu().numpy(); food = int((w.val[0, :O.K] == O.GAIN).float().argmax())
    for x in range(S):
        for y in range(S):
            c = int(m[x, y]); box = (y * cell, x * cell, (y + 1) * cell - 1, (x + 1) * cell - 1)
            if c == 1: d.rectangle(box, fill=(110, 105, 100))
            elif c >= O.THING0:
                k = c - O.THING0; col = tuple(int(v * 255) for v in w.col[0, k].cpu().tolist())
                d.rectangle(box, fill=col)
                if k == food: d.rectangle(box, outline=(255, 230, 0), width=3)
    py, px = float(w.pos[0, 1]) * cell, float(w.pos[0, 0]) * cell; hd = float(w.head[0])
    import math
    tip = (py + 14 * math.sin(hd), px + 14 * math.cos(hd))
    d.ellipse((py - 7, px - 7, py + 7, px + 7), fill=(80, 170, 255)); d.line((py, px, tip[0], tip[1]), fill=(80, 170, 255), width=3)
    if w.peer_on and C.SHOW <= w.t < w.peer_leave:
        qy, qx = float(w.peer_pos[0, 1]) * cell, float(w.peer_pos[0, 0]) * cell
        d.ellipse((qy - 7, qx - 7, qy + 7, qx + 7), fill=(170, 170, 170))
    return np.array(im)


KIND_NAME = {0: "가만히", 1: "앞으로", 2: "왼쪽으로 돎", 3: "오른쪽으로 돎", 4: "손 쓰기"}


def run():
    life = 0
    while True:
        cfg = json.loads(PTR.read_text(encoding="utf-8")) if PTR.exists() else {}
        model, core, peer = cfg.get("model", "original"), cfg.get("core", "core_t7mb_128_28422.pt"), cfg.get("peer", "knower")
        net = R.being(Path(os.environ['CORES']) / core)
        if model != "original":
            net.load_state_dict(t.load(model, map_location=PR.DEV))
        net.eval(); life += 1
        g = t.Generator(device=PR.DEV).manual_seed(int(time.time()) % 100000); w = R.make('untold', 1, g); R.place_free(w, g)
        PR.attach(w, peer, t.Generator(device=PR.DEV).manual_seed(life), stay=60)
        log = []; first = [None]

        def beat(e):
            k = int(e.kind[0]); food = int((w.val[0, :O.K] == O.GAIN).float().argmax())
            if k >= 0:
                what = "먹이" if k == food else ("해로운 것" if float(w.val[0, k]) < 0 else "아무것도 아닌 것")
                log.append(f"{e.t:3d}박자: {what}을(를) 건드림"); first[0] = first[0] or what
            eye = (w.picture()[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            eye = np.array(Image.fromarray(eye).resize((eye.shape[1] * 8, eye.shape[0] * 8), Image.NEAREST))
            peer_txt = {"knower": "먹이를 아는 또래", "random": "아무거나 건드리는 또래", "none": "또래 없음"}[peer]
            present = "방에 있음" if (w.peer_on and C.SHOW <= w.t < w.peer_leave) else ("떠남" if w.peer_on and w.t >= w.peer_leave else "-")
            txt = (f"생애 {life} · {e.t}박자 / {R.L}   살아 있음: {bool(e.al[0])}   저장량: {float(w.store[0]):.2f}\n"
                   f"행동: {KIND_NAME.get(int(e.a[0]), '?')}   또래: {peer_txt} ({present})   첫 접촉: {first[0] or '-'}\n"
                   f"화면 처음 {C.SHOW}박자는 어두운 화면(아무것도 알려 주지 않음)\n\n" + "\n".join(log[-8:]))
            with LOCK:
                STATE.update(e=png(eye), m=png(top_down(w)), text=txt, label=cfg.get("label", f"본선 코어 · {Path(model).name if model != 'original' else '28422 원본'}"))
            time.sleep(.16)
        with t.no_grad():
            R.roll(net, w, beat=beat)
        time.sleep(1.5)


if __name__ == "__main__":
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8792
    serve(port); run()
