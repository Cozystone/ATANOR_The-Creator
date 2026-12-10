# Redmi Watch 5 as part of ATANOR — what it can be, and the plan (2026-12-10)

Written after reading four reverse-engineering repos and looking at how AR/AI glasses use a companion wrist/finger device.
The watch is paired to the glasses (bond <device-mac>, **Bluetooth Classic / BR-EDR**) and we hold its auth key
(`glasses/backups/watch_auth_1210.txt`). Our exact model is o65w; the repos cover the Watch 5 **Active** or generic Mi Wear,
so protocol details are a strong lead, not gospel for o65w — they must be confirmed on our handshake.

## What the watch can be for us (ceiling, by evidence)

1. **Body-sensor source + alert surface — SOLID, our own client, no root.** Over Classic SPP, authenticated with our key
   (handshake "miwear-auth": HKDF/HMAC-SHA256 from the 32-hex token, then AES-CTR), the documented protocol gives:
   - IN: live heart rate, steps, calories, SpO2, stress, sleep + sleep stages, worn state, battery.
   - OUT: push a notification (with a custom icon bitmap), buzz/find, create/delete alarms, two-way reminders.
   This is the real integration: the watch becomes **the being's body-sensor on a human wrist**, and a second place the
   glasses can surface an alert. Reference: vvlasov-dev/redmi-watch-live (AGPL — reimplement from the protocol, don't copy
   its code, to stay license-clean). Cross-checked by Zioove/miwear-ble-protocol (MIT spec).

2. **Button / touch "console" — PARTLY available (corrected 12-10 after reading Gadgetbridge's source).** The four RE repos
   show no button events, but the protocol has watch→host commands from the watch's own screens: music remote
   (type 18 sub 2: play/pause/next/previous/volume), camera-shutter remote (type 2 sub 8), "find phone" (type 2 sub 17),
   notification dismiss / quick reply (type 7), settings changed on the watch (type 2 sub 42/45). So the watch's existing
   screens can serve as a small remote, without any app of ours. Raw sensor batches also exist (type 8 sub 53). Industry note: no AR-glasses maker uses a *watch* as an input device. The one real precedent for wrist/finger
   control is **Even Realities' R1 ring** (official: a touchpad + IMU, events tagged by source: ring vs temple). Rokid ships
   **no** official ring/controller/wearable SDK (github.com/rokid is glasses + voice only); Rokid glasses input is the temple
   touchpad + voice. So if we ever want a wrist controller for the glasses, the pattern is a **ring**, not this watch.

3. **Custom watchface ("our own OS" look) — possible but RISKY, deferred.** Only triwahyu45/RE_Redmi-Watch-5-Active documents
   a watchface install: a BLE-OTA `.bin` (LVGL, magic 0x1234A55A, 320x385, RGB565/ARGB8888). It is Active-specific, unverified
   on o65w, and its flasher can brick the watch. A custom ATANOR face is imaginable later, with great caution; not now.
   Byterialab/xiaomi-smart-watch-research is exploit/DoS material — never load its payloads on the device.

4. **Root / custom firmware / kernel — closed.** Signed Vela, no public unlock. "Our own watch OS" in the full sense is out.

## Our own UI on the watch, without new firmware (12-10, founder: "rebuild it our way")

Full OS replacement (AsteroidOS / InfiniTime style) stays closed: the closest model (Watch 5 Active, SiFli SF32LB551,
256 KB SRAM) has an RSA-checked bootloader and no booted custom OS anywhere; our o65w's chip is not even known yet.
What is open is the layer above the OS, the way Bangle.js works:
- **Our own quick app (.rpk)** — Xiaomi Vela JS (manifest.json + .ux pages; AIoT-IDE or the `aiot-toolkit` CLI;
  docs iot.mi.com/vela/quickapp). Redmi Watch 5 screen: 432x514, rectangular. We sign it with our own certificate.
  Install: protocol type 20 (install, launch, list, delete) + bulk upload type 22 kind 64 — the same link we already hold.
  Usable APIs listed for third-party apps: canvas, timers, vibrator, storage, compass; no heart-rate or accelerometer API
  on this model (we read those over the protocol instead).
- **A channel between that app and our PC/glasses** — `@system.interconnect` in the app; on the wire it is type 20 sub 8
  `RpkMessage {app, payload}`. The watch checks that the companion's package name and signing certificate match the
  app's. Unverified: whether a PC (not an Android app) can be that companion. If not, the glasses' Android bridge can be
  (same package name + certificate as the rpk).
- **Our own watchface** — only through closed third-party compilers (Mi Create, EasyFace); faces cannot show our data.
  The quick app is the better place for our UI.
- Design to copy from open watch systems: one shell app, one small typed message envelope with acks, the watch side
  stateless (redraw from the last message), heavy thinking on the PC.

## Library (apps/watch-link, 12-10)

Our own Python client, written from protocol facts (no code copied): `watchlink/frames.py` (v2 frames, CRC-16/ARC,
v1 version probe), `crypto.py` (miwear-auth keys, proofs, AES-CCM, AES-CTR), `pb.py` (small protobuf), `link.py`
(connect, handshake, send/receive, named events). `test_offline.py`: 13 checks pass. `run_live.py`: first live session
(handshake, battery, device info, state, realtime stats, listen for watch-side presses). Not yet run on the watch: the
watch is not paired to the PC (RFCOMM connect times out).

## From the PC through Kali (12-10 afternoon)

Kali in WSL now drives the PC's own Bluetooth (MediaTek MT6639, via a backported WSL kernel; tools/wsl-bt-kernel).
With it the watch answers by name ("Redmi Watch 5 283D", so it is in range), but refuses every link from the PC:
l2ping and SDP "connection refused", pairing "No Resources". Windows' own stack timed out the same way. The glasses were
away at the time, so the watch was free. Reading: **the watch only accepts its bonded host's Bluetooth address**
(the glasses). The auth key is not the issue; the link is refused before any of our protocol starts.

Ways forward, cheapest first:
1. **Glasses as the radio** (recommended): the glasses are the bonded host. The bridge app opens the watch's serial
   channel and passes raw bytes to the PC over Tailscale TCP; watch-link on the PC speaks the protocol unchanged.
   Fits the design (glasses = hub, PC = thinking). Needs the glasses at hand to install.
2. **Move the bond to the PC**: only via the vendor's bind flow from an Android host, which re-binds and gives a new key.
3. **Present the glasses' address from the PC adapter** (MediaTek supports setting the public address): the watch would
   accept the link but we lack the link key, so it would ask to re-pair; may disturb the glasses' bond. Experimental.

## Decision

Build **our own Classic-SPP client as a WatchLink module in the bridge app** (com.atanor.linkbridge), reimplementing the
miwear-auth handshake + the read/write opcodes from the protocol spec in Kotlin (Android BluetoothSocket, UUID
00001101-… SPP). Milestones:
- M1: connect + authenticate with our key, read battery + live HR (proves transport + auth + a sensor).
- M2: stream HR / steps / worn-state into the being as body signals; push a glasses alert to the watch (notification/vibrate).
- M3 (optional, cautious): a custom ATANOR watchface, only after M1–M2 and a careful read of the OTA format on o65w.

Gadgetbridge (installed, 2026.11.1, supports Redmi Watch 5) stays as a cross-check tool; its BLE discovery did not surface
the Classic-bonded watch, which is why the own-client path (SPP direct) is cleaner for us anyway.

Keep the whole thing honest to ATANOR's rules: the watch is a sensor/limb, not an LLM bridge; lived body data (HR etc.) stays
local and bounded.
