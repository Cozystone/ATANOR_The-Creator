# ATANOR phone being v0.2 (12-13, side session) - NOT the room's being

Android 4.0.4 app for the founder's old Galaxy S2 HD LTE, built by hand (`build.sh`: aapt2 + javac + d8 + apksigner, no Gradle;
signing key outside the repo). Installed over home Wi-Fi from a PC page (`http://<pc>:8799/atanor-phone.apk`).

- `World.java` - the inner world: things of never-named colours come and go on an 8 x 5 field; a hidden colour rule says feed / harm.
- `Being.java` - eye that learns only "what follows is the same thing" (temporal slowness), a fixed-size store of met things
  (recall by likeness; used memories thicken, total thickness fixed), body store with wholeness 1-(1-s)^2; choice = foretold
  wholeness change + pull to where its memory is thin. Infancy: the first 4,000 beats it only watches and is kept fed.
- `Organs.java` / `Body.java` - the phone's organs as 53 unnamed shuffled numbers and 4 unnamed acts (buzz, shine, hum, glow).
  The being learns which numbers its own acts move (it "wears" them) and acts for the progress of that learning, at most one
  act per 5 s; new acts are tried first, then it acts while its own foretelling still improves by > 5%.
- No rights beyond the organs: no storage, contacts, messages, calls or settings - Android keeps it inside its own folder.
- v0.4: lives in a background service (screen off, back after reboot or update). Link on port 8080, our adb stand-in:
  `phone.py status | log | sh "cmd" | update | save` (key in D:ATANOR-gadgetphone_token.txt, off the repo). The shell runs as
  the app, inside Android's sandbox (no storage rights), so it can read and run but not delete the owner's data.
  Wearing -> seeing (worn senses into the eye) is held back: on the PC a worn, slowly drifting room took over the eye.

PC checks (headless Java, scratch): inner world - learned eye 45 -> 52% / 27 -> 45% good touches vs a hand-made colour eye
69% / 58% (the eye is the weak part); fake organs - after 8,000 beats it wears exactly the moved senses (shake -> 3 tilt,
hum -> 3 sound, shine -> light + 40 camera, glow -> none) with no false ones.

Mobile test (Rovee-Collier, 12-13 19:20-20:40, `mobile_test.py`):
- Phases: baseline 20 min, mobile tied 40 min (physical act 'hum' also moves compass-x), untied 20 min.
- Result: **0 acts in all three phases (9,434 beats)**, so it never found the mobile.
- A drive based only on learning progress goes silent once the being's own acts are learnt, and it stops re-checking a world that changed.
- Missing: spontaneous activity and the 12-07 "my act changes the world" bedrock. Sent to the main session the same day.

