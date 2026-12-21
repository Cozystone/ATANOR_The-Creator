"""ATANET v1 home: where the soul lives.

The home never listens on a known port. It dials out to a meeting server, takes
end-to-end sessions from its own approved bodies (straight, or through the
server), and pipes each body's life stream to the local home service (the
program that already waits for bodies, default 127.0.0.1:48011) over an ordinary
local TCP connection. To the home service it looks like a body that connected
locally, so the home service does not change.

It also keeps the pulses its bodies send (alive, here) and can wake a sleeping
body, or revoke one.

    python -m atanet.home --key home.key --server meet.json [--home-service 127.0.0.1:48011]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time

from .identity import Identity, check_approval, revoke_body
from .link import REVOKE, rec
from .node import Node, Peer, ServerInfo

log = logging.getLogger("atanet.home")

HOME_SERVICE = ("127.0.0.1", 48011)


class Home(Node):
    def __init__(self, soul: Identity, server: ServerInfo, home_service: tuple[str, int] = HOME_SERVICE, **kw):
        super().__init__(soul, "soul", soul.id, server, name=f"home:{soul.id[:8]}", **kw)
        self.home_service = home_service
        self.revoked: set[str] = set()
        self.bodies: dict[str, dict] = {}  # what the home has heard from its bodies (pulses)
        self.pipes: dict[str, asyncio.Task] = {}
        self.sessions_seen = 0
        self.on_peer = self._on_body
        self.on_pulse = self._on_pulse_in

    def accept_peer(self, proof: dict) -> str | None:
        if proof.get("role") != "body":
            return "a home takes only bodies"
        if proof["id"] in self.revoked:
            return "revoked"
        return check_approval(proof.get("cert"), soul_id=self.me.id, body_pub=proof["pub_bytes"])

    # -- pulses from bodies
    def _on_pulse_in(self, sender_id: str, sender_pub: bytes, content: dict) -> None:
        known = self.bodies.get(sender_id)
        if known is None:
            # First word from a body: it must carry an approval this soul signed.
            if check_approval(content.get("cert"), soul_id=self.me.id, body_pub=sender_pub) or sender_id in self.revoked:
                log.info("%s: ignored a pulse from a stranger %s", self.name, sender_id[:8])
                return
            known = self.bodies[sender_id] = {}
        if "noise" in content:
            known["noise"] = content["noise"]
        known["last"] = content
        known["seen"] = time.time()
        log.info("%s: pulse from body %s: %s", self.name, sender_id[:8], content.get("t"))

    def wake(self, body_id: str) -> None:
        """Ask a sleeping body to start breathing (open its live session)."""
        noise = self.bodies.get(body_id, {}).get("noise")
        if noise is None:
            raise KeyError("this body has not been heard from yet")
        self.send_pulse(body_id, bytes.fromhex(noise), {"t": "wake"})

    def sleep(self, body_id: str) -> None:
        noise = self.bodies.get(body_id, {}).get("noise")
        if noise:
            self.send_pulse(body_id, bytes.fromhex(noise), {"t": "sleep"})

    def revoke(self, body_id: str) -> dict:
        """Take a body away for good: here, at the meeting server, and wherever the revocation goes."""
        rev = revoke_body(self.me, body_id)
        self.revoked.add(body_id)
        self._server_send(rec(REVOKE, json.dumps(rev).encode()))
        p = self.peers.get(bytes.fromhex(body_id))
        if p:
            p.close()
        return rev

    # -- each live body <-> one local connection to the home service
    async def _on_body(self, p: Peer) -> None:
        self.sessions_seen += 1
        old = self.pipes.pop(p.id, None)
        if old:
            old.cancel()
        self.pipes[p.id] = asyncio.current_task()
        try:
            reader, writer = await asyncio.open_connection(*self.home_service)
        except OSError as e:
            log.warning("%s: home service unreachable: %s", self.name, e)
            p.close()
            return

        async def body_to_home():
            while True:
                writer.write(await p.recv())
                await writer.drain()

        async def home_to_body():
            while True:
                data = await reader.read(65536)
                if not data:
                    return
                await p.send(data)

        tasks = [asyncio.create_task(body_to_home()), asyncio.create_task(home_to_body())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            home_hung_up = tasks[1] in done and not p.closed.is_set()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            writer.close()
        if home_hung_up:
            log.info("%s: home service closed body %s; ending its session", self.name, p.id[:8])
            p.close()


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atanet.home", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, help="soul key file")
    ap.add_argument("--server", required=True, help="meeting server info (JSON from atanet.meet --info-out)")
    ap.add_argument("--home-service", default=f"{HOME_SERVICE[0]}:{HOME_SERVICE[1]}")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(message)s")
    with open(a.server, encoding="utf-8") as f:
        server = ServerInfo.from_dict(json.load(f))
    host, _, port = a.home_service.rpartition(":")
    home = Home(Identity.load(a.key), server, (host, int(port)))

    async def main():
        await home.start()
        print(f"ATANET home {home.me.id}", flush=True)
        await asyncio.Event().wait()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
