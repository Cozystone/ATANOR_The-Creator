"""ATANET v1 home: where the soul lives.

The home never listens on a known port. It dials out to a meeting server, takes
end-to-end sessions from its own approved bodies (straight, or through the
server), and pipes each body's life stream to the local home service (the
program that already waits for bodies, default 127.0.0.1:48011) over an ordinary
local TCP connection. To the home service it looks like a body that connected
locally, so the home service does not change.

It also keeps the pulses its bodies send (alive, here) and can wake a sleeping
body, or revoke one.

    python -m atanet.home --key home.key --body BODY_ID [--server meet.json] [--lan] [--home-service 127.0.0.1:48011]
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
from .pairing import PUBLIC_DHT_ENTRY
from .rendezvous import LAN_PORT, Finder, family_secret

log = logging.getLogger("atanet.home")

HOME_SERVICE = ("127.0.0.1", 48011)


class Home(Node):
    def __init__(self, soul: Identity, server: ServerInfo | None = None,
                 home_service: tuple[str, int] = HOME_SERVICE, bodies: list[str] = (),
                 rdv_interval: float = 30.0, lan: tuple[str, int] | None = None,
                 bridge: dict | None = None, **kw):
        super().__init__(soul, "soul", soul.id, server, name=f"home:{soul.id[:8]}", **kw)
        self.home_service = home_service
        # Without servers: publish where we are in the public DHT and on the same network,
        # and knock toward our bodies so their first packet gets through our NAT.
        self.finder = Finder(self, family_secret(soul), rdv_interval, lan=lan)
        self.known_bodies: set[str] = set(bodies)
        self.waking: set[str] = set()
        self.bridge_info = bridge  # if this home lends a meeting point (a bridge) to its family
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
        """Ask a sleeping body to start breathing (open its live session).
        Through a server's mailbox if there is one, and in the home's own DHT record either way."""
        self.waking.add(body_id)
        noise = self.bodies.get(body_id, {}).get("noise")
        if noise is not None and self.server_sess is not None:
            self.send_pulse(body_id, bytes.fromhex(noise), {"t": "wake"})
        self._publish_now()

    def sleep(self, body_id: str) -> None:
        self.waking.discard(body_id)
        noise = self.bodies.get(body_id, {}).get("noise")
        if noise:
            self.send_pulse(body_id, bytes.fromhex(noise), {"t": "sleep"})
        self._publish_now()

    def _publish_now(self) -> None:
        if self.dht is not None:
            asyncio.ensure_future(self._publish())

    async def _publish(self) -> None:
        try:
            await self.finder.publish("home", wake=sorted(self.waking))
            if self.bridge_info:
                await self.finder.publish("bridge", server=self.bridge_info)
        except Exception as e:  # the DHT is best effort
            log.info("%s: publish failed: %s", self.name, e)

    async def _find_loop(self) -> None:
        while True:
            await self._publish()
            self.finder.announce_lan("home")
            if self.server is None:
                found = await self.finder.lookup("bridge")
                if found and "server" in found:
                    self.server = ServerInfo.from_dict(found["server"])
                    log.info("%s: using a family bridge", self.name)
            for body_id in list(self.known_bodies | set(self.bodies)):
                if bytes.fromhex(body_id) in self.peers:
                    continue
                found = await self.finder.lookup(f"body:{body_id}", expect_id=body_id)
                if found and "addr" in found:
                    self.knock(found["addr"])
            await asyncio.sleep(self.finder.interval)

    async def start(self) -> "Home":
        await super().start()
        if self.dht_bootstrap or self.finder.lan:
            self._tasks.append(asyncio.create_task(self._find_loop()))
        return self

    def close(self) -> None:
        self.finder.close()
        super().close()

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
        self.known_bodies.add(p.id)
        self.bodies.setdefault(p.id, {})["noise"] = p.proof["noise_bytes"].hex()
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
    ap.add_argument("--server", help="meeting server info JSON (optional: without it the home uses the DHT)")
    ap.add_argument("--body", action="append", default=[], help="identity of one of this soul's bodies (repeatable)")
    ap.add_argument("--no-public-dht", action="store_true", help="do not use the public DHT")
    ap.add_argument("--lan", nargs="?", const=f"255.255.255.255:{LAN_PORT}",
                    help="announce on the same network (default broadcast port %d)" % LAN_PORT)
    ap.add_argument("--home-service", default=f"{HOME_SERVICE[0]}:{HOME_SERVICE[1]}")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(message)s")
    server = None
    if a.server:
        with open(a.server, encoding="utf-8") as f:
            server = ServerInfo.from_dict(json.load(f))
    if server is None and a.no_public_dht and not a.lan:
        ap.error("with no server and no public DHT, give --lan")
    host, _, port = a.home_service.rpartition(":")
    lan = None
    if a.lan:
        lh, _, lp = a.lan.rpartition(":")
        lan = (lh, int(lp))
    home = Home(Identity.load(a.key), server, (host, int(port)), bodies=a.body, lan=lan,
                dht_bootstrap=[] if a.no_public_dht else PUBLIC_DHT_ENTRY)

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
