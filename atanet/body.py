"""ATANET v1 body: any device a soul wears, over the internet.

A body needs only its own key and the pairing bundle its soul gave it once
(the approval, the home's identity and link key, the meeting servers). It dials
out, sends small pulses to its home (alive, here), and breathes (opens the live
end-to-end session that carries the body protocol) either always or only when
its home wakes it. Nothing is installed on the machine a body is plugged into:
this reference body is a program; a small USB body would follow PROTOCOL.md.

    python -m atanet.body --key body.key --bundle body.bundle.json [--on-wake] [--local HOST:PORT]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging

from .identity import Identity, check_approval
from .node import Node, Peer, ServerInfo
from .rendezvous import LAN_PORT, Finder

log = logging.getLogger("atanet.body")


class Body(Node):
    def __init__(self, body: Identity, bundle: dict, breathe: str = "always", rdv_interval: float = 30.0,
                 lan: tuple[str, int] | None = None, **kw):
        cert = bundle["approval"]
        reason = check_approval(cert, body_pub=body.pub)
        if reason:
            raise ValueError(f"approval does not fit this body: {reason}")
        servers = bundle.get("servers") or []
        server = ServerInfo.from_dict(servers[0]) if servers else None
        kw.setdefault("dht_bootstrap", [tuple(a) for a in bundle.get("dht", [])])
        super().__init__(body, "body", cert["soul"], server, cert=cert, name=f"body:{body.id[:8]}", **kw)
        self.finder = Finder(self, bytes.fromhex(bundle["family"]), rdv_interval, lan=lan) if bundle.get("family") else None
        self.home_addr: tuple | None = None
        self._lookups = 0
        self.home_id: str = bundle["home"]["id"]
        self.home_noise: bytes = bytes.fromhex(bundle["home"]["noise"])
        if self.home_id != cert["soul"]:
            raise ValueError("bundle home is not the approving soul")
        self.breathe = breathe  # "always" or "on_wake"
        self.session: Peer | None = None
        self._changed = asyncio.Condition()
        self.on_peer = self._on_session
        self.on_peer_end = self._on_session_end
        self.on_pulse = self._on_pulse_in
        self._breathing = breathe == "always"

    def accept_peer(self, proof: dict) -> str | None:
        if proof.get("role") != "soul" or proof["id"] != self.home_id:
            return "not my soul"
        return None

    async def _after_server_up(self) -> None:
        # Tell the home we are here (through the mailbox if the home is away), then breathe if we should.
        self.send_pulse(self.home_id, self.home_noise,
                        {"t": "here", "cert": self.cert, "noise": self.me.noise_pub.hex()})
        if self._breathing and self.home_id_bytes not in self.peers:
            self.open_peer(self.home_id, self.home_noise)

    @property
    def home_id_bytes(self) -> bytes:
        return bytes.fromhex(self.home_id)

    def _on_pulse_in(self, sender_id: str, sender_pub: bytes, content: dict) -> None:
        if sender_id != self.home_id:
            return
        if content.get("t") == "wake":
            self._breathing = True
            if self.home_id_bytes not in self.peers:
                self.open_peer(self.home_id, self.home_noise)
        elif content.get("t") == "sleep" and self.breathe != "always":
            self._breathing = False
            p = self.peers.get(self.home_id_bytes)
            if p:
                p.close()

    async def _maintain_breath(self) -> None:
        while True:
            await asyncio.sleep(max(self.handshake_timeout, 0.2))
            if self._breathing and self.home_id_bytes not in self.peers and (self.server_sess or self.home_addr):
                self.open_peer(self.home_id, self.home_noise, direct=self.home_addr)

    def _found_home(self, rec_: dict) -> None:
        if "addr" in rec_:
            self.home_addr = rec_["addr"]
        if self.me.id in rec_.get("wake", []):
            self._breathing = True

    async def _find_loop(self) -> None:
        while True:
            if self.home_id_bytes not in self.peers:
                try:
                    await self.finder.publish(f"body:{self.me.id}")
                    found = await self.finder.lookup("home", expect_id=self.home_id)
                    if found:
                        self._found_home(found)
                    self._lookups += 1
                    if self.server is None and self._lookups >= 2 and self.home_id_bytes not in self.peers:
                        bridge = await self.finder.lookup("bridge")
                        if bridge and "server" in bridge:
                            self.server = ServerInfo.from_dict(bridge["server"])
                            log.info("%s: no direct path yet, using a family bridge", self.name)
                except Exception as e:  # the DHT is best effort
                    log.info("%s: lookup failed: %s", self.name, e)
            await asyncio.sleep(self.finder.interval)

    async def start(self) -> "Body":
        await super().start()
        self._tasks.append(asyncio.create_task(self._maintain_breath()))
        if self.finder is not None:
            if self.finder.lan is not None:
                self.finder.on_lan = lambda r: r.get("id") == self.home_id and self._found_home(r)
                await self.finder.start_lan_listener(self.udp_host)
            if self.dht_bootstrap:
                self._tasks.append(asyncio.create_task(self._find_loop()))
        if self.server is None:
            # No server: tell the home we are here as soon as there is any path.
            self.send_pulse(self.home_id, self.home_noise,
                            {"t": "here", "cert": self.cert, "noise": self.me.noise_pub.hex()})
        return self

    def close(self) -> None:
        if getattr(self, "finder", None) is not None:
            self.finder.close()
        super().close()

    async def _on_session(self, p: Peer) -> None:
        async with self._changed:
            self.session = p
            self._changed.notify_all()

    async def _on_session_end(self, p: Peer) -> None:
        async with self._changed:
            if self.session is p:
                self.session = None
            self._changed.notify_all()

    async def wait_session(self, timeout: float | None = None, other_than: Peer | None = None) -> Peer:
        async def _wait():
            async with self._changed:
                await self._changed.wait_for(
                    lambda: self.session is not None and self.session is not other_than
                    and not self.session.closed.is_set())
                return self.session
        return await asyncio.wait_for(_wait(), timeout)

    def pulse(self, content: dict) -> None:
        """Send a small signed message to the home, whatever its state."""
        self.send_pulse(self.home_id, self.home_noise, content)


async def pipe_to_local(body: Body, local: tuple[str, int]) -> None:
    """For each live session, connect to a local body-protocol service and pipe bytes."""
    last = None
    while True:
        s = await body.wait_session(other_than=last)
        last = s
        try:
            reader, writer = await asyncio.open_connection(*local)
        except OSError as e:
            log.warning("local %s:%s unreachable: %s", *local, e)
            continue

        async def up():
            while True:
                data = await reader.read(65536)
                if not data:
                    return
                await s.send(data)

        async def down():
            while True:
                writer.write(await s.recv())
                await writer.drain()

        tasks = [asyncio.create_task(up()), asyncio.create_task(down())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            writer.close()


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atanet.body", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, help="body key file")
    ap.add_argument("--bundle", required=True, help="pairing bundle from the soul")
    ap.add_argument("--on-wake", action="store_true", help="breathe only when the home wakes this body")
    ap.add_argument("--local", help="HOST:PORT of a local body-protocol service to pipe sessions to")
    ap.add_argument("--lan", nargs="?", const=f"0.0.0.0:{LAN_PORT}", help="listen for the home on the same network")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(message)s")
    with open(a.bundle, encoding="utf-8") as f:
        bundle = json.load(f)
    lan = None
    if a.lan:
        lh, _, lp = a.lan.rpartition(":")
        lan = (lh, int(lp))
    body = Body(Identity.load(a.key), bundle, breathe="on_wake" if a.on_wake else "always", lan=lan)

    async def main():
        await body.start()
        print(f"ATANET body {body.me.id} of soul {body.home_id}", flush=True)
        if a.local:
            host, _, port = a.local.rpartition(":")
            await pipe_to_local(body, (host, int(port)))
        else:
            await asyncio.Event().wait()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
