"""ATANET v0 relay: a rendezvous anyone can run, that sees nothing.

Souls and bodies both dial out to a relay. The relay checks that each one holds
the key it claims, and that a body carries an approval signed by its soul. Then
it pairs a soul with its bodies and carries end-to-end frames between them,
unread. It holds no secrets: everything it checks is public keys and signatures.

    python -m atanet.relay --host 0.0.0.0 --port 48100 [--max-bodies 1] [--tls-cert C --tls-key K]
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import ssl as ssl_mod
import time
from typing import Iterable

from .identity import Identity, check_approval
from .wire import (
    FrameWriter,
    ProtocolError,
    Refused,
    Rejected,
    T,
    jdump,
    jload,
    read_frame,
    server_handshake,
)

log = logging.getLogger("atanet.relay")


class Conn:
    def __init__(self, hello: dict, reader, fw: FrameWriter):
        self.reader = reader
        self.fw = fw
        self.role: str = hello["role"]
        self.id: str = hello["id"]
        self.idb: bytes = bytes.fromhex(hello["id"])
        self.pub: bytes = hello["pub_bytes"]
        self.soul: str = hello["soul"]
        self.cert: dict | None = hello.get("cert")
        self.last_shared = hello.get("last_shared")
        self.since = time.monotonic()
        self.last_rx = self.since

    def peer_info(self) -> dict:
        info = {"peer": self.id, "id": self.id, "pub": self.pub.hex(), "role": self.role}
        if self.cert is not None:
            info["cert"] = self.cert
        if self.last_shared is not None:
            info["last_shared"] = self.last_shared
        return info

    def __repr__(self) -> str:
        return f"{self.role}:{self.id[:8]}"


class Relay:
    def __init__(
        self,
        identity: Identity | None = None,
        max_bodies: int = 1,
        hb_interval: float = 10.0,
        hb_timeout: float = 30.0,
        handshake_timeout: float = 10.0,
        revoked: Iterable[str] = (),
        ssl: ssl_mod.SSLContext | None = None,
    ):
        self.me = identity or Identity.generate()
        self.max_bodies = max_bodies  # a policy, not a constant: one soul may wear many bodies later
        self.hb_interval = hb_interval
        self.hb_timeout = hb_timeout
        self.handshake_timeout = handshake_timeout
        self.revoked = set(revoked)
        self.ssl = ssl
        self.souls: dict[str, Conn] = {}
        self.bodies: dict[str, dict[str, Conn]] = {}
        self.server: asyncio.base_events.Server | None = None
        self.port: int | None = None
        self.forwarded = 0  # E2E frames carried (for tests and status)
        self.tap = None  # optional callable(payload) to observe what passes (tests)

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> "Relay":
        self.server = await asyncio.start_server(self._handle, host, port, ssl=self.ssl)
        self.port = self.server.sockets[0].getsockname()[1]
        log.info("relay %s listening on %s:%s", self.me.id[:8], host, self.port)
        return self

    async def close(self) -> None:
        if self.server:
            self.server.close()
        for c in list(self.souls.values()) + [b for bs in self.bodies.values() for b in bs.values()]:
            c.fw.close()
        if self.server:
            await self.server.wait_closed()

    # -- who may register
    def _check_hello(self, hello: dict) -> str | None:
        if hello["id"] in self.revoked:
            return "key revoked"
        if hello["role"] == "soul":
            if hello["soul"] != hello["id"]:
                return "a soul registers as itself"
            return None
        if hello["soul"] in self.revoked:
            return "soul revoked"
        return check_approval(hello.get("cert"), soul_id=hello["soul"], body_pub=bytes.fromhex(hello["pub"]))

    # -- registration and pairing
    async def _send(self, c: Conn, t: int, payload: bytes = b"") -> None:
        try:
            await c.fw.send(t, payload)
        except Exception:
            c.fw.close()

    async def _pair(self, soul: Conn, body: Conn) -> None:
        log.info("pair %s <-> %s", soul, body)
        await self._send(soul, T.PAIRED, jdump(body.peer_info()))
        await self._send(body, T.PAIRED, jdump(soul.peer_info()))

    async def _register(self, c: Conn) -> None:
        if c.role == "soul":
            old = self.souls.get(c.soul)
            self.souls[c.soul] = c
            if old:
                log.info("soul %s replaced by a newer link", old)
                await self._send(old, T.ERR, jdump({"reason": "replaced by a newer link"}))
                old.fw.close()
            for b in list(self.bodies.get(c.soul, {}).values()):
                await self._pair(c, b)
            return
        bs = self.bodies.setdefault(c.soul, {})
        olds = []
        if c.id in bs:  # the same body came back (replug): the newer link wins
            olds.append(bs.pop(c.id))
        while len(bs) >= self.max_bodies:  # over the policy: the oldest body gives way
            oldest = min(bs.values(), key=lambda x: x.since)
            olds.append(bs.pop(oldest.id))
        bs[c.id] = c
        soul = self.souls.get(c.soul)
        for old in olds:
            log.info("body %s replaced by a newer link", old)
            if soul:
                await self._send(soul, T.UNPAIRED, jdump({"peer": old.id, "reason": "replaced"}))
            await self._send(old, T.ERR, jdump({"reason": "replaced by a newer link"}))
            old.fw.close()
        if soul:
            await self._pair(soul, c)

    async def _unregister(self, c: Conn, reason: str) -> None:
        if c.role == "soul":
            if self.souls.get(c.soul) is not c:
                return
            del self.souls[c.soul]
            for b in list(self.bodies.get(c.soul, {}).values()):
                await self._send(b, T.UNPAIRED, jdump({"peer": c.id, "reason": reason}))
            return
        bs = self.bodies.get(c.soul, {})
        if bs.get(c.id) is not c:
            return
        del bs[c.id]
        if not bs:
            self.bodies.pop(c.soul, None)
        soul = self.souls.get(c.soul)
        if soul:
            await self._send(soul, T.UNPAIRED, jdump({"peer": c.id, "reason": reason}))

    def _peers(self, c: Conn) -> dict[bytes, Conn]:
        if c.role == "soul":
            return {b.idb: b for b in self.bodies.get(c.soul, {}).values()}
        s = self.souls.get(c.soul)
        return {s.idb: s} if s else {}

    # -- one connection
    async def _handle(self, reader, writer) -> None:
        fw = FrameWriter(writer)
        try:
            hello = await server_handshake(reader, fw, self.me, "relay", self._check_hello,
                                           timeout=self.handshake_timeout)
        except (Refused, Rejected, ProtocolError, ConnectionError, OSError, asyncio.TimeoutError) as e:
            log.info("refused a registration: %s", e)
            fw.close()
            return
        c = Conn(hello, reader, fw)
        log.info("registered %s (soul %s)", c, c.soul[:8])
        await self._register(c)
        hb = asyncio.create_task(self._heartbeat(c))
        reason = "gone"
        try:
            while True:
                t, payload = await read_frame(reader)
                c.last_rx = time.monotonic()
                if t == T.PING:
                    await c.fw.send(T.PONG, payload)
                elif t == T.PONG:
                    pass
                elif t == T.E2E:
                    await self._forward(c, payload)
                else:
                    raise ProtocolError(f"unexpected frame {t:#x}")
        except (ConnectionError, OSError, ProtocolError, asyncio.IncompleteReadError) as e:
            reason = str(e) or type(e).__name__
        finally:
            hb.cancel()
            fw.close()
            await self._unregister(c, reason)
            log.info("unregistered %s: %s", c, reason)

    async def _forward(self, c: Conn, payload: bytes) -> None:
        if len(payload) < 17:
            raise ProtocolError("short E2E frame")
        dest = self._peers(c).get(payload[:16])
        if dest is None:
            return  # not paired (any more): drop
        if self.tap:
            self.tap(payload)
        self.forwarded += 1
        # Tell the receiver who it came from; the rest is carried unread.
        await self._send(dest, T.E2E, c.idb + payload[16:])

    async def _heartbeat(self, c: Conn) -> None:
        while True:
            await asyncio.sleep(self.hb_interval)
            if time.monotonic() - c.last_rx > self.hb_timeout:
                log.info("%s silent for %.1fs, dropping", c, self.hb_timeout)
                c.fw.close()
                return
            await self._send(c, T.PING)

    def status(self) -> dict:
        return {"souls": len(self.souls), "bodies": sum(len(b) for b in self.bodies.values()),
                "forwarded": self.forwarded}


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atanet.relay", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=48100)
    ap.add_argument("--key", help="relay key file (optional; a fresh key is made if absent)")
    ap.add_argument("--max-bodies", type=int, default=1, help="bodies per soul (v0 policy: 1)")
    ap.add_argument("--hb-interval", type=float, default=10.0)
    ap.add_argument("--hb-timeout", type=float, default=30.0)
    ap.add_argument("--revoked", help="file with one revoked identity per line")
    ap.add_argument("--tls-cert")
    ap.add_argument("--tls-key")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(message)s")
    ctx = None
    if a.tls_cert:
        ctx = ssl_mod.create_default_context(ssl_mod.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(a.tls_cert, a.tls_key)
    revoked = []
    if a.revoked:
        with open(a.revoked, encoding="ascii") as f:
            revoked = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    relay = Relay(Identity.load(a.key) if a.key else None, max_bodies=a.max_bodies,
                  hb_interval=a.hb_interval, hb_timeout=a.hb_timeout, revoked=revoked, ssl=ctx)

    async def serve():
        await relay.start(a.host, a.port)
        print(f"ATANET relay {relay.me.id} on {a.host}:{relay.port}", flush=True)
        await relay.server.serve_forever()

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
