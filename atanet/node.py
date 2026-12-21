"""ATANET v0 node: what the soul side and the body side share.

A Node holds one identity and keeps links: to relays (dialled out) or direct
links (a soul dials a body in the same space). Over a link, each peer gets a
Session: an end-to-end encrypted pipe whose life channel carries the body
protocol, unread by ATANET.
"""

from __future__ import annotations

import asyncio
import logging
import random
import ssl as ssl_mod
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from . import e2e
from .identity import Identity, check_approval, id_of
from .wire import (
    FrameWriter,
    ProtocolError,
    Refused,
    Rejected,
    T,
    client_handshake,
    jload,
    read_frame,
    server_handshake,
)

log = logging.getLogger("atanet")

LINK_ERRORS = (OSError, ConnectionError, Refused, Rejected, ProtocolError, asyncio.TimeoutError)


@dataclass
class Path:
    """One way to reach the network: a relay, or a body in the same space."""

    kind: str  # "relay" or "direct"
    host: str
    port: int
    ssl: ssl_mod.SSLContext | None = None

    @classmethod
    def parse(cls, kind: str, spec: str) -> "Path":
        host, _, port = spec.rpartition(":")
        return cls(kind, host or "127.0.0.1", int(port))


class Session:
    """A live end-to-end session with one peer."""

    def __init__(self, link: "Link", peer: dict, e2e_session: e2e.E2ESession):
        self.link = link
        self.peer_id: str = peer["id"]
        self.peer_idb: bytes = bytes.fromhex(peer["id"])
        self.peer_role: str = peer["role"]
        self.peer_cert: dict | None = peer.get("cert")
        self.last_shared: str | None = peer.get("last_shared")  # reserved for reunion
        self.via: str = link.kind
        self.e2e = e2e_session
        self.ready = asyncio.Event()
        self.closed = asyncio.Event()
        self.inbox: asyncio.Queue[bytes | None] = asyncio.Queue()

    async def send(self, data: bytes) -> None:
        """Send body-protocol bytes on the life channel."""
        await self.ready.wait()
        if self.closed.is_set():
            raise ConnectionError("session closed")
        for i in range(0, len(data), e2e.MAX_DATA):
            await self.link.send_e2e(self.peer_idb, self.e2e.seal(e2e.LIFE, data[i:i + e2e.MAX_DATA]))

    async def recv(self) -> bytes:
        """The next life-channel bytes; raises ConnectionError once closed."""
        data = await self.inbox.get()
        if data is None:
            self.inbox.put_nowait(None)
            raise ConnectionError("session closed")
        return data

    def _close(self) -> None:
        if not self.closed.is_set():
            self.closed.set()
            self.ready.set()
            self.inbox.put_nowait(None)

    def close(self) -> None:
        """Drop this session by dropping the link it rides on."""
        self.link.close()

    def __repr__(self) -> str:
        return f"Session({self.peer_role} {self.peer_id[:12]} via {self.via})"


class Link:
    """One authenticated frame connection."""

    def __init__(self, node: "Node", reader, fw: FrameWriter, kind: str):
        self.node = node
        self.reader = reader
        self.fw = fw
        self.kind = kind  # "relay" or "direct"
        self.sessions: dict[bytes, Session] = {}
        self.last_rx = time.monotonic()
        self.closed = asyncio.Event()

    async def send_e2e(self, peer_idb: bytes, inner: bytes) -> None:
        await self.fw.send(T.E2E, peer_idb + inner)

    def close(self) -> None:
        self.fw.close()

    async def open_session(self, peer: dict) -> None:
        reason = self.node.check_peer(peer)
        if reason:
            log.warning("%s: refusing peer %s: %s", self.node.name, peer.get("id", "?")[:12], reason)
            return
        old = self.sessions.pop(bytes.fromhex(peer["id"]), None)
        if old:
            await self.node._end(old)
        s = Session(self, peer, e2e.E2ESession(self.node.me, self.node.role, bytes.fromhex(peer["id"]),
                                               bytes.fromhex(peer["pub"])))
        self.sessions[s.peer_idb] = s
        await self.send_e2e(s.peer_idb, s.e2e.keyx())

    async def run(self) -> str:
        hb = asyncio.create_task(self._heartbeat())
        try:
            while True:
                t, payload = await read_frame(self.reader)
                self.last_rx = time.monotonic()
                if t == T.PING:
                    await self.fw.send(T.PONG, payload)
                elif t == T.PONG:
                    pass
                elif t == T.E2E:
                    await self._on_e2e(payload)
                elif t == T.PAIRED and self.kind == "relay":
                    await self.open_session(jload(payload))
                elif t == T.UNPAIRED and self.kind == "relay":
                    peer = jload(payload).get("peer", "")
                    s = self.sessions.pop(bytes.fromhex(peer), None) if len(peer) == 32 else None
                    if s:
                        await self.node._end(s)
                elif t == T.ERR:
                    raise Refused(jload(payload).get("reason", "refused") if payload else "refused")
                else:
                    raise ProtocolError(f"unexpected frame {t:#x}")
        except LINK_ERRORS as e:
            return f"{type(e).__name__}: {e}"
        finally:
            hb.cancel()
            self.close()
            self.closed.set()
            for s in list(self.sessions.values()):
                await self.node._end(s)
            self.sessions.clear()

    async def _on_e2e(self, payload: bytes) -> None:
        if len(payload) < 17:
            raise ProtocolError("short E2E frame")
        if self.kind == "relay":
            # The relay replaced the destination with the sender's identity.
            s = self.sessions.get(payload[:16])
        else:
            # A direct link has one peer; the identity field still names the destination: us.
            s = next(iter(self.sessions.values()), None) if payload[:16] == self.node.me.idb else None
        if s is None:
            return  # a peer we do not (or no longer) know
        inner = payload[16:]
        if inner[0] == e2e.KEYX:
            s.e2e.on_keyx(inner)
            if not s.ready.is_set():
                s.ready.set()
                await self.node._ready(s)
            return
        chan, data = s.e2e.open(inner)
        if chan == e2e.LIFE:
            s.inbox.put_nowait(data)
        # LESSON and PRESENCE are reserved in v0 and ignored.

    async def _heartbeat(self) -> None:
        n = self.node
        while True:
            await asyncio.sleep(n.hb_interval)
            if time.monotonic() - self.last_rx > n.hb_timeout:
                log.info("%s: link silent for %.1fs, dropping", n.name, n.hb_timeout)
                self.close()
                return
            try:
                await self.fw.send(T.PING, b"")
            except Exception:
                self.close()
                return


class Node:
    """One identity (a soul or a body) and its links."""

    def __init__(
        self,
        me: Identity,
        role: str,
        soul_id: str,
        cert: dict | None = None,
        hb_interval: float = 10.0,
        hb_timeout: float = 30.0,
        handshake_timeout: float = 10.0,
        name: str | None = None,
    ):
        if role not in ("soul", "body"):
            raise ValueError("role must be soul or body")
        self.me = me
        self.role = role
        self.soul_id = soul_id
        self.cert = cert
        self.hb_interval = hb_interval
        self.hb_timeout = hb_timeout
        self.handshake_timeout = handshake_timeout
        self.name = name or f"{role}:{me.id[:8]}"
        self.links: set[Link] = set()
        self.on_session: Callable[[Session], Awaitable[None] | None] | None = None
        self.on_session_end: Callable[[Session], Awaitable[None] | None] | None = None

    # -- who may be our peer (checked end to end, whatever the relay says)
    def check_peer(self, peer: dict) -> str | None:
        try:
            pub = bytes.fromhex(peer["pub"])
            if id_of(pub) != peer["id"]:
                return "peer id does not match its key"
        except (KeyError, ValueError, TypeError):
            return "malformed peer"
        if self.role == "soul":
            if peer.get("role") != "body":
                return "a soul only pairs with bodies"
            return check_approval(peer.get("cert"), soul_id=self.me.id, body_pub=pub)
        if peer.get("role") != "soul" or peer["id"] != self.soul_id:
            return "not my soul"
        return None

    async def _ready(self, s: Session) -> None:
        log.info("%s: session ready with %s", self.name, s)
        if self.on_session:
            r = self.on_session(s)
            if asyncio.iscoroutine(r):
                await r

    async def _end(self, s: Session) -> None:
        was_ready = s.ready.is_set()
        s._close()
        if was_ready:
            log.info("%s: session ended with %s", self.name, s)
            if self.on_session_end:
                r = self.on_session_end(s)
                if asyncio.iscoroutine(r):
                    await r

    async def _run_link(self, link: Link) -> str:
        self.links.add(link)
        try:
            return await link.run()
        finally:
            self.links.discard(link)

    async def dial(self, path: Path) -> str:
        """Dial out along one path and live on the link until it ends. Returns why it ended."""
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(path.host, path.port, ssl=path.ssl), self.handshake_timeout)
        fw = FrameWriter(writer)
        try:
            # On a direct link the server is the peer itself, so check it end to end now.
            check = self.check_peer if path.kind == "direct" else None
            ch = await client_handshake(reader, fw, self.me, self.role, self.soul_id, cert=self.cert,
                                        check_server=check, timeout=self.handshake_timeout)
        except BaseException:
            fw.close()
            raise
        link = Link(self, reader, fw, path.kind)
        if path.kind == "direct":
            await link.open_session(ch)
        log.info("%s: link up via %s %s:%s", self.name, path.kind, path.host, path.port)
        return await self._run_link(link)

    async def accept_direct(self, reader, writer) -> str:
        """Serve one direct link dialled by our soul (body side, same space)."""
        fw = FrameWriter(writer)

        def check(hello: dict) -> str | None:
            return self.check_peer(hello)

        try:
            hello = await server_handshake(reader, fw, self.me, self.role, check, cert=self.cert,
                                           timeout=self.handshake_timeout)
        except LINK_ERRORS as e:
            fw.close()
            return f"{type(e).__name__}: {e}"
        link = Link(self, reader, fw, "direct")
        await link.open_session(hello)
        log.info("%s: direct link up", self.name)
        return await self._run_link(link)

    async def run_paths(self, paths: list[Path], backoff_min: float = 0.5, backoff_max: float = 30.0,
                        stable_after: float = 10.0) -> None:
        """Keep a link up forever: try each path in order, back off with jitter between rounds."""
        delay = backoff_min
        while True:
            for path in paths:
                started = time.monotonic()
                try:
                    why = await self.dial(path)
                except LINK_ERRORS as e:
                    why = f"{type(e).__name__}: {e}"
                log.info("%s: %s %s:%s ended: %s", self.name, path.kind, path.host, path.port, why)
                if time.monotonic() - started > stable_after:
                    delay = backoff_min
            await asyncio.sleep(delay * (0.5 + random.random()))
            delay = min(backoff_max, delay * 2)

    def close(self) -> None:
        for link in list(self.links):
            link.close()


__all__ = ["Node", "Link", "Session", "Path", "LINK_ERRORS"]
