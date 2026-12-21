"""ATANET v1 node: what a home and a body share.

A node keeps one session with a meeting server (UDP, or the TCP fallback when UDP
is blocked) and end-to-end sessions with its peers (a home with its bodies, a
body with its home). A peer session is bound to keys, not to an address: its
packets go straight to the peer when a direct path is open, through the meeting
server otherwise, and switch between the two without breaking the session.
"""

from __future__ import annotations

import asyncio
import json
import logging
import ssl as ssl_mod
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from . import pulse as pulse_mod
from .dht import Dht
from .identity import Identity
from .link import (
    ACK, BYE, DATA, INIT, INTRO, INTRO_REQ, KNOCK, LIFE, MAIL, MAILED, PING, PONG, PROLOGUE, PULSE, RELAY, RELAYED,
    RESP, STREAM, LinkError, Session, Stream, TcpLink, Udp, check_packet, check_proof, data_receiver,
    make_proof, new_index, pack_init, pack_resp, parse_records, rec, send_to, unpack_init, unpack_resp,
)
from .noise import Initiator, NoiseError, Responder

log = logging.getLogger("atanet")


@dataclass
class ServerInfo:
    """How to reach a meeting server: its address and its keys (from a pairing bundle)."""

    host: str
    udp: int | None
    noise: bytes
    tcp: int | None = None
    id: str = ""
    tls: bool = False
    ssl: ssl_mod.SSLContext | None = field(default=None, repr=False)

    @classmethod
    def from_dict(cls, d: dict) -> "ServerInfo":
        return cls(host=d["host"], udp=d.get("udp"), noise=bytes.fromhex(d["noise"]), tcp=d.get("tcp"),
                   id=d.get("id", ""), tls=bool(d.get("tls")))


class Peer:
    """An end-to-end session with one peer. The life channel is a reliable stream."""

    def __init__(self, node: "Node", proof: dict, session: Session, via):
        self.node = node
        self.id: str = proof["id"]
        self.idb: bytes = bytes.fromhex(proof["id"])
        self.role: str = proof["role"]
        self.proof = proof
        self.session = session
        self.direct: tuple | None = via[1] if via[0] == "direct" else None
        self.direct_seen = time.monotonic() if self.direct else 0.0
        self.life = Stream(LIFE, self._emit, rto=node.rto)
        self.ready = asyncio.Event()
        self.closed = asyncio.Event()
        self.candidates: list[tuple] = []

    @property
    def via(self) -> str:
        return "direct" if self._direct_ok() else "relay"

    def _direct_ok(self) -> bool:
        return self.direct is not None and time.monotonic() - self.direct_seen < self.node.dead_after / 2

    def _emit(self, record: bytes) -> None:
        self.send_records(record)

    def send_records(self, records: bytes, to: tuple | None = None) -> None:
        if self.closed.is_set():
            return
        packet = self.session.seal(records)
        if to is not None:
            self.node.udp.send(packet, to)
        else:
            self.route_raw(packet)

    def route_raw(self, packet: bytes) -> None:
        """Send a packet along the best known path: direct, else through a meeting server or bridge,
        else straight to the last address we knew (no server at all)."""
        if self._direct_ok() or (self.direct is not None and self.node.server_sess is None):
            self.node.udp.send(packet, self.direct)
        else:
            self.node._server_send(rec(RELAY, self.idb + packet))

    # -- the body protocol, unread
    async def send(self, data: bytes) -> None:
        await self.life.send(data)

    async def recv(self) -> bytes:
        return await self.life.recv()

    def close(self, say_bye: bool = True) -> None:
        if say_bye and not self.closed.is_set():
            self.send_records(rec(BYE))
        self.node._end_peer(self)

    def __repr__(self) -> str:
        return f"Peer({self.role} {self.id[:8]} via {self.via})"


class Node:
    def __init__(self, me: Identity, role: str, soul_id: str, server: ServerInfo | None, cert: dict | None = None,
                 ka_interval: float = 10.0, dead_after: float = 30.0, handshake_timeout: float = 1.5,
                 rto: float = 0.25, udp_host: str = "0.0.0.0", name: str | None = None,
                 dht_bootstrap: list[tuple] | None = None):
        self.dht_bootstrap = [tuple(a) for a in (dht_bootstrap or [])]
        self.dht: Dht | None = None
        self.carry: deque = deque(maxlen=256)  # pulses waiting for a path (no server, no session)
        self.me = me
        self.role = role
        self.soul_id = soul_id
        self.server = server
        self.cert = cert
        self.ka_interval = ka_interval
        self.dead_after = dead_after
        self.handshake_timeout = handshake_timeout
        self.rto = rto
        self.udp_host = udp_host
        self.name = name or f"{role}:{me.id[:8]}"
        self.udp = Udp(self._on_packet)
        self.tcp: TcpLink | None = None
        self.server_sess: Session | None = None
        self.server_addr = None
        self._server_pending: tuple[int, Initiator] | None = None
        self._server_up = asyncio.Event()
        self.peers: dict[bytes, Peer] = {}
        self.by_idx: dict[int, Peer] = {}
        self._peer_pending: dict[int, tuple[Initiator, dict]] = {}
        self.on_peer: Callable[[Peer], Awaitable[None] | None] | None = None
        self.on_peer_end: Callable[[Peer], Awaitable[None] | None] | None = None
        self.on_pulse: Callable[[str, bytes, dict], Awaitable[None] | None] | None = None
        self._tasks: list[asyncio.Task] = []
        self.using_tcp = False

    # ------------------------------------------------------------ lifecycle
    async def start(self) -> "Node":
        await self.udp.open(self.udp_host, 0)
        if self.dht_bootstrap:
            # The DHT shares our UDP socket, so the outside address it learns is ours.
            self.dht = Dht(lambda data, addr: self.udp.send(data, addr), timeout=self.handshake_timeout)
        self._tasks.append(asyncio.create_task(self._maintain()))
        self._tasks.append(asyncio.create_task(self._ticker()))
        return self

    async def wait_server(self, timeout: float | None = None) -> None:
        await asyncio.wait_for(self._server_up.wait(), timeout)

    def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        for p in list(self.peers.values()):
            p.close()
        if self.server_sess:
            self._server_send(rec(BYE))
        self.udp.close()
        if self.tcp:
            self.tcp.close()

    async def roam(self) -> None:
        """Change address (as when a device moves from one network to another). Sessions follow."""
        old = self.udp
        self.udp = Udp(self._on_packet)
        self.udp.drop = old.drop
        await self.udp.open(self.udp_host, 0)
        old.close()
        if self.server and self.server_addr and self.server_addr[0] == "udp":
            self.server_addr = ("udp", (self.server.host, self.server.udp))
        self._server_send(rec(PING, b"roam"))
        for p in self.peers.values():
            p.send_records(rec(PING, b"roam"))

    # ------------------------------------------------------------ the meeting server
    def _server_send(self, records: bytes) -> None:
        if self.server_sess is None or self.server_addr is None:
            return
        send_to(self.udp, self.server_addr, self.server_sess.seal(records))

    async def _connect_server(self) -> None:
        self._server_up.clear()
        payload = make_proof(self.me, self.role, self.soul_id, cert=self.cert)
        attempts = []
        if self.server.udp:
            attempts += [("udp", (self.server.host, self.server.udp))] * 2
        if self.server.tcp:
            attempts.append("tcp")
        for target in attempts:
            if target == "tcp":
                try:
                    ctx = self.server.ssl or (ssl_mod.create_default_context() if self.server.tls else None)
                    r, w = await asyncio.wait_for(
                        asyncio.open_connection(self.server.host, self.server.tcp, ssl=ctx), self.handshake_timeout * 2)
                except (OSError, asyncio.TimeoutError):
                    continue
                if self.tcp:
                    self.tcp.close()
                self.tcp = TcpLink(r, w, self._on_packet)
                self._tasks.append(asyncio.create_task(self.tcp.run()))
                target = ("tcp", self.tcp)
            idx = new_index()
            ini = Initiator(self.me.noise_priv, self.server.noise, PROLOGUE)
            self._server_pending = (idx, ini)
            self.server_addr = target
            send_to(self.udp, target, pack_init(idx, ini.write_message_1(payload)))
            try:
                await asyncio.wait_for(self._server_up.wait(), self.handshake_timeout)
                self.using_tcp = target[0] == "tcp"
                log.info("%s: meeting server up via %s", self.name, target[0])
                await self._after_server_up()
                return
            except asyncio.TimeoutError:
                continue
        raise ConnectionError("meeting server unreachable")

    async def _after_server_up(self) -> None:
        """Hook for homes and bodies."""

    async def _maintain(self) -> None:
        delay = 0.2
        while True:
            try:
                if self.server is not None and (
                        self.server_sess is None or time.monotonic() - self.server_sess.last_rx > self.dead_after):
                    self.server_sess = None
                    await self._connect_server()
                    delay = 0.2
                self._server_send(rec(PING))
                now = time.monotonic()
                for p in list(self.peers.values()):
                    if now - p.session.last_rx > self.dead_after:
                        log.info("%s: %s silent, ending", self.name, p)
                        p.close(say_bye=False)
                    else:
                        p.send_records(rec(PING))
                await asyncio.sleep(self.ka_interval)
            except ConnectionError as e:
                log.info("%s: %s; retrying", self.name, e)
                await asyncio.sleep(delay)
                delay = min(30.0, delay * 2)

    async def _ticker(self) -> None:
        while True:
            await asyncio.sleep(min(0.05, self.rto / 4))
            for p in list(self.peers.values()):
                p.life.tick()

    # ------------------------------------------------------------ packets
    def _on_packet(self, data: bytes, addr) -> None:
        try:
            t = check_packet(data)
            if t == ord("d"):  # a bencoded DHT message on our shared socket
                if self.dht is not None and addr[0] == "udp":
                    self.dht.on_packet(data, addr[1])
                return
            if t == KNOCK:  # someone opening the way through their NAT for us: nothing to do
                return
            if t == RESP:
                _, receiver, _ = unpack_resp(data)
                if self._server_pending and receiver == self._server_pending[0]:
                    self._on_server_resp(data, addr)
                else:
                    self._on_peer_packet(data, ("direct", addr[1]) if addr[0] == "udp" else None)
            elif t == DATA:
                idx = data_receiver(data)
                if self.server_sess and idx == self.server_sess.local_idx:
                    pt = self.server_sess.open(data)
                    if addr[0] == "udp":
                        self.server_addr = addr
                    for rt, body in parse_records(pt):
                        self._on_server_record(rt, body)
                else:
                    self._on_peer_packet(data, ("direct", addr[1]) if addr[0] == "udp" else None)
            elif t == INIT and addr[0] == "udp":
                self._on_peer_packet(data, ("direct", addr[1]))
        except (LinkError, NoiseError, ValueError, pulse_mod.PulseError) as e:
            log.debug("%s: dropped packet: %s", self.name, e)

    def _on_server_resp(self, data: bytes, addr) -> None:
        sender, receiver, msg2 = unpack_resp(data)
        idx, ini = self._server_pending
        payload, send, recv = ini.read_message_2(msg2)
        proof = check_proof(payload, self.server.noise)
        if proof.get("role") != "meet" or (self.server.id and proof["id"] != self.server.id):
            raise LinkError("not the meeting server we expected")
        self.server_sess = Session(idx, sender, send, recv)
        self.server_addr = addr
        self._server_pending = None
        self._server_up.set()

    def _on_server_record(self, t: int, body: bytes) -> None:
        if t == PING:
            self._server_send(rec(PONG, body))
        elif t == RELAYED and len(body) > 16:
            self._on_peer_packet(body[16:], ("relay", body[:16]))
        elif t == MAILED and len(body) > 16:
            self._on_blob(body[16:])
        elif t == INTRO:
            info = json.loads(body.decode())
            if info.get("udp"):
                self._on_intro(bytes.fromhex(info["id"]), tuple(info["udp"]))

    def _on_intro(self, peer_idb: bytes, addr: tuple) -> None:
        """Try to open a direct path: send a few pings straight to the peer's outside address."""
        p = self.peers.get(peer_idb)
        if p is None:
            return
        p.candidates.append(addr)

        async def punch():
            for _ in range(10):
                if p.closed.is_set() or p._direct_ok():
                    return
                p.send_records(rec(PING, b"punch"), to=addr)
                await asyncio.sleep(0.1)
        asyncio.ensure_future(punch())

    def _on_peer_packet(self, data: bytes, via) -> None:
        if via is None:
            return
        t = data[0]
        if t == INIT:
            self._on_peer_init(data, via)
        elif t == RESP:
            self._on_peer_resp(data, via)
        elif t == DATA:
            p = self.by_idx.get(data_receiver(data))
            if p is None:
                return
            if via[0] == "relay" and via[1] != p.idb:
                return
            pt = p.session.open(data)
            if via[0] == "direct":
                p.direct, p.direct_seen = via[1], time.monotonic()
            for rt, body in parse_records(pt):
                if rt == PING:
                    p.send_records(rec(PONG, body), to=via[1] if via[0] == "direct" else None)
                elif rt == PONG:
                    pass
                elif rt == STREAM and body[:1] == bytes([LIFE]):
                    p.life.on_segment(body)
                elif rt == ACK and body[:1] == bytes([LIFE]):
                    p.life.on_ack(body)
                elif rt == PULSE:
                    self._on_blob(body)
                elif rt == BYE:
                    self._end_peer(p)
                    return

    # ------------------------------------------------------------ peer handshakes
    def accept_peer(self, proof: dict) -> str | None:
        """Who may open an end-to-end session with us. Homes and bodies decide."""
        return "not accepting"

    def _on_peer_init(self, data: bytes, via) -> None:
        sender, msg1 = unpack_init(data)
        r = Responder(self.me.noise_priv, PROLOGUE)
        proof = check_proof(r.read_message_1(msg1), r.rs)
        if via[0] == "relay" and via[1].hex() != proof["id"]:
            raise LinkError("relayed handshake from someone else")
        reason = self.accept_peer(proof)
        if reason:
            log.info("%s: refused %s: %s", self.name, proof["id"][:8], reason)
            return
        old = self.peers.get(bytes.fromhex(proof["id"]))
        if old:
            self._end_peer(old)
        idx = new_index()
        msg2, send, recv = r.write_message_2(make_proof(self.me, self.role, self.soul_id, cert=self.cert))
        p = Peer(self, proof, Session(idx, sender, send, recv), via)
        self.peers[p.idb] = p
        self.by_idx[idx] = p
        packet = pack_resp(idx, sender, msg2)
        if via[0] == "direct":
            self.udp.send(packet, via[1])
        else:
            self._server_send(rec(RELAY, p.idb + packet))
        self._server_send(rec(INTRO_REQ, p.idb))
        self._peer_ready(p)

    def open_peer(self, peer_id: str, peer_noise: bytes, direct: tuple | None = None) -> None:
        """Start an end-to-end session (the initiator knows the peer's link key)."""
        idx = new_index()
        ini = Initiator(self.me.noise_priv, peer_noise, PROLOGUE)
        packet = pack_init(idx, ini.write_message_1(make_proof(self.me, self.role, self.soul_id, cert=self.cert)))
        self._peer_pending = {idx: (ini, {"id": peer_id, "noise": peer_noise})}
        idb = bytes.fromhex(peer_id)
        self._server_send(rec(RELAY, idb + packet))
        if direct:
            self.udp.send(packet, direct)

    def _on_peer_resp(self, data: bytes, via) -> None:
        sender, receiver, msg2 = unpack_resp(data)
        pending = self._peer_pending.pop(receiver, None)
        if pending is None:
            return
        ini, want = pending
        payload, send, recv = ini.read_message_2(msg2)
        proof = check_proof(payload, want["noise"])
        if proof["id"] != want["id"]:
            raise LinkError("answered by someone else")
        reason = self.accept_peer(proof)
        if reason:
            log.info("%s: refused %s: %s", self.name, proof["id"][:8], reason)
            return
        p = Peer(self, proof, Session(receiver, sender, send, recv), via)
        old = self.peers.get(p.idb)
        if old:
            self._end_peer(old)
        self.peers[p.idb] = p
        self.by_idx[receiver] = p
        self._server_send(rec(INTRO_REQ, p.idb))
        self._peer_ready(p)

    def knock(self, addr: tuple, times: int = 3) -> None:
        """Open our NAT toward someone who is about to reach us."""
        for _ in range(times):
            self.udp.send(bytes([KNOCK]), addr)

    def _flush_carry(self, p: Peer) -> None:
        keep = [(d, b) for d, b in self.carry if d != p.id]
        for d, b in self.carry:
            if d == p.id:
                p.send_records(rec(PULSE, b))
        self.carry.clear()
        self.carry.extend(keep)

    def _peer_ready(self, p: Peer) -> None:
        p.ready.set()
        self._flush_carry(p)
        log.info("%s: session with %s", self.name, p)
        if self.on_peer:
            r = self.on_peer(p)
            if asyncio.iscoroutine(r):
                asyncio.ensure_future(r)

    def _end_peer(self, p: Peer) -> None:
        if p.closed.is_set():
            return
        p.closed.set()
        p.life.close()
        if self.peers.get(p.idb) is p:
            del self.peers[p.idb]
        self.by_idx.pop(p.session.local_idx, None)
        log.info("%s: session ended with %s", self.name, p.id[:8])
        if self.on_peer_end:
            r = self.on_peer_end(p)
            if asyncio.iscoroutine(r):
                asyncio.ensure_future(r)

    # ------------------------------------------------------------ pulses
    def send_pulse(self, dest_id: str, dest_noise: bytes, content: dict) -> None:
        """A small signed message, sealed to the recipient; through the session or the mailbox."""
        blob = pulse_mod.seal(self.me, dest_noise, dict(content, ts=int(time.time())))
        p = self.peers.get(bytes.fromhex(dest_id))
        if p is not None and p.ready.is_set():
            p.send_records(rec(PULSE, blob))
        elif self.server_sess is not None:
            self._server_send(rec(MAIL, bytes.fromhex(dest_id) + blob))
        else:
            self.carry.append((dest_id, blob))  # no path now: carry it until there is one

    def _on_blob(self, blob: bytes) -> None:
        sender_id, sender_pub, content = pulse_mod.open_(self.me, blob)
        if self.on_pulse:
            r = self.on_pulse(sender_id, sender_pub, content)
            if asyncio.iscoroutine(r):
                asyncio.ensure_future(r)
