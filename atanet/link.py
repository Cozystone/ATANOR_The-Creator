"""ATANET v1 link: packets, sessions bound to keys, records, the reliable stream, transports.

Packets (one UDP datagram, or one length-prefixed frame on the TCP fallback):

    INIT  0x01 | sender index (4) | Noise IK message 1
    RESP  0x02 | sender index (4) | receiver index (4) | Noise IK message 2
    DATA  0x03 | receiver index (4) | counter (8) | ciphertext of records

A session is found by its index, never by address: if the same keys speak from
a new address (Wi-Fi to cellular, a new port), the session follows them.

Records inside DATA:  type (1) | length (2) | body
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import time
from typing import Callable

from .identity import Identity, check_binding, id_of
from .noise import CipherState, NoiseError

PROLOGUE = b"atanet/1"
VERSION = 1

INIT, RESP, DATA = 0x01, 0x02, 0x03
KNOCK = 0x04  # an empty packet that only opens the sender's NAT toward someone

# records
PING, PONG = 0x10, 0x11
STREAM, ACK = 0x20, 0x21
PULSE = 0x30
INTRO_REQ, INTRO = 0x41, 0x42
RELAY, RELAYED = 0x43, 0x44
MAIL, MAILED = 0x45, 0x46
REVOKE = 0x49
BYE = 0x4F

# stream channels
LIFE = 0x01      # the body protocol; ATANET never reads it
LESSON = 0x02    # reserved
PRESENCE = 0x03  # reserved: commit right (lease), reunion

_U32 = struct.Struct(">I")
_DATA_HDR = struct.Struct(">BIQ")
_REC = struct.Struct(">BH")


class LinkError(Exception):
    pass


def new_index() -> int:
    while True:
        i = int.from_bytes(os.urandom(4), "big")
        if i:
            return i


def rec(t: int, body: bytes = b"") -> bytes:
    return _REC.pack(t, len(body)) + body


def parse_records(pt: bytes) -> list[tuple[int, bytes]]:
    out, i = [], 0
    while i < len(pt):
        if i + 3 > len(pt):
            raise LinkError("truncated record")
        t, n = _REC.unpack_from(pt, i)
        i += 3
        if i + n > len(pt):
            raise LinkError("truncated record body")
        out.append((t, pt[i:i + n]))
        i += n
    return out


def pack_init(sender_idx: int, msg1: bytes) -> bytes:
    return bytes([INIT]) + _U32.pack(sender_idx) + msg1


def pack_resp(sender_idx: int, receiver_idx: int, msg2: bytes) -> bytes:
    return bytes([RESP]) + _U32.pack(sender_idx) + _U32.pack(receiver_idx) + msg2


def unpack_init(p: bytes) -> tuple[int, bytes]:
    if len(p) < 5:
        raise LinkError("short INIT")
    return _U32.unpack_from(p, 1)[0], p[5:]


def unpack_resp(p: bytes) -> tuple[int, int, bytes]:
    if len(p) < 9:
        raise LinkError("short RESP")
    return _U32.unpack_from(p, 1)[0], _U32.unpack_from(p, 5)[0], p[9:]


def data_receiver(p: bytes) -> int:
    if len(p) < _DATA_HDR.size:
        raise LinkError("short DATA")
    return _DATA_HDR.unpack_from(p)[1]


# ---------------------------------------------------------------- proofs

def make_proof(me: Identity, role: str, soul_id: str, cert: dict | None = None, **extra) -> bytes:
    """Who I am: carried encrypted inside the handshake."""
    p = {"v": VERSION, "role": role, "id": me.id, "pub": me.pub.hex(), "bind": me.binding.hex(), "soul": soul_id}
    if cert is not None:
        p["cert"] = cert
    p.update(extra)
    return json.dumps(p, separators=(",", ":")).encode()


def check_proof(payload: bytes, remote_static: bytes) -> dict:
    """Parse a proof and check that its identity key vouches for the Noise static key we saw."""
    try:
        p = json.loads(payload.decode())
        pub = bytes.fromhex(p["pub"])
        bind = bytes.fromhex(p["bind"])
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as e:
        raise LinkError("malformed proof") from e
    if not isinstance(p, dict) or p.get("v") != VERSION:
        raise LinkError("unknown proof version")
    if p.get("id") != id_of(pub):
        raise LinkError("id does not match its key")
    if not check_binding(pub, remote_static, bind):
        raise LinkError("identity key does not vouch for this link key")
    p["pub_bytes"] = pub
    p["noise_bytes"] = remote_static
    return p


# ---------------------------------------------------------------- session

class ReplayWindow:
    """Accept each counter once, tolerating reordering within 1024 packets."""

    SIZE = 1024

    def __init__(self):
        self.top = -1
        self.mask = 0

    def check(self, n: int) -> bool:
        if n > self.top:
            return True
        off = self.top - n
        return off < self.SIZE and not (self.mask >> off) & 1

    def mark(self, n: int) -> None:
        if n > self.top:
            shift = n - self.top
            self.mask = ((self.mask << shift) | 1) & ((1 << self.SIZE) - 1) if shift < self.SIZE else 1
            self.top = n
        else:
            self.mask |= 1 << (self.top - n)


class Session:
    """Transport keys between two link keys, found by index."""

    def __init__(self, local_idx: int, remote_idx: int, send: CipherState, recv: CipherState):
        self.local_idx = local_idx
        self.remote_idx = remote_idx
        self._send = send
        self._recv = recv
        self._ctr = 0
        self._window = ReplayWindow()
        self.last_rx = time.monotonic()

    def seal(self, plaintext: bytes) -> bytes:
        n = self._ctr
        self._ctr += 1
        hdr = _DATA_HDR.pack(DATA, self.remote_idx, n)
        return hdr + self._send.encrypt_n(n, hdr, plaintext)

    def open(self, packet: bytes) -> bytes:
        _, idx, n = _DATA_HDR.unpack_from(packet)
        if idx != self.local_idx:
            raise LinkError("wrong session")
        if not self._window.check(n):
            raise LinkError("replayed packet")
        pt = self._recv.decrypt_n(n, packet[:_DATA_HDR.size], packet[_DATA_HDR.size:])
        self._window.mark(n)
        self.last_rx = time.monotonic()
        return pt


# ---------------------------------------------------------------- reliable stream

class Stream:
    """Ordered, reliable bytes over lossy, reordering packets (small selective-repeat ARQ)."""

    SEG = 1100
    WINDOW = 256

    def __init__(self, chan: int, emit: Callable[[bytes], None], rto: float = 0.25):
        self.chan = chan
        self.emit = emit  # sends one record (already encoded)
        self.rto = rto
        self.next_seq = 0
        self.unacked: dict[int, list] = {}
        self.recv_next = 0
        self.recv_buf: dict[int, bytes] = {}
        self.inbox: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._space = asyncio.Event()
        self._space.set()
        self.closed = False
        self.retransmits = 0

    async def send(self, data: bytes) -> None:
        for i in range(0, len(data), self.SEG):
            while len(self.unacked) >= self.WINDOW:
                self._space.clear()
                await self._space.wait()
                if self.closed:
                    raise ConnectionError("stream closed")
            if self.closed:
                raise ConnectionError("stream closed")
            seq = self.next_seq
            self.next_seq += 1
            chunk = data[i:i + self.SEG]
            self.unacked[seq] = [chunk, time.monotonic()]
            self._emit(seq, chunk)

    def _emit(self, seq: int, chunk: bytes) -> None:
        self.emit(rec(STREAM, bytes([self.chan]) + _U32.pack(seq) + chunk))

    def on_segment(self, body: bytes) -> None:
        seq = _U32.unpack_from(body, 1)[0]
        data = body[5:]
        if seq >= self.recv_next and seq not in self.recv_buf and seq - self.recv_next < 4 * self.WINDOW:
            self.recv_buf[seq] = data
            while self.recv_next in self.recv_buf:
                self.inbox.put_nowait(self.recv_buf.pop(self.recv_next))
                self.recv_next += 1
        self.emit(rec(ACK, bytes([self.chan]) + _U32.pack(self.recv_next)))

    def on_ack(self, body: bytes) -> None:
        nxt = _U32.unpack_from(body, 1)[0]
        for seq in [s for s in self.unacked if s < nxt]:
            del self.unacked[seq]
        if len(self.unacked) < self.WINDOW:
            self._space.set()

    def tick(self) -> None:
        now = time.monotonic()
        for seq, item in sorted(self.unacked.items())[:64]:
            if now - item[1] > self.rto:
                item[1] = now
                self.retransmits += 1
                self._emit(seq, item[0])

    async def recv(self) -> bytes:
        data = await self.inbox.get()
        if data is None:
            self.inbox.put_nowait(None)
            raise ConnectionError("stream closed")
        return data

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.inbox.put_nowait(None)
            self._space.set()


# ---------------------------------------------------------------- transports

Addr = tuple  # ("udp", (host, port)) or ("tcp", TcpLink)


class Udp(asyncio.DatagramProtocol):
    """One UDP socket. `drop(addr, data, outgoing)` is a test hook to simulate loss and blocked paths."""

    def __init__(self, on_packet: Callable[[bytes, Addr], None]):
        self.on_packet = on_packet
        self.transport: asyncio.DatagramTransport | None = None
        self.drop: Callable[[tuple, bytes, bool], bool] | None = None

    async def open(self, host: str = "0.0.0.0", port: int = 0) -> "Udp":
        loop = asyncio.get_running_loop()
        await loop.create_datagram_endpoint(lambda: self, local_addr=(host, port), allow_broadcast=True)
        return self

    def connection_made(self, transport) -> None:
        self.transport = transport

    @property
    def local(self) -> tuple:
        return self.transport.get_extra_info("sockname")[:2]

    def send(self, data: bytes, addr: tuple) -> None:
        if self.transport is None or self.transport.is_closing():
            return
        if self.drop and self.drop(addr, data, True):
            return
        self.transport.sendto(data, addr)

    def datagram_received(self, data: bytes, addr) -> None:
        if self.drop and self.drop(addr[:2], data, False):
            return
        self.on_packet(data, ("udp", addr[:2]))

    def error_received(self, exc) -> None:
        pass

    def close(self) -> None:
        if self.transport:
            self.transport.close()


class TcpLink:
    """The fallback path: the same packets, each prefixed with a 2-byte length, on TCP (or TLS, port 443)."""

    _LEN = struct.Struct(">H")

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                 on_packet: Callable[[bytes, Addr], None]):
        self.reader = reader
        self.writer = writer
        self.on_packet = on_packet
        self.closed = asyncio.Event()

    def send(self, data: bytes) -> None:
        if not self.writer.is_closing():
            self.writer.write(self._LEN.pack(len(data)) + data)

    async def run(self) -> None:
        try:
            while True:
                n = self._LEN.unpack(await self.reader.readexactly(2))[0]
                self.on_packet(await self.reader.readexactly(n), ("tcp", self))
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            self.close()

    def close(self) -> None:
        self.closed.set()
        try:
            self.writer.close()
        except Exception:
            pass


def send_to(udp: Udp | None, addr: Addr, data: bytes) -> None:
    kind, where = addr
    if kind == "udp":
        if udp is not None:
            udp.send(data, where)
    else:
        where.send(data)


def check_packet(data: bytes) -> int:
    if not data:
        raise LinkError("empty packet")
    return data[0]


__all__ = [n for n in dir() if not n.startswith("_")] + ["NoiseError"]
