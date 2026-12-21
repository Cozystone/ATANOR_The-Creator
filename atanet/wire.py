"""ATANET v0 wire: frames and the registration handshake.

A frame is a 4-byte header and a payload:

    version (1 byte, 0) | type (1 byte) | payload length (2 bytes, big-endian) | payload

Frames ride on any ordered byte stream (TCP, TLS, a serial line, a radio link).
Nothing here assumes TCP. See PROTOCOL.md for the full rules.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import struct
from enum import IntEnum
from typing import Any, Awaitable, Callable

from .identity import Identity, id_of, verify

VERSION = 0
HEADER = struct.Struct(">BBH")
MAX_PAYLOAD = 0xFFFF
NONCE_LEN = 32


class T(IntEnum):
    HELLO = 0x01      # client -> server: who I am
    CHALLENGE = 0x02  # server -> client: who I am, prove yourself
    AUTH = 0x03       # client -> server: proof
    OK = 0x04         # server -> client: registered
    ERR = 0x05        # either way: refused / fatal, then close
    PAIRED = 0x10     # relay -> client: a peer is here
    UNPAIRED = 0x11   # relay -> client: the peer is gone
    PING = 0x20       # either way: are you there
    PONG = 0x21       # answer to PING, same payload
    E2E = 0x30        # end-to-end message for a peer; the relay forwards it unread


class ProtocolError(Exception):
    """The other side broke the protocol."""


class Refused(Exception):
    """The other side refused us (ERR frame)."""


class Rejected(Exception):
    """We refused the other side."""


def encode(t: int, payload: bytes = b"") -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload too large for one frame")
    return HEADER.pack(VERSION, int(t), len(payload)) + payload


async def read_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    try:
        hdr = await reader.readexactly(HEADER.size)
    except asyncio.IncompleteReadError as e:
        raise ConnectionError("link closed") from e
    ver, t, n = HEADER.unpack(hdr)
    if ver != VERSION:
        raise ProtocolError(f"unknown frame version {ver}")
    try:
        payload = await reader.readexactly(n) if n else b""
    except asyncio.IncompleteReadError as e:
        raise ConnectionError("link closed mid-frame") from e
    return t, payload


def jdump(obj: Any) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


def jload(payload: bytes) -> dict:
    try:
        obj = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError("payload is not JSON") from e
    if not isinstance(obj, dict):
        raise ProtocolError("payload is not a JSON object")
    return obj


class FrameWriter:
    """Serialises writes from several tasks onto one stream."""

    def __init__(self, writer: asyncio.StreamWriter):
        self.writer = writer
        self._lock = asyncio.Lock()

    async def send(self, t: int, payload: bytes = b"") -> None:
        data = encode(t, payload)
        async with self._lock:
            self.writer.write(data)
            await self.writer.drain()

    def close(self) -> None:
        try:
            self.writer.close()
        except Exception:
            pass


# ---------------------------------------------------------------- handshake

def _h(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def server_transcript(hello: bytes, server_nonce: bytes) -> bytes:
    return b"atanet/0 server\x00" + _h(hello) + server_nonce


def client_transcript(hello: bytes, challenge: bytes) -> bytes:
    return b"atanet/0 client\x00" + _h(hello) + _h(challenge)


def _hex(obj: dict, key: str, nbytes: int) -> bytes:
    v = obj.get(key)
    if not isinstance(v, str) or len(v) != 2 * nbytes:
        raise ProtocolError(f"bad field {key!r}")
    try:
        return bytes.fromhex(v)
    except ValueError as e:
        raise ProtocolError(f"bad field {key!r}") from e


def _check_identity_fields(obj: dict) -> bytes:
    pub = _hex(obj, "pub", 32)
    if obj.get("id") != id_of(pub):
        raise ProtocolError("id does not match public key")
    return pub


async def _expect(reader, timeout: float, *types: int) -> tuple[int, bytes]:
    t, payload = await asyncio.wait_for(read_frame(reader), timeout)
    if t == T.ERR:
        raise Refused(jload(payload).get("reason", "refused") if payload else "refused")
    if t not in types:
        raise ProtocolError(f"expected {[T(x).name for x in types]}, got {t:#x}")
    return t, payload


async def client_handshake(
    reader: asyncio.StreamReader,
    fw: FrameWriter,
    me: Identity,
    role: str,
    soul_id: str,
    cert: dict | None = None,
    last_shared: str | None = None,
    check_server: Callable[[dict], str | None] | None = None,
    timeout: float = 10.0,
) -> dict:
    """Register with a server (a relay, or a body accepting a direct link).

    Returns the server's CHALLENGE object, with its public key under "pub_bytes".
    Raises Refused if the server says no, ProtocolError/Rejected if the server
    cannot prove who it is or is not who we want.
    """
    hello = {"v": VERSION, "role": role, "id": me.id, "pub": me.pub.hex(), "soul": soul_id,
             "nonce": os.urandom(NONCE_LEN).hex()}
    if cert is not None:
        hello["cert"] = cert
    if last_shared is not None:
        hello["last_shared"] = last_shared  # reserved: last shared point, for reunion
    hello_b = jdump(hello)
    await fw.send(T.HELLO, hello_b)

    _, challenge_b = await _expect(reader, timeout, T.CHALLENGE)
    ch = jload(challenge_b)
    server_pub = _check_identity_fields(ch)
    server_nonce = _hex(ch, "nonce", NONCE_LEN)
    if not verify(server_pub, _hex(ch, "sig", 64), server_transcript(hello_b, server_nonce)):
        raise ProtocolError("server could not prove its identity")
    if check_server is not None:
        reason = check_server(ch)
        if reason:
            await fw.send(T.ERR, jdump({"reason": reason}))
            raise Rejected(reason)

    await fw.send(T.AUTH, jdump({"sig": me.sign(client_transcript(hello_b, challenge_b)).hex()}))
    await _expect(reader, timeout, T.OK)
    ch["pub_bytes"] = server_pub
    return ch


async def server_handshake(
    reader: asyncio.StreamReader,
    fw: FrameWriter,
    me: Identity,
    role: str,
    check_hello: Callable[[dict], str | None | Awaitable[str | None]],
    cert: dict | None = None,
    timeout: float = 10.0,
) -> dict:
    """Accept a registration. Returns the client's HELLO, with "pub_bytes".

    check_hello(hello) returns a reason to refuse, or None. It runs before the
    challenge; the proof of the key is checked after it.
    """
    try:
        _, hello_b = await _expect(reader, timeout, T.HELLO)
        hello = jload(hello_b)
        if hello.get("v") != VERSION:
            raise Rejected("unsupported version")
        if hello.get("role") not in ("soul", "body"):
            raise Rejected("unknown role")
        pub = _check_identity_fields(hello)
        _hex(hello, "nonce", NONCE_LEN)
        _hex(hello, "soul", 16)
        reason = check_hello(hello)
        if asyncio.iscoroutine(reason):
            reason = await reason
        if reason:
            raise Rejected(reason)

        server_nonce = os.urandom(NONCE_LEN)
        ch = {"v": VERSION, "role": role, "id": me.id, "pub": me.pub.hex(), "nonce": server_nonce.hex()}
        if cert is not None:
            ch["cert"] = cert
        ch["sig"] = me.sign(server_transcript(hello_b, server_nonce)).hex()
        challenge_b = jdump(ch)
        await fw.send(T.CHALLENGE, challenge_b)

        _, auth_b = await _expect(reader, timeout, T.AUTH)
        sig = _hex(jload(auth_b), "sig", 64)
        if not verify(pub, sig, client_transcript(hello_b, challenge_b)):
            raise Rejected("authentication failed")
    except (Rejected, ProtocolError) as e:
        try:
            await fw.send(T.ERR, jdump({"reason": str(e)}))
        except Exception:
            pass
        raise
    await fw.send(T.OK, jdump({"v": VERSION}))
    hello["pub_bytes"] = pub
    return hello
