"""ATANET rendezvous without servers: finding each other in a public DHT or on the same network.

A soul and its bodies share one family secret (in the pairing bundle). From it,
each day, they derive for every name ("home", "body:<id>", "bridge"):

    a signing key   -> the DHT record is filed under this key (so the name changes daily)
    an enclosing key -> the record is encrypted, only the family can read it
    a short tag     -> to recognise the family's announcements on the same network

The record says where the publisher can be reached now, and is signed again by the
publisher's identity key, so even a family member cannot pretend to be the home.
Outsiders see a random key with an unreadable blob that changes every day.
"""

from __future__ import annotations

import json
import os
import time

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.exceptions import InvalidTag

from .identity import Identity, canon, id_of, verify

LAN_MAGIC = b"ATNT"
LAN_PORT = 48199


class RendezvousError(Exception):
    pass


def family_secret(soul: Identity) -> bytes:
    """The secret a soul shares with its bodies (derived from the soul's own key)."""
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=b"atanet/1 family", info=b"").derive(soul.seed())


def today(t: float | None = None) -> str:
    return time.strftime("%Y%m%d", time.gmtime(time.time() if t is None else t))


def days_to_try(t: float | None = None) -> list[str]:
    now = time.time() if t is None else t
    return [today(now), today(now - 86400)]  # around midnight, yesterday's record may still be the live one


def _derive(secret: bytes, what: bytes, name: str, day: str, n: int = 32) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=n, salt=b"atanet/1 rendezvous " + what,
                info=name.encode() + b"|" + day.encode()).derive(secret)


def name_key(secret: bytes, name: str, day: str) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(_derive(secret, b"sign", name, day))


def name_pub(secret: bytes, name: str, day: str) -> bytes:
    from cryptography.hazmat.primitives import serialization
    return name_key(secret, name, day).public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def name_tag(secret: bytes, name: str, day: str) -> bytes:
    return _derive(secret, b"tag", name, day, 8)


def make_record(secret: bytes, name: str, me: Identity, addr: tuple | None, day: str | None = None,
                **extra) -> bytes:
    day = day or today()
    body = {"id": me.id, "pub": me.pub.hex(), "noise": me.noise_pub.hex(), "ts": int(time.time()), **extra}
    if addr is not None:
        body["addr"] = [addr[0], addr[1]]
    sig = me.sign(b"atanet/1 rendezvous\x00" + name.encode() + b"|" + day.encode() + b"|" + canon(body))
    plain = json.dumps({"b": body, "s": sig.hex()}, separators=(",", ":")).encode()
    nonce = os.urandom(12)
    return nonce + ChaCha20Poly1305(_derive(secret, b"enclose", name, day)).encrypt(nonce, plain, name.encode())


def open_record(secret: bytes, name: str, blob: bytes, day: str, expect_id: str | None = None) -> dict:
    """Open a family record and check who signed it. Returns the body (with "addr" as a tuple)."""
    if len(blob) < 12 + 16:
        raise RendezvousError("short record")
    try:
        plain = ChaCha20Poly1305(_derive(secret, b"enclose", name, day)).decrypt(blob[:12], blob[12:], name.encode())
        rec = json.loads(plain.decode())
        body, sig = rec["b"], bytes.fromhex(rec["s"])
        pub = bytes.fromhex(body["pub"])
    except (InvalidTag, ValueError, KeyError, TypeError, UnicodeDecodeError) as e:
        raise RendezvousError("cannot open record") from e
    if id_of(pub) != body.get("id") or (expect_id and body["id"] != expect_id):
        raise RendezvousError("record from someone else")
    if not verify(pub, sig, b"atanet/1 rendezvous\x00" + name.encode() + b"|" + day.encode() + b"|" + canon(body)):
        raise RendezvousError("record not signed by its publisher")
    if "addr" in body:
        body["addr"] = (str(body["addr"][0]), int(body["addr"][1]))
    return body


def lan_packet(secret: bytes, name: str, me: Identity, addr: tuple, day: str | None = None) -> bytes:
    day = day or today()
    return LAN_MAGIC + name_tag(secret, name, day) + make_record(secret, name, me, addr, day)


def read_lan_packet(secret: bytes, name: str, data: bytes, expect_id: str | None = None) -> dict | None:
    if not data.startswith(LAN_MAGIC) or len(data) < 12:
        return None
    for day in days_to_try():
        if data[4:12] == name_tag(secret, name, day):
            return open_record(secret, name, data[12:], day, expect_id)
    return None


# ---------------------------------------------------------------- the finder loop

import asyncio  # noqa: E402
import logging  # noqa: E402
import socket  # noqa: E402

log = logging.getLogger("atanet.rendezvous")


def local_ip(bound_host: str) -> str:
    """The address others on the same network would use for us (no packet is sent)."""
    if bound_host not in ("", "0.0.0.0"):
        return bound_host
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))  # documentation address; connect() on UDP sends nothing
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class _LanListener(asyncio.DatagramProtocol):
    def __init__(self, on_packet):
        self.on_packet = on_packet
        self.transport = None

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        self.on_packet(data, addr[:2])


class Finder:
    """Publishes where a node is and looks up where its family is: public DHT, same-network broadcast."""

    def __init__(self, node, secret: bytes, interval: float = 30.0,
                 lan: tuple[str, int] | None = None, listen_lan: bool = False):
        self.node = node
        self.secret = secret
        self.interval = interval
        self.lan = lan                  # (broadcast address, port) to announce on, or None
        self.listen_lan = listen_lan
        self.lan_listener: _LanListener | None = None
        self.on_lan = None              # callback(body dict) for family announcements heard
        self.dht_ready = False

    async def start_lan_listener(self, host: str = "0.0.0.0") -> None:
        loop = asyncio.get_running_loop()
        port = self.lan[1] if self.lan else LAN_PORT
        _, self.lan_listener = await loop.create_datagram_endpoint(
            lambda: _LanListener(self._heard), local_addr=(host, port), reuse_port=None, allow_broadcast=True)

    def _heard(self, data: bytes, addr: tuple) -> None:
        if self.on_lan:
            try:
                rec_ = read_lan_packet(self.secret, "home", data)
            except RendezvousError:
                return
            if rec_:
                self.on_lan(rec_)

    def close(self) -> None:
        if self.lan_listener and self.lan_listener.transport:
            self.lan_listener.transport.close()

    async def ensure_dht(self) -> bool:
        dht = self.node.dht
        if dht is None:
            return False
        if not dht.known:
            await dht.bootstrap(self.node.dht_bootstrap)
        self.dht_ready = bool(dht.known)
        return self.dht_ready

    def outside_addr(self) -> tuple:
        dht = self.node.dht
        if dht is not None and dht.external:
            return dht.external
        return (local_ip(self.node.udp_host), self.node.udp.local[1])

    async def publish(self, name: str, **extra) -> int:
        if not await self.ensure_dht():
            return 0
        day = today()
        blob = make_record(self.secret, name, self.node.me, self.outside_addr(), day, **extra)
        return await self.node.dht.put_mutable(name_key(self.secret, name, day), blob, seq=time.time_ns() // 1_000_000)

    async def lookup(self, name: str, expect_id: str | None = None) -> dict | None:
        if not await self.ensure_dht():
            return None
        for day in days_to_try():
            found = await self.node.dht.get_mutable(name_pub(self.secret, name, day))
            if found:
                try:
                    return open_record(self.secret, name, found[1], day, expect_id)
                except RendezvousError as e:
                    log.info("ignored a record for %s: %s", name, e)
        return None

    def announce_lan(self, name: str) -> None:
        if not self.lan:
            return
        addr = (local_ip(self.node.udp_host), self.node.udp.local[1])
        self.node.udp.send(lan_packet(self.secret, name, self.node.me, addr), self.lan)
