"""A small Mainline DHT (BitTorrent BEP 5) speaker with signed mutable records (BEP 44).

The public Mainline DHT is kept by millions of computers and belongs to no one.
BEP 44 lets anyone file a small record (up to about 1000 bytes) under an Ed25519
public key, signed with that key; later writes need a higher sequence number.
ATANET's identities are Ed25519 too, so homes and bodies can find each other
there without any server of ours.

`Dht` can act as a read-only client (what homes and bodies do: it shares the
node's UDP socket, so the outside address it learns is the node's own) or as a
serving node (used by the tests to build a small DHT on one machine).

Records are filed at target = SHA-1(public key | salt). The signed bytes are
    [ "4:salt" <len> ":" <salt> ]  "3:seqi" <seq> "e1:v" <bencoded v>
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import socket
import struct
import time
from typing import Callable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

K = 8          # bucket size / closest set
ALPHA = 6      # parallel queries
MAX_V = 1000   # BEP 44 value limit (bencoded)


class BencodeError(ValueError):
    pass


# ---------------------------------------------------------------- bencode

def bencode(x) -> bytes:
    if isinstance(x, bool):
        raise BencodeError("no booleans")
    if isinstance(x, int):
        return b"i%de" % x
    if isinstance(x, str):
        x = x.encode()
    if isinstance(x, (bytes, bytearray)):
        return b"%d:%s" % (len(x), bytes(x))
    if isinstance(x, (list, tuple)):
        return b"l" + b"".join(bencode(i) for i in x) + b"e"
    if isinstance(x, dict):
        items = sorted(((k.encode() if isinstance(k, str) else k), v) for k, v in x.items())
        return b"d" + b"".join(bencode(k) + bencode(v) for k, v in items) + b"e"
    raise BencodeError(f"cannot bencode {type(x)}")


def bdecode(data: bytes):
    def dec(i: int):
        c = data[i:i + 1]
        if c == b"i":
            j = data.index(b"e", i)
            return int(data[i + 1:j]), j + 1
        if c == b"l":
            out, i = [], i + 1
            while data[i:i + 1] != b"e":
                v, i = dec(i)
                out.append(v)
            return out, i + 1
        if c == b"d":
            out, i = {}, i + 1
            while data[i:i + 1] != b"e":
                k, i = dec(i)
                if not isinstance(k, bytes):
                    raise BencodeError("dict key not a string")
                out[k], i = dec(i)
            return out, i + 1
        if c.isdigit():
            j = data.index(b":", i)
            n = int(data[i:j])
            if n < 0 or j + 1 + n > len(data):
                raise BencodeError("bad string length")
            return data[j + 1:j + 1 + n], j + 1 + n
        raise BencodeError("bad bencode")
    try:
        v, end = dec(0)
    except (ValueError, IndexError) as e:
        raise BencodeError(str(e)) from e
    if end != len(data):
        raise BencodeError("trailing data")
    return v


# ---------------------------------------------------------------- BEP 44 helpers

def signed_bytes(salt: bytes, seq: int, v: bytes) -> bytes:
    pre = b"4:salt%d:%s" % (len(salt), salt) if salt else b""
    return pre + b"3:seqi%de1:v" % seq + bencode(v)


def target_of(pub: bytes, salt: bytes = b"") -> bytes:
    return hashlib.sha1(pub + salt).digest()


def check_item(k: bytes, salt: bytes, seq: int, v: bytes, sig: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(k).verify(sig, signed_bytes(salt, seq, v))
        return True
    except (InvalidSignature, ValueError):
        return False


def compact_addr(addr: tuple) -> bytes:
    return socket.inet_aton(addr[0]) + struct.pack(">H", addr[1])


def parse_addr(b: bytes) -> tuple:
    return socket.inet_ntoa(b[:4]), struct.unpack(">H", b[4:6])[0]


def _dist(a: bytes, b: bytes) -> int:
    return int.from_bytes(a, "big") ^ int.from_bytes(b, "big")


# ---------------------------------------------------------------- the node

class Dht:
    def __init__(self, send: Callable[[bytes, tuple], None], serve: bool = False, node_id: bytes | None = None,
                 timeout: float = 1.0, ttl: float = 7200.0):
        self.send = send
        self.serve = serve
        self.id = node_id or os.urandom(20)
        self.timeout = timeout
        self.ttl = ttl
        self.known: dict[bytes, tuple] = {}
        self.pending: dict[bytes, asyncio.Future] = {}
        self.items: dict[bytes, dict] = {}
        self.external: tuple | None = None   # our address as the DHT sees it
        self._secret = os.urandom(16)
        self._tid = 0

    # -- wire
    def on_packet(self, data: bytes, addr: tuple) -> None:
        try:
            msg = bdecode(data)
        except BencodeError:
            return
        if not isinstance(msg, dict):
            return
        y = msg.get(b"y")
        if y == b"q" and self.serve:
            self._answer(msg, addr)
        elif y in (b"r", b"e"):
            fut = self.pending.pop(msg.get(b"t", b""), None)
            if fut and not fut.done():
                if y == b"r":
                    ip = msg.get(b"ip")
                    if isinstance(ip, bytes) and len(ip) == 6:
                        self.external = parse_addr(ip)
                    r = msg.get(b"r")
                    if isinstance(r, dict):
                        nid = r.get(b"id")
                        if isinstance(nid, bytes) and len(nid) == 20:
                            self.known[nid] = addr
                    fut.set_result(r if isinstance(r, dict) else None)
                else:
                    fut.set_result(None)

    async def query(self, addr: tuple, q: str, args: dict) -> dict | None:
        self._tid = (self._tid + 1) % 65536
        tid = struct.pack(">H", self._tid)
        a = dict(args, id=self.id)
        msg = {"t": tid, "y": "q", "q": q, "a": a}
        if not self.serve:
            msg["ro"] = 1  # BEP 43: read-only, do not add us to routing tables
        fut = asyncio.get_running_loop().create_future()
        self.pending[tid] = fut
        self.send(bencode(msg), addr)
        try:
            return await asyncio.wait_for(fut, self.timeout)
        except asyncio.TimeoutError:
            self.pending.pop(tid, None)
            return None

    # -- serving
    def _token(self, addr: tuple) -> bytes:
        return hmac.new(self._secret, addr[0].encode(), hashlib.sha1).digest()[:8]

    def _closest_compact(self, target: bytes) -> bytes:
        near = sorted(self.known.items(), key=lambda kv: _dist(kv[0], target))[:K]
        return b"".join(nid + compact_addr(a) for nid, a in near)

    def _answer(self, msg: dict, addr: tuple) -> None:
        q, a, t = msg.get(b"q"), msg.get(b"a") or {}, msg.get(b"t", b"")
        nid = a.get(b"id")
        if isinstance(nid, bytes) and len(nid) == 20 and not msg.get(b"ro"):
            self.known[nid] = addr
        r = {"id": self.id}
        if q in (b"find_node", b"get"):
            target = a.get(b"target", b"")
            r["nodes"] = self._closest_compact(target)
            if q == b"get":
                r["token"] = self._token(addr)
                item = self.items.get(target)
                if item and time.monotonic() - item["at"] < self.ttl:
                    r.update(k=item["k"], seq=item["seq"], sig=item["sig"], v=item["v"])
        elif q == b"put":
            err = self._store(a, addr)
            if err:
                self.send(bencode({"t": t, "y": "e", "e": [err[0], err[1]]}), addr)
                return
        elif q != b"ping":
            self.send(bencode({"t": t, "y": "e", "e": [204, "method unknown"]}), addr)
            return
        self.send(bencode({"t": t, "y": "r", "r": r, "ip": compact_addr(addr)}), addr)

    def _store(self, a: dict, addr: tuple) -> tuple | None:
        k, sig, v, seq = a.get(b"k"), a.get(b"sig"), a.get(b"v"), a.get(b"seq")
        salt = a.get(b"salt", b"")
        if a.get(b"token") != self._token(addr):
            return 203, "bad token"
        if not (isinstance(k, bytes) and len(k) == 32 and isinstance(sig, bytes) and isinstance(seq, int)):
            return 203, "malformed"
        if len(bencode(v)) > MAX_V or len(salt) > 64:
            return 205, "too big"
        if not check_item(k, salt, seq, v, sig):
            return 206, "bad signature"
        target = target_of(k, salt)
        old = self.items.get(target)
        if old and old["seq"] > seq:
            return 302, "sequence number less than current"
        self.items[target] = {"k": k, "seq": seq, "sig": sig, "v": v, "at": time.monotonic()}
        return None

    # -- client
    async def bootstrap(self, addrs: list[tuple]) -> int:
        loop = asyncio.get_running_loop()
        resolved = []
        for host, port in addrs:
            try:
                infos = await loop.getaddrinfo(host, port, family=socket.AF_INET, type=socket.SOCK_DGRAM)
                resolved.append(infos[0][4][:2])
            except OSError:
                continue
        for _ in range(3):  # the first packets from a fresh socket are sometimes lost: try again
            res = await asyncio.gather(*(self.query(a, "find_node", {"target": self.id}) for a in resolved))
            for r in res:
                self._learn(r)
            if self.known:
                break
        if self.known and len(self.known) < 2 * K:
            # widen a little: ask the nodes we just learned about for our neighbourhood
            near = list(self.known.values())[:ALPHA * 2]
            for r in await asyncio.gather(*(self.query(a, "find_node", {"target": self.id}) for a in near)):
                self._learn(r)
        return len(self.known)

    def _learn(self, r: dict | None) -> None:
        if not r:
            return
        nodes = r.get(b"nodes", b"")
        for i in range(0, len(nodes) - 25, 26):
            nid, addr = nodes[i:i + 20], parse_addr(nodes[i + 20:i + 26])
            if nid != self.id:
                self.known.setdefault(nid, addr)

    async def _lookup(self, target: bytes) -> tuple[list[tuple], dict | None]:
        """Iterative 'get': returns the closest nodes that gave a token, and the freshest item seen."""
        queried: set[bytes] = set()
        tokens: dict[bytes, bytes] = {}
        best = None
        for _ in range(40):  # on the public DHT a lookup takes several hops to converge
            near = sorted(self.known.items(), key=lambda kv: _dist(kv[0], target))[:K]
            todo = [(nid, a) for nid, a in near if nid not in queried][:ALPHA]
            if not todo:
                break
            for nid, _a in todo:
                queried.add(nid)
            res = await asyncio.gather(*(self.query(a, "get", {"target": target}) for _n, a in todo))
            for (nid, _a), r in zip(todo, res):
                if not r:
                    self.known.pop(nid, None)
                    continue
                self._learn(r)
                if isinstance(r.get(b"token"), bytes):
                    tokens[nid] = r[b"token"]
                if b"v" in r and (best is None or r.get(b"seq", -1) > best.get(b"seq", -1)):
                    best = r
        near = sorted(((nid, self.known[nid]) for nid in tokens if nid in self.known),
                      key=lambda kv: _dist(kv[0], target))[:K]
        return [(nid, a, tokens[nid]) for nid, a in near], best

    async def put_mutable(self, sk: Ed25519PrivateKey, v: bytes, seq: int, salt: bytes = b"") -> int:
        k = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        if len(bencode(v)) > MAX_V:
            raise ValueError("record too big for the DHT")
        sig = sk.sign(signed_bytes(salt, seq, v))
        closest, _ = await self._lookup(target_of(k, salt))
        args = {"k": k, "seq": seq, "sig": sig, "v": v}
        if salt:
            args["salt"] = salt
        res = await asyncio.gather(*(self.query(a, "put", dict(args, token=tok)) for _n, a, tok in closest))
        return sum(1 for r in res if r is not None)

    async def get_mutable(self, pub: bytes, salt: bytes = b"") -> tuple[int, bytes] | None:
        _, best = await self._lookup(target_of(pub, salt))
        if not best:
            return None
        k, seq, v, sig = best.get(b"k"), best.get(b"seq"), best.get(b"v"), best.get(b"sig")
        if k != pub or not isinstance(seq, int) or not isinstance(v, bytes) or not isinstance(sig, bytes):
            return None
        if not check_item(pub, salt, seq, v, sig):
            return None
        return seq, v


class DhtNode(asyncio.DatagramProtocol):
    """A serving DHT node on its own UDP socket (for building a small DHT in tests)."""

    def __init__(self):
        self.transport = None
        self.dht = Dht(self._send, serve=True)

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> "DhtNode":
        await asyncio.get_running_loop().create_datagram_endpoint(lambda: self, local_addr=(host, port))
        return self

    @property
    def addr(self) -> tuple:
        return self.transport.get_extra_info("sockname")[:2]

    def connection_made(self, transport) -> None:
        self.transport = transport

    def datagram_received(self, data, addr) -> None:
        self.dht.on_packet(data, addr[:2])

    def _send(self, data: bytes, addr: tuple) -> None:
        if self.transport and not self.transport.is_closing():
            self.transport.sendto(data, addr)

    def close(self) -> None:
        if self.transport:
            self.transport.close()


async def small_dht(n: int = 6, host: str = "127.0.0.1") -> list[DhtNode]:
    """n serving nodes that know each other (a DHT on one machine, for tests)."""
    nodes = [await DhtNode().start(host) for _ in range(n)]
    for a in nodes:
        await a.dht.bootstrap([b.addr for b in nodes if b is not a])
    return nodes
