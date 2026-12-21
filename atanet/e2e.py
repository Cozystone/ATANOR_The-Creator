"""ATANET v0 end-to-end: soul and body talk so that no relay can read or forge.

Inside an E2E frame (after the 16-byte peer identity) the first byte says what follows:

    0x01 KEYX    eph_pub (32) | sig (64)
                 sig = Ed25519 over  "atanet/0 keyx\\0" | eph_pub | my_id (16) | peer_id (16)
    0x02 SEALED  counter (8, big-endian) | ChaCha20-Poly1305 ciphertext of  channel (1) | data

Keys: X25519 between the two ephemeral keys, then HKDF-SHA256 (64 bytes) with
salt "atanet/0 e2e" and info soul_id | body_id | soul_eph | body_eph.
The first 32 bytes seal soul->body, the last 32 body->soul. The AEAD nonce is
4 zero bytes and the counter; the associated data is "atanet/0".
A receiver drops any counter not larger than the last one it accepted.
"""

from __future__ import annotations

import struct

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .identity import Identity, verify
from .wire import MAX_PAYLOAD, ProtocolError

KEYX = 0x01
SEALED = 0x02

# Channels inside a sealed message.
LIFE = 0x01      # the body protocol: senses and actions. ATANET never reads it.
LESSON = 0x02    # reserved: lessons shared between beings (v3)
PRESENCE = 0x03  # reserved: commit right (lease), reunion, session control (v1)

AAD = b"atanet/0"
OVERHEAD = 16 + 1 + 8 + 16 + 1  # peer id, subtype, counter, tag, channel
MAX_DATA = MAX_PAYLOAD - OVERHEAD
_CTR = struct.Struct(">Q")


def _raw(pub) -> bytes:
    return pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


class E2ESession:
    """One end-to-end session between a soul and one of its bodies."""

    def __init__(self, me: Identity, my_role: str, peer_idb: bytes, peer_pub: bytes):
        if my_role not in ("soul", "body"):
            raise ValueError("role must be soul or body")
        self.me = me
        self.my_role = my_role
        self.peer_idb = peer_idb
        self.peer_pub = peer_pub
        self._eph = X25519PrivateKey.generate()
        self._eph_pub = _raw(self._eph.public_key())
        self._send = None
        self._recv = None
        self._send_ctr = 0
        self._recv_ctr = -1

    @property
    def ready(self) -> bool:
        return self._send is not None

    def keyx(self) -> bytes:
        msg = b"atanet/0 keyx\x00" + self._eph_pub + self.me.idb + self.peer_idb
        return bytes([KEYX]) + self._eph_pub + self.me.sign(msg)

    def on_keyx(self, inner: bytes) -> None:
        if len(inner) != 1 + 32 + 64 or inner[0] != KEYX:
            raise ProtocolError("bad key exchange")
        peer_eph, sig = inner[1:33], inner[33:97]
        msg = b"atanet/0 keyx\x00" + peer_eph + self.peer_idb + self.me.idb
        if not verify(self.peer_pub, sig, msg):
            raise ProtocolError("key exchange not signed by the peer")
        shared = self._eph.exchange(X25519PublicKey.from_public_bytes(peer_eph))
        if self.my_role == "soul":
            info = self.me.idb + self.peer_idb + self._eph_pub + peer_eph
        else:
            info = self.peer_idb + self.me.idb + peer_eph + self._eph_pub
        okm = HKDF(algorithm=hashes.SHA256(), length=64, salt=b"atanet/0 e2e", info=info).derive(shared)
        s2b, b2s = ChaCha20Poly1305(okm[:32]), ChaCha20Poly1305(okm[32:])
        self._send, self._recv = (s2b, b2s) if self.my_role == "soul" else (b2s, s2b)
        self._send_ctr, self._recv_ctr = 0, -1

    def seal(self, chan: int, data: bytes) -> bytes:
        if not self.ready:
            raise RuntimeError("keys not ready")
        if len(data) > MAX_DATA:
            raise ValueError("data too large for one sealed message")
        ctr = self._send_ctr
        self._send_ctr += 1
        nonce = b"\x00" * 4 + _CTR.pack(ctr)
        return bytes([SEALED]) + _CTR.pack(ctr) + self._send.encrypt(nonce, bytes([chan]) + data, AAD)

    def open(self, inner: bytes) -> tuple[int, bytes]:
        if not self.ready:
            raise ProtocolError("sealed message before key exchange")
        if len(inner) < 1 + 8 + 16 + 1 or inner[0] != SEALED:
            raise ProtocolError("bad sealed message")
        (ctr,) = _CTR.unpack(inner[1:9])
        if ctr <= self._recv_ctr:
            raise ProtocolError("replayed or reordered message")
        try:
            plain = self._recv.decrypt(b"\x00" * 4 + inner[1:9], inner[9:], AAD)
        except InvalidTag as e:
            raise ProtocolError("message failed authentication") from e
        self._recv_ctr = ctr
        return plain[0], plain[1:]
