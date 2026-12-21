"""Noise IK handshake (Noise_IK_25519_ChaChaPoly_SHA256), after the Noise Protocol Framework, revision 34.

The same handshake shape WireGuard uses: the initiator already knows the
responder's static key, so authentication is one round trip and the
initiator's first message is already encrypted.

    <- s
    ...
    -> e, es, s, ss
    <- e, ee, se

Transport messages use explicit 64-bit counters as nonces (as WireGuard does),
so packets may arrive out of order over UDP.
"""

from __future__ import annotations

import hashlib
import hmac
import struct

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

PROTOCOL_NAME = b"Noise_IK_25519_ChaChaPoly_SHA256"
DHLEN = 32
HASHLEN = 32
TAGLEN = 16


class NoiseError(Exception):
    pass


def _hash(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _hmac(key: bytes, data: bytes) -> bytes:
    return hmac.new(key, data, hashlib.sha256).digest()


def _hkdf2(ck: bytes, ikm: bytes) -> tuple[bytes, bytes]:
    temp = _hmac(ck, ikm)
    out1 = _hmac(temp, b"\x01")
    out2 = _hmac(temp, out1 + b"\x02")
    return out1, out2


def _nonce(n: int) -> bytes:
    return b"\x00" * 4 + struct.pack("<Q", n)


def _raw(pub) -> bytes:
    return pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _dh(priv: X25519PrivateKey, pub: bytes) -> bytes:
    try:
        return priv.exchange(X25519PublicKey.from_public_bytes(pub))
    except ValueError as e:  # low-order point
        raise NoiseError("bad public key") from e


class CipherState:
    def __init__(self, k: bytes | None = None):
        self.k = k
        self.n = 0
        self._aead = ChaCha20Poly1305(k) if k else None

    def has_key(self) -> bool:
        return self.k is not None

    def encrypt_ad(self, ad: bytes, pt: bytes) -> bytes:
        if not self._aead:
            return pt
        ct = self._aead.encrypt(_nonce(self.n), pt, ad)
        self.n += 1
        return ct

    def decrypt_ad(self, ad: bytes, ct: bytes) -> bytes:
        if not self._aead:
            return ct
        try:
            pt = self._aead.decrypt(_nonce(self.n), ct, ad)
        except InvalidTag as e:
            raise NoiseError("decryption failed") from e
        self.n += 1
        return pt

    # explicit-nonce transport use
    def encrypt_n(self, n: int, ad: bytes, pt: bytes) -> bytes:
        return self._aead.encrypt(_nonce(n), pt, ad)

    def decrypt_n(self, n: int, ad: bytes, ct: bytes) -> bytes:
        try:
            return self._aead.decrypt(_nonce(n), ct, ad)
        except InvalidTag as e:
            raise NoiseError("decryption failed") from e


class SymmetricState:
    def __init__(self):
        name = PROTOCOL_NAME
        self.h = name + b"\x00" * (HASHLEN - len(name)) if len(name) <= HASHLEN else _hash(name)
        self.ck = self.h
        self.cs = CipherState()

    def mix_key(self, ikm: bytes) -> None:
        self.ck, temp_k = _hkdf2(self.ck, ikm)
        self.cs = CipherState(temp_k)

    def mix_hash(self, data: bytes) -> None:
        self.h = _hash(self.h + data)

    def encrypt_and_hash(self, pt: bytes) -> bytes:
        ct = self.cs.encrypt_ad(self.h, pt)
        self.mix_hash(ct)
        return ct

    def decrypt_and_hash(self, ct: bytes) -> bytes:
        pt = self.cs.decrypt_ad(self.h, ct)
        self.mix_hash(ct)
        return pt

    def split(self) -> tuple[CipherState, CipherState]:
        k1, k2 = _hkdf2(self.ck, b"")
        return CipherState(k1), CipherState(k2)


class Initiator:
    """IK initiator: knows the responder's static key in advance."""

    def __init__(self, s: X25519PrivateKey, rs: bytes, prologue: bytes = b""):
        self.ss = SymmetricState()
        self.ss.mix_hash(prologue)
        self.ss.mix_hash(rs)
        self.s = s
        self.rs = rs
        self.e = X25519PrivateKey.generate()

    def write_message_1(self, payload: bytes) -> bytes:
        ss = self.ss
        e_pub = _raw(self.e.public_key())
        ss.mix_hash(e_pub)
        ss.mix_key(_dh(self.e, self.rs))
        enc_s = ss.encrypt_and_hash(_raw(self.s.public_key()))
        ss.mix_key(_dh(self.s, self.rs))
        return e_pub + enc_s + ss.encrypt_and_hash(payload)

    def read_message_2(self, msg: bytes) -> tuple[bytes, CipherState, CipherState]:
        """Returns (payload, send cipher, receive cipher)."""
        if len(msg) < DHLEN + TAGLEN:
            raise NoiseError("short message 2")
        ss = self.ss
        re = msg[:DHLEN]
        ss.mix_hash(re)
        ss.mix_key(_dh(self.e, re))
        ss.mix_key(_dh(self.s, re))
        payload = ss.decrypt_and_hash(msg[DHLEN:])
        c1, c2 = ss.split()
        return payload, c1, c2


class Responder:
    """IK responder: learns the initiator's static key from message 1."""

    def __init__(self, s: X25519PrivateKey, prologue: bytes = b""):
        self.ss = SymmetricState()
        self.ss.mix_hash(prologue)
        self.ss.mix_hash(_raw(s.public_key()))
        self.s = s
        self.rs: bytes | None = None
        self.re: bytes | None = None

    def read_message_1(self, msg: bytes) -> bytes:
        """Returns the payload; the initiator's static key is then in self.rs."""
        if len(msg) < DHLEN + DHLEN + TAGLEN + TAGLEN:
            raise NoiseError("short message 1")
        ss = self.ss
        self.re = msg[:DHLEN]
        ss.mix_hash(self.re)
        ss.mix_key(_dh(self.s, self.re))
        self.rs = ss.decrypt_and_hash(msg[DHLEN:DHLEN + DHLEN + TAGLEN])
        ss.mix_key(_dh(self.s, self.rs))
        return ss.decrypt_and_hash(msg[DHLEN + DHLEN + TAGLEN:])

    def write_message_2(self, payload: bytes) -> tuple[bytes, CipherState, CipherState]:
        """Returns (message, send cipher, receive cipher)."""
        ss = self.ss
        e = X25519PrivateKey.generate()
        e_pub = _raw(e.public_key())
        ss.mix_hash(e_pub)
        ss.mix_key(_dh(e, self.re))
        ss.mix_key(_dh(e, self.rs))
        msg = e_pub + ss.encrypt_and_hash(payload)
        c1, c2 = ss.split()
        return msg, c2, c1
