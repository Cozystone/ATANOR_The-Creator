"""ATANET v1 pulse: small signed messages, sealed to one recipient.

A pulse can travel any way: inside a live session, or through a meeting server's
mailbox while the recipient is away. Only the recipient can open it, and it
proves who sent it.

    blob = ephemeral X25519 pub (32) | ChaCha20-Poly1305( sender pub (32) | sig (64) | JSON body )
    key  = HKDF-SHA256(X25519(eph, recipient link key), salt "atanet/1 pulse", info eph_pub | recipient link key)
    sig  = Ed25519 by the sender over  "atanet/1 pulse\\0" | recipient link key | JSON body
"""

from __future__ import annotations

import json

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .identity import Identity, id_of, verify

_DOMAIN = b"atanet/1 pulse\x00"
_NONCE = b"\x00" * 12


class PulseError(Exception):
    pass


def _key(shared: bytes, eph_pub: bytes, recipient: bytes) -> ChaCha20Poly1305:
    k = HKDF(algorithm=hashes.SHA256(), length=32, salt=b"atanet/1 pulse",
             info=eph_pub + recipient).derive(shared)
    return ChaCha20Poly1305(k)


def seal(sender: Identity, recipient_link_key: bytes, content: dict) -> bytes:
    body = json.dumps(content, separators=(",", ":")).encode()
    sig = sender.sign(_DOMAIN + recipient_link_key + body)
    eph = X25519PrivateKey.generate()
    eph_pub = eph.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    shared = eph.exchange(X25519PublicKey.from_public_bytes(recipient_link_key))
    return eph_pub + _key(shared, eph_pub, recipient_link_key).encrypt(_NONCE, sender.pub + sig + body, eph_pub)


def open_(recipient: Identity, blob: bytes) -> tuple[str, bytes, dict]:
    """Returns (sender id, sender identity key, content)."""
    if len(blob) < 32 + 16 + 96:
        raise PulseError("short pulse")
    eph_pub = blob[:32]
    try:
        shared = recipient.noise_priv.exchange(X25519PublicKey.from_public_bytes(eph_pub))
        pt = _key(shared, eph_pub, recipient.noise_pub).decrypt(_NONCE, blob[32:], eph_pub)
    except (InvalidTag, ValueError) as e:
        raise PulseError("cannot open pulse") from e
    sender_pub, sig, body = pt[:32], pt[32:96], pt[96:]
    if not verify(sender_pub, sig, _DOMAIN + recipient.noise_pub + body):
        raise PulseError("pulse not signed by its sender")
    try:
        content = json.loads(body.decode())
    except (ValueError, UnicodeDecodeError) as e:
        raise PulseError("pulse body is not JSON") from e
    if not isinstance(content, dict):
        raise PulseError("pulse body is not an object")
    return id_of(sender_pub), sender_pub, content
