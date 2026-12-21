"""ATANET identity: a key is an address.

Every soul and every body holds an Ed25519 key. Its identity is derived from the
public key, so nobody needs a registry or a certificate authority to check it:
whoever can sign with the key is that identity.

A body becomes "a body of this soul" only through an approval: a small record
signed by the soul's key that names the body's public key.

CLI:
    python -m atanet.identity new --out home.key
    python -m atanet.identity approve --soul home.key --body body.key --out body.cert.json
    python -m atanet.identity show --key home.key
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

ID_LEN = 16  # bytes of an identity on the wire
_ID_DOMAIN = b"atanet/0 id\x00"
BINDING_DOMAIN = b"atanet/1 link key\x00"


def id_bytes(pub: bytes) -> bytes:
    """The 16-byte identity of a 32-byte Ed25519 public key."""
    if len(pub) != 32:
        raise ValueError("public key must be 32 bytes")
    return hashlib.sha256(_ID_DOMAIN + pub).digest()[:ID_LEN]


def id_of(pub: bytes) -> str:
    """The identity of a public key, as 32 lowercase hex characters."""
    return id_bytes(pub).hex()


def verify(pub: bytes, sig: bytes, data: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(pub).verify(sig, data)
        return True
    except (InvalidSignature, ValueError):
        return False


def check_binding(pub: bytes, noise_pub: bytes, binding: bytes) -> bool:
    """True if the identity key `pub` vouches for the link key `noise_pub`."""
    return verify(pub, binding, BINDING_DOMAIN + noise_pub)


def canon(obj: Any) -> bytes:
    """Canonical JSON: sorted keys, no spaces, ASCII only."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


class Identity:
    """A private key and the identity it proves."""

    def __init__(self, sk: Ed25519PrivateKey):
        self._sk = sk
        self.pub: bytes = sk.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        self.idb: bytes = id_bytes(self.pub)
        self.id: str = self.idb.hex()
        # The link key (X25519) is derived from the identity seed, so one key file holds both.
        # The identity key signs the link key: that signature binds them for everyone else.
        seed = sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                serialization.NoEncryption())
        nk = HKDF(algorithm=hashes.SHA256(), length=32, salt=b"atanet/1 link key",
                  info=b"x25519 static").derive(seed)
        self.noise_priv = X25519PrivateKey.from_private_bytes(nk)
        self.noise_pub: bytes = self.noise_priv.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        self.binding: bytes = sk.sign(BINDING_DOMAIN + self.noise_pub)

    @classmethod
    def generate(cls) -> "Identity":
        return cls(Ed25519PrivateKey.generate())

    @classmethod
    def from_seed(cls, seed: bytes) -> "Identity":
        return cls(Ed25519PrivateKey.from_private_bytes(seed))

    def seed(self) -> bytes:
        return self._sk.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )

    def sign(self, data: bytes) -> bytes:
        return self._sk.sign(data)

    def save(self, path: str) -> None:
        data = json.dumps({"atanet": 0, "id": self.id, "seed": self.seed().hex()}, indent=1)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(data + "\n")

    @classmethod
    def load(cls, path: str) -> "Identity":
        with open(path, encoding="ascii") as f:
            obj = json.load(f)
        ident = cls.from_seed(bytes.fromhex(obj["seed"]))
        if obj.get("id") not in (None, ident.id):
            raise ValueError(f"{path}: id does not match key")
        return ident

    def __repr__(self) -> str:
        return f"Identity({self.id[:12]}...)"


# ---------------------------------------------------------------- approvals

APPROVAL_KIND = "body-approval"


def approve_body(soul: Identity, body_pub: bytes, issued: int | None = None) -> dict:
    """The soul's signed statement: this public key is one of my bodies."""
    body = {
        "v": 0,
        "kind": APPROVAL_KIND,
        "soul": soul.id,
        "soul_pub": soul.pub.hex(),
        "body": id_of(body_pub),
        "body_pub": body_pub.hex(),
        "issued": int(time.time() if issued is None else issued),
    }
    return {**body, "sig": soul.sign(canon(body)).hex()}


def check_approval(cert: Any, soul_id: str | None = None, body_pub: bytes | None = None) -> str | None:
    """Return None if the approval is valid, else the reason it is not."""
    if not isinstance(cert, dict):
        return "no approval"
    try:
        if cert.get("v") != 0 or cert.get("kind") != APPROVAL_KIND:
            return "unknown approval kind"
        soul_pub = bytes.fromhex(cert["soul_pub"])
        cert_body_pub = bytes.fromhex(cert["body_pub"])
        sig = bytes.fromhex(cert["sig"])
        if id_of(soul_pub) != cert["soul"]:
            return "approval soul id does not match its key"
        if id_of(cert_body_pub) != cert["body"]:
            return "approval body id does not match its key"
        if soul_id is not None and cert["soul"] != soul_id:
            return "approval is for another soul"
        if body_pub is not None and cert_body_pub != body_pub:
            return "approval is for another body"
        unsigned = {k: v for k, v in cert.items() if k != "sig"}
        if not verify(soul_pub, sig, canon(unsigned)):
            return "approval signature is invalid"
    except (KeyError, ValueError, TypeError):
        return "malformed approval"
    return None


# ---------------------------------------------------------------- revocation

REVOKE_KIND = "body-revocation"


def revoke_body(soul: Identity, body_id: str, issued: int | None = None) -> dict:
    """The soul's signed statement: this body is no longer mine."""
    body = {"v": 0, "kind": REVOKE_KIND, "soul": soul.id, "soul_pub": soul.pub.hex(), "body": body_id,
            "issued": int(time.time() if issued is None else issued)}
    return {**body, "sig": soul.sign(canon(body)).hex()}


def check_revocation(rev: Any) -> str | None:
    """Return None if the revocation is validly signed by its soul, else the reason."""
    if not isinstance(rev, dict):
        return "no revocation"
    try:
        if rev.get("v") != 0 or rev.get("kind") != REVOKE_KIND:
            return "unknown revocation kind"
        soul_pub = bytes.fromhex(rev["soul_pub"])
        if id_of(soul_pub) != rev["soul"]:
            return "revocation soul id does not match its key"
        unsigned = {k: v for k, v in rev.items() if k != "sig"}
        if not verify(soul_pub, bytes.fromhex(rev["sig"]), canon(unsigned)):
            return "revocation signature is invalid"
    except (KeyError, ValueError, TypeError):
        return "malformed revocation"
    return None


# ---------------------------------------------------------------- CLI


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atanet.identity", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("new", help="make a new key file (never commit it)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("approve", help="the soul approves a body")
    p.add_argument("--soul", required=True, help="soul key file")
    p.add_argument("--body", required=True, help="body key file, or a body public key in hex")
    p.add_argument("--out", required=True)
    p = sub.add_parser("show", help="print the identity of a key file")
    p.add_argument("--key", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "new":
        ident = Identity.generate()
        ident.save(a.out)
        print(ident.id)
    elif a.cmd == "approve":
        soul = Identity.load(a.soul)
        body_pub = Identity.load(a.body).pub if os.path.exists(a.body) else bytes.fromhex(a.body)
        cert = approve_body(soul, body_pub)
        with open(a.out, "x", encoding="ascii") as f:
            json.dump(cert, f, indent=1)
            f.write("\n")
        print(f"soul {cert['soul']} approved body {cert['body']}")
    elif a.cmd == "show":
        ident = Identity.load(a.key)
        print(f"id    {ident.id}\npub   {ident.pub.hex()}\nlink  {ident.noise_pub.hex()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
