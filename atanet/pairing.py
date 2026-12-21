"""ATANET v1 pairing: the soul gives a body everything it needs, once.

The bundle holds the soul's approval of the body, the home's identity and link
key, and the meeting servers. After that the body needs nothing and nobody:
wherever it is plugged in, it reaches its home by itself.

    python -m atanet.pairing --soul home.key --body body.key --server meet.json --out body.bundle.json
"""

from __future__ import annotations

import argparse
import json
import os

from .identity import Identity, approve_body


def make_bundle(soul: Identity, body_pub: bytes, servers: list[dict]) -> dict:
    return {
        "v": 1,
        "approval": approve_body(soul, body_pub),
        "home": {"id": soul.id, "pub": soul.pub.hex(), "noise": soul.noise_pub.hex(), "bind": soul.binding.hex()},
        "servers": servers,
    }


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atanet.pairing", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--soul", required=True, help="soul key file")
    ap.add_argument("--body", required=True, help="body key file, or the body's identity public key in hex")
    ap.add_argument("--server", action="append", required=True, help="meeting server info JSON (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    soul = Identity.load(a.soul)
    body_pub = Identity.load(a.body).pub if os.path.exists(a.body) else bytes.fromhex(a.body)
    servers = []
    for path in a.server:
        with open(path, encoding="utf-8") as f:
            servers.append(json.load(f))
    bundle = make_bundle(soul, body_pub, servers)
    with open(a.out, "x", encoding="utf-8") as f:
        json.dump(bundle, f, indent=1)
        f.write("\n")
    print(f"soul {soul.id[:12]} paired body {bundle['approval']['body'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
