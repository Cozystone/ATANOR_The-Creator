"""ATANET v1 meeting server: where homes and bodies first find each other.

Anyone can run one. It knows who is here and where (the outside address it sees),
introduces a soul's home to that soul's bodies so they can open a direct path,
carries their end-to-end packets when no direct path opens, and keeps small
sealed pulses for whoever is away. It reads none of it: what it carries is
encrypted between the home and the body, and it holds no secrets but its own key.

    python -m atanet.meet --key meet.key --host 0.0.0.0 --udp 48100 --tcp 48443 --announce PUBLIC_HOST
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import ssl as ssl_mod
import time
from collections import deque
from typing import Iterable

from .identity import Identity, check_approval, check_revocation
from .link import (
    BYE, INIT, INTRO, INTRO_REQ, MAIL, MAILED, PING, PONG, PROLOGUE, RELAY, RELAYED, RESP, REVOKE, DATA,
    LinkError, Session, TcpLink, Udp, check_packet, check_proof, data_receiver, make_proof, new_index,
    pack_resp, parse_records, rec, send_to, unpack_init,
)
from .noise import NoiseError, Responder

log = logging.getLogger("atanet.meet")


class Member:
    def __init__(self, proof: dict, session: Session, addr):
        self.id: str = proof["id"]
        self.idb: bytes = bytes.fromhex(proof["id"])
        self.role: str = proof["role"]
        self.soul: str = proof["soul"]
        self.session = session
        self.addr = addr
        self.since = time.monotonic()

    def udp_addr(self):
        return list(self.addr[1]) if self.addr[0] == "udp" else None

    def __repr__(self) -> str:
        return f"{self.role}:{self.id[:8]}"


class MeetServer:
    def __init__(self, identity: Identity | None = None, dead_after: float = 30.0, mail_max: int = 64,
                 mail_ttl: float = 86400.0, revoked: Iterable[str] = (), max_bodies: int = 8):
        self.me = identity or Identity.generate()
        self.dead_after = dead_after
        self.mail_max = mail_max
        self.mail_ttl = mail_ttl
        self.revoked = set(revoked)
        self.max_bodies = max_bodies  # bodies per soul: a policy, not a constant
        self.by_idx: dict[int, Member] = {}
        self.by_id: dict[str, Member] = {}
        self.mail: dict[bytes, deque] = {}
        self.udp = Udp(self._on_packet)
        self.tcp_server: asyncio.base_events.Server | None = None
        self.tcp_links: set[TcpLink] = set()
        self.tap = None  # test hook: sees every relayed or mailed payload
        self.relayed = 0
        self._tasks: list[asyncio.Task] = []

    def info(self, host: str) -> dict:
        """What a home or body needs to reach this server (goes into pairing bundles)."""
        udp = self.udp.local[1]
        tcp = self.tcp_server.sockets[0].getsockname()[1] if self.tcp_server else None
        return {"id": self.me.id, "pub": self.me.pub.hex(), "noise": self.me.noise_pub.hex(),
                "bind": self.me.binding.hex(), "host": host, "udp": udp, "tcp": tcp}

    async def start(self, host: str = "127.0.0.1", udp_port: int = 0, tcp_port: int | None = 0,
                    ssl: ssl_mod.SSLContext | None = None) -> "MeetServer":
        await self.udp.open(host, udp_port)
        if tcp_port is not None:
            self.tcp_server = await asyncio.start_server(self._on_tcp, host, tcp_port, ssl=ssl)
        self._tasks.append(asyncio.create_task(self._reaper()))
        log.info("meeting server %s on udp %s", self.me.id[:8], self.udp.local)
        return self

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        self.udp.close()
        for link in list(self.tcp_links):
            link.close()
        if self.tcp_server:
            self.tcp_server.close()
            await self.tcp_server.wait_closed()

    async def _on_tcp(self, reader, writer) -> None:
        link = TcpLink(reader, writer, self._on_packet)
        self.tcp_links.add(link)
        try:
            await link.run()
        finally:
            self.tcp_links.discard(link)

    # -- packets
    def _on_packet(self, data: bytes, addr) -> None:
        try:
            t = check_packet(data)
            if t == INIT:
                self._on_init(data, addr)
            elif t == DATA:
                m = self.by_idx.get(data_receiver(data))
                if m is None:
                    return
                pt = m.session.open(data)
                if addr != m.addr:  # the member moved (new address or port): follow it
                    m.addr = addr
                for rt, body in parse_records(pt):
                    self._on_record(m, rt, body)
        except (LinkError, NoiseError, ValueError) as e:
            log.debug("dropped packet: %s", e)

    def _check(self, p: dict) -> str | None:
        if p["id"] in self.revoked:
            return "revoked"
        if p.get("role") == "soul":
            return None if p.get("soul") == p["id"] else "a soul registers as itself"
        if p.get("role") == "body":
            if p.get("soul") in self.revoked:
                return "soul revoked"
            return check_approval(p.get("cert"), soul_id=p.get("soul"), body_pub=p["pub_bytes"])
        return "unknown role"

    def _on_init(self, data: bytes, addr) -> None:
        sender_idx, msg1 = unpack_init(data)
        r = Responder(self.me.noise_priv, PROLOGUE)
        proof = check_proof(r.read_message_1(msg1), r.rs)
        reason = self._check(proof)
        if reason:
            log.info("refused %s %s: %s", proof.get("role"), proof["id"][:8], reason)
            return  # no answer: refusals do not teach strangers anything
        local_idx = new_index()
        msg2, send, recv = r.write_message_2(make_proof(self.me, "meet", self.me.id))
        m = Member(proof, Session(local_idx, sender_idx, send, recv), addr)
        old = self.by_id.get(m.id)
        if old is not None:
            self.by_idx.pop(old.session.local_idx, None)
        if m.role == "body":
            fam = [x for x in self.by_id.values() if x.role == "body" and x.soul == m.soul and x.id != m.id]
            while len(fam) >= self.max_bodies:
                oldest = min(fam, key=lambda x: x.since)
                fam.remove(oldest)
                self._drop(oldest)
        self.by_idx[local_idx] = m
        self.by_id[m.id] = m
        send_to(self.udp, addr, pack_resp(local_idx, sender_idx, msg2))
        log.info("registered %s (soul %s)", m, m.soul[:8])
        self._flush_mail(m)

    def _send(self, m: Member, records: bytes) -> None:
        send_to(self.udp, m.addr, m.session.seal(records))

    def _family(self, a: Member, b: Member) -> bool:
        return a.soul == b.soul and a.id != b.id

    def _peer(self, m: Member, idb: bytes) -> Member | None:
        target = self.by_id.get(idb.hex())
        return target if target is not None and self._family(m, target) else None

    def _on_record(self, m: Member, t: int, body: bytes) -> None:
        if t == PING:
            self._send(m, rec(PONG, body))
        elif t == PONG:
            pass
        elif t == INTRO_REQ and len(body) == 16:
            peer = self._peer(m, body)
            if peer:
                self._send(m, rec(INTRO, json.dumps({"id": peer.id, "udp": peer.udp_addr()}).encode()))
                self._send(peer, rec(INTRO, json.dumps({"id": m.id, "udp": m.udp_addr()}).encode()))
        elif t == RELAY and len(body) > 16:
            peer = self._peer(m, body[:16])
            if peer:
                if self.tap:
                    self.tap(body[16:])
                self.relayed += 1
                self._send(peer, rec(RELAYED, m.idb + body[16:]))
        elif t == MAIL and len(body) > 16:
            self._on_mail(m, body[:16], body[16:])
        elif t == REVOKE:
            self._on_revoke(m, body)
        elif t == BYE:
            self._drop(m)

    def _on_mail(self, m: Member, dest: bytes, blob: bytes) -> None:
        dest_id = dest.hex()
        # A body may write only to its soul; a soul only to its own bodies (by approval) or itself.
        if m.role == "body" and dest_id != m.soul:
            return
        if self.tap:
            self.tap(blob)
        target = self.by_id.get(dest_id)
        if target is not None and (m.role == "body" or target.soul == m.id):
            self._send(target, rec(MAILED, m.idb + blob))
            return
        if m.role == "soul" and target is not None and target.soul != m.id:
            return
        q = self.mail.setdefault(dest, deque(maxlen=self.mail_max))
        q.append((time.monotonic(), m.idb, m.id if m.role == "soul" else m.soul, blob))

    def _flush_mail(self, m: Member) -> None:
        q = self.mail.pop(m.idb, None)
        if not q:
            return
        now = time.monotonic()
        for ts, src, src_soul, blob in q:
            if now - ts <= self.mail_ttl and src_soul == m.soul:
                self._send(m, rec(MAILED, src + blob))

    def _on_revoke(self, m: Member, body: bytes) -> None:
        try:
            rev = json.loads(body.decode())
        except (ValueError, UnicodeDecodeError):
            return
        if m.role != "soul" or check_revocation(rev) or rev.get("soul") != m.id:
            return
        self.revoked.add(rev["body"])
        target = self.by_id.get(rev["body"])
        if target is not None:
            self._drop(target)
        log.info("soul %s revoked body %s", m.id[:8], rev["body"][:8])

    def _drop(self, m: Member) -> None:
        if self.by_id.get(m.id) is m:
            del self.by_id[m.id]
        self.by_idx.pop(m.session.local_idx, None)

    async def _reaper(self) -> None:
        while True:
            await asyncio.sleep(min(1.0, self.dead_after / 4))
            now = time.monotonic()
            for m in list(self.by_id.values()):
                if now - m.session.last_rx > self.dead_after:
                    log.info("%s silent, dropped", m)
                    self._drop(m)

    def status(self) -> dict:
        return {"members": len(self.by_id), "relayed": self.relayed,
                "mail": sum(len(q) for q in self.mail.values())}


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atanet.meet", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", help="server key file (a fresh key is made if absent)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--udp", type=int, default=48100)
    ap.add_argument("--tcp", type=int, default=48443, help="TCP fallback port (use 443 in the field)")
    ap.add_argument("--tls-cert")
    ap.add_argument("--tls-key")
    ap.add_argument("--announce", required=True, help="public host name or address that homes and bodies dial")
    ap.add_argument("--info-out", help="write the server info (for pairing) to this file")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(message)s")
    ctx = None
    if a.tls_cert:
        ctx = ssl_mod.create_default_context(ssl_mod.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(a.tls_cert, a.tls_key)
    server = MeetServer(Identity.load(a.key) if a.key else None)

    async def serve():
        await server.start(a.host, a.udp, a.tcp, ssl=ctx)
        info = json.dumps(dict(server.info(a.announce), tls=bool(ctx)), indent=1)
        if a.info_out:
            with open(a.info_out, "w", encoding="ascii") as f:
                f.write(info + "\n")
        print(info, flush=True)
        await asyncio.Event().wait()

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
